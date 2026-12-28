/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/aoti/slim/core/slim_tensor.h>
#include <executorch/backends/cuda/runtime/backend_options.h>
#include <executorch/backends/cuda/runtime/cuda_kv_cache.h>
#include <executorch/backends/cuda/runtime/cuda_kv_pool.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/runtime/core/evalue.h>
#include <gtest/gtest.h>
#include <array>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cu = ::executorch::backends::cuda;
namespace cache = ::executorch::extension::llm::cache;
namespace aoti = ::executorch::backends::aoti;
namespace slim = ::executorch::backends::aoti::slim;
namespace slimc10 = ::executorch::backends::aoti::slim::c10;
using ::executorch::runtime::Error;
using ::executorch::runtime::EValue;

namespace {

struct Binding {
  void* data{nullptr};
  slimc10::ScalarType dtype{slimc10::ScalarType::Undefined};
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
};

struct FakeContainer {
  std::vector<std::string> internal_names;
  std::vector<std::string> fqns;
  std::unordered_map<std::string, Binding> bound;
  int updates{0};
  // Compiled metadata the fake reports for a constant index. Unset entries
  // report what the most recent make_cache() geometry and config declare.
  std::unordered_map<size_t, int32_t> dtype_override{};
  size_t last_update_pairs{0};
  // Compiled dtype and bytes by FQN, for constants make_cache() cannot
  // describe: storage built straight on a CudaKVPool, side buffers, and
  // programs compiled for another geometry than the cache's.
  std::unordered_map<std::string, std::pair<int32_t, size_t>> declared{};
  // Compiled shape by FQN, as the serialized FQN-weight metadata carries it.
  std::unordered_map<std::string, std::vector<int64_t>> shapes{};
};

// Declares `fqn` as compiled with `dtype` and contiguous `sizes`.
void declare(
    FakeContainer& container,
    const std::string& fqn,
    slimc10::ScalarType dtype,
    std::initializer_list<int64_t> sizes) {
  size_t bytes = slimc10::elementSize(dtype);
  for (const int64_t size : sizes) {
    bytes *= static_cast<size_t>(size);
  }
  container.declared[fqn] = {static_cast<int32_t>(dtype), bytes};
  container.shapes[fqn] = sizes;
}

// What the program under test was "compiled" with, for the fake's defaults.
struct Compiled {
  cache::CacheGeometry geometry;
  cache::CacheConfig config;
};
Compiled& compiled() {
  static Compiled value;
  return value;
}

std::shared_ptr<cache::Cache> make_cache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  compiled() = Compiled{geometry, cfg};
  return cu::make_cuda_sequence_kv_cache(geometry, cfg);
}

// Rows the compiled program declares for one layer's K or V: the capacity,
// or window + max_write - 1 for a ring.
int64_t declared_rows(
    const cache::LayerGeometry& layer,
    const cache::CacheConfig& cfg) {
  return layer.policy.kind == cache::LayerPolicy::Kind::Ring
      ? layer.policy.window + cfg.max_write.value_or(1) - 1
      : cfg.capacity;
}

// Bytes the compiled program declares for one layer's K or V: BSHD at the
// declared rows.
size_t declared_bytes(
    const cache::LayerGeometry& layer,
    const cache::CacheConfig& cfg) {
  return static_cast<size_t>(declared_rows(layer, cfg)) * layer.n_kv_heads *
      layer.head_dim *
      slimc10::elementSize(static_cast<slimc10::ScalarType>(cfg.kv_dtype));
}

size_t layer_of(const std::string& fqn) {
  const std::string prefix = "__et_offgraph_kv_layer_";
  return std::stoul(fqn.substr(prefix.size()));
}

// The shapes the serialized metadata carries for the container's off-graph
// constants: what declare() recorded, else what the most recent make_cache()
// geometry and config declare for a layer.
std::unordered_map<std::string, std::vector<int64_t>> compiled_shapes(
    const FakeContainer& container) {
  std::unordered_map<std::string, std::vector<int64_t>> shapes;
  const auto& layers = compiled().geometry.layers;
  for (const std::string& fqn : container.fqns) {
    const auto declared = container.shapes.find(fqn);
    if (declared != container.shapes.end()) {
      shapes[fqn] = declared->second;
    } else if (
        fqn.rfind("__et_offgraph_kv_layer_", 0) == 0 &&
        layer_of(fqn) < layers.size()) {
      const auto& layer = layers[layer_of(fqn)];
      shapes[fqn] = {
          1,
          declared_rows(layer, compiled().config),
          layer.n_kv_heads,
          layer.head_dim};
    }
  }
  return shapes;
}

Error get_num_constants(
    aoti::AOTInductorModelContainerHandle container,
    size_t* count) {
  *count = reinterpret_cast<FakeContainer*>(container)->fqns.size();
  return Error::Ok;
}

Error get_constant_name(
    aoti::AOTInductorModelContainerHandle container,
    size_t index,
    const char** name) {
  *name = reinterpret_cast<FakeContainer*>(container)
              ->internal_names.at(index)
              .c_str();
  return Error::Ok;
}

Error get_constant_fqn(
    aoti::AOTInductorModelContainerHandle container,
    size_t index,
    const char** fqn) {
  *fqn = reinterpret_cast<FakeContainer*>(container)->fqns.at(index).c_str();
  return Error::Ok;
}

Error get_constant_dtype(
    aoti::AOTInductorModelContainerHandle container,
    size_t index,
    int32_t* dtype) {
  auto* fake = reinterpret_cast<FakeContainer*>(container);
  const auto it = fake->dtype_override.find(index);
  if (it != fake->dtype_override.end()) {
    *dtype = it->second;
    return Error::Ok;
  }
  const auto declared = fake->declared.find(fake->fqns.at(index));
  *dtype = declared != fake->declared.end() ? declared->second.first
                                            : compiled().config.kv_dtype;
  return Error::Ok;
}

Error get_constant_data_size(
    aoti::AOTInductorModelContainerHandle container,
    size_t index,
    size_t* data_size) {
  auto* fake = reinterpret_cast<FakeContainer*>(container);
  const std::string& fqn = fake->fqns.at(index);
  const auto declared = fake->declared.find(fqn);
  if (declared != fake->declared.end()) {
    *data_size = declared->second.second;
    return Error::Ok;
  }
  *data_size = declared_bytes(
      compiled().geometry.layers.at(layer_of(fqn)), compiled().config);
  return Error::Ok;
}

Error update_pairs(
    aoti::AOTInductorModelContainerHandle container,
    const aoti::AOTInductorConstantMapEntry* pairs,
    size_t count,
    bool,
    bool) {
  auto* fake = reinterpret_cast<FakeContainer*>(container);
  ++fake->updates;
  fake->last_update_pairs = count;
  for (size_t index = 0; index < count; ++index) {
    auto* tensor = reinterpret_cast<slim::SlimTensor*>(pairs[index].handle);
    fake->bound[pairs[index].name] = Binding{
        tensor->data_ptr(),
        tensor->dtype(),
        std::vector<int64_t>(tensor->sizes().begin(), tensor->sizes().end()),
        std::vector<int64_t>(
            tensor->strides().begin(), tensor->strides().end())};
  }
  return Error::Ok;
}

cu::CudaDelegateHandle make_handle(FakeContainer& container) {
  cu::CudaDelegateHandle handle;
  handle.container_handle =
      reinterpret_cast<aoti::AOTInductorModelContainerHandle>(&container);
  handle.get_num_constants = get_num_constants;
  handle.get_constant_name = get_constant_name;
  handle.get_constant_original_fqn = get_constant_fqn;
  handle.get_constant_dtype = get_constant_dtype;
  handle.get_constant_data_size = get_constant_data_size;
  handle.update_user_managed_constant_buffer_pairs = update_pairs;
  handle.offgraph_kv_sizes = compiled_shapes(container);
  return handle;
}

bool has_cuda_device() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

constexpr int kHeads = 2;
constexpr int kDim = 8;
constexpr int kRow = kHeads * kDim; // elements in one sequence row

cache::CacheGeometry flat_and_ring(int window) {
  cache::CacheGeometry geometry;
  geometry.layers = {
      {{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim},
      {{cache::LayerPolicy::Kind::Ring, window}, kHeads, kDim},
  };
  return geometry;
}

FakeContainer flat_and_ring_container() {
  return FakeContainer{
      {"flat_k", "flat_v", "ring_k", "ring_v"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_layer_1_k",
       "__et_offgraph_kv_layer_1_v"},
      {},
      0};
}

std::vector<uint16_t> iota_rows(int rows) {
  std::vector<uint16_t> values(static_cast<size_t>(rows) * kRow);
  for (size_t index = 0; index < values.size(); ++index) {
    values[index] = static_cast<uint16_t>(index + 1);
  }
  return values;
}

std::vector<uint16_t> read_rows(void* device, int rows) {
  std::vector<uint16_t> values(static_cast<size_t>(rows) * kRow);
  EXPECT_EQ(
      cudaMemcpy(
          values.data(),
          device,
          values.size() * sizeof(uint16_t),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  return values;
}

class CudaKVCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!has_cuda_device()) {
      GTEST_SKIP() << "CUDA device required";
    }
  }

  static cache::CacheConfig config(int capacity, int initial, int max_write) {
    cache::CacheConfig cfg;
    cfg.capacity = capacity;
    cfg.initial_capacity = initial;
    cfg.max_write = max_write;
    cfg.kv_dtype = static_cast<int>(slimc10::ScalarType::BFloat16);
    return cfg;
  }
};

} // namespace

TEST_F(CudaKVCacheTest, LayersGrowGeometricallyAndKeepHistory) {
  constexpr int kWindow = 4;
  constexpr int kMaxWrite = 9;
  auto cache_ptr = make_cache(flat_and_ring(kWindow), config(32, 4, kMaxWrite));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto container = flat_and_ring_container();
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());
  // Nothing is allocated until the first step asks for it.
  EXPECT_EQ(kv.metrics().allocated_bytes, 0);

  // A ring starts as small as a flat layer: it cannot wrap before it is full.
  ASSERT_EQ(kv.prepare_step(3, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  constexpr int kRingRows = kWindow + kMaxWrite - 1;
  constexpr int64_t kRowBytes = kRow * static_cast<int64_t>(sizeof(uint16_t));
  EXPECT_EQ(kv.metrics().flat_capacity, 4);
  EXPECT_EQ(kv.metrics().growth_count, 0);
  EXPECT_EQ(kv.metrics().allocated_bytes, 2 * (4 + 4) * kRowBytes);

  // Stand in for the kernels: the step writes rows [0, 3) of both layers.
  const auto history = iota_rows(3);
  for (const char* name : {"flat_k", "ring_k"}) {
    ASSERT_EQ(
        cudaMemcpy(
            container.bound[name].data,
            history.data(),
            history.size() * sizeof(uint16_t),
            cudaMemcpyHostToDevice),
        cudaSuccess);
  }
  void* first_flat = container.bound["flat_k"].data;
  void* first_ring = container.bound["ring_k"].data;
  ASSERT_EQ(kv.commit_step(3), Error::Ok);

  // 3 + 2 > 4: doubles to 8, moves both layers, keeps what was written.
  ASSERT_EQ(kv.prepare_step(2, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(kv.metrics().flat_capacity, 8);
  EXPECT_EQ(kv.metrics().growth_count, 1);
  EXPECT_NE(container.bound["flat_k"].data, first_flat);
  EXPECT_NE(container.bound["ring_k"].data, first_ring);
  EXPECT_EQ(read_rows(container.bound["flat_k"].data, 3), history);
  EXPECT_EQ(read_rows(container.bound["ring_k"].data, 3), history);
  ASSERT_EQ(kv.commit_step(2), Error::Ok);

  // A step wider than doubling asks for: grows straight to what it needs. The
  // ring stops at its slots and no longer moves.
  ASSERT_EQ(kv.prepare_step(9, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(kv.metrics().flat_capacity, 16);
  EXPECT_EQ(kv.metrics().allocated_bytes, 2 * (16 + kRingRows) * kRowBytes);
  void* full_ring = container.bound["ring_k"].data;
  ASSERT_EQ(kv.commit_step(9), Error::Ok);
  ASSERT_EQ(kv.prepare_step(9, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(kv.metrics().flat_capacity, 32);
  EXPECT_EQ(kv.metrics().growth_count, 3);
  EXPECT_EQ(kv.metrics().allocated_bytes, 2 * (32 + kRingRows) * kRowBytes);
  EXPECT_EQ(container.bound["ring_k"].data, full_ring);
  ASSERT_EQ(kv.commit_step(9), Error::Ok);

  // Filling to exactly the declared capacity needs no growth; one more token
  // past it is refused, not grown into.
  ASSERT_EQ(kv.prepare_step(9, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(kv.metrics().growth_count, 3);
  ASSERT_EQ(kv.commit_step(9), Error::Ok);
  EXPECT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::InvalidArgument);
  EXPECT_EQ(kv.metrics().logical_length, 32);

  // A reset keeps the grown storage, so it neither regrows nor moves.
  cache_ptr->as<cache::SequenceControl>()->clear();
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(kv.metrics().logical_length, 0);
  EXPECT_EQ(kv.metrics().flat_capacity, 32);
  EXPECT_EQ(kv.metrics().growth_count, 3);
  kv.forget_handle(&handle);
}

TEST_F(CudaKVCacheTest, MetricsClampFlatCapacityAtTheFlatLayers) {
  // The ring's ceiling (4 + 8 - 1 = 11) dominates the flat capacity, so
  // doubling from 6 rows lands the shared count at 11 while the flat layer
  // caps at 8. metrics must report what the flat layers hold.
  auto cache_ptr = make_cache(flat_and_ring(4), config(8, 3, 8));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto container = flat_and_ring_container();
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());
  for (int token = 0; token < 7; ++token) {
    ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.commit_step(1), Error::Ok);
  }
  EXPECT_EQ(kv.metrics().logical_length, 7);
  EXPECT_EQ(kv.metrics().flat_capacity, 8);
  EXPECT_EQ(kv.metrics().growth_count, 2);
  kv.forget_handle(&handle);
}

TEST_F(CudaKVCacheTest, BindsTheDeclaredShapeOverTheCurrentAllocation) {
  constexpr int kWindow = 4;
  constexpr int kMaxWrite = 4;
  auto cache_ptr = make_cache(flat_and_ring(kWindow), config(64, 8, kMaxWrite));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto container = flat_and_ring_container();
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());

  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);

  // The program's own declaration: BSHD at the maximum rows, although only
  // 8 flat rows are allocated. The ring is fixed at window + max_write - 1.
  const std::vector<int64_t> flat_sizes{1, 64, kHeads, kDim};
  const std::vector<int64_t> flat_strides{64 * kRow, kRow, kDim, 1};
  const std::vector<int64_t> ring_sizes{
      1, kWindow + kMaxWrite - 1, kHeads, kDim};
  EXPECT_EQ(container.bound["flat_k"].sizes, flat_sizes);
  EXPECT_EQ(container.bound["flat_k"].strides, flat_strides);
  EXPECT_EQ(container.bound["flat_v"].sizes, flat_sizes);
  EXPECT_EQ(container.bound["ring_k"].sizes, ring_sizes);
  EXPECT_EQ(kv.metrics().flat_capacity, 8);

  // Rebinding is cached until storage moves.
  const int updates = container.updates;
  ASSERT_EQ(kv.commit_step(1), Error::Ok);
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(container.updates, updates);
  kv.forget_handle(&handle);
}

TEST_F(CudaKVCacheTest, GrowthIsOrderedOnTheStepStream) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim}};
  auto cache_ptr = make_cache(geometry, config(1 << 16, 4, 4096));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  FakeContainer container{
      {"flat_k", "flat_v"},
      {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
      {},
      0};
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());

  // Enough rows that an unordered copy would plausibly overtake the write.
  constexpr int kRows = 4096;
  ASSERT_EQ(kv.prepare_step(kRows, stream), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  const auto history = iota_rows(kRows);
  // The "kernel" writes asynchronously on the step stream, exactly as the
  // compiled program would; nothing waits for it before the next step grows.
  ASSERT_EQ(
      cudaMemcpyAsync(
          container.bound["flat_k"].data,
          history.data(),
          history.size() * sizeof(uint16_t),
          cudaMemcpyHostToDevice,
          stream),
      cudaSuccess);
  ASSERT_EQ(kv.commit_step(kRows), Error::Ok);

  ASSERT_EQ(kv.prepare_step(1, stream), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(kv.metrics().growth_count, 1);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(read_rows(container.bound["flat_k"].data, kRows), history);
  kv.forget_handle(&handle);
  cache_ptr.reset();
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(CudaKVCacheTest, FailedGrowthLeavesTheCacheAsItWas) {
  // Layer 0 grows first and fits; layer 1 is sized so its growth cannot be
  // allocated on any device (tens of GB per row times tens of thousands of
  // rows), so the failure lands after one layer has already grown.
  constexpr int kHugeDim = 1 << 22;
  cache::CacheGeometry geometry;
  geometry.layers = {
      {{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim},
      {{cache::LayerPolicy::Kind::Flat, 0}, 1, kHugeDim},
  };
  auto cache_ptr = make_cache(geometry, config(1 << 16, 4, 1 << 16));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  FakeContainer container{
      {"small_k", "small_v", "huge_k", "huge_v"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_layer_1_k",
       "__et_offgraph_kv_layer_1_v"},
      {},
      0};
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());

  ASSERT_EQ(kv.prepare_step(3, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  const auto history = iota_rows(3);
  ASSERT_EQ(
      cudaMemcpy(
          container.bound["small_k"].data,
          history.data(),
          history.size() * sizeof(uint16_t),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(kv.commit_step(3), Error::Ok);
  const auto before = kv.metrics();
  void* small_k = container.bound["small_k"].data;
  void* huge_k = container.bound["huge_k"].data;
  const int updates = container.updates;

  EXPECT_EQ(
      kv.prepare_step(60000, cudaStreamPerThread),
      Error::MemoryAllocationFailed);

  // Nothing moved: the bindings still point at live storage, which still holds
  // the history, and capacity and accounting are unchanged.
  const auto after = kv.metrics();
  EXPECT_EQ(after.flat_capacity, before.flat_capacity);
  EXPECT_EQ(after.growth_count, 0);
  EXPECT_EQ(after.allocated_bytes, before.allocated_bytes);
  EXPECT_EQ(after.logical_length, 3);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(container.updates, updates);
  EXPECT_EQ(container.bound["small_k"].data, small_k);
  EXPECT_EQ(container.bound["huge_k"].data, huge_k);
  EXPECT_EQ(read_rows(small_k, 3), history);

  // And the cache is still usable: a step that fits runs, and a modest growth
  // succeeds.
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(1), Error::Ok);
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(kv.metrics().flat_capacity, 8);
  EXPECT_EQ(kv.metrics().growth_count, 1);
  kv.forget_handle(&handle);
}

TEST_F(CudaKVCacheTest, FailedFirstAllocationCanBeRetried) {
  cache::CacheGeometry geometry;
  geometry.layers = {
      {{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim},
      {{cache::LayerPolicy::Kind::Flat, 0}, 1, 1 << 22},
  };
  auto cache_ptr = make_cache(geometry, config(1 << 16, 4, 1 << 16));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  FakeContainer container{
      {"small_k", "small_v", "huge_k", "huge_v"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_layer_1_k",
       "__et_offgraph_kv_layer_1_v"},
      {},
      0};
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());

  // A first step too wide to allocate frees what it did allocate...
  EXPECT_EQ(
      kv.prepare_step(60000, cudaStreamPerThread),
      Error::MemoryAllocationFailed);
  EXPECT_EQ(kv.metrics().allocated_bytes, 0);
  // ...and a narrower one then allocates normally.
  ASSERT_EQ(kv.prepare_step(3, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(kv.metrics().flat_capacity, 4);
  kv.forget_handle(&handle);
}

TEST_F(CudaKVCacheTest, StepOnAnotherStreamWaitsForThePreviousOne) {
  cudaStream_t first = nullptr;
  cudaStream_t second = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&first, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&second, cudaStreamNonBlocking), cudaSuccess);
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim}};
  auto cache_ptr = make_cache(geometry, config(1 << 16, 4, 4096));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  FakeContainer container{
      {"flat_k", "flat_v"},
      {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
      {},
      0};
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());

  constexpr int kRows = 1024;
  ASSERT_EQ(kv.prepare_step(kRows, first), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  // The previous step's "kernel" is held back on its stream, then writes.
  const size_t bytes = static_cast<size_t>(kRows) * kRow * sizeof(uint16_t);
  uint16_t* pinned = nullptr;
  ASSERT_EQ(cudaMallocHost(&pinned, bytes), cudaSuccess);
  const auto history = iota_rows(kRows);
  std::copy(history.begin(), history.end(), pinned);
  ASSERT_EQ(
      cudaLaunchHostFunc(
          first,
          [](void*) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
          },
          nullptr),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpyAsync(
          container.bound["flat_k"].data,
          pinned,
          bytes,
          cudaMemcpyHostToDevice,
          first),
      cudaSuccess);
  ASSERT_EQ(kv.commit_step(kRows), Error::Ok);

  // The next step runs on another stream and grows. Its copy must wait for the
  // held-back write rather than copy what was there before it.
  ASSERT_EQ(kv.prepare_step(1, second), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(kv.metrics().growth_count, 1);
  ASSERT_EQ(cudaStreamSynchronize(second), cudaSuccess);
  EXPECT_EQ(read_rows(container.bound["flat_k"].data, kRows), history);

  ASSERT_EQ(cudaStreamSynchronize(first), cudaSuccess);
  ASSERT_EQ(cudaFreeHost(pinned), cudaSuccess);
  kv.forget_handle(&handle);
  cache_ptr.reset();
  ASSERT_EQ(cudaStreamDestroy(first), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(second), cudaSuccess);
}

TEST_F(CudaKVCacheTest, CacheNotMatchingTheCompiledRingIsRejected) {
  // Compiled with max_write 8: the ring constants span window + 8 - 1 rows.
  // A cache installed with max_write 1 would allocate window rows and let a
  // one-token step at position `window` write past them.
  constexpr int kWindow = 16;
  auto cache_ptr = make_cache(flat_and_ring(kWindow), config(64, 4, 1));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto container = flat_and_ring_container();
  for (const char* fqn :
       {"__et_offgraph_kv_layer_1_k", "__et_offgraph_kv_layer_1_v"}) {
    declare(
        container,
        fqn,
        slimc10::ScalarType::BFloat16,
        {1, kWindow + 8 - 1, kHeads, kDim});
  }
  auto handle = make_handle(container);

  EXPECT_EQ(kv.note_handle(&handle).error(), Error::InvalidProgram);
  EXPECT_EQ(container.updates, 0);
}

TEST_F(CudaKVCacheTest, RingWithinTheSamePaddedBytesIsRejected) {
  // One bf16 head of 16: a ring compiled at window 2 spans 64 bytes, and one
  // installed at window 1 allocates 32, which AOTI's 64-byte rounding also
  // reports as 64. A step at position 1 would index the second row, past the
  // allocation, so only the shape may decide.
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Ring, 1}, 1, 16}};
  auto cache_ptr = make_cache(geometry, config(64, 4, 1));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  FakeContainer container{
      {"ring_k", "ring_v"},
      {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
      {},
      0};
  for (const char* fqn :
       {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
    declare(container, fqn, slimc10::ScalarType::BFloat16, {1, 2, 1, 16});
  }
  ASSERT_EQ(container.declared["__et_offgraph_kv_layer_0_k"].second, 64u);
  auto handle = make_handle(container);

  EXPECT_EQ(kv.note_handle(&handle).error(), Error::InvalidProgram);
  EXPECT_EQ(container.updates, 0);
}

TEST_F(CudaKVCacheTest, CacheNotMatchingTheCompiledCapacityIsRejected) {
  auto cache_ptr = make_cache(flat_and_ring(4), config(64, 4, 4));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto container = flat_and_ring_container();
  for (const char* fqn :
       {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
    declare(
        container, fqn, slimc10::ScalarType::BFloat16, {1, 128, kHeads, kDim});
  }
  auto handle = make_handle(container);

  EXPECT_EQ(kv.note_handle(&handle).error(), Error::InvalidProgram);
}

TEST_F(CudaKVCacheTest, CacheNotMatchingTheCompiledDtypeIsRejected) {
  // One-byte storage for a program whose kernels read bf16 would under-
  // allocate by half; the dtype check refuses it before any binding.
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim}};
  auto cfg = config(32, 4, 4);
  cfg.kv_dtype = static_cast<int>(slimc10::ScalarType::Byte);
  auto cache_ptr = make_cache(geometry, cfg);
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  FakeContainer container{
      {"flat_k", "flat_v"},
      {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
      {},
      0};
  const auto bf16 = static_cast<int32_t>(slimc10::ScalarType::BFloat16);
  container.dtype_override = {{0, bf16}, {1, bf16}};
  auto handle = make_handle(container);

  EXPECT_EQ(kv.note_handle(&handle).error(), Error::InvalidProgram);
}

TEST_F(CudaKVCacheTest, ReloadingAHandleBindsEachConstantOnce) {
  auto cache_ptr = make_cache(flat_and_ring(4), config(64, 4, 4));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto container = flat_and_ring_container();
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());
  ASSERT_TRUE(kv.note_handle(&handle).get());

  ASSERT_EQ(kv.prepare_step(2, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);

  EXPECT_EQ(container.updates, 1);
  EXPECT_EQ(container.last_update_pairs, 4);
  kv.forget_handle(&handle);
}

TEST_F(CudaKVCacheTest, CommitAdmitsTheStepOnEveryLayer) {
  // The flat layer alone would accept an 8-token step; the ring, sized for
  // max_write 4, cannot, and commit must refuse it as prepare would.
  auto cache_ptr = make_cache(flat_and_ring(4), config(64, 4, 4));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto container = flat_and_ring_container();
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());
  ASSERT_EQ(kv.prepare_step(2, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(2), Error::Ok);

  EXPECT_EQ(kv.commit_step(8), Error::InvalidArgument);
  EXPECT_EQ(kv.metrics().logical_length, 2);
  kv.forget_handle(&handle);
}

TEST_F(CudaKVCacheTest, CacheOutlivesTheStreamItLastSteppedOn) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  auto cache_ptr = make_cache(flat_and_ring(4), config(64, 4, 4));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto container = flat_and_ring_container();
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());
  ASSERT_EQ(kv.prepare_step(2, stream), Error::Ok);
  ASSERT_EQ(kv.commit_step(2), Error::Ok);
  kv.forget_handle(&handle);

  // The caller's stream goes first; tearing the cache down must not use it.
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  cache_ptr.reset();
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(OffGraphKVRequirementTest, ReadFromTheProgramNotTheCaller) {
  // A program lowered off-graph must not run without a cache even when the
  // caller passed no key; one that is not must not be asked for one.
  auto offgraph = flat_and_ring_container();
  auto offgraph_handle = make_handle(offgraph);
  const auto needs = cu::requires_offgraph_kv_storage(offgraph_handle);
  ASSERT_TRUE(needs.ok());
  EXPECT_TRUE(needs.get());

  FakeContainer in_graph{{"weight"}, {"tok_embeddings.weight"}, {}, 0};
  auto in_graph_handle = make_handle(in_graph);
  const auto plain = cu::requires_offgraph_kv_storage(in_graph_handle);
  ASSERT_TRUE(plain.ok());
  EXPECT_FALSE(plain.get());
}

TEST_F(CudaKVCacheTest, RingLayersRequireMaxWrite) {
  auto cfg = config(32, 4, 4);
  cfg.max_write.reset();
  EXPECT_EQ(make_cache(flat_and_ring(4), cfg), nullptr);

  cache::CacheGeometry flat_only;
  flat_only.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim}};
  EXPECT_NE(make_cache(flat_only, cfg), nullptr);
}

TEST_F(CudaKVCacheTest, ProgramWithoutStorageIsNotServed) {
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim}};
  auto cache_ptr = make_cache(geometry, config(32, 4, 4));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  FakeContainer embedding{{"weight"}, {"tok_embeddings.weight"}, {}, 0};
  auto handle = make_handle(embedding);
  const auto serves = kv.note_handle(&handle);
  ASSERT_EQ(serves.error(), Error::Ok);
  EXPECT_FALSE(serves.get());
  EXPECT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(embedding.updates, 0);
}

TEST_F(CudaKVCacheTest, SupportedDenseDtypesControlStorageAndBindings) {
  for (const auto dtype : {
           slimc10::ScalarType::Byte,
           slimc10::ScalarType::Char,
           slimc10::ScalarType::Short,
           slimc10::ScalarType::Int,
           slimc10::ScalarType::Long,
           slimc10::ScalarType::Half,
           slimc10::ScalarType::Float,
           slimc10::ScalarType::Bool,
           slimc10::ScalarType::BFloat16,
       }) {
    SCOPED_TRACE(slimc10::toString(dtype));
    auto cfg = config(8, 4, 4);
    cfg.kv_dtype = static_cast<int>(dtype);
    cache::CacheGeometry geometry;
    geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim}};
    auto cache_ptr = make_cache(geometry, cfg);
    ASSERT_NE(cache_ptr, nullptr);
    auto& kv = *cache_ptr->as<cu::CudaKVCache>();
    FakeContainer container{
        {"flat_k", "flat_v"},
        {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
        {},
        0};
    auto handle = make_handle(container);
    ASSERT_TRUE(kv.note_handle(&handle).get());

    ASSERT_EQ(kv.prepare_step(4, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
    EXPECT_EQ(container.bound["flat_k"].dtype, dtype);
    EXPECT_EQ(container.bound["flat_v"].dtype, dtype);
    const int64_t element_size =
        static_cast<int64_t>(slimc10::elementSize(dtype));
    EXPECT_EQ(kv.metrics().allocated_bytes, 2 * 4 * kRow * element_size);

    // Growth carries the rows across byte-for-byte whatever the dtype.
    std::vector<uint8_t> values(4 * kRow * element_size);
    for (size_t index = 0; index < values.size(); ++index) {
      values[index] = static_cast<uint8_t>(index % 251 + 1);
    }
    ASSERT_EQ(
        cudaMemcpy(
            container.bound["flat_k"].data,
            values.data(),
            values.size(),
            cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(kv.commit_step(4), Error::Ok);
    ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
    EXPECT_EQ(kv.metrics().flat_capacity, 8);
    std::vector<uint8_t> copied(values.size());
    ASSERT_EQ(
        cudaMemcpy(
            copied.data(),
            container.bound["flat_k"].data,
            copied.size(),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(copied, values);
    kv.forget_handle(&handle);
  }
}

TEST_F(CudaKVCacheTest, LayersStoreTheirOwnFormat) {
  // A q4_gs32_zpf16 flat layer (40 bytes per 64-wide head) beside a BF16 ring.
  constexpr int kHeadDim = 64;
  constexpr int kRing = 4 + 4 - 1;
  constexpr int kRingRow = kHeads * kHeadDim * 2;
  constexpr int kPacked = 40;
  constexpr int kFlatRow = kHeads * kPacked;
  auto cfg = config(16, 4, 4);
  cfg.layer_storage = {cache::KVStorage::Q4_GS32_ZPF16, cache::KVStorage::FP32};
  cache::CacheGeometry geometry;
  geometry.layers = {
      {{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kHeadDim},
      {{cache::LayerPolicy::Kind::Ring, 4}, kHeads, kHeadDim},
  };
  const auto program = [&](bool swapped) {
    auto container = flat_and_ring_container();
    for (int layer = 0; layer < 2; ++layer) {
      const bool is_packed = (layer == 0) != swapped;
      for (const char* suffix : {"k", "v"}) {
        declare(
            container,
            cu::offgraph_kv_layer_fqn(layer, suffix),
            is_packed ? slimc10::ScalarType::Byte
                      : slimc10::ScalarType::BFloat16,
            {1,
             layer == 0 ? 16 : kRing,
             kHeads,
             is_packed ? kPacked : kHeadDim});
      }
    }
    return container;
  };
  {
    // A program storing the layers the other way round is not this cache's.
    auto cache_ptr = cu::make_cuda_sequence_kv_cache(geometry, cfg);
    ASSERT_NE(cache_ptr, nullptr);
    auto container = program(/*swapped=*/true);
    auto handle = make_handle(container);
    EXPECT_FALSE(cache_ptr->as<cu::CudaKVCache>()->note_handle(&handle).ok());
  }
  {
    // The floating layer stores kv_dtype, so FP16 is not the BF16 program's.
    auto half = cfg;
    half.kv_dtype = static_cast<int>(slimc10::ScalarType::Half);
    auto cache_ptr = cu::make_cuda_sequence_kv_cache(geometry, half);
    ASSERT_NE(cache_ptr, nullptr);
    auto container = program(/*swapped=*/false);
    auto handle = make_handle(container);
    EXPECT_FALSE(cache_ptr->as<cu::CudaKVCache>()->note_handle(&handle).ok());
  }
  auto cache_ptr = cu::make_cuda_sequence_kv_cache(geometry, cfg);
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto container = program(/*swapped=*/false);
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());
  ASSERT_EQ(kv.prepare_step(4, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(container.bound["flat_k"].dtype, slimc10::ScalarType::Byte);
  EXPECT_EQ(
      container.bound["flat_k"].sizes,
      (std::vector<int64_t>{1, 16, kHeads, kPacked}));
  EXPECT_EQ(container.bound["ring_v"].dtype, slimc10::ScalarType::BFloat16);
  EXPECT_EQ(
      container.bound["ring_v"].sizes,
      (std::vector<int64_t>{1, kRing, kHeads, kHeadDim}));
  EXPECT_EQ(kv.metrics().allocated_bytes, 2 * 4 * (kFlatRow + kRingRow));

  // Growth carries each layer's live rows at its own width.
  std::vector<std::vector<uint8_t>> written;
  for (const auto& [name, row] :
       {std::pair{"flat_k", kFlatRow}, std::pair{"ring_k", kRingRow}}) {
    std::vector<uint8_t> bytes(4 * row);
    for (size_t index = 0; index < bytes.size(); ++index) {
      bytes[index] = static_cast<uint8_t>(index * 7 + row);
    }
    ASSERT_EQ(
        cudaMemcpy(
            container.bound[name].data,
            bytes.data(),
            bytes.size(),
            cudaMemcpyHostToDevice),
        cudaSuccess);
    written.push_back(std::move(bytes));
  }
  ASSERT_EQ(kv.commit_step(4), Error::Ok);
  ASSERT_EQ(kv.prepare_step(4, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(kv.metrics().growth_count, 1);
  EXPECT_EQ(
      kv.metrics().allocated_bytes, 2 * (8 * kFlatRow + kRing * kRingRow));
  size_t layer = 0;
  for (const char* name : {"flat_k", "ring_k"}) {
    std::vector<uint8_t> held(written[layer].size());
    ASSERT_EQ(
        cudaMemcpy(
            held.data(),
            container.bound[name].data,
            held.size(),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(held, written[layer++]) << name;
  }
  kv.forget_handle(&handle);

  // Each layer's storage must fit its head: a floating layer takes any width,
  // a q4_gs32_zpf16 one only a power of two of at least 32. The list names
  // every layer, each known. Q4_1 storage and emulated quantization are
  // refused; FP32 layers ignore kv_quant_impl.
  cfg.max_seqs = 2;
  geometry.layers[1].head_dim = 48;
  auto fp32_emulated = cfg;
  fp32_emulated.layer_storage.clear();
  fp32_emulated.kv_quant_impl = cache::KVQuantImpl::Emulated;
  for (const auto& good : {cfg, fp32_emulated}) {
    EXPECT_NE(cu::make_cuda_sequence_kv_cache(geometry, good), nullptr);
    EXPECT_NE(cu::make_cuda_cell_kv_cache(geometry, good), nullptr);
    EXPECT_NE(cu::make_cuda_batched_sequence_kv_cache(geometry, good), nullptr);
  }
  auto narrow = geometry;
  narrow.layers[0].head_dim = 16;
  auto uneven = geometry;
  uneven.layers[0].head_dim = 48;
  auto swapped = cfg;
  std::swap(swapped.layer_storage[0], swapped.layer_storage[1]);
  auto short_list = cfg;
  short_list.layer_storage.pop_back();
  auto unknown = cfg;
  unknown.layer_storage[1] = static_cast<cache::KVStorage>(7);
  auto q4_1 = cfg;
  q4_1.layer_storage[0] = cache::KVStorage::Q4_1;
  auto emulated = cfg;
  emulated.kv_quant_impl = cache::KVQuantImpl::Emulated;
  for (const auto& [bad_geometry, bad] :
       {std::pair{narrow, cfg},
        std::pair{uneven, cfg},
        std::pair{geometry, swapped},
        std::pair{geometry, short_list},
        std::pair{geometry, unknown},
        std::pair{geometry, q4_1},
        std::pair{geometry, emulated}}) {
    EXPECT_EQ(cu::make_cuda_sequence_kv_cache(bad_geometry, bad), nullptr);
    EXPECT_EQ(cu::make_cuda_cell_kv_cache(bad_geometry, bad), nullptr);
    EXPECT_EQ(
        cu::make_cuda_batched_sequence_kv_cache(bad_geometry, bad), nullptr);
  }
}

TEST_F(CudaKVCacheTest, NVFP4LayerStoresPackedByteRows) {
  // A 64-wide head packs into 32 code bytes, then 4 scale bytes.
  constexpr int kNVFP4Dim = 64;
  constexpr int kPacked = 36;
  auto cfg = config(8, 4, 4);
  cfg.layer_storage = {cache::KVStorage::NVFP4};
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kNVFP4Dim}};
  const std::vector<std::string> fqns = {
      "__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"};
  for (const auto compiled_dtype :
       {slimc10::ScalarType::Byte, slimc10::ScalarType::BFloat16}) {
    SCOPED_TRACE(slimc10::toString(compiled_dtype));
    const bool packed = compiled_dtype == slimc10::ScalarType::Byte;
    auto cache_ptr = cu::make_cuda_sequence_kv_cache(geometry, cfg);
    ASSERT_NE(cache_ptr, nullptr);
    auto& kv = *cache_ptr->as<cu::CudaKVCache>();
    FakeContainer container{{"flat_k", "flat_v"}, fqns, {}, 0};
    for (const auto& fqn : fqns) {
      declare(
          container,
          fqn,
          compiled_dtype,
          {1, 8, kHeads, packed ? kPacked : kNVFP4Dim});
    }
    auto handle = make_handle(container);
    // A program compiled for BF16 storage is not this cache's.
    if (!packed) {
      EXPECT_FALSE(kv.note_handle(&handle).ok());
      continue;
    }
    ASSERT_TRUE(kv.note_handle(&handle).get());
    ASSERT_EQ(kv.prepare_step(4, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
    EXPECT_EQ(container.bound["flat_k"].dtype, slimc10::ScalarType::Byte);
    EXPECT_EQ(
        container.bound["flat_v"].sizes,
        (std::vector<int64_t>{1, 8, kHeads, kPacked}));
    EXPECT_EQ(kv.metrics().allocated_bytes, 2 * 4 * kHeads * kPacked);
    kv.forget_handle(&handle);
  }

  // Every layout packs power-of-two heads of at least 32 values.
  cfg.max_seqs = 2;
  EXPECT_NE(cu::make_cuda_cell_kv_cache(geometry, cfg), nullptr);
  EXPECT_NE(cu::make_cuda_batched_sequence_kv_cache(geometry, cfg), nullptr);
  for (const int head_dim : {16, 48}) {
    geometry.layers[0].head_dim = head_dim;
    EXPECT_EQ(cu::make_cuda_sequence_kv_cache(geometry, cfg), nullptr);
    EXPECT_EQ(cu::make_cuda_cell_kv_cache(geometry, cfg), nullptr);
    EXPECT_EQ(cu::make_cuda_batched_sequence_kv_cache(geometry, cfg), nullptr);
  }
}

TEST(OffGraphKVStepWidthTest, ParsesInputIndexAndDim) {
  const auto parsed = cu::parse_offgraph_kv_step_width("12:3");
  ASSERT_EQ(parsed.error(), Error::Ok);
  EXPECT_EQ(parsed.get().input, 12);
  EXPECT_EQ(parsed.get().dim, 3);

  for (const char* bad : {"", "1", ":0", "1:", "a:0", "1:-1", "-1:0", "1:0x"}) {
    SCOPED_TRACE(bad);
    EXPECT_EQ(
        cu::parse_offgraph_kv_step_width(bad).error(), Error::InvalidArgument);
  }
}

TEST(OffGraphKVStepWidthTest, ReadsTheExtentOfTheNamedInput) {
  namespace etensor = ::executorch::runtime::etensor;
  etensor::TensorImpl::SizesType sizes[] = {1, 7};
  etensor::TensorImpl::DimOrderType dim_order[] = {0, 1};
  int64_t data[7] = {};
  etensor::TensorImpl impl(
      etensor::ScalarType::Long, 2, sizes, data, dim_order);
  EValue scalar(static_cast<int64_t>(3));
  EValue tensor{etensor::Tensor(&impl)};
  EValue* inputs[] = {&scalar, &tensor};
  const ::executorch::runtime::Span<EValue*> span(inputs, 2);

  const auto width = cu::read_offgraph_kv_step_width({1, 1}, span);
  ASSERT_EQ(width.error(), Error::Ok);
  EXPECT_EQ(width.get(), 7);

  // Wrong input, a non-tensor, a dim past the rank, and an empty step.
  EXPECT_EQ(
      cu::read_offgraph_kv_step_width({2, 0}, span).error(),
      Error::InvalidArgument);
  EXPECT_EQ(
      cu::read_offgraph_kv_step_width({0, 0}, span).error(),
      Error::InvalidArgument);
  EXPECT_EQ(
      cu::read_offgraph_kv_step_width({1, 2}, span).error(),
      Error::InvalidArgument);
  sizes[1] = 0;
  etensor::TensorImpl empty(
      etensor::ScalarType::Long, 2, sizes, data, dim_order);
  EValue empty_tensor{etensor::Tensor(&empty)};
  EValue* empty_inputs[] = {&scalar, &empty_tensor};
  EXPECT_EQ(
      cu::read_offgraph_kv_step_width(
          {1, 1}, ::executorch::runtime::Span<EValue*>(empty_inputs, 2))
          .error(),
      Error::InvalidArgument);
}

TEST_F(CudaKVCacheTest, GrowthDropsACapturedGraphOnlyWhenStorageMoves) {
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim}};
  auto cache_ptr = make_cache(geometry, config(32, 4, 4));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  FakeContainer container{
      {"flat_k", "flat_v"},
      {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
      {},
      0};
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());

  // A decode graph captured against the initial storage.
  ASSERT_EQ(kv.prepare_step(3, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  auto& graph = handle.cuda_graph_state;
  graph.phase = cu::CudaGraphPhase::Replay;
  void* static_input = nullptr;
  ASSERT_EQ(cudaMalloc(&static_input, 16), cudaSuccess);
  graph.static_input_ptrs = {static_input};
  graph.static_input_nbytes = {16};
  graph.static_input_sizes = {{4}};
  ASSERT_EQ(kv.commit_step(3), Error::Ok);

  // Fits the current storage: the graph keeps replaying.
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(kv.metrics().growth_count, 0);
  EXPECT_EQ(graph.phase, cu::CudaGraphPhase::Replay);
  EXPECT_EQ(graph.static_input_ptrs.size(), 1);
  ASSERT_EQ(kv.commit_step(1), Error::Ok);

  // Grows: the graph points at freed storage, so the growth itself drops it
  // -- freeing what the capture pinned -- and this very call captures again,
  // after one eager step that absorbs AOTI's constant fold.
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.metrics().growth_count, 1);
  EXPECT_EQ(graph.phase, cu::CudaGraphPhase::Warmup);
  EXPECT_EQ(graph.warmup_remaining, 1);
  EXPECT_TRUE(graph.static_input_ptrs.empty());
  EXPECT_TRUE(graph.static_input_nbytes.empty());
  EXPECT_TRUE(graph.static_input_sizes.empty());
  EXPECT_EQ(graph.graph_exec, nullptr);

  // Once recaptured, later steps that fit replay it untouched.
  graph.phase = cu::CudaGraphPhase::Replay;
  ASSERT_EQ(kv.commit_step(1), Error::Ok);
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(graph.phase, cu::CudaGraphPhase::Replay);
  kv.forget_handle(&handle);
}

TEST_F(CudaKVCacheTest, GrowthJustBeforeFirstCaptureKeepsAnEagerStep) {
  // A handle whose warmup has run out captures on its next call. A growth
  // now rebinds its constants, which must first be folded eagerly, so it gets
  // one eager step back -- while a longer outstanding warmup is left alone.
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim}};
  auto cache_ptr = make_cache(geometry, config(64, 4, 16));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto names = [] {
    return FakeContainer{
        {"flat_k", "flat_v"},
        {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
        {},
        0};
  };
  auto about_container = names();
  auto warming_container = names();
  auto about_to_capture = make_handle(about_container);
  auto still_warming = make_handle(warming_container);
  ASSERT_TRUE(kv.note_handle(&about_to_capture).get());
  ASSERT_TRUE(kv.note_handle(&still_warming).get());
  about_to_capture.cuda_graph_state.phase = cu::CudaGraphPhase::Warmup;
  about_to_capture.cuda_graph_state.warmup_remaining = 0;
  still_warming.cuda_graph_state.phase = cu::CudaGraphPhase::Warmup;
  still_warming.cuda_graph_state.warmup_remaining = 2;

  ASSERT_EQ(kv.prepare_step(4, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(4), Error::Ok);
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.metrics().growth_count, 1);

  EXPECT_EQ(
      about_to_capture.cuda_graph_state.phase, cu::CudaGraphPhase::Warmup);
  EXPECT_EQ(about_to_capture.cuda_graph_state.warmup_remaining, 1);
  EXPECT_EQ(still_warming.cuda_graph_state.warmup_remaining, 2);
  kv.forget_handle(&about_to_capture);
  kv.forget_handle(&still_warming);
}

TEST_F(CudaKVCacheTest, RetiringAGraphFreesWhatItsLastLaunchAllocated) {
  // A captured program allocates its outputs inside the graph. Dropping the
  // graph to recapture must free them; AutoFreeOnLaunch only would on a next
  // launch of the same graph, which never comes.
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  auto graph_mem_in_use = [device] {
    size_t used = 0;
    EXPECT_EQ(
        cudaDeviceGetGraphMemAttribute(
            device, cudaGraphMemAttrUsedMemCurrent, &used),
        cudaSuccess);
    return used;
  };
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  // Only memory a graph still holds survives a trim, so measure after one.
  ASSERT_EQ(cudaDeviceGraphMemTrim(device), cudaSuccess);
  const size_t before = graph_mem_in_use();

  constexpr size_t kBytes = 4 << 20;
  cu::CudaGraphState graph;
  void* output = nullptr;
  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  ASSERT_EQ(cudaMallocAsync(&output, kBytes, stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(output, 0, kBytes, stream), cudaSuccess);
  void* scratch = nullptr;
  ASSERT_EQ(cudaMallocAsync(&scratch, kBytes, stream), cudaSuccess);
  ASSERT_EQ(cudaFreeAsync(scratch, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph.graph), cudaSuccess);
  ASSERT_EQ(
      cudaGraphInstantiate(
          &graph.graph_exec,
          graph.graph,
          cudaGraphInstantiateFlagAutoFreeOnLaunch),
      cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(graph.graph_exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_GE(graph_mem_in_use(), before + kBytes);
  graph.note_graph_allocations();
  // Only the allocation the graph leaves outstanding is its to free.
  ASSERT_EQ(graph.graph_allocations.size(), 1);
  EXPECT_EQ(graph.graph_allocations[0], output);

  graph.release();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaDeviceGraphMemTrim(device), cudaSuccess);
  EXPECT_EQ(graph_mem_in_use(), before);
  EXPECT_TRUE(graph.graph_allocations.empty());
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(CudaKVCacheTest, GrowthDuringAnotherMethodDropsItsGraph) {
  // Prefill runs eagerly and is where most growth happens, while decode's
  // graph sits idle. The growth must reach decode too.
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, kHeads, kDim}};
  auto cache_ptr = make_cache(geometry, config(64, 4, 16));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto names = [] {
    return FakeContainer{
        {"flat_k", "flat_v"},
        {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
        {},
        0};
  };
  auto prefill_container = names();
  auto decode_container = names();
  auto prefill = make_handle(prefill_container);
  auto decode = make_handle(decode_container);
  ASSERT_TRUE(kv.note_handle(&prefill).get());
  ASSERT_TRUE(kv.note_handle(&decode).get());

  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&decode), Error::Ok);
  decode.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
  void* captured_storage = decode_container.bound["flat_k"].data;
  ASSERT_EQ(kv.commit_step(1), Error::Ok);

  // Prefill grows the cache; decode is not running.
  ASSERT_EQ(kv.prepare_step(16, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.metrics().growth_count, 1);
  EXPECT_EQ(decode.cuda_graph_state.phase, cu::CudaGraphPhase::Warmup);
  EXPECT_EQ(decode.cuda_graph_state.warmup_remaining, 1);
  // A handle that never captured is left as it was.
  EXPECT_EQ(prefill.cuda_graph_state.phase, cu::CudaGraphPhase::Disabled);
  ASSERT_EQ(kv.rebind_for_execute(&prefill), Error::Ok);
  ASSERT_EQ(kv.commit_step(16), Error::Ok);

  // decode's next run rebinds away from the storage it captured.
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&decode), Error::Ok);
  EXPECT_NE(decode_container.bound["flat_k"].data, captured_storage);
  kv.forget_handle(&prefill);
  kv.forget_handle(&decode);
}

namespace {

// One growable layer, one fixed layer and two side buffers: everything the
// pool distinguishes, and nothing about what the rows mean.
class CudaKVPoolTest : public CudaKVCacheTest {
 protected:
  static constexpr int kDeclaredRows = 64;
  static constexpr int kFixedRows = 6;

  std::unique_ptr<cu::CudaKVPool> make_pool(int initial_rows) {
    return std::make_unique<cu::CudaKVPool>(
        std::vector<cu::CudaKVPool::Layer>{
            {kHeads, kDim, kDeclaredRows, /*growable=*/true},
            {kHeads, kDim, kFixedRows, /*growable=*/false},
        },
        std::vector<cu::CudaKVPool::SideBuffer>{
            {"__et_offgraph_kv_cells", slimc10::ScalarType::Long, {16}},
            {"__et_offgraph_kv_mask_w0",
             slimc10::ScalarType::Bool,
             {1, 1, 16, kDeclaredRows}},
        },
        initial_rows);
  }

  // What a program lowered for make_pool() declares, for `fqns`.
  static void declare_pool(FakeContainer& container) {
    const auto bf16 = slimc10::ScalarType::BFloat16;
    for (const char* fqn :
         {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
      declare(container, fqn, bf16, {1, kDeclaredRows, kHeads, kDim});
    }
    for (const char* fqn :
         {"__et_offgraph_kv_layer_1_k", "__et_offgraph_kv_layer_1_v"}) {
      declare(container, fqn, bf16, {1, kFixedRows, kHeads, kDim});
    }
    declare(
        container, "__et_offgraph_kv_cells", slimc10::ScalarType::Long, {16});
    declare(
        container,
        "__et_offgraph_kv_mask_w0",
        slimc10::ScalarType::Bool,
        {1, 1, 16, kDeclaredRows});
  }

  static FakeContainer full_container() {
    FakeContainer container{
        {"grow_k", "grow_v", "fixed_k", "fixed_v", "cells", "mask"},
        {"__et_offgraph_kv_layer_0_k",
         "__et_offgraph_kv_layer_0_v",
         "__et_offgraph_kv_layer_1_k",
         "__et_offgraph_kv_layer_1_v",
         "__et_offgraph_kv_cells",
         "__et_offgraph_kv_mask_w0"},
        {},
        0};
    declare_pool(container);
    return container;
  }
};

} // namespace

TEST_F(CudaKVPoolTest, SideBuffersBindAtFixedAddressesAcrossGrowth) {
  auto pool = make_pool(4);
  auto container = full_container();
  auto handle = make_handle(container);
  ASSERT_TRUE(pool->note_handle(&handle).get());
  ASSERT_EQ(pool->validate(), Error::Ok);

  ASSERT_EQ(pool->prepare(3, 0, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(pool->bind(&handle), Error::Ok);
  void* grow_k = container.bound["grow_k"].data;
  void* fixed_k = container.bound["fixed_k"].data;
  void* cells = container.bound["cells"].data;
  void* mask = container.bound["mask"].data;
  EXPECT_EQ(cells, pool->side_buffer(0));
  EXPECT_EQ(mask, pool->side_buffer(1));
  EXPECT_EQ(pool->side_buffer_bytes(0), 16 * sizeof(int64_t));
  EXPECT_EQ(container.bound["cells"].sizes, std::vector<int64_t>({16}));
  const std::vector<int64_t> mask_sizes{1, 1, 16, kDeclaredRows};
  EXPECT_EQ(container.bound["mask"].sizes, mask_sizes);
  EXPECT_EQ(container.bound["mask"].dtype, slimc10::ScalarType::Bool);
  const std::vector<int64_t> fixed_sizes{1, kFixedRows, kHeads, kDim};
  EXPECT_EQ(container.bound["fixed_k"].sizes, fixed_sizes);

  // Side buffers start zeroed.
  std::vector<int64_t> cells_host(16, -1);
  ASSERT_EQ(
      cudaMemcpy(
          cells_host.data(),
          cells,
          cells_host.size() * sizeof(int64_t),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(cells_host, std::vector<int64_t>(16, 0));
  ASSERT_EQ(pool->mark_step_done(pool->stream()), Error::Ok);

  // Growth moves only the growable layer.
  ASSERT_EQ(pool->prepare(5, 3, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(pool->rows(), 8);
  EXPECT_EQ(pool->growth_count(), 1);
  ASSERT_EQ(pool->bind(&handle), Error::Ok);
  EXPECT_NE(container.bound["grow_k"].data, grow_k);
  EXPECT_EQ(container.bound["fixed_k"].data, fixed_k);
  EXPECT_EQ(container.bound["cells"].data, cells);
  EXPECT_EQ(container.bound["mask"].data, mask);
  pool->forget_handle(&handle);
}

TEST_F(CudaKVPoolTest, GrowthCarriesLiveRowsAndCapsAtDeclaredRows) {
  auto pool = make_pool(4);
  auto container = full_container();
  auto handle = make_handle(container);
  ASSERT_TRUE(pool->note_handle(&handle).get());
  ASSERT_EQ(pool->prepare(4, 0, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(pool->bind(&handle), Error::Ok);
  const auto history = iota_rows(3);
  ASSERT_EQ(
      cudaMemcpy(
          container.bound["grow_k"].data,
          history.data(),
          history.size() * sizeof(uint16_t),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(pool->mark_step_done(pool->stream()), Error::Ok);

  // Asking past twice the rows grows straight to what is asked; past the
  // declared rows it is capped there.
  ASSERT_EQ(pool->prepare(20, 3, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(pool->rows(), 20);
  ASSERT_EQ(pool->bind(&handle), Error::Ok);
  EXPECT_EQ(read_rows(container.bound["grow_k"].data, 3), history);
  ASSERT_EQ(pool->prepare(kDeclaredRows, 3, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(pool->rows(), kDeclaredRows);
  EXPECT_EQ(
      pool->allocated_bytes(),
      2 * (kDeclaredRows + kFixedRows) * kRow *
          static_cast<int64_t>(sizeof(uint16_t)));
  pool->forget_handle(&handle);
}

TEST_F(CudaKVPoolTest, EachLayerHasItsOwnDtypeAndRowBytes) {
  constexpr int kPacked = 40;
  const std::vector<cu::CudaKVPool::Layer> layers{
      {kHeads,
       kPacked,
       kDeclaredRows,
       /*growable=*/true,
       slimc10::ScalarType::Byte},
      {kHeads, kDim, kDeclaredRows, /*growable=*/true},
  };
  cu::CudaKVPool pool(layers, {}, 4);
  EXPECT_EQ(pool.layer_row_bytes(0), size_t{kHeads * kPacked});
  EXPECT_EQ(pool.layer_row_bytes(1), kRow * sizeof(uint16_t));
  const auto program = [&](slimc10::ScalarType packed_dtype) {
    FakeContainer container{
        {"q_k", "q_v", "b_k", "b_v"},
        {"__et_offgraph_kv_layer_0_k",
         "__et_offgraph_kv_layer_0_v",
         "__et_offgraph_kv_layer_1_k",
         "__et_offgraph_kv_layer_1_v"},
        {},
        0};
    for (const char* suffix : {"k", "v"}) {
      declare(
          container,
          cu::offgraph_kv_layer_fqn(0, suffix),
          packed_dtype,
          {1, kDeclaredRows, kHeads, kPacked});
      declare(
          container,
          cu::offgraph_kv_layer_fqn(1, suffix),
          slimc10::ScalarType::BFloat16,
          {1, kDeclaredRows, kHeads, kDim});
    }
    return container;
  };
  // The compiled dtype is checked per layer.
  auto mismatched = program(slimc10::ScalarType::Char);
  auto mismatched_handle = make_handle(mismatched);
  EXPECT_FALSE(pool.note_handle(&mismatched_handle).ok());
  auto container = program(slimc10::ScalarType::Byte);
  auto handle = make_handle(container);
  ASSERT_TRUE(pool.note_handle(&handle).get());
  ASSERT_EQ(pool.prepare(4, 0, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(pool.bind(&handle), Error::Ok);
  EXPECT_EQ(container.bound["q_k"].dtype, slimc10::ScalarType::Byte);
  EXPECT_EQ(container.bound["b_v"].dtype, slimc10::ScalarType::BFloat16);
  EXPECT_EQ(
      pool.allocated_bytes(),
      static_cast<int64_t>(
          2 * 4 * (pool.layer_row_bytes(0) + pool.layer_row_bytes(1))));
  pool.forget_handle(&handle);
}

TEST_F(CudaKVPoolTest, CompiledSizeRoundedUpBy64IsAccepted) {
  // AOTI reports constant bytes rounded up to 64 when the program also holds
  // CPU constants: a 16-byte read_len buffer reads as 64. Its serialized
  // shape still matches what the pool declares.
  cu::CudaKVPool pool(
      {{kHeads, kDim, kDeclaredRows, /*growable=*/true}},
      {{"__et_offgraph_kv_read_len", slimc10::ScalarType::Long, {2}}},
      4);
  FakeContainer container{
      {"k", "v", "read_len"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_read_len"},
      {},
      0};
  for (const char* fqn :
       {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
    declare(
        container,
        fqn,
        slimc10::ScalarType::BFloat16,
        {1, kDeclaredRows, kHeads, kDim});
  }
  declare(
      container, "__et_offgraph_kv_read_len", slimc10::ScalarType::Long, {2});
  container.declared["__et_offgraph_kv_read_len"].second = 64;
  auto handle = make_handle(container);
  EXPECT_TRUE(pool.note_handle(&handle).get());

  // Rounded past the next multiple of 64: the library and its metadata
  // disagree.
  container.declared["__et_offgraph_kv_read_len"].second = 128;
  EXPECT_EQ(pool.note_handle(&handle).error(), Error::InvalidProgram);
  pool.forget_handle(&handle);
}

TEST_F(CudaKVPoolTest, ShapeHiddenByPaddingIsRejected) {
  // A read_len compiled at {4} spans 32 bytes, and the pool's {2} spans 16;
  // padded, both read as 64. The serialized shape tells them apart.
  cu::CudaKVPool pool(
      {{kHeads, kDim, kDeclaredRows, /*growable=*/true}},
      {{"__et_offgraph_kv_read_len", slimc10::ScalarType::Long, {2}}},
      4);
  FakeContainer container{
      {"k", "v", "read_len"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_read_len"},
      {},
      0};
  for (const char* fqn :
       {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
    declare(
        container,
        fqn,
        slimc10::ScalarType::BFloat16,
        {1, kDeclaredRows, kHeads, kDim});
  }
  declare(
      container, "__et_offgraph_kv_read_len", slimc10::ScalarType::Long, {4});
  container.declared["__et_offgraph_kv_read_len"].second = 64;
  auto handle = make_handle(container);
  EXPECT_EQ(pool.note_handle(&handle).error(), Error::InvalidProgram);

  // Nor is a constant accepted without a serialized shape to check.
  handle.offgraph_kv_sizes.erase("__et_offgraph_kv_read_len");
  EXPECT_EQ(pool.note_handle(&handle).error(), Error::InvalidProgram);
}

TEST_F(CudaKVPoolTest, ConstantNotMatchingItsCompiledSizeIsRejected) {
  // A side buffer compiled at another shape than the pool allocates would
  // be addressed past its allocation.
  auto pool = make_pool(4);
  auto container = full_container();
  declare(
      container,
      "__et_offgraph_kv_mask_w0",
      slimc10::ScalarType::Bool,
      {1, 1, 16, 2 * kDeclaredRows});
  auto handle = make_handle(container);
  EXPECT_EQ(pool->note_handle(&handle).error(), Error::InvalidProgram);

  // And one compiled with another dtype.
  auto wrong_dtype = full_container();
  declare(
      wrong_dtype, "__et_offgraph_kv_cells", slimc10::ScalarType::Int, {16});
  auto wrong_dtype_handle = make_handle(wrong_dtype);
  EXPECT_EQ(
      pool->note_handle(&wrong_dtype_handle).error(), Error::InvalidProgram);
}

TEST_F(CudaKVPoolTest, ProgramMissingSideBuffersIsRejected) {
  auto pool = make_pool(4);
  // Every layer, but only one of the two side buffers: the lowering and the
  // runtime disagree about the layout.
  FakeContainer partial{
      {"grow_k", "grow_v", "fixed_k", "fixed_v", "cells"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_layer_1_k",
       "__et_offgraph_kv_layer_1_v",
       "__et_offgraph_kv_cells"},
      {},
      0};
  declare_pool(partial);
  auto handle = make_handle(partial);
  EXPECT_EQ(pool->note_handle(&handle).error(), Error::InvalidProgram);

  // A program with no storage at all is simply not served.
  FakeContainer embedding{{"weight"}, {"tok_embeddings.weight"}, {}, 0};
  auto embedding_handle = make_handle(embedding);
  const auto serves = pool->note_handle(&embedding_handle);
  ASSERT_EQ(serves.error(), Error::Ok);
  EXPECT_FALSE(serves.get());
  // Neither program contributed storage, the rejected one included.
  EXPECT_EQ(pool->validate(), Error::InvalidProgram);
}

// Scripted widest-fit searches: `fits(width, attempt)` decides each probe.
struct WidestFitScript {
  std::vector<int> probes;
  int releases = 0;
  template <typename Fits>
  ::executorch::runtime::Result<int> run(int widest, int narrowest, Fits fits) {
    return cu::detail::allocate_widest(
        widest,
        narrowest,
        [&](int width) {
          probes.push_back(width);
          return fits(width, static_cast<int>(probes.size()));
        },
        [&]() { ++releases; });
  }
};

TEST(CudaKVPoolWidestFitTest, RefusalCostsTwoProbes) {
  WidestFitScript script;
  const auto width =
      script.run(9, 3, [](int, int) { return Error::MemoryAllocationFailed; });
  EXPECT_EQ(width.error(), Error::MemoryAllocationFailed);
  EXPECT_EQ(script.probes, (std::vector<int>{9, 3}));
  EXPECT_EQ(script.releases, 0);
}

TEST(CudaKVPoolWidestFitTest, PartialFitFindsTheWidestWidth) {
  WidestFitScript script;
  const auto width = script.run(9, 3, [](int width, int) {
    return width <= 6 ? Error::Ok : Error::MemoryAllocationFailed;
  });
  ASSERT_TRUE(width.ok());
  EXPECT_EQ(width.get(), 6);
  EXPECT_EQ(script.probes, (std::vector<int>{9, 3, 6, 8, 7, 6}));
  EXPECT_EQ(script.releases, 2);
}

TEST(CudaKVPoolWidestFitTest, OtherErrorsReturnImmediately) {
  WidestFitScript script;
  const auto width = script.run(9, 3, [](int, int) { return Error::Internal; });
  EXPECT_EQ(width.error(), Error::Internal);
  EXPECT_EQ(script.probes, (std::vector<int>{9}));
}

TEST(CudaKVPoolWidestFitTest, RestartsWhenAFitNoLongerFits) {
  // Six columns fit until the sixth probe; then only four do.
  WidestFitScript script;
  const auto width = script.run(9, 3, [](int width, int attempt) {
    return width <= (attempt < 6 ? 6 : 4) ? Error::Ok
                                          : Error::MemoryAllocationFailed;
  });
  ASSERT_TRUE(width.ok());
  EXPECT_EQ(width.get(), 4);
  EXPECT_EQ(script.probes, (std::vector<int>{9, 3, 6, 8, 7, 6, 3, 5, 4}));
  EXPECT_EQ(script.releases, 3);
}

TEST_F(CudaKVPoolTest, FailedSideBufferAllocationLeavesThePoolRetryable) {
  // A side buffer too large for any device fails the first allocation, which
  // must leave nothing allocated.
  cu::CudaKVPool pool(
      {{kHeads, kDim, kDeclaredRows, /*growable=*/true}},
      {{"__et_offgraph_kv_huge",
        slimc10::ScalarType::Byte,
        {int64_t{1} << 50}}},
      4);
  FakeContainer container{
      {"k", "v", "huge"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_huge"},
      {},
      0};
  for (const char* fqn :
       {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
    declare(
        container,
        fqn,
        slimc10::ScalarType::BFloat16,
        {1, kDeclaredRows, kHeads, kDim});
  }
  declare(
      container,
      "__et_offgraph_kv_huge",
      slimc10::ScalarType::Byte,
      {int64_t{1} << 50});
  auto handle = make_handle(container);
  ASSERT_TRUE(pool.note_handle(&handle).get());
  EXPECT_NE(pool.prepare(1, 0, cudaStreamPerThread), Error::Ok);
  EXPECT_FALSE(pool.allocated());
  EXPECT_EQ(pool.allocated_bytes(), 0);
  pool.forget_handle(&handle);
}

TEST_F(CudaKVPoolTest, FailedFirstAllocationReleasesSideBuffers) {
  // The side buffers are allocated before the widest-fit probes. When no
  // width of these layers fits, they must be released again.
  constexpr int kHugeHeads = 64;
  constexpr int kHugeDim = 1 << 20;
  constexpr int64_t kRows = 1 << 12;
  constexpr int64_t kSideBytes = int64_t{256} << 20;
  cu::CudaKVPool pool(
      {{kHugeHeads,
        kHugeDim,
        kRows,
        /*growable=*/true,
        slimc10::ScalarType::BFloat16}},
      {{"__et_offgraph_kv_side", slimc10::ScalarType::Byte, {kSideBytes}}},
      kRows);
  FakeContainer container{
      {"k", "v", "side"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_side"},
      {},
      0};
  for (const char* fqn :
       {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
    declare(
        container,
        fqn,
        slimc10::ScalarType::BFloat16,
        {1, kRows, kHugeHeads, kHugeDim});
  }
  declare(
      container,
      "__et_offgraph_kv_side",
      slimc10::ScalarType::Byte,
      {kSideBytes});
  auto handle = make_handle(container);
  ASSERT_TRUE(pool.note_handle(&handle).get());
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
  size_t before = 0, after = 0, total = 0;
  ASSERT_EQ(cudaMemGetInfo(&before, &total), cudaSuccess);
  EXPECT_NE(pool.prepare(1, 0, cudaStreamPerThread), Error::Ok);
  EXPECT_FALSE(pool.allocated());
  EXPECT_EQ(pool.allocated_bytes(), 0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
  ASSERT_EQ(cudaMemGetInfo(&after, &total), cudaSuccess);
  // A leaked side buffer would keep 256 MiB from the driver.
  EXPECT_GT(after + (size_t{64} << 20), before);
  pool.forget_handle(&handle);
}

namespace {

// A flat layer and a window-2 layer over 16 cells, steps of up to 8 tokens.
class CudaCellCacheTest : public CudaKVCacheTest {
 protected:
  static constexpr int kCells = 16;
  static constexpr int kMaxWrite = 8;
  static constexpr int kWindow = 2;

  static std::shared_ptr<cache::Cache> make(
      int initial = 4,
      std::optional<int> block_size = std::nullopt) {
    auto geometry = flat_and_ring(kWindow);
    geometry.dflash_block_size = block_size;
    return cu::make_cuda_cell_kv_cache(
        geometry, config(kCells, initial, kMaxWrite));
  }

  // What a program lowered in the cell layout for make() declares: every
  // layer at kCells rows, and the step buffers at the widest step.
  static FakeContainer container() {
    FakeContainer container{
        {"f_k", "f_v", "r_k", "r_v", "cells", "read_len", "mask0", "mask2"},
        {"__et_offgraph_kv_layer_0_k",
         "__et_offgraph_kv_layer_0_v",
         "__et_offgraph_kv_layer_1_k",
         "__et_offgraph_kv_layer_1_v",
         "__et_offgraph_kv_cells",
         "__et_offgraph_kv_read_len",
         "__et_offgraph_kv_mask_w0",
         "__et_offgraph_kv_mask_w2"},
        {},
        0};
    for (size_t index = 0; index < 4; ++index) {
      declare(
          container,
          container.fqns[index],
          slimc10::ScalarType::BFloat16,
          {1, kCells, kHeads, kDim});
    }
    declare(
        container,
        "__et_offgraph_kv_cells",
        slimc10::ScalarType::Long,
        {kMaxWrite});
    declare(
        container, "__et_offgraph_kv_read_len", slimc10::ScalarType::Long, {1});
    for (const char* mask :
         {"__et_offgraph_kv_mask_w0", "__et_offgraph_kv_mask_w2"}) {
      declare(
          container,
          mask,
          slimc10::ScalarType::Bool,
          {1, 1, kMaxWrite, kCells});
    }
    return container;
  }

  static std::vector<int64_t> read_longs(void* device, int count) {
    std::vector<int64_t> values(count);
    EXPECT_EQ(
        cudaMemcpy(
            values.data(),
            device,
            count * sizeof(int64_t),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    return values;
  }

  // Rows [0, rows) over columns [0, cols) of a [kMaxWrite, kCells] mask.
  static std::vector<std::vector<int>>
  read_mask(void* device, int rows, int cols) {
    std::vector<uint8_t> flat(static_cast<size_t>(kMaxWrite) * kCells);
    EXPECT_EQ(
        cudaMemcpy(flat.data(), device, flat.size(), cudaMemcpyDeviceToHost),
        cudaSuccess);
    std::vector<std::vector<int>> out(rows, std::vector<int>(cols));
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < cols; ++j) {
        out[i][j] = flat[static_cast<size_t>(i) * kCells + j];
      }
    }
    return out;
  }

  // declare + prepare + bind, as the executor and the delegate do per forward.
  // `width` is the program's step width, the declared tokens by default; a
  // wider program pads.
  static Error step(
      cache::Cache& cache,
      cu::CudaDelegateHandle& handle,
      const std::vector<int32_t>& seq_ids,
      int64_t width = 0) {
    auto* control = cache.as<cache::BatchControl>();
    auto* kv = cache.as<cu::CudaKVCache>();
    if (!control->declare_step(seq_ids)) {
      return Error::InvalidArgument;
    }
    if (width == 0) {
      width = static_cast<int64_t>(seq_ids.size());
    }
    ET_CHECK_OK_OR_RETURN_ERROR(kv->prepare_step(width, cudaStreamPerThread));
    ET_CHECK_OK_OR_RETURN_ERROR(kv->rebind_for_execute(&handle));
    return kv->commit_step(width);
  }
};

} // namespace

TEST_F(CudaCellCacheTest, InterleavedSequencesWritePlacementAndMasks) {
  auto cache_ptr = make();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  ASSERT_NE(control, nullptr);
  ASSERT_NE(kv, nullptr);
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  const int32_t b = *control->seq_new();

  // Both prefill in one forward.
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a, b, b}), Error::Ok);
  EXPECT_EQ(
      read_longs(fake.bound["cells"].data, 5),
      std::vector<int64_t>({0, 1, 2, 3, 4}));
  EXPECT_EQ(
      read_longs(fake.bound["read_len"].data, 1), std::vector<int64_t>({5}));
  using Mask = std::vector<std::vector<int>>;
  EXPECT_EQ(
      read_mask(fake.bound["mask0"].data, 5, 5),
      Mask(
          {{1, 0, 0, 0, 0},
           {1, 1, 0, 0, 0},
           {1, 1, 1, 0, 0},
           {0, 0, 0, 1, 0},
           {0, 0, 0, 1, 1}}));
  // The window-2 layer drops a's position 0 for its position-2 query.
  EXPECT_EQ(
      read_mask(fake.bound["mask2"].data, 5, 5),
      Mask(
          {{1, 0, 0, 0, 0},
           {1, 1, 0, 0, 0},
           {0, 1, 1, 0, 0},
           {0, 0, 0, 1, 0},
           {0, 0, 0, 1, 1}}));
  EXPECT_EQ(
      fake.bound["mask0"].sizes,
      std::vector<int64_t>({1, 1, kMaxWrite, kCells}));
  EXPECT_EQ(fake.bound["cells"].dtype, slimc10::ScalarType::Long);
  EXPECT_EQ(fake.bound["mask0"].dtype, slimc10::ScalarType::Bool);
  // Pools are declared at every cell; allocated past the first step's reach,
  // plus the scratch row.
  EXPECT_EQ(
      fake.bound["r_k"].sizes, std::vector<int64_t>({1, kCells, kHeads, kDim}));
  EXPECT_EQ(kv->metrics().flat_capacity, 6);

  // Then they decode together, in the other order.
  ASSERT_EQ(step(*cache_ptr, handle, {b, a}), Error::Ok);
  EXPECT_EQ(
      read_longs(fake.bound["cells"].data, 2), std::vector<int64_t>({5, 6}));
  EXPECT_EQ(
      read_longs(fake.bound["read_len"].data, 1), std::vector<int64_t>({7}));
  EXPECT_EQ(
      read_mask(fake.bound["mask0"].data, 2, 7),
      Mask({{0, 0, 0, 1, 1, 1, 0}, {1, 1, 1, 0, 0, 0, 1}}));
  EXPECT_EQ(control->pos(a), 4);
  EXPECT_EQ(control->pos(b), 3);
  const auto metrics = kv->metrics();
  EXPECT_EQ(metrics.logical_length, 7);
  EXPECT_EQ(metrics.flat_capacity, 12);
  EXPECT_EQ(metrics.growth_count, 1);
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, SwitchingSequencesKeepsACapturedGraph) {
  // Room for every step below but the last: the pool grows ahead of placement
  // to where the step could reach, occupied cells + width (no holes here).
  auto cache_ptr = make(/*initial=*/12);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto prefill_fake = container();
  auto decode_fake = container();
  auto prefill = make_handle(prefill_fake);
  auto decode = make_handle(decode_fake);
  ASSERT_TRUE(kv->note_handle(&prefill).get());
  ASSERT_TRUE(kv->note_handle(&decode).get());
  const int32_t a = *control->seq_new();
  const int32_t b = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, prefill, {a, a, b, b}), Error::Ok);

  ASSERT_EQ(step(*cache_ptr, decode, {a}), Error::Ok);
  auto& graph = decode.cuda_graph_state;
  graph.phase = cu::CudaGraphPhase::Replay;
  const auto bound = decode_fake.bound;

  // Another sequence, then both: the graph reads new placements from the same
  // addresses, so it stays captured.
  ASSERT_EQ(step(*cache_ptr, decode, {b}), Error::Ok);
  EXPECT_EQ(graph.phase, cu::CudaGraphPhase::Replay);
  ASSERT_EQ(step(*cache_ptr, prefill, {b, a}), Error::Ok);
  ASSERT_EQ(step(*cache_ptr, decode, {a}), Error::Ok);
  EXPECT_EQ(graph.phase, cu::CudaGraphPhase::Replay);
  for (const auto& [name, binding] : bound) {
    EXPECT_EQ(decode_fake.bound[name].data, binding.data) << name;
  }
  // The two methods share every buffer.
  for (const auto& [name, binding] : decode_fake.bound) {
    EXPECT_EQ(prefill_fake.bound[name].data, binding.data) << name;
  }

  // Growth moves the pools: the graph is captured again, and only the pools'
  // bindings change.
  ASSERT_EQ(step(*cache_ptr, prefill, {a, a, a, b, b}), Error::Ok);
  EXPECT_NE(graph.phase, cu::CudaGraphPhase::Replay);
  ASSERT_EQ(step(*cache_ptr, decode, {a}), Error::Ok);
  EXPECT_NE(decode_fake.bound["f_k"].data, bound.at("f_k").data);
  EXPECT_EQ(decode_fake.bound["cells"].data, bound.at("cells").data);
  EXPECT_EQ(decode_fake.bound["mask2"].data, bound.at("mask2").data);
  kv->forget_handle(&prefill);
  kv->forget_handle(&decode);
}

TEST_F(CudaCellCacheTest, StepIntoAFreedCellDoesNotGrow) {
  // Four cells holding a, a, b, b, plus the scratch row. Once a goes, b's
  // next token takes cell 0 and read_len stays 4, so the pool must not grow,
  // copy, or drop the graph.
  auto cache_ptr = make(/*initial=*/5);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  const int32_t b = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, b, b}), Error::Ok);
  ASSERT_EQ(kv->metrics().flat_capacity, 5);
  auto& graph = handle.cuda_graph_state;
  graph.phase = cu::CudaGraphPhase::Replay;
  const void* pool = fake.bound["f_k"].data;

  ASSERT_TRUE(control->seq_rm(a));
  ASSERT_EQ(step(*cache_ptr, handle, {b}), Error::Ok);

  EXPECT_EQ(read_longs(fake.bound["cells"].data, 1), std::vector<int64_t>({0}));
  EXPECT_EQ(
      read_longs(fake.bound["read_len"].data, 1), std::vector<int64_t>({4}));
  const auto metrics = kv->metrics();
  EXPECT_EQ(metrics.flat_capacity, 5);
  EXPECT_EQ(metrics.growth_count, 0);
  EXPECT_EQ(graph.phase, cu::CudaGraphPhase::Replay);
  EXPECT_EQ(fake.bound["f_k"].data, pool);
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, UploadsOutliveTheStepTheyWereBuiltFrom) {
  // The base's step is invalidated by the next verb, which may run before
  // the stream reaches the uploads. They must still deliver the step that
  // was prepared.
  auto cache_ptr = make(/*initial=*/8);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  const int32_t b = *control->seq_new();
  ASSERT_TRUE(control->declare_step({a, a, b}));
  ASSERT_EQ(kv->prepare_step(3, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  ASSERT_TRUE(control->seq_rm(b));
  ASSERT_TRUE(control->declare_step({a}));

  ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  EXPECT_EQ(
      read_longs(fake.bound["cells"].data, 3), std::vector<int64_t>({0, 1, 2}));
  EXPECT_EQ(
      read_longs(fake.bound["read_len"].data, 1), std::vector<int64_t>({3}));
  EXPECT_EQ(
      read_mask(fake.bound["mask0"].data, 3, 3),
      std::vector<std::vector<int>>({{1, 0, 0}, {1, 1, 0}, {0, 0, 1}}));
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, ClonedSequenceSharesCellsUntilItsLastOwnerGoes) {
  auto cache_ptr = make(/*initial=*/8);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a}), Error::Ok);

  const auto c = control->seq_clone(a, std::nullopt);
  ASSERT_TRUE(c.has_value());
  EXPECT_EQ(control->pos(*c), 3);
  ASSERT_EQ(step(*cache_ptr, handle, {*c}), Error::Ok);
  EXPECT_EQ(read_longs(fake.bound["cells"].data, 1), std::vector<int64_t>({3}));
  EXPECT_EQ(
      read_mask(fake.bound["mask0"].data, 1, 4),
      std::vector<std::vector<int>>({{1, 1, 1, 1}}));

  // The table holds every declared cell but the scratch row.
  auto* cells = static_cast<cache::CellCache*>(cache_ptr.get());
  EXPECT_EQ(cells->capacity(), kCells - 1);
  ASSERT_TRUE(control->seq_rm(a));
  EXPECT_EQ(cells->free_cells(), kCells - 1 - 4);
  ASSERT_TRUE(control->seq_rm(*c));
  EXPECT_EQ(cells->free_cells(), kCells - 1);
  EXPECT_EQ(cells->used_end(), 0);
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, RejectsStepsThatDisagreeWithTheDeclaration) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();

  // Nothing declared.
  EXPECT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::InvalidState);
  // Declared three, the program takes two: a narrower program cannot run it.
  ASSERT_TRUE(control->declare_step({a, a, a}));
  EXPECT_EQ(kv->prepare_step(2, cudaStreamPerThread), Error::InvalidState);
  // Wider than the step buffers the program declared.
  EXPECT_EQ(
      kv->prepare_step(kMaxWrite + 1, cudaStreamPerThread),
      Error::InvalidArgument);
  // More tokens than free cells, or an id that was never handed out, never
  // declares; the scratch row is not free.
  EXPECT_FALSE(control->declare_step(std::vector<int32_t>(kCells, a)));
  EXPECT_FALSE(control->declare_step({-1}));
  // A rejected step leaves the table untouched.
  EXPECT_EQ(control->pos(a), 0);
  // And the earlier accepted declaration still stands.
  ASSERT_EQ(kv->prepare_step(3, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(kv->commit_step(3), Error::Ok);
  EXPECT_EQ(control->pos(a), 3);
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, PaddingRowsWriteTheScratchRowAndCopyTheLastMask) {
  auto cache_ptr = make(/*initial=*/12);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  const int32_t b = *control->seq_new();

  // Three tokens in a program of width 8: rows 3..7 are padding.
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, b}, kMaxWrite), Error::Ok);
  const int64_t rows = kv->metrics().flat_capacity;
  const int64_t scratch = rows - 1;
  const auto cells = read_longs(fake.bound["cells"].data, kMaxWrite);
  EXPECT_EQ(
      cells,
      std::vector<int64_t>(
          {0, 1, 2, scratch, scratch, scratch, scratch, scratch}));
  const int64_t read_len = read_longs(fake.bound["read_len"].data, 1)[0];
  EXPECT_EQ(read_len, 3);
  // The scratch row lies past every cell the step reads.
  EXPECT_GE(scratch, read_len);
  using Mask = std::vector<std::vector<int>>;
  const Mask mask = read_mask(fake.bound["mask0"].data, kMaxWrite, 3);
  for (int row = 3; row < kMaxWrite; ++row) {
    EXPECT_EQ(mask[row], mask[2]) << row;
  }
  EXPECT_EQ(mask[2], std::vector<int>({0, 0, 1}));
  // Padding was never declared: the table saw three tokens.
  EXPECT_EQ(control->pos(a), 2);
  EXPECT_EQ(control->pos(b), 1);
  EXPECT_EQ(kv->metrics().logical_length, 3);
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, NarrowStepsNeverLeaveAWiderStepsCells) {
  auto cache_ptr = make(/*initial=*/16);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto wide_fake = container();
  auto narrow_fake = container();
  auto wide = make_handle(wide_fake);
  auto narrow = make_handle(narrow_fake);
  ASSERT_TRUE(kv->note_handle(&wide).get());
  ASSERT_TRUE(kv->note_handle(&narrow).get());
  const int32_t a = *control->seq_new();
  const int32_t b = *control->seq_new();

  // A full-width step fills cells 0..7 of the shared placement buffer.
  ASSERT_EQ(
      step(*cache_ptr, wide, {a, a, a, a, b, b, b, b}, kMaxWrite), Error::Ok);
  // Then one token through a width-4 program: rows 1..3 must not still name
  // cells 1..3 (a's history), or the forward would overwrite it.
  ASSERT_EQ(step(*cache_ptr, narrow, {b}, /*width=*/4), Error::Ok);
  const int64_t scratch = kv->metrics().flat_capacity - 1;
  EXPECT_EQ(
      read_longs(narrow_fake.bound["cells"].data, 4),
      std::vector<int64_t>({8, scratch, scratch, scratch}));
  const int64_t read_len = read_longs(narrow_fake.bound["read_len"].data, 1)[0];
  EXPECT_EQ(read_len, 9);
  EXPECT_GE(scratch, read_len);
  kv->forget_handle(&wide);
  kv->forget_handle(&narrow);
}

TEST_F(CudaCellCacheTest, ScratchRowStaysPastEveryReadAsThePoolGrows) {
  auto cache_ptr = make(/*initial=*/2);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  // Decode one token at a time through a width-2 program until the table is
  // full: every step pads one row, and the pool grows several times.
  for (int token = 0; token < kCells - 1; ++token) {
    ASSERT_EQ(step(*cache_ptr, handle, {a}, /*width=*/2), Error::Ok) << token;
    const int64_t rows = kv->metrics().flat_capacity;
    const auto cells = read_longs(fake.bound["cells"].data, 2);
    const int64_t read_len = read_longs(fake.bound["read_len"].data, 1)[0];
    EXPECT_EQ(cells[0], token) << token;
    EXPECT_EQ(cells[1], rows - 1) << token;
    EXPECT_GE(rows - 1, read_len) << token;
    EXPECT_LE(rows, kCells) << token;
  }
  EXPECT_GE(kv->metrics().growth_count, 2);
  // The table is full; the scratch row was never handed out.
  EXPECT_FALSE(control->declare_step({a}));
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, GrowthGivesAHandleAboutToCaptureOneEagerRunFirst) {
  // Growth rebinds every handle, and a rebound handle's next run refolds
  // AOTI's constants, which cannot happen inside a stream capture. A handle
  // whose warmup is about to capture on that very run must run eagerly once
  // more; one with warmup left keeps it.
  auto cache_ptr = make(/*initial=*/4);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto due_fake = container();
  auto early_fake = container();
  auto due = make_handle(due_fake);
  auto early = make_handle(early_fake);
  ASSERT_TRUE(kv->note_handle(&due).get());
  ASSERT_TRUE(kv->note_handle(&early).get());
  const int32_t a = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, due, {a}), Error::Ok);
  due.cuda_graph_state.phase = cu::CudaGraphPhase::Warmup;
  due.cuda_graph_state.warmup_remaining = 0;
  early.cuda_graph_state.phase = cu::CudaGraphPhase::Warmup;
  early.cuda_graph_state.warmup_remaining = 3;

  // Past the four allocated rows: the pool grows.
  ASSERT_EQ(step(*cache_ptr, early, {a, a, a, a}), Error::Ok);
  ASSERT_EQ(kv->metrics().growth_count, 1);
  EXPECT_EQ(due.cuda_graph_state.phase, cu::CudaGraphPhase::Warmup);
  EXPECT_EQ(due.cuda_graph_state.warmup_remaining, 1);
  EXPECT_EQ(early.cuda_graph_state.warmup_remaining, 3);
  kv->forget_handle(&due);
  kv->forget_handle(&early);
}

TEST_F(CudaCellCacheTest, DFlashUploadsKVWideCellsAndQueryWideOwnerMasks) {
  auto cache_ptr = make(4, 2);
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new(), b = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, handle, {b, b, b, b, b, a, a, a}), Error::Ok);
  EXPECT_EQ(
      read_longs(fake.bound["cells"].data, 8),
      std::vector<int64_t>({0, 1, 2, 3, 4, 5, 6, 7}));
  EXPECT_EQ(read_longs(fake.bound["read_len"].data, 1)[0], 8);
  using Mask = std::vector<std::vector<int>>;
  EXPECT_EQ(
      read_mask(fake.bound["mask0"].data, 4, 8),
      Mask(
          {{1, 1, 1, 1, 1, 0, 0, 0},
           {1, 1, 1, 1, 1, 0, 0, 0},
           {0, 0, 0, 0, 0, 1, 1, 1},
           {0, 0, 0, 0, 0, 1, 1, 1}}));
  EXPECT_EQ(
      read_mask(fake.bound["mask2"].data, 4, 8),
      Mask(
          {{0, 0, 1, 1, 1, 0, 0, 0},
           {0, 0, 0, 1, 1, 0, 0, 0},
           {0, 0, 0, 0, 0, 1, 1, 1},
           {0, 0, 0, 0, 0, 0, 1, 1}}));
  EXPECT_EQ(control->pos(b), 3);
  EXPECT_EQ(control->pos(a), 1);
  // Block removal leaves holes; the next owner order is reversed.
  handle.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
  void* cells = fake.bound["cells"].data;
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, b, b}), Error::Ok);
  EXPECT_EQ(
      read_longs(fake.bound["cells"].data, 4),
      std::vector<int64_t>({3, 4, 6, 7}));
  EXPECT_EQ(
      read_mask(fake.bound["mask0"].data, 4, 8),
      Mask(
          {{0, 0, 0, 1, 1, 1, 0, 0},
           {0, 0, 0, 1, 1, 1, 0, 0},
           {1, 1, 1, 0, 0, 0, 1, 1},
           {1, 1, 1, 0, 0, 0, 1, 1}}));
  EXPECT_EQ(
      read_mask(fake.bound["mask2"].data, 4, 8),
      Mask(
          {{0, 0, 0, 1, 1, 1, 0, 0},
           {0, 0, 0, 1, 1, 0, 0, 0},
           {0, 0, 1, 0, 0, 0, 1, 1},
           {0, 0, 0, 0, 0, 0, 1, 1}}));
  EXPECT_EQ(handle.cuda_graph_state.phase, cu::CudaGraphPhase::Replay);
  EXPECT_EQ(fake.bound["cells"].data, cells);
  EXPECT_EQ(control->pos(b), 3);
  EXPECT_EQ(control->pos(a), 1);
  kv->forget_handle(&handle);
}

TEST_F(
    CudaCellCacheTest,
    DFlashRejectsGroupingAndNarrowProgramsBeforeAllocation) {
  auto cache_ptr = make(4, 2);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new(), b = *control->seq_new();
  EXPECT_FALSE(control->declare_step({a, a, b, b, a, a}));
  EXPECT_FALSE(control->declare_step({a, a, b}));
  ASSERT_TRUE(control->declare_step({b, b, a, a}));
  EXPECT_EQ(kv->prepare_step(3, cudaStreamPerThread), Error::InvalidState);
  EXPECT_EQ(kv->metrics().allocated_bytes, 0);
  EXPECT_EQ(control->pos(a), 0);
  EXPECT_EQ(control->pos(b), 0);
  ASSERT_EQ(kv->prepare_step(4, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->commit_step(4), Error::Ok);
  EXPECT_EQ(control->pos(a), 0);
  EXPECT_EQ(control->pos(b), 0);
  kv->forget_handle(&handle);
}

TEST_F(
    CudaCellCacheTest,
    DFlashAbandonedCoBatchCannotContinueUntilWholeCacheCleared) {
  auto cache_ptr = make(4, 2);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new(), b = *control->seq_new();
  ASSERT_TRUE(control->declare_step({a, a, a, b, b, b}));
  ASSERT_EQ(kv->prepare_step(6, cudaStreamPerThread), Error::Ok);
  // A failed forward does not commit: neither owner may continue or fork.
  EXPECT_FALSE(control->declare_step({a, a}));
  EXPECT_FALSE(control->rewind(a, 0));
  EXPECT_FALSE(control->seq_clone(b, std::nullopt));
  EXPECT_EQ(kv->prepare_step(6, cudaStreamPerThread), Error::InvalidState);
  EXPECT_EQ(kv->commit_step(5), Error::InvalidState);
  EXPECT_EQ(kv->commit_step(6), Error::InvalidState);
  control->clear();
  EXPECT_EQ(kv->metrics().logical_length, 0);
  const int32_t reused = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, handle, {reused, reused, reused}), Error::Ok);
  EXPECT_EQ(control->pos(reused), 1);
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, DFlashStaticProgramPadsTailIntoScratch) {
  auto cache_ptr = make(4, 2);
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new(), b = *control->seq_new();
  // One context row for a, none for b, padded to an eight-row program.
  ASSERT_TRUE(control->declare_step({a, a, a, b, b}));
  ASSERT_EQ(kv->prepare_step(8, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  const auto cells = read_longs(fake.bound["cells"].data, 8);
  EXPECT_EQ(
      std::vector<int64_t>(cells.begin(), cells.begin() + 5),
      std::vector<int64_t>({0, 1, 2, 3, 4}));
  for (int row = 5; row < 8; ++row) {
    EXPECT_EQ(cells[row], cells[7]) << row;
    EXPECT_GE(cells[row], 5) << row;
  }
  using Mask = std::vector<std::vector<int>>;
  EXPECT_EQ(
      read_mask(fake.bound["mask0"].data, 4, 5),
      Mask(
          {{1, 1, 1, 0, 0},
           {1, 1, 1, 0, 0},
           {0, 0, 0, 1, 1},
           {0, 0, 0, 1, 1}}));
  ASSERT_EQ(kv->commit_step(8), Error::Ok);
  EXPECT_EQ(control->pos(a), 1);
  EXPECT_EQ(control->pos(b), 0);
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, DFlashWarmupCommitsAllContextWithOneQueryPerOwner) {
  auto cache_ptr = make(4, 0);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new(), b = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, handle, {b, b, b, a}), Error::Ok);
  EXPECT_EQ(
      read_mask(fake.bound["mask2"].data, 2, 4),
      std::vector<std::vector<int>>({{0, 1, 1, 0}, {0, 0, 0, 1}}));
  EXPECT_EQ(control->pos(b), 3);
  EXPECT_EQ(control->pos(a), 1);
  kv->forget_handle(&handle);
}

TEST_F(
    CudaCellCacheTest,
    DFlashCommitFencesGPUWorkBeforeDroppingTemporaryCells) {
  auto cache_ptr = make(4, 2);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  ASSERT_TRUE(control->declare_step({a, a, a}));
  ASSERT_EQ(kv->prepare_step(3, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  std::atomic<bool> finished{false};
  ASSERT_EQ(
      cudaLaunchHostFunc(
          cudaStreamPerThread,
          [](void* state) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            static_cast<std::atomic<bool>*>(state)->store(true);
          },
          &finished),
      cudaSuccess);
  ASSERT_EQ(kv->commit_step(3), Error::Ok);
  EXPECT_TRUE(finished.load());
  EXPECT_EQ(control->pos(a), 1);
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, DFlashClearFromAnotherThreadFencesAbandonedForward) {
  auto cache_ptr = make(4, 2);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  ASSERT_TRUE(control->declare_step({a, a, a}));
  ASSERT_EQ(kv->prepare_step(3, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  std::atomic<bool> finished{false};
  ASSERT_EQ(
      cudaLaunchHostFunc(
          cudaStreamPerThread,
          [](void* state) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            static_cast<std::atomic<bool>*>(state)->store(true);
          },
          &finished),
      cudaSuccess);
  bool finished_when_cleared = false;
  std::thread cleanup([&] {
    control->clear();
    finished_when_cleared = finished.load();
  });
  cleanup.join();
  EXPECT_TRUE(finished_when_cleared);
  EXPECT_EQ(kv->metrics().logical_length, 0);
  const int32_t reused = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, handle, {reused, reused, reused}), Error::Ok);
  EXPECT_EQ(control->pos(reused), 1);
  kv->forget_handle(&handle);
}

TEST_F(CudaCellCacheTest, DFlashBuilderRejectsUnsupportedSequenceLayout) {
  auto geometry = flat_and_ring(kWindow);
  for (const int block : {0, 2}) {
    geometry.dflash_block_size = block;
    EXPECT_EQ(make_cache(geometry, config(kCells, 4, kMaxWrite)), nullptr);
  }
  geometry.dflash_block_size = -1;
  EXPECT_EQ(
      cu::make_cuda_cell_kv_cache(geometry, config(kCells, 4, kMaxWrite)),
      nullptr);
  geometry.dflash_block_size = kMaxWrite + 1;
  EXPECT_EQ(
      cu::make_cuda_cell_kv_cache(geometry, config(kCells, 4, kMaxWrite)),
      nullptr);
}

TEST_F(CudaCellCacheTest, BuilderValidatesAndIsRegisteredForBatchedKinds) {
  auto no_max_write = config(kCells, 4, kMaxWrite);
  no_max_write.max_write.reset();
  EXPECT_EQ(
      cu::make_cuda_cell_kv_cache(flat_and_ring(kWindow), no_max_write),
      nullptr);
  EXPECT_EQ(
      cu::make_cuda_cell_kv_cache(
          flat_and_ring(kWindow), config(kCells, 4, kCells + 1)),
      nullptr);
  // One cell would all go to the padding scratch row.
  EXPECT_EQ(
      cu::make_cuda_cell_kv_cache(flat_and_ring(kWindow), config(1, 1, 1)),
      nullptr);
  for (const char* kind : {cache::kind::kBatchedCell, cache::kind::kBatched}) {
    auto built = cache::CacheFactory::global().build(
        cu::kCudaBackendId,
        kind,
        flat_and_ring(kWindow),
        config(kCells, 4, kMaxWrite));
    ASSERT_TRUE(built.ok()) << kind;
    EXPECT_NE(built.get()->as<cache::BatchControl>(), nullptr) << kind;
    EXPECT_NE(built.get()->as<cu::CudaKVCache>(), nullptr) << kind;
  }
}

namespace {

class CudaBatchedSequenceCacheTest : public CudaKVCacheTest {
 protected:
  static constexpr int kCapacity = 16;
  static constexpr int kMaxWrite = 8;
  static constexpr int kMaxSeqs = 3;
  static constexpr int kColumns = kMaxSeqs + 1;
  static constexpr int kWindow = 2;
  // min(capacity, window + max_write - 1)
  static constexpr int kRingRows = kWindow + kMaxWrite - 1;
  static constexpr int kSegments = 2 * kMaxSeqs;

  static cache::CacheConfig sequence_config(int initial = 4) {
    auto cfg = config(kCapacity, initial, kMaxWrite);
    cfg.max_seqs = kMaxSeqs;
    return cfg;
  }

  static std::shared_ptr<cache::Cache> make(
      int initial = 4,
      std::optional<int> block_size = std::nullopt) {
    auto geometry = flat_and_ring(kWindow);
    geometry.dflash_block_size = block_size;
    auto result = cu::make_cuda_batched_sequence_kv_cache(
        geometry, sequence_config(initial));
    if (result) {
      // Admit max_seqs owners so the physical width matches the declared one.
      auto* control = result->as<cache::BatchControl>();
      for (int index = 0; index < kMaxSeqs; ++index) {
        EXPECT_TRUE(control->seq_new().has_value());
      }
      control->clear();
    }
    return result;
  }

  // What a program lowered in the batched-sequence layout declares for make().
  static FakeContainer container() {
    FakeContainer container{
        {"f_k", "f_v", "r_k", "r_v", "seq_cols", "seq_info"},
        {"__et_offgraph_kv_layer_0_k",
         "__et_offgraph_kv_layer_0_v",
         "__et_offgraph_kv_layer_1_k",
         "__et_offgraph_kv_layer_1_v",
         "__et_offgraph_kv_seq_cols",
         "__et_offgraph_kv_seq_info"},
        {},
        0};
    for (size_t index = 0; index < 4; ++index) {
      declare(
          container,
          container.fqns[index],
          slimc10::ScalarType::BFloat16,
          {1, (index < 2 ? kCapacity : kRingRows) * kColumns, kHeads, kDim});
    }
    declare(
        container,
        "__et_offgraph_kv_seq_cols",
        slimc10::ScalarType::Long,
        {kMaxWrite});
    declare(
        container,
        "__et_offgraph_kv_seq_info",
        slimc10::ScalarType::Int,
        {kSegments, 5});
    return container;
  }

  static std::vector<int64_t> read_cols(void* device, int count) {
    std::vector<int64_t> values(count);
    EXPECT_EQ(
        cudaMemcpy(
            values.data(),
            device,
            count * sizeof(int64_t),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    return values;
  }

  using Info = std::vector<std::array<int32_t, 5>>;
  static Info read_info(void* device, int rows) {
    std::vector<int32_t> flat(kSegments * 5);
    EXPECT_EQ(
        cudaMemcpy(
            flat.data(),
            device,
            flat.size() * sizeof(int32_t),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    Info out(rows);
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < 5; ++j) {
        out[i][j] = flat[i * 5 + j];
      }
    }
    return out;
  }

  static Error step(
      cache::Cache& cache,
      cu::CudaDelegateHandle& handle,
      const std::vector<int32_t>& seq_ids,
      int64_t width = 0) {
    auto* control = cache.as<cache::BatchControl>();
    auto* kv = cache.as<cu::CudaKVCache>();
    if (!control->declare_step(seq_ids)) {
      return Error::InvalidArgument;
    }
    if (width == 0) {
      width = static_cast<int64_t>(seq_ids.size());
    }
    ET_CHECK_OK_OR_RETURN_ERROR(kv->prepare_step(width, cudaStreamPerThread));
    ET_CHECK_OK_OR_RETURN_ERROR(kv->rebind_for_execute(&handle));
    return kv->commit_step(width);
  }
};

} // namespace

TEST_F(CudaBatchedSequenceCacheTest, EachSequenceWritesItsOwnColumn) {
  auto cache_ptr = make();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  ASSERT_NE(control, nullptr);
  ASSERT_NE(kv, nullptr);
  EXPECT_EQ(control->max_seqs(), kMaxSeqs);
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  const int32_t b = *control->seq_new();

  // Prefilled together in a program two wider: padding names the scratch.
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a, b, b}, 7), Error::Ok);
  EXPECT_EQ(
      read_cols(fake.bound["seq_cols"].data, 7),
      std::vector<int64_t>({0, 0, 0, 1, 1, kMaxSeqs, kMaxSeqs}));
  EXPECT_EQ(
      read_info(fake.bound["seq_info"].data, 3),
      Info(
          {{0, 3, 0, 3, kColumns},
           {3, 2, 1, 2, kColumns},
           {0, 0, 0, 0, kColumns}}));
  EXPECT_EQ(
      fake.bound["f_k"].sizes,
      std::vector<int64_t>({1, kCapacity * kColumns, kHeads, kDim}));
  EXPECT_EQ(fake.bound["seq_info"].dtype, slimc10::ScalarType::Int);
  EXPECT_EQ(kv->metrics().flat_capacity, 4);

  // Decoding in the other order keeps each one's column and own length.
  ASSERT_EQ(step(*cache_ptr, handle, {b, a}), Error::Ok);
  EXPECT_EQ(
      read_cols(fake.bound["seq_cols"].data, 2), std::vector<int64_t>({1, 0}));
  EXPECT_EQ(
      read_info(fake.bound["seq_info"].data, 2),
      Info({{0, 1, 1, 3, kColumns}, {1, 1, 0, 4, kColumns}}));
  EXPECT_EQ(control->pos(a), 4);
  EXPECT_EQ(control->pos(b), 3);
  EXPECT_EQ(kv->metrics().logical_length, 4);

  // The longest sequence decides the rows; growth doubles them.
  ASSERT_EQ(step(*cache_ptr, handle, {a}), Error::Ok);
  const auto metrics = kv->metrics();
  EXPECT_EQ(metrics.flat_capacity, 8);
  EXPECT_EQ(metrics.growth_count, 1);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, RuntimeCapKeepsCompiledGeometry) {
  constexpr int kCap = 5; // Below both the compiled step width and ring size.
  auto cfg = sequence_config();
  cfg.capacity = kCap;
  auto cache_ptr = cu::make_cuda_batched_sequence_kv_cache_for_program(
      flat_and_ring(kWindow), cfg, kCapacity);
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  const int32_t b = *control->seq_new();
  // A compiled step can be wider than one sequence's cap.
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a, a, b, b}, kMaxWrite), Error::Ok);
  const auto initial_metrics = kv->metrics();
  EXPECT_EQ(initial_metrics.physical_columns, 3);
  EXPECT_EQ(initial_metrics.flat_capacity, cfg.initial_capacity);
  EXPECT_EQ(initial_metrics.growth_count, 0);
  EXPECT_EQ(
      initial_metrics.allocated_bytes,
      4 * cfg.initial_capacity * initial_metrics.physical_columns * kHeads *
          kDim * sizeof(uint16_t));
  EXPECT_EQ(fake.bound["f_k"].sizes[1], kCapacity * kColumns);
  EXPECT_EQ(fake.bound["r_k"].sizes[1], kRingRows * kColumns);
  EXPECT_EQ(
      read_cols(fake.bound["seq_cols"].data, kMaxWrite),
      std::vector<int64_t>({a, a, a, a, b, b, 2, 2}));

  // Doubling would allocate eight rows for each layer, but both stop at five.
  ASSERT_EQ(step(*cache_ptr, handle, {a}), Error::Ok);
  EXPECT_EQ(control->pos(a), kCap);
  EXPECT_FALSE(control->declare_step({a}));
  EXPECT_TRUE(control->declare_step({b}));
  const auto metrics = kv->metrics();
  EXPECT_EQ(metrics.flat_capacity, kCap);
  EXPECT_EQ(metrics.growth_count, 1);
  EXPECT_EQ(
      metrics.allocated_bytes,
      4 * kCap * metrics.physical_columns * kHeads * kDim * sizeof(uint16_t));
  EXPECT_EQ(fake.bound["f_k"].sizes[1], kCapacity * kColumns);
  EXPECT_EQ(fake.bound["r_k"].sizes[1], kRingRows * kColumns);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, RuntimeCapIncludesTemporaryDraftBlock) {
  constexpr int kCap = 5;
  auto cfg = sequence_config();
  cfg.capacity = kCap;
  auto geometry = flat_and_ring(kWindow);
  geometry.dflash_block_size = 2;
  auto cache_ptr = cu::make_cuda_batched_sequence_kv_cache_for_program(
      geometry, cfg, kCapacity);
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto owner = control->seq_new();
  ASSERT_TRUE(owner.has_value());
  const int32_t a = *owner;

  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a, a}, kMaxWrite), Error::Ok);
  EXPECT_EQ(control->pos(a), 2); // The temporary block is rewound.
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a}, kMaxWrite), Error::Ok);
  EXPECT_EQ(control->pos(a), 3);
  const auto metrics = kv->metrics();
  EXPECT_EQ(metrics.physical_columns, 2);
  EXPECT_EQ(metrics.flat_capacity, kCap);
  EXPECT_EQ(metrics.growth_count, 1);
  EXPECT_EQ(
      metrics.allocated_bytes,
      4 * kCap * metrics.physical_columns * kHeads * kDim * sizeof(uint16_t));
  EXPECT_FALSE(control->declare_step({a, a, a})); // 4 context + 2 block.
  EXPECT_TRUE(control->declare_step({a, a})); // 3 context + 2 block.
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, AdmissionIsPerSequenceAndBounded) {
  auto cache_ptr = make(/*initial=*/kCapacity);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  for (int i = 0; i < kMaxSeqs; ++i) {
    ids.push_back(*control->seq_new());
  }
  EXPECT_FALSE(control->seq_new().has_value());
  // Unknown ids, and steps past max_write, are refused.
  EXPECT_FALSE(control->declare_step({ids[0], 99}));
  EXPECT_FALSE(
      control->declare_step(std::vector<int32_t>(kMaxWrite + 1, ids[0])));
  // A sequence fills its own capacity without touching another's room.
  for (int i = 0; i < kCapacity / kMaxWrite; ++i) {
    ASSERT_EQ(
        step(*cache_ptr, handle, std::vector<int32_t>(kMaxWrite, ids[0])),
        Error::Ok);
  }
  EXPECT_EQ(control->pos(ids[0]), kCapacity);
  EXPECT_FALSE(control->declare_step({ids[0]}));
  EXPECT_TRUE(control->declare_step({ids[1]}));
  ASSERT_TRUE(control->seq_rm(ids[0]));
  EXPECT_EQ(control->seq_new(), ids[0]);
  EXPECT_EQ(control->pos(ids[0]), 0);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, CloneCopiesThePrefixIntoAFreeColumn) {
  auto cache_ptr = make(/*initial=*/8);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a, a}), Error::Ok);

  // Fill a's column with a recognizable pattern, then clone its first 3 rows.
  const size_t slot = kHeads * kDim * sizeof(uint16_t);
  const size_t pitch = slot * kColumns;
  std::vector<uint8_t> rows(pitch * 8, 0);
  for (int r = 0; r < 4; ++r) {
    std::fill_n(rows.begin() + r * pitch, slot, static_cast<uint8_t>(r + 1));
  }
  ASSERT_EQ(
      cudaMemcpy(
          fake.bound["f_k"].data,
          rows.data(),
          rows.size(),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  const auto c = control->seq_clone(a, 3);
  ASSERT_TRUE(c.has_value());
  EXPECT_NE(*c, a);
  EXPECT_EQ(control->pos(*c), 3);
  EXPECT_EQ(control->pos(a), 4);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint8_t> after(rows.size());
  ASSERT_EQ(
      cudaMemcpy(
          after.data(),
          fake.bound["f_k"].data,
          after.size(),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (int r = 0; r < 4; ++r) {
    EXPECT_EQ(after[r * pitch + *c * slot], r < 3 ? r + 1 : 0) << r;
  }
  // The clone continues at its own length.
  ASSERT_EQ(step(*cache_ptr, handle, {*c}), Error::Ok);
  EXPECT_EQ(
      read_info(fake.bound["seq_info"].data, 1),
      Info({{0, 1, *c, 4, kColumns}}));
  EXPECT_FALSE(control->seq_clone(99, std::nullopt).has_value());
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, CloneCopiesEachLayerAtItsOwnWidth) {
  // A q4_gs32_zpf16 layer (40 bytes per 64-wide head) beside a BF16 one: the
  // clone copies whole slots of each.
  constexpr int kPacked = 40;
  cache::CacheGeometry geometry;
  geometry.layers = {
      {{cache::LayerPolicy::Kind::Flat, 0}, kHeads, 64},
      {{cache::LayerPolicy::Kind::Flat, 0}, kHeads, 64},
  };
  auto cfg = sequence_config(8);
  cfg.layer_storage = {cache::KVStorage::Q4_GS32_ZPF16, cache::KVStorage::FP32};
  auto cache_ptr = cu::make_cuda_batched_sequence_kv_cache(geometry, cfg);
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  FakeContainer fake{
      {"q_k", "q_v", "b_k", "b_v", "seq_cols", "seq_info"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_layer_1_k",
       "__et_offgraph_kv_layer_1_v",
       "__et_offgraph_kv_seq_cols",
       "__et_offgraph_kv_seq_info"},
      {},
      0};
  for (size_t index = 0; index < 4; ++index) {
    const bool packed = index < 2;
    declare(
        fake,
        fake.fqns[index],
        packed ? slimc10::ScalarType::Byte : slimc10::ScalarType::BFloat16,
        {1, kCapacity * kColumns, kHeads, packed ? kPacked : 64});
  }
  declare(
      fake,
      "__et_offgraph_kv_seq_cols",
      slimc10::ScalarType::Long,
      {kMaxWrite});
  declare(
      fake,
      "__et_offgraph_kv_seq_info",
      slimc10::ScalarType::Int,
      {kSegments, 5});
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  // Record the declared width before the first allocation, as make() does.
  for (int index = 0; index < kMaxSeqs; ++index) {
    ASSERT_TRUE(control->seq_new().has_value());
  }
  control->clear();
  const int32_t a = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a, a}), Error::Ok);
  ASSERT_EQ(kv->metrics().physical_columns, kColumns);
  EXPECT_EQ(fake.bound["q_k"].dtype, slimc10::ScalarType::Byte);
  EXPECT_EQ(fake.bound["b_k"].dtype, slimc10::ScalarType::BFloat16);

  for (const auto& [name, slot] :
       {std::pair{"q_v", size_t{kHeads * kPacked}},
        std::pair{"b_v", size_t{kHeads * 64 * 2}}}) {
    SCOPED_TRACE(name);
    const size_t pitch = slot * kColumns;
    std::vector<uint8_t> rows(pitch * 8, 0);
    for (int r = 0; r < 4; ++r) {
      std::fill_n(
          rows.begin() + r * pitch + a * slot,
          slot,
          static_cast<uint8_t>(r + 1));
    }
    ASSERT_EQ(
        cudaMemcpy(
            fake.bound[name].data,
            rows.data(),
            rows.size(),
            cudaMemcpyHostToDevice),
        cudaSuccess);
  }
  const auto c = control->seq_clone(a, 3);
  ASSERT_TRUE(c.has_value());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (const auto& [name, slot] :
       {std::pair{"q_v", size_t{kHeads * kPacked}},
        std::pair{"b_v", size_t{kHeads * 64 * 2}}}) {
    SCOPED_TRACE(name);
    const size_t pitch = slot * kColumns;
    std::vector<uint8_t> after(pitch * 8);
    ASSERT_EQ(
        cudaMemcpy(
            after.data(),
            fake.bound[name].data,
            after.size(),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (int r = 0; r < 4; ++r) {
      for (const size_t byte : {size_t{0}, slot - 1}) {
        EXPECT_EQ(after[r * pitch + *c * slot + byte], r < 3 ? r + 1 : 0) << r;
      }
      // Nothing reaches past the slot into the next column.
      if (*c + 1 < kColumns && *c + 1 != a) {
        EXPECT_EQ(after[r * pitch + (*c + 1) * slot], 0) << r;
      }
    }
  }
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, ClearRecoversAbandonedDFlashStep) {
  auto cache_ptr = make(kCapacity, 2);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto a = *control->seq_new();
  ASSERT_TRUE(control->declare_step({a, a, a}));
  ASSERT_EQ(kv->prepare_step(3, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(control->pos(a), 3);
  control->clear();
  const auto b = *control->seq_new();
  ASSERT_TRUE(control->declare_step({b, b, b}));
  EXPECT_EQ(kv->prepare_step(3, cudaStreamPerThread), Error::Ok);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, PreparedDFlashOwnerClosesAfterCommit) {
  auto cache_ptr = make(kCapacity, 2);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto id = control->seq_new();
  ASSERT_TRUE(id.has_value());
  ASSERT_TRUE(control->declare_step({*id, *id, *id}));
  ASSERT_EQ(kv->prepare_step(3, cudaStreamPerThread), Error::Ok);
  EXPECT_FALSE(control->seq_rm(*id));
  EXPECT_FALSE(control->seq_new());
  ASSERT_EQ(kv->commit_step(3), Error::Ok);
  EXPECT_EQ(control->pos(*id), 1);
  ASSERT_TRUE(control->seq_rm(*id));
  ASSERT_EQ(control->seq_new(), id);
  EXPECT_EQ(control->pos(*id), 0);
  ASSERT_EQ(step(*cache_ptr, handle, {*id, *id, *id}), Error::Ok);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, CloneOnAnotherStreamWaitsForTheCopy) {
  auto cache_ptr = make(kCapacity);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  cudaStream_t first = nullptr;
  cudaStream_t second = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&first, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&second, cudaStreamNonBlocking), cudaSuccess);
  const auto a = *control->seq_new();
  ASSERT_TRUE(control->declare_step({a, a, a, a}));
  ASSERT_EQ(kv->prepare_step(4, first), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(kv->commit_step(4), Error::Ok);
  ASSERT_EQ(cudaStreamSynchronize(first), cudaSuccess);
  const size_t slot = kHeads * kDim * sizeof(uint16_t);
  const size_t pitch = slot * kColumns;
  std::vector<uint8_t> before(pitch * kCapacity, 0);
  for (int row = 0; row < 4; ++row) {
    std::fill_n(before.begin() + row * pitch + a * slot, slot, 0x3c);
  }
  ASSERT_EQ(
      cudaMemcpy(
          fake.bound["f_k"].data,
          before.data(),
          before.size(),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  uint8_t* after = nullptr;
  ASSERT_EQ(cudaMallocHost(&after, before.size()), cudaSuccess);
  ASSERT_EQ(
      cudaLaunchHostFunc(
          first,
          [](void*) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
          },
          nullptr),
      cudaSuccess);
  const auto b = control->seq_clone(a, 4);
  ASSERT_TRUE(b.has_value());
  ASSERT_TRUE(control->declare_step({*b}));
  ASSERT_EQ(kv->prepare_step(1, second), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(
      cudaMemcpyAsync(
          after,
          fake.bound["f_k"].data,
          before.size(),
          cudaMemcpyDeviceToHost,
          second),
      cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(second), cudaSuccess);
  for (int row = 0; row < 4; ++row) {
    EXPECT_EQ(after[row * pitch + *b * slot], 0x3c) << row;
  }
  EXPECT_EQ(cudaStreamSynchronize(first), cudaSuccess);
  EXPECT_EQ(cudaFreeHost(after), cudaSuccess);
  kv->forget_handle(&handle);
  cache_ptr.reset();
  EXPECT_EQ(cudaStreamDestroy(second), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(first), cudaSuccess);
}

TEST_F(
    CudaBatchedSequenceCacheTest,
    CloneAcrossPerThreadStreamsWaitsForWrites) {
  auto cache_ptr = make(kCapacity);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto a = *control->seq_new();
  ASSERT_TRUE(control->declare_step({a, a, a, a}));
  ASSERT_EQ(kv->prepare_step(4, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(kv->commit_step(4), Error::Ok);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const size_t slot = kHeads * kDim * sizeof(uint16_t);
  const size_t pitch = slot * kColumns;
  auto* data = fake.bound["f_k"].data;
  ASSERT_EQ(cudaMemset(data, 0, pitch * kCapacity), cudaSuccess);
  uint8_t* after = nullptr;
  cudaStream_t reader = nullptr;
  ASSERT_EQ(cudaMallocHost(&after, pitch * kCapacity), cudaSuccess);
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking), cudaSuccess);
  // The writer runs a second step wholly on its own per-thread stream, as a
  // delegate thread would, so the step-done event lands behind its delayed
  // writes. The clone below runs on another thread's stream and must wait for
  // them: without the fence it reads zeros, the writes still being behind
  // the sleep.
  std::atomic<bool> ready{false}, release{false};
  std::thread writer([&]() {
    EXPECT_EQ(cudaSetDevice(0), cudaSuccess);
    EXPECT_TRUE(control->declare_step({a, a, a, a}));
    EXPECT_EQ(kv->prepare_step(4, cudaStreamPerThread), Error::Ok);
    EXPECT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
    EXPECT_EQ(
        cudaLaunchHostFunc(
            cudaStreamPerThread,
            [](void*) {
              std::this_thread::sleep_for(std::chrono::milliseconds(200));
            },
            nullptr),
        cudaSuccess);
    EXPECT_EQ(
        cudaMemset2DAsync(
            static_cast<uint8_t*>(data) + a * slot,
            pitch,
            0x3c,
            slot,
            4,
            cudaStreamPerThread),
        cudaSuccess);
    EXPECT_EQ(kv->commit_step(4), Error::Ok);
    ready.store(true);
    while (!release.load())
      std::this_thread::yield();
    EXPECT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  });
  while (!ready.load())
    std::this_thread::yield();
  const auto b = control->seq_clone(a, 4);
  EXPECT_TRUE(b.has_value());
  if (b) {
    EXPECT_TRUE(control->declare_step({*b}));
    EXPECT_EQ(kv->prepare_step(1, reader), Error::Ok);
    EXPECT_EQ(
        cudaMemcpyAsync(
            after, data, pitch * kCapacity, cudaMemcpyDeviceToHost, reader),
        cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(reader), cudaSuccess);
    for (int row = 0; row < 4; ++row) {
      EXPECT_EQ(after[row * pitch + *b * slot], 0x3c) << row;
    }
  }
  release.store(true);
  writer.join();
  EXPECT_EQ(cudaFreeHost(after), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(reader), cudaSuccess);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, CloneOfAnUnwrappedRingCopiesThePrefix) {
  auto cache_ptr = make(/*initial=*/4);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a, a}), Error::Ok);

  // The ring holds kRingRows rows but the pool only 4 per column: the clone
  // copies the 4-row prefix, not the whole ring.
  const size_t slot = kHeads * kDim * sizeof(uint16_t);
  const size_t pitch = slot * kColumns;
  std::vector<uint8_t> rows(pitch * 4, 0);
  for (int r = 0; r < 4; ++r) {
    std::fill_n(rows.begin() + r * pitch, slot, static_cast<uint8_t>(r + 1));
  }
  ASSERT_EQ(
      cudaMemcpy(
          fake.bound["r_k"].data,
          rows.data(),
          rows.size(),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  const auto c = control->seq_clone(a, std::nullopt);
  ASSERT_TRUE(c.has_value());
  EXPECT_EQ(control->pos(*c), 4);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint8_t> after(rows.size());
  ASSERT_EQ(
      cudaMemcpy(
          after.data(),
          fake.bound["r_k"].data,
          after.size(),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (int r = 0; r < 4; ++r) {
    EXPECT_EQ(after[r * pitch + *c * slot], r + 1) << r;
  }
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, RingLayersGrowUntilTheyHoldTheirSlots) {
  auto cache_ptr = make(/*initial=*/2);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  constexpr int64_t kRowBytes =
      kHeads * kDim * static_cast<int64_t>(sizeof(uint16_t)) * kColumns;
  const int32_t a = *control->seq_new();

  // Two rows per column for both layers, not the ring's kRingRows up front.
  ASSERT_EQ(step(*cache_ptr, handle, {a, a}), Error::Ok);
  EXPECT_EQ(kv->metrics().allocated_bytes, 2 * (2 + 2) * kRowBytes);

  // Past kRingRows the ring stops growing while the flat layer keeps going.
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(kMaxWrite, a)), Error::Ok);
  constexpr int kLength = 2 + kMaxWrite;
  static_assert(kLength > kRingRows);
  EXPECT_EQ(control->pos(a), kLength);
  EXPECT_EQ(kv->metrics().flat_capacity, kLength);
  EXPECT_EQ(
      kv->metrics().allocated_bytes, 2 * (kLength + kRingRows) * kRowBytes);

  // A wrapped ring is cloned whole.
  const size_t slot = kHeads * kDim * sizeof(uint16_t);
  std::vector<uint8_t> ring(slot * kColumns * kRingRows, 0);
  for (int r = 0; r < kRingRows; ++r) {
    std::fill_n(
        ring.begin() + (r * kColumns + a) * slot,
        slot,
        static_cast<uint8_t>(r + 1));
  }
  ASSERT_EQ(
      cudaMemcpy(
          fake.bound["r_k"].data,
          ring.data(),
          ring.size(),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  const auto c = control->seq_clone(a, std::nullopt);
  ASSERT_TRUE(c.has_value());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint8_t> after(ring.size());
  ASSERT_EQ(
      cudaMemcpy(
          after.data(),
          fake.bound["r_k"].data,
          after.size(),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (int r = 0; r < kRingRows; ++r) {
    EXPECT_EQ(after[(r * kColumns + *c) * slot], r + 1) << r;
  }
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, RewindRespectsTheRingFloor) {
  auto cache_ptr = make(/*initial=*/kCapacity);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(kMaxWrite, a)), Error::Ok);
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(kMaxWrite, a)), Error::Ok);
  // A ring of kRingRows rows retains back to 16 - window = 14 only.
  EXPECT_FALSE(control->rewind(a, 2));
  EXPECT_TRUE(control->rewind(a, 15));
  EXPECT_EQ(control->pos(a), 15);
  EXPECT_FALSE(control->rewind(a, 16));
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, DFlashQueriesOnlyEachOwnersBlock) {
  constexpr int kBlock = 2;
  auto cache_ptr = make(/*initial=*/kCapacity, kBlock);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const int32_t a = *control->seq_new();
  const int32_t b = *control->seq_new();
  // a: 3 new context + block; b: 1 new context + block; padded to 8.
  ASSERT_EQ(step(*cache_ptr, handle, {a, a, a, a, a, b, b, b}), Error::Ok);
  EXPECT_EQ(
      read_cols(fake.bound["seq_cols"].data, 8),
      std::vector<int64_t>({0, 0, 0, 0, 0, 1, 1, 1}));
  // Queries pack block by block; each sees its context and its block.
  EXPECT_EQ(
      read_info(fake.bound["seq_info"].data, 2),
      Info({{0, kBlock, 0, 5, kColumns}, {kBlock, kBlock, 1, 3, kColumns}}));
  // The blocks are dropped after the forward.
  EXPECT_EQ(control->pos(a), 3);
  EXPECT_EQ(control->pos(b), 1);
  // An owner split into two runs, or one short of its block, is refused.
  EXPECT_FALSE(control->declare_step({a, a, b, b, a}));
  EXPECT_FALSE(control->declare_step({a, b, b}));
  kv->forget_handle(&handle);
}

namespace {

class CudaRuntimeColumnCacheTest : public CudaKVCacheTest {
 protected:
  // What the KV storage pool reserves for its live storage but does not use,
  // once a synchronization has returned what it freed. Later KV allocations
  // draw on that before the driver's free memory.
  static size_t kv_pool_slack(const cu::CudaKVCache& kv) {
    const auto metrics = kv.metrics();
    return metrics.reserved_bytes > metrics.allocated_bytes
        ? static_cast<size_t>(metrics.reserved_bytes - metrics.allocated_bytes)
        : 0;
  }

  static constexpr int kCapacity = 64;
  static constexpr int kMaxWrite = 32;
  static constexpr int kMaxSeqs = 21;
  static constexpr int kDeclaredColumns = kMaxSeqs + 1;
  static constexpr int kSegments = 2 * kMaxSeqs;

  static std::shared_ptr<cache::Cache> make() {
    auto cfg = config(kCapacity, 4, kMaxWrite);
    cfg.max_seqs = kMaxSeqs;
    return cu::make_cuda_batched_sequence_kv_cache(flat_and_ring(2), cfg);
  }

  // The same layout for a DFlash draft with `block`-row blocks.
  static std::shared_ptr<cache::Cache> make_draft(int block) {
    auto cfg = config(kCapacity, 4, kMaxWrite);
    cfg.max_seqs = kMaxSeqs;
    auto geometry = flat_and_ring(2);
    geometry.dflash_block_size = block;
    return cu::make_cuda_batched_sequence_kv_cache(geometry, cfg);
  }

  // A draft step: each owner's `context` new rows, then its block.
  static std::vector<int32_t>
  draft_ids(const std::vector<int32_t>& owners, int context, int block) {
    std::vector<int32_t> ids;
    for (const int32_t owner : owners) {
      ids.insert(ids.end(), context + block, owner);
    }
    return ids;
  }

  template <size_t Fields = 5>
  static std::vector<std::array<int32_t, Fields>> read_info(
      void* data,
      int rows) {
    std::vector<std::array<int32_t, Fields>> info(rows);
    EXPECT_EQ(
        cudaMemcpy(
            info.data(),
            data,
            info.size() * sizeof(info[0]),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    return info;
  }

  // Holds all free device memory except about `budget` bytes until destroyed.
  // One cudaMalloc of nearly all of cudaMemGetInfo's free memory can fail by
  // tens of MiB depending on the device's state, so take most of it in one
  // block, fill the rest in small blocks and give `budget` of those back.
  //
  // With `slack`, it instead takes a single block that leaves between `budget`
  // and `budget + slack` free. Filling to exhaustion lets some drivers hand
  // other memory pools' idle memory over, which a test of that idle memory
  // must keep.
  class DeviceMemoryHold {
   public:
    explicit DeviceMemoryHold(size_t budget, size_t slack = 0)
        : budget_(budget) {
      constexpr size_t kHeadroom = size_t{512} << 20;
      size_t free_bytes = 0, total_bytes = 0;
      if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        return;
      }
      if (slack > 0) {
        void* block = nullptr;
        for (size_t extra = 0; extra <= slack; extra += kBlock) {
          if (free_bytes > budget + extra &&
              cudaMalloc(&block, free_bytes - budget - extra) == cudaSuccess) {
            large_ = block;
            held_ = true;
            return;
          }
          (void)cudaGetLastError();
        }
        return;
      }
      void* block = nullptr;
      if (free_bytes > kHeadroom + budget &&
          cudaMalloc(&block, free_bytes - kHeadroom - budget) == cudaSuccess) {
        large_ = block;
      }
      (void)cudaGetLastError();
      while (cudaMalloc(&block, kBlock) == cudaSuccess) {
        small_.push_back(block);
      }
      (void)cudaGetLastError();
      // Round down, so at most `budget` becomes allocatable again.
      const size_t returned = budget / kBlock;
      if (small_.size() < returned) {
        return;
      }
      for (size_t i = 0; i < returned; ++i) {
        (void)cudaFree(small_.back());
        small_.pop_back();
      }
      held_ = true;
    }
    ~DeviceMemoryHold() {
      release();
    }
    DeviceMemoryHold(const DeviceMemoryHold&) = delete;
    DeviceMemoryHold& operator=(const DeviceMemoryHold&) = delete;
    bool held() const {
      return held_;
    }
    // Takes back what other processes freed since, so the budget holds for
    // the next operation.
    void top_up() {
      size_t free_bytes = 0, total_bytes = 0;
      if (!held_ || cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        return;
      }
      void* block = nullptr;
      for (; free_bytes > budget_ + kBlock; free_bytes -= kBlock) {
        if (cudaMalloc(&block, kBlock) != cudaSuccess) {
          (void)cudaGetLastError();
          return;
        }
        small_.push_back(block);
      }
    }
    void release() {
      for (void* block : small_) {
        (void)cudaFree(block);
      }
      small_.clear();
      if (large_) {
        (void)cudaFree(large_);
        large_ = nullptr;
      }
      held_ = false;
    }

   private:
    static constexpr size_t kBlock = size_t{2} << 20;
    const size_t budget_;
    void* large_ = nullptr;
    std::vector<void*> small_;
    bool held_ = false;
  };

  static FakeContainer container(int info_width = 5) {
    auto fake = flat_and_ring_container();
    fake.internal_names.insert(
        fake.internal_names.end(), {"seq_cols", "seq_info"});
    fake.fqns.insert(
        fake.fqns.end(),
        {"__et_offgraph_kv_seq_cols", "__et_offgraph_kv_seq_info"});
    for (size_t index = 0; index < 4; ++index) {
      declare(
          fake,
          fake.fqns[index],
          slimc10::ScalarType::BFloat16,
          {1,
           (index < 2 ? kCapacity : kMaxWrite + 1) * kDeclaredColumns,
           kHeads,
           kDim});
    }
    declare(fake, fake.fqns[4], slimc10::ScalarType::Long, {kMaxWrite});
    declare(
        fake, fake.fqns[5], slimc10::ScalarType::Int, {kSegments, info_width});
    return fake;
  }

  static Error step(
      cache::Cache& cache,
      cu::CudaDelegateHandle& handle,
      const std::vector<int32_t>& ids,
      int width = 0) {
    auto* control = cache.as<cache::BatchControl>();
    auto* kv = cache.as<cu::CudaKVCache>();
    if (!control->declare_step(ids)) {
      return Error::InvalidArgument;
    }
    width = width == 0 ? static_cast<int>(ids.size()) : width;
    ET_CHECK_OK_OR_RETURN_ERROR(kv->prepare_step(width, cudaStreamPerThread));
    ET_CHECK_OK_OR_RETURN_ERROR(kv->rebind_for_execute(&handle));
    return kv->commit_step(width);
  }

  static std::vector<uint16_t>
  read_column(void* data, int rows, int columns, int column) {
    std::vector<uint16_t> out(static_cast<size_t>(rows) * kRow);
    EXPECT_EQ(
        cudaMemcpy2D(
            out.data(),
            kRow * sizeof(uint16_t),
            static_cast<uint16_t*>(data) + static_cast<size_t>(column) * kRow,
            static_cast<size_t>(columns) * kRow * sizeof(uint16_t),
            kRow * sizeof(uint16_t),
            rows,
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    return out;
  }

  static void seed(FakeContainer& fake, int rows, int columns) {
    for (size_t layer = 0; layer < 4; ++layer) {
      std::vector<uint16_t> values(static_cast<size_t>(rows) * columns * kRow);
      for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
          for (int element = 0; element < kRow; ++element) {
            const size_t index =
                (static_cast<size_t>(row) * columns + column) * kRow + element;
            values[index] = static_cast<uint16_t>(
                1000 * layer + 100 * row + 20 * column + element);
          }
        }
      }
      EXPECT_EQ(
          cudaMemcpy(
              fake.bound[fake.internal_names[layer]].data,
              values.data(),
              values.size() * sizeof(uint16_t),
              cudaMemcpyHostToDevice),
          cudaSuccess);
    }
  }
};

// Column administration moves rows as opaque bytes, so every storage format
// grows, clones and falls back alike: BF16, packed q4_gs32_zpf16, and q4 full
// attention beside a BF16 sliding window, as models export it.
struct ColumnStorage {
  const char* name;
  cache::KVStorage flat;
  cache::KVStorage ring;
};

class CudaColumnStorageTest
    : public CudaRuntimeColumnCacheTest,
      public ::testing::WithParamInterface<ColumnStorage> {
 protected:
  // q4_gs32_zpf16 needs a power-of-two head_dim of at least 32.
  static constexpr int kStorageDim = 64;
  // flat_k, flat_v, ring_k, ring_v.
  static constexpr size_t kTensors = 4;
  // The allocator's pool reserves whole granules for each allocation.
  static constexpr size_t kPoolGranule = size_t{32} << 20;

  bool packed(size_t layer) const {
    return (layer == 0 ? GetParam().flat : GetParam().ring) ==
        cache::KVStorage::Q4_GS32_ZPF16;
  }

  int width(size_t layer) const {
    return packed(layer) ? dims_[layer] / 2 + dims_[layer] / 8 : dims_[layer];
  }

  // Bytes of one logical row of `tensor` in one column.
  size_t slot(size_t tensor) const {
    const size_t layer = tensor / 2;
    return static_cast<size_t>(heads_[layer]) * width(layer) *
        (packed(layer) ? 1 : sizeof(uint16_t));
  }

  // A flat layer and a window-2 ring layer, each of heads x dim given by the
  // layer's format, in the format under test.
  std::shared_ptr<cache::Cache> make_storage(
      std::array<int, 2> packed_shape,
      std::array<int, 2> floating_shape,
      int capacity,
      int initial,
      int max_write,
      int max_seqs,
      std::optional<int> runtime_cap = std::nullopt) {
    for (size_t layer = 0; layer < 2; ++layer) {
      const auto& shape = packed(layer) ? packed_shape : floating_shape;
      heads_[layer] = shape[0];
      dims_[layer] = shape[1];
    }
    capacity_ = capacity;
    ring_rows_ = std::min(capacity, 2 + max_write - 1);
    max_write_ = max_write;
    max_seqs_ = max_seqs;
    auto cfg = config(runtime_cap.value_or(capacity), initial, max_write);
    cfg.max_seqs = max_seqs;
    cfg.layer_storage = {GetParam().flat, GetParam().ring};
    cache::CacheGeometry geometry;
    geometry.layers = {
        {{cache::LayerPolicy::Kind::Flat, 0}, heads_[0], dims_[0]},
        {{cache::LayerPolicy::Kind::Ring, 2}, heads_[1], dims_[1]},
    };
    return runtime_cap ? cu::make_cuda_batched_sequence_kv_cache_for_program(
                             geometry, cfg, capacity)
                       : cu::make_cuda_batched_sequence_kv_cache(geometry, cfg);
  }

  std::shared_ptr<cache::Cache> make_small() {
    return make_storage(
        {kHeads, kStorageDim},
        {kHeads, kStorageDim},
        kCapacity,
        4,
        kMaxWrite,
        kMaxSeqs);
  }

  // Two rows per sequence, written one token at a time, of 20 MiB (packed)
  // or 16 MiB: each column adds at least a granule to every allocation.
  std::shared_ptr<cache::Cache> make_large(int max_seqs) {
    return make_storage({2, 1 << 24}, {1, 1 << 23}, 2, 2, 1, max_seqs);
  }

  // Bytes make_large() allocates at `columns` physical columns, and what the
  // pool reserves for them.
  size_t large_bytes(int columns, bool reserved = false) const {
    size_t bytes = 0;
    for (size_t tensor = 0; tensor < kTensors; ++tensor) {
      const size_t allocation = 2 * columns * slot(tensor);
      bytes += reserved
          ? (allocation + kPoolGranule - 1) / kPoolGranule * kPoolGranule
          : allocation;
    }
    return bytes;
  }

  // The KV pool's unused reservation a replacement allocation can draw on:
  // not the granule tails of live storage at `columns`.
  size_t replacement_slack(const cu::CudaKVCache& kv, int columns) const {
    const size_t tails = large_bytes(columns, true) - large_bytes(columns);
    const size_t slack = kv_pool_slack(kv);
    return slack > tails ? slack - tails : 0;
  }

  // What a program lowered for the last make_storage() declares.
  FakeContainer storage_container(int info_width = 5) const {
    auto fake = flat_and_ring_container();
    fake.internal_names.insert(
        fake.internal_names.end(), {"seq_cols", "seq_info"});
    fake.fqns.insert(
        fake.fqns.end(),
        {"__et_offgraph_kv_seq_cols", "__et_offgraph_kv_seq_info"});
    for (size_t tensor = 0; tensor < kTensors; ++tensor) {
      declare(
          fake,
          fake.fqns[tensor],
          packed(tensor / 2) ? slimc10::ScalarType::Byte
                             : slimc10::ScalarType::BFloat16,
          {1,
           (tensor < 2 ? capacity_ : ring_rows_) * (max_seqs_ + 1),
           heads_[tensor / 2],
           width(tensor / 2)});
    }
    declare(fake, fake.fqns[4], slimc10::ScalarType::Long, {max_write_});
    declare(
        fake,
        fake.fqns[5],
        slimc10::ScalarType::Int,
        {2 * max_seqs_, info_width});
    return fake;
  }

  // Row `row` of `source`'s history in `tensor`: 16-bit words unique to the
  // tensor, owner and row, which a copy at the wrong pitch cannot reproduce.
  std::vector<uint16_t> history(size_t tensor, int source, int row) const {
    std::vector<uint16_t> words(slot(tensor) / sizeof(uint16_t));
    const uint32_t key =
        static_cast<uint32_t>((tensor * 32 + source) * 128 + row) * 40503u;
    for (size_t index = 0; index < words.size(); ++index) {
      words[index] = static_cast<uint16_t>(key + index);
    }
    return words;
  }

  uint8_t* slot_data(
      FakeContainer& fake,
      size_t tensor,
      int columns,
      int column,
      int row) const {
    return static_cast<uint8_t*>(fake.bound[fake.internal_names[tensor]].data) +
        (static_cast<size_t>(row) * columns + column) * slot(tensor);
  }

  // A ring holds at most its own rows of a longer history.
  int held_rows(size_t tensor, int rows) const {
    return tensor < 2 ? rows : std::min(rows, ring_rows_);
  }

  // Writes the first `rows` rows of `column`, `columns` wide, in every tensor.
  void seed_owner(FakeContainer& fake, int columns, int column, int rows)
      const {
    for (size_t tensor = 0; tensor < kTensors; ++tensor) {
      for (int row = 0; row < held_rows(tensor, rows); ++row) {
        const auto words = history(tensor, column, row);
        EXPECT_EQ(
            cudaMemcpy(
                slot_data(fake, tensor, columns, column, row),
                words.data(),
                slot(tensor),
                cudaMemcpyHostToDevice),
            cudaSuccess);
      }
    }
  }

  // The first `rows` rows of `column`, `columns` wide, hold what seed_owner()
  // wrote for `source`.
  void expect_owner(
      FakeContainer& fake,
      int columns,
      int column,
      int source,
      int rows) const {
    for (size_t tensor = 0; tensor < kTensors; ++tensor) {
      for (int row = 0; row < held_rows(tensor, rows); ++row) {
        std::vector<uint16_t> words(slot(tensor) / sizeof(uint16_t));
        EXPECT_EQ(
            cudaMemcpy(
                words.data(),
                slot_data(fake, tensor, columns, column, row),
                slot(tensor),
                cudaMemcpyDeviceToHost),
            cudaSuccess);
        EXPECT_TRUE(words == history(tensor, source, row))
            << fake.internal_names[tensor] << " column " << column << " row "
            << row;
      }
    }
  }

  // One cache of a pair, as the DFlash executor admits a target and its
  // draft: make_storage() geometry with two rows per sequence, written one
  // token at a time, and the program lowered for it.
  struct PairSide {
    std::shared_ptr<cache::Cache> cache;
    cache::BatchControl* control = nullptr;
    cu::CudaKVCache* kv = nullptr;
    std::unique_ptr<FakeContainer> fake;
    cu::CudaDelegateHandle handle;
    std::array<int, 2> heads{};
    std::array<int, 2> dims{};
    int max_seqs = 0;
  };

  void make_side(
      PairSide& side,
      std::array<int, 2> packed_shape,
      std::array<int, 2> floating_shape,
      int max_seqs) {
    side.cache = make_storage(packed_shape, floating_shape, 2, 2, 1, max_seqs);
    ASSERT_NE(side.cache, nullptr);
    side.control = side.cache->as<cache::BatchControl>();
    side.kv = side.cache->as<cu::CudaKVCache>();
    side.fake = std::make_unique<FakeContainer>(storage_container());
    side.handle = make_handle(*side.fake);
    ASSERT_TRUE(side.kv->note_handle(&side.handle).get());
    side.heads = heads_;
    side.dims = dims_;
    side.max_seqs = max_seqs_;
  }

  // Points slot(), large_bytes(), seed_owner() and expect_owner() at `side`.
  void select(const PairSide& side) {
    heads_ = side.heads;
    dims_ = side.dims;
    max_seqs_ = side.max_seqs;
  }

  // Admits owners 0 and 1 with a first forward, writes two rows of history
  // into each, and leaves the cache at three columns.
  void seed_pair_side(PairSide& side) {
    select(side);
    ASSERT_EQ(side.control->seq_new().value_or(-1), 0);
    ASSERT_EQ(step(*side.cache, side.handle, {0}), Error::Ok);
    ASSERT_EQ(side.control->seq_new().value_or(-1), 1);
    for (int32_t id = 0; id < 2; ++id) {
      while (side.control->pos(id) < 2) {
        ASSERT_EQ(step(*side.cache, side.handle, {id}), Error::Ok);
      }
    }
    ASSERT_EQ(side.kv->metrics().physical_columns, 3);
    ASSERT_EQ(side.kv->rebind_for_execute(&side.handle), Error::Ok);
    seed_owner(*side.fake, 3, 0, 2);
    seed_owner(*side.fake, 3, 1, 2);
  }

  // Owners 0 and 1 hold their own histories; owners from `first_clone` on
  // are clones of owner 0, and the ones between hold no history.
  void expect_pair_side(PairSide& side, int owners, int first_clone) {
    select(side);
    const int columns = static_cast<int>(side.kv->metrics().physical_columns);
    ASSERT_EQ(side.kv->rebind_for_execute(&side.handle), Error::Ok);
    for (int column = 0; column < owners; ++column) {
      if (column >= 2 && column < first_clone) {
        continue;
      }
      expect_owner(*side.fake, columns, column, column < 2 ? column : 0, 2);
    }
  }

  // Releases idle allocator memory, then holds all free device memory but
  // `budget`, less the unused reservation the KV pools of `sides` can hand a
  // replacement; null when the device cannot be held that way.
  std::unique_ptr<DeviceMemoryHold> hold_all_but(
      size_t budget,
      std::initializer_list<PairSide*> sides = {}) {
    int device = 0;
    EXPECT_EQ(cudaGetDevice(&device), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
    size_t free_bytes = 0, total_bytes = 0;
    EXPECT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
    if (free_bytes <= budget + (size_t{128} << 20)) {
      return nullptr;
    }
    size_t slack = 0;
    for (PairSide* side : sides) {
      select(*side);
      slack += replacement_slack(
          *side->kv, static_cast<int>(side->kv->metrics().physical_columns));
    }
    auto held =
        std::make_unique<DeviceMemoryHold>(budget - std::min(budget, slack));
    if (!held->held()) {
      return nullptr;
    }
    held->top_up();
    return held;
  }

  std::array<int, 2> heads_{kHeads, kHeads};
  std::array<int, 2> dims_{kStorageDim, kStorageDim};
  int capacity_{kCapacity};
  int ring_rows_{kMaxWrite + 1};
  int max_write_{kMaxWrite};
  int max_seqs_{kMaxSeqs};
};

INSTANTIATE_TEST_SUITE_P(
    Formats,
    CudaColumnStorageTest,
    ::testing::Values(
        ColumnStorage{"BF16", cache::KVStorage::FP32, cache::KVStorage::FP32},
        ColumnStorage{
            "Q4",
            cache::KVStorage::Q4_GS32_ZPF16,
            cache::KVStorage::Q4_GS32_ZPF16},
        ColumnStorage{
            "Q4FlatBF16Ring",
            cache::KVStorage::Q4_GS32_ZPF16,
            cache::KVStorage::FP32}),
    [](const ::testing::TestParamInfo<ColumnStorage>& info) {
      return std::string(info.param.name);
    });

} // namespace

TEST_P(CudaColumnStorageTest, RuntimeCapSurvivesColumnGrowthAndCompaction) {
  constexpr int kCap = 47;
  constexpr int kInitial = 4;
  auto ptr = make_storage(
      {kHeads, kStorageDim},
      {kHeads, kStorageDim},
      kCapacity,
      kInitial,
      kMaxWrite,
      kMaxSeqs,
      kCap);
  ASSERT_NE(ptr, nullptr);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto first = control->seq_new();
  ASSERT_TRUE(first);
  auto expect_bytes = [&](int columns, int rows) {
    const auto metrics = kv->metrics();
    EXPECT_EQ(metrics.physical_columns, columns);
    EXPECT_EQ(metrics.declared_columns, kDeclaredColumns);
    EXPECT_EQ(metrics.flat_capacity, rows);
    const size_t bytes_per_column =
        2 * (rows * slot(0) + std::min(rows, ring_rows_) * slot(2));
    EXPECT_EQ(metrics.allocated_bytes, columns * bytes_per_column);
  };
  ASSERT_EQ(
      step(*ptr, handle, std::vector<int32_t>(kInitial, *first)), Error::Ok);
  expect_bytes(2, kInitial);
  ASSERT_EQ(
      step(*ptr, handle, std::vector<int32_t>(kMaxWrite - kInitial, *first)),
      Error::Ok);
  ASSERT_EQ(
      step(*ptr, handle, std::vector<int32_t>(kCap - kMaxWrite, *first)),
      Error::Ok);
  expect_bytes(2, kCap);
  ASSERT_EQ(control->pos(*first), kCap);
  EXPECT_FALSE(control->declare_step({*first}));
  seed_owner(fake, 2, 0, kCap);

  const auto second = control->seq_new();
  ASSERT_TRUE(second);
  expect_bytes(3, kCap);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  expect_owner(fake, 3, 0, 0, kCap);
  ASSERT_EQ(
      step(*ptr, handle, std::vector<int32_t>(kMaxWrite, *second)), Error::Ok);
  ASSERT_EQ(
      step(*ptr, handle, std::vector<int32_t>(kCap - kMaxWrite, *second)),
      Error::Ok);
  seed_owner(fake, 3, 1, kCap);
  ASSERT_TRUE(control->seq_rm(*first));
  expect_bytes(3, kCap);

  // Explicitly request no spare owner columns; idle maintenance need not
  // compact a half-full cache. The surviving owner moves from column 1 to 0.
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  expect_bytes(2, kCap);
  EXPECT_EQ(control->pos(*second), kCap);
  EXPECT_FALSE(control->declare_step({*second}));
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  expect_owner(fake, 2, 0, 1, kCap);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, AdmissionWithoutGrowthKeepsSparseColumns) {
  // Owners 2 and 3 survive in columns 2 and 3 of five. An admission that needs
  // no growth copies nothing, so it must not move them onto a closed owner's
  // column.
  for (const bool clone : {false, true}) {
    SCOPED_TRACE("clone=" + std::to_string(clone));
    auto cache_ptr = make_small();
    ASSERT_NE(cache_ptr, nullptr);
    auto* control = cache_ptr->as<cache::BatchControl>();
    auto* kv = cache_ptr->as<cu::CudaKVCache>();
    auto fake = storage_container();
    auto handle = make_handle(fake);
    ASSERT_TRUE(kv->note_handle(&handle).get());
    std::vector<int32_t> ids;
    for (int index = 0; index < 4; ++index) {
      const auto id = control->seq_new();
      ASSERT_TRUE(id.has_value());
      ids.push_back(*id);
    }
    ASSERT_EQ(step(*cache_ptr, handle, ids), Error::Ok);
    ASSERT_EQ(kv->metrics().physical_columns, 5);
    for (int column = 0; column < 4; ++column) {
      seed_owner(fake, 5, column, 1);
    }
    ASSERT_TRUE(control->seq_rm(ids[0]));
    ASSERT_TRUE(control->seq_rm(ids[1]));
    const auto before = kv->metrics();
    const auto admitted =
        clone ? control->seq_clone(ids[2], 1) : control->seq_new();
    ASSERT_TRUE(admitted.has_value());
    EXPECT_EQ(*admitted, 0);
    EXPECT_EQ(kv->metrics().physical_columns, 5);
    EXPECT_EQ(kv->metrics().column_resize_count, before.column_resize_count);
    ASSERT_EQ(step(*cache_ptr, handle, {ids[2], ids[3], *admitted}), Error::Ok);
    std::array<int64_t, 3> cols{};
    ASSERT_EQ(
        cudaMemcpy(
            cols.data(),
            fake.bound["seq_cols"].data,
            sizeof(cols),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(cols[0], 2);
    EXPECT_EQ(cols[1], 3);
    // Each survivor still reads its own history, and a clone its source's.
    expect_owner(fake, 5, 2, 2, 1);
    expect_owner(fake, 5, 3, 3, 1);
    if (clone) {
      expect_owner(fake, 5, static_cast<int>(cols[2]), 2, 1);
    }
    EXPECT_EQ(control->pos(ids[2]), 2);
    EXPECT_EQ(control->pos(ids[3]), 2);
    EXPECT_EQ(control->pos(*admitted), clone ? 2 : 1);
    kv->forget_handle(&handle);
  }
}

TEST_F(CudaRuntimeColumnCacheTest, ClearRecoversAbandonedGrowingStep) {
  auto ptr = make();
  ASSERT_NE(ptr, nullptr);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto first = control->seq_new();
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(control->declare_step({*first, *first}));
  ASSERT_EQ(kv->prepare_step(2, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_GT(kv->metrics().allocated_bytes, 0);
  // Clear must recover a prepared step without committing or aborting it.
  control->clear();
  EXPECT_EQ(kv->metrics().live_sequences, 0);
  EXPECT_EQ(kv->metrics().physical_columns, 2);
  const auto replacement = control->seq_new();
  ASSERT_TRUE(replacement.has_value());
  EXPECT_EQ(control->pos(*replacement), 0);
  ASSERT_TRUE(control->declare_step({*replacement, *replacement}));
  ASSERT_EQ(kv->prepare_step(2, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(kv->commit_step(2), Error::Ok);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, GrowthAndSparseIdCompactionPreserveAllKV) {
  auto cache_ptr = make_small();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  int columns = 2;
  // Owners arrive one at a time and every owner steps each round, so owner i
  // sits in column i holding count - i rows when owner `count` arrives.
  for (int count = 0; count < 16; ++count) {
    for (int owner = 0; owner < static_cast<int>(ids.size()); ++owner) {
      seed_owner(fake, columns, owner, control->pos(ids[owner]));
    }
    const auto before = kv->metrics();
    const int updates = fake.updates;
    handle.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
    const auto id = control->seq_new();
    ASSERT_TRUE(id.has_value());
    ids.push_back(*id);
    const bool grows = count + 1 >= columns;
    if (grows) {
      columns = 2 * (columns - 1) + 1;
    }
    const auto after = kv->metrics();
    EXPECT_EQ(after.physical_columns, columns) << count;
    EXPECT_EQ(after.declared_columns, kDeclaredColumns);
    EXPECT_EQ(after.live_sequences, count + 1);
    EXPECT_EQ(
        after.column_resize_count,
        before.column_resize_count + (grows ? 1 : 0));
    // A resize moves the storage under every binding and captured graph.
    EXPECT_EQ(
        handle.cuda_graph_state.phase,
        grows ? cu::CudaGraphPhase::Warmup : cu::CudaGraphPhase::Replay);
    if (count > 0) {
      ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
      EXPECT_EQ(fake.updates, updates + (grows ? 1 : 0));
    }
    ASSERT_EQ(step(*cache_ptr, handle, ids), Error::Ok);
    EXPECT_EQ(
        fake.bound["flat_k"].sizes,
        std::vector<int64_t>(
            {1, kCapacity * kDeclaredColumns, kHeads, width(0)}));
    const auto info = read_info(fake.bound["seq_info"].data, kSegments);
    for (int row = 0; row < kSegments; ++row) {
      EXPECT_EQ(info[row][4], columns) << row;
    }
    for (int owner = 0; owner < static_cast<int>(ids.size()); ++owner) {
      EXPECT_EQ(info[owner][2], owner);
      EXPECT_EQ(info[owner][3], control->pos(ids[owner]));
      if (owner < count) {
        expect_owner(fake, columns, owner, owner, control->pos(ids[owner]) - 1);
      }
    }
  }

  // Preserve a nonzero logical ID while compacting it into physical column 0.
  const int32_t survivor = ids[5];
  const int rows = control->pos(survivor);
  seed_owner(fake, columns, 5, rows);
  const auto before = kv->metrics();
  for (const int32_t id : ids) {
    if (id != survivor) {
      ASSERT_TRUE(control->seq_rm(id));
    }
  }
  EXPECT_EQ(kv->metrics().physical_columns, before.physical_columns);
  EXPECT_EQ(kv->metrics().allocated_bytes, before.allocated_bytes);
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  const auto after = kv->metrics();
  EXPECT_EQ(after.physical_columns, 2);
  EXPECT_EQ(after.live_sequences, 1);
  EXPECT_EQ(after.flat_capacity, before.flat_capacity);
  EXPECT_EQ(control->pos(survivor), rows);
  EXPECT_LT(after.allocated_bytes, before.allocated_bytes);
  EXPECT_EQ(after.allocated_bytes * columns, before.allocated_bytes * 2);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  expect_owner(fake, 2, 0, 5, rows);
  ASSERT_EQ(step(*cache_ptr, handle, {survivor}, 4), Error::Ok);
  std::array<int64_t, 4> cols{};
  ASSERT_EQ(
      cudaMemcpy(
          cols.data(),
          fake.bound["seq_cols"].data,
          sizeof(cols),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(cols, (std::array<int64_t, 4>{0, 1, 1, 1}));
  const auto info = read_info(fake.bound["seq_info"].data, kSegments);
  EXPECT_EQ(info[0], (std::array<int32_t, 5>{0, 1, 0, rows + 1, 2}));
  for (int row = 0; row < kSegments; ++row) {
    EXPECT_EQ(info[row][4], 2);
  }
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, SparseSurvivorsKeepTheirColumnsAcrossGrowth) {
  auto cache_ptr = make_small();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  for (int owner = 0; owner < 4; ++owner) {
    const auto id = control->seq_new();
    ASSERT_TRUE(id.has_value());
    ids.push_back(*id);
  }
  ASSERT_EQ(kv->metrics().physical_columns, 5);
  // Owner i holds i + 2 rows in column i.
  for (int owner = 0; owner < 4; ++owner) {
    ASSERT_EQ(
        step(*cache_ptr, handle, std::vector<int32_t>(owner + 2, ids[owner])),
        Error::Ok);
  }
  for (int owner = 0; owner < 4; ++owner) {
    seed_owner(fake, 5, owner, owner + 2);
  }
  // Owners 0 and 3 survive apart. A clone of owner 3 and a fresh owner refill
  // the lowest free columns without a resize; the next owner grows the width.
  ASSERT_TRUE(control->seq_rm(ids[1]));
  ASSERT_TRUE(control->seq_rm(ids[2]));
  const auto resizes = kv->metrics().column_resize_count;
  const auto clone = control->seq_clone(ids[3], 3);
  const auto fresh = control->seq_new();
  ASSERT_TRUE(clone && fresh);
  EXPECT_EQ(kv->metrics().physical_columns, 5);
  EXPECT_EQ(kv->metrics().column_resize_count, resizes);
  const auto grown = control->seq_new();
  ASSERT_TRUE(grown.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 9);
  EXPECT_EQ(kv->metrics().column_resize_count, resizes + 1);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  expect_owner(fake, 9, 0, 0, 2);
  expect_owner(fake, 9, 3, 3, 5);
  expect_owner(fake, 9, 1, 3, 3);
  ASSERT_EQ(
      step(*cache_ptr, handle, {ids[0], ids[3], *clone, *fresh, *grown}),
      Error::Ok);
  const auto info = read_info(fake.bound["seq_info"].data, 5);
  const std::array<int32_t, 5> columns{0, 3, 1, 2, 4};
  const std::array<int32_t, 5> lengths{3, 6, 4, 1, 1};
  for (int32_t row = 0; row < 5; ++row) {
    EXPECT_EQ(
        info[row],
        (std::array<int32_t, 5>{row, 1, columns[row], lengths[row], 9}));
  }
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, StartsAtTwoColumnsAndGrowsOnAdmission) {
  auto cache_ptr = make_small();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  EXPECT_EQ(kv->metrics().physical_columns, 2);
  EXPECT_EQ(kv->metrics().declared_columns, kDeclaredColumns);
  const auto first = control->seq_new();
  ASSERT_TRUE(first.has_value());
  ASSERT_EQ(step(*cache_ptr, handle, {*first}), Error::Ok);
  for (size_t tensor = 0; tensor < kTensors; ++tensor) {
    const auto& bound = fake.bound[fake.internal_names[tensor]];
    EXPECT_EQ(
        bound.dtype,
        packed(tensor / 2) ? slimc10::ScalarType::Byte
                           : slimc10::ScalarType::BFloat16);
    EXPECT_EQ(
        bound.sizes,
        std::vector<int64_t>(
            {1,
             (tensor < 2 ? kCapacity : kMaxWrite + 1) * kDeclaredColumns,
             kHeads,
             width(tensor / 2)}));
  }
  // Every layer holds the four initial rows of each column at its own width.
  const auto bytes = [&](int columns) {
    int64_t total = 0;
    for (size_t tensor = 0; tensor < kTensors; ++tensor) {
      total += static_cast<int64_t>(4 * columns * slot(tensor));
    }
    return total;
  };
  EXPECT_EQ(kv->metrics().allocated_bytes, bytes(2));
  for (const int columns : {3, 5}) {
    ASSERT_TRUE(control->seq_new().has_value());
    EXPECT_EQ(kv->metrics().physical_columns, columns);
    EXPECT_EQ(kv->metrics().allocated_bytes, bytes(columns));
  }
  EXPECT_EQ(kv->metrics().column_resize_count, 2);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, CloneAndContractionCopyWrappedRingHistory) {
  auto cache_ptr = make_small();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto source = control->seq_new();
  ASSERT_TRUE(source.has_value());
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(32, *source)), Error::Ok);
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(8, *source)), Error::Ok);
  // The 33-row ring has wrapped, so the clone copies all of it.
  ASSERT_EQ(control->pos(*source), 40);
  seed_owner(fake, 2, 0, 40);
  const auto clone = control->seq_clone(*source, 40);
  ASSERT_TRUE(clone.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  expect_owner(fake, 3, 0, 0, 40);
  expect_owner(fake, 3, 1, 0, 40);
  ASSERT_TRUE(control->seq_rm(*source));
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(control->pos(*clone), 40);
  expect_owner(fake, 2, 0, 0, 40);
  ASSERT_EQ(step(*cache_ptr, handle, {*clone}), Error::Ok);
  EXPECT_EQ(control->pos(*clone), 41);
  EXPECT_EQ(
      read_info(fake.bound["seq_info"].data, 1)[0],
      (std::array<int32_t, 5>{0, 1, 0, 41, 2}));
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, DeclaredStepCanClose) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto id = control->seq_new();
  ASSERT_TRUE(id.has_value());
  ASSERT_TRUE(control->declare_step({*id}));
  ASSERT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->commit_step(1), Error::Ok);
  ASSERT_TRUE(control->declare_step({*id}));
  ASSERT_TRUE(control->seq_rm(*id));
  EXPECT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::InvalidArgument);
  EXPECT_EQ(kv->metrics().live_sequences, 0);
  EXPECT_EQ(control->seq_new(), id);
  ASSERT_EQ(step(*cache_ptr, handle, {*id}), Error::Ok);
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, AbortFencesBeforeCloseAndReuse) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto id = control->seq_new();
  ASSERT_TRUE(id.has_value());
  ASSERT_TRUE(control->declare_step({*id}));
  ASSERT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::Ok);
  EXPECT_FALSE(control->seq_clone(*id, std::nullopt).has_value());
  EXPECT_FALSE(control->seq_new().has_value());
  EXPECT_EQ(kv->metrics().live_sequences, 1);
  std::atomic<bool> finished{false};
  ASSERT_EQ(
      cudaLaunchHostFunc(
          cudaStreamPerThread,
          [](void* state) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            static_cast<std::atomic<bool>*>(state)->store(true);
          },
          &finished),
      cudaSuccess);
  ASSERT_EQ(kv->abort_step(), Error::Ok);
  EXPECT_TRUE(finished.load());
  ASSERT_TRUE(control->seq_rm(*id));
  EXPECT_EQ(control->seq_new(), id);
  ASSERT_EQ(step(*cache_ptr, handle, {*id}), Error::Ok);
  EXPECT_TRUE(finished.load());
  EXPECT_EQ(control->pos(*id), 1);
  EXPECT_EQ(kv->metrics().live_sequences, 1);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, AbortInvalidatesOnlyPreparedTargetOwners) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto affected = control->seq_new();
  const auto unaffected = control->seq_new();
  ASSERT_TRUE(affected && unaffected);
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(8, *affected)), Error::Ok);
  ASSERT_EQ(step(*cache_ptr, handle, {*affected, *unaffected}), Error::Ok);
  ASSERT_EQ(control->pos(*affected), kRingRows);
  ASSERT_EQ(control->pos(*unaffected), 1);

  // Preparing a wrapped write must not publish a new frontier. A commit with
  // the wrong width must not publish it either.
  ASSERT_TRUE(control->declare_step({*affected}));
  ASSERT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(control->pos(*affected), kRingRows);
  EXPECT_EQ(kv->commit_step(2), Error::InvalidArgument);
  EXPECT_EQ(control->pos(*affected), kRingRows);
  EXPECT_FALSE(control->seq_rm(*affected));
  EXPECT_FALSE(control->rewind(*affected, kRingRows));

  // Simulate a partial kernel write to the wrapped ring row before abort.
  const auto affected_column = read_cols(fake.bound.at("seq_cols").data, 1)[0];
  const int ring_row = control->pos(*affected) % kRingRows;
  auto* ring_k = static_cast<uint16_t*>(fake.bound.at("r_k").data);
  ASSERT_EQ(
      cudaMemsetAsync(
          ring_k + (ring_row * kColumns + affected_column) * kRow,
          0xff,
          kRow * sizeof(uint16_t),
          cudaStreamPerThread),
      cudaSuccess);
  ASSERT_EQ(kv->abort_step(), Error::Ok);
  EXPECT_EQ(control->pos(*affected), kRingRows);
  EXPECT_FALSE(control->declare_step({*unaffected, *affected}));
  EXPECT_FALSE(control->rewind(*affected, kRingRows));
  EXPECT_FALSE(control->seq_clone(*affected, std::nullopt));
  EXPECT_FALSE(control->seq_clone(*affected, kRingRows - 1));
  ASSERT_EQ(step(*cache_ptr, handle, {*unaffected}), Error::Ok);
  EXPECT_EQ(control->pos(*unaffected), 2);
  const auto clone = control->seq_clone(*unaffected, 2);
  ASSERT_TRUE(clone);
  EXPECT_TRUE(control->seq_rm(*clone));
  EXPECT_TRUE(control->seq_rm(*affected));
  ASSERT_EQ(control->seq_new(), affected);
  ASSERT_EQ(step(*cache_ptr, handle, {*affected}), Error::Ok);
  EXPECT_EQ(control->pos(*affected), 1);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, CompactionPreservesHealthyOwnerAfterAbort) {
  auto cache_ptr = make_small();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto affected = control->seq_new();
  const auto gap1 = control->seq_new();
  const auto gap2 = control->seq_new();
  const auto survivor = control->seq_new();
  ASSERT_TRUE(affected && gap1 && gap2 && survivor);
  constexpr int kRingRows = kMaxWrite + 1;
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(kMaxWrite, *affected)),
      Error::Ok);
  ASSERT_EQ(
      step(*cache_ptr, handle, {*affected, *survivor, *survivor}), Error::Ok);
  const auto read_cols = [&](int count) {
    std::vector<int64_t> result(count);
    EXPECT_EQ(
        cudaMemcpy(
            result.data(),
            fake.bound.at("seq_cols").data,
            result.size() * sizeof(int64_t),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    return result;
  };
  constexpr int kOldWidth = 5;
  ASSERT_EQ(kv->metrics().physical_columns, kOldWidth);
  ASSERT_EQ(read_cols(2)[1], 3);
  seed_owner(fake, kOldWidth, 3, 2);
  ASSERT_TRUE(control->declare_step({*affected}));
  ASSERT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  // A partial write to the affected owner's wrapped ring row before abort.
  const int affected_col = read_cols(1)[0];
  const int wrapped_row = control->pos(*affected) % kRingRows;
  ASSERT_EQ(
      cudaMemsetAsync(
          slot_data(fake, 2, kOldWidth, affected_col, wrapped_row),
          0xff,
          slot(2),
          cudaStreamPerThread),
      cudaSuccess);
  ASSERT_EQ(kv->abort_step(), Error::Ok);
  ASSERT_TRUE(control->seq_rm(*gap1));
  ASSERT_TRUE(control->seq_rm(*gap2));
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  EXPECT_EQ(kv->metrics().live_sequences, 2);
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  EXPECT_FALSE(control->declare_step({*affected}));
  EXPECT_FALSE(control->seq_clone(*affected, std::nullopt));
  EXPECT_FALSE(control->rewind(*affected, kRingRows));
  ASSERT_EQ(step(*cache_ptr, handle, {*survivor}), Error::Ok);
  EXPECT_EQ(read_cols(1)[0], 1);
  EXPECT_EQ(control->pos(*survivor), 3);
  expect_owner(fake, 3, 1, 3, 2);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, FailedRebindDoesNotExposePreparedOwner) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto affected = control->seq_new();
  const auto unaffected = control->seq_new();
  ASSERT_TRUE(affected && unaffected);
  ASSERT_TRUE(control->declare_step({*affected}));
  ASSERT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::Ok);
  handle.update_user_managed_constant_buffer_pairs =
      [](aoti::AOTInductorModelContainerHandle,
         const aoti::AOTInductorConstantMapEntry*,
         size_t,
         bool,
         bool) { return Error::Internal; };
  EXPECT_EQ(kv->rebind_for_execute(&handle), Error::Internal);
  ASSERT_EQ(kv->abort_step(), Error::Ok);
  EXPECT_EQ(control->pos(*affected), 0);
  EXPECT_FALSE(control->declare_step({*affected}));
  handle.update_user_managed_constant_buffer_pairs = update_pairs;
  ASSERT_EQ(step(*cache_ptr, handle, {*unaffected}), Error::Ok);
  EXPECT_EQ(control->pos(*unaffected), 1);
  control->clear();
  ASSERT_EQ(control->seq_new(), affected);
  ASSERT_EQ(step(*cache_ptr, handle, {*affected}), Error::Ok);
  EXPECT_EQ(control->pos(*affected), 1);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, FailedDeclaredStepCanCloseAndReuseId) {
  auto cache_ptr = make(/*initial=*/4);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto id = control->seq_new();
  ASSERT_TRUE(id.has_value());
  ASSERT_TRUE(control->declare_step({*id}));
  EXPECT_EQ(kv->prepare_step(0, cudaStreamPerThread), Error::InvalidArgument);
  ASSERT_TRUE(control->seq_rm(*id));
  EXPECT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::InvalidArgument);
  EXPECT_EQ(control->seq_new(), id);
  ASSERT_EQ(step(*cache_ptr, handle, {*id}), Error::Ok);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, AdmissionsGrowGeometricallyAndStepsKeepWidth) {
  auto cache_ptr = make_small();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  int expected_columns = 2;
  for (int count = 1; count <= kMaxSeqs; ++count) {
    const auto id = control->seq_new();
    ASSERT_TRUE(id.has_value());
    ids.push_back(*id);
    if (count >= expected_columns) {
      expected_columns =
          std::min(kDeclaredColumns, 2 * (expected_columns - 1) + 1);
    }
    EXPECT_EQ(kv->metrics().physical_columns, expected_columns) << count;
    const int64_t resizes = kv->metrics().column_resize_count;
    for (int repeat = 0; repeat < 2; ++repeat) {
      ASSERT_EQ(step(*cache_ptr, handle, ids), Error::Ok);
      EXPECT_EQ(kv->metrics().physical_columns, expected_columns);
      EXPECT_EQ(kv->metrics().column_resize_count, resizes);
    }
  }
  EXPECT_FALSE(control->seq_new().has_value());
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, ActiveStepRejectsResizeUntilExplicitAbort) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto id = control->seq_new();
  ASSERT_TRUE(id.has_value());
  // Simulate a failed forward: prepare runs, commit never does.
  ASSERT_TRUE(control->declare_step({*id}));
  ASSERT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::Ok);
  const auto before = kv->metrics();
  EXPECT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::InvalidState);
  EXPECT_EQ(kv->metrics().column_resize_count, before.column_resize_count);
  EXPECT_EQ(kv->metrics().physical_columns, before.physical_columns);
  ASSERT_EQ(kv->abort_step(), Error::Ok);
  EXPECT_EQ(kv->abort_step(), Error::Ok);
  EXPECT_FALSE(control->declare_step({*id}));
  EXPECT_EQ(control->pos(*id), 0);
  ASSERT_TRUE(control->seq_rm(*id));
  ASSERT_EQ(control->seq_new(), id);
  ASSERT_EQ(step(*cache_ptr, handle, {*id}), Error::Ok);
  EXPECT_EQ(control->pos(*id), 1);
  kv->forget_handle(&handle);
}

// A program lowered for one sequence declares two columns, its owner's and the
// scratch, and the Helion attention plan addresses its K and V at that declared
// pitch: its cache runs at exactly two columns through steps, compaction and
// its owner closing and a new one opening (never narrower: the owner and the
// scratch each take a column; never wider: max_seqs + 1 bounds every width),
// and seq_info's columns field says so.
TEST_F(CudaRuntimeColumnCacheTest, OneSequenceProgramRunsAtItsDeclaredColumns) {
  constexpr int kOneSequence = 1;
  constexpr int kTwoColumns = kOneSequence + 1;
  auto cfg = config(kCapacity, 4, kMaxWrite);
  cfg.max_seqs = kOneSequence;
  auto cache_ptr =
      cu::make_cuda_batched_sequence_kv_cache(flat_and_ring(2), cfg);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = flat_and_ring_container();
  fake.internal_names.insert(
      fake.internal_names.end(), {"seq_cols", "seq_info"});
  fake.fqns.insert(
      fake.fqns.end(),
      {"__et_offgraph_kv_seq_cols", "__et_offgraph_kv_seq_info"});
  for (size_t index = 0; index < 4; ++index) {
    declare(
        fake,
        fake.fqns[index],
        slimc10::ScalarType::BFloat16,
        {1,
         (index < 2 ? kCapacity : kMaxWrite + 1) * kTwoColumns,
         kHeads,
         kDim});
  }
  declare(fake, fake.fqns[4], slimc10::ScalarType::Long, {kMaxWrite});
  declare(fake, fake.fqns[5], slimc10::ScalarType::Int, {2 * kOneSequence, 5});
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto expect_two_columns = [&](const char* when) {
    SCOPED_TRACE(when);
    EXPECT_EQ(kv->metrics().physical_columns, kTwoColumns);
    EXPECT_EQ(read_info(fake.bound["seq_info"].data, 1)[0][4], kTwoColumns);
  };
  auto id = control->seq_new();
  ASSERT_TRUE(id.has_value());
  EXPECT_FALSE(control->seq_new().has_value());
  ASSERT_EQ(step(*cache_ptr, handle, {*id, *id, *id}), Error::Ok);
  expect_two_columns("the first step");
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(kMaxWrite, *id)),
      Error::Ok);
  expect_two_columns("a full step");
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  ASSERT_EQ(step(*cache_ptr, handle, {*id}), Error::Ok);
  expect_two_columns("compaction with the owner open");
  ASSERT_TRUE(control->seq_rm(*id));
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  id = control->seq_new();
  ASSERT_TRUE(id.has_value());
  ASSERT_EQ(step(*cache_ptr, handle, {*id, *id}), Error::Ok);
  expect_two_columns("compaction without an owner, then a new owner");
  EXPECT_EQ(kv->metrics().column_resize_count, 0);
  kv->forget_handle(&handle);
}

// Every step of such a program checks that width: another is an error, not
// attention at the wrong rows.
TEST(CudaRuntimeOneSequenceColumnsTest, OnlyItsDeclaredColumns) {
  EXPECT_EQ(cu::check_one_sequence_columns(1, 2), Error::Ok);
  EXPECT_EQ(cu::check_one_sequence_columns(1, 1), Error::InvalidState);
  EXPECT_EQ(cu::check_one_sequence_columns(1, 3), Error::InvalidState);
  EXPECT_EQ(cu::check_one_sequence_columns(4, 3), Error::Ok);
}

// A program exported before seq_info carried the physical pitch addresses
// every declared column at the declared pitch: its cache holds them all from
// the start, never resizes, and writes four-field rows.
TEST_F(CudaRuntimeColumnCacheTest, FourFieldSequenceInfoKeepsTheDeclaredWidth) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  // A method without KV storage, such as an embedding, may load first.
  FakeContainer embedding{{"weight"}, {"tok_embeddings.weight"}, {}, 0};
  auto embedding_handle = make_handle(embedding);
  ASSERT_FALSE(kv->note_handle(&embedding_handle).get());
  auto fake = container(4);
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  EXPECT_EQ(kv->metrics().physical_columns, kDeclaredColumns);
  kv->set_max_growth_columns(0);
  std::vector<int32_t> ids;
  for (int count = 0; count < kMaxSeqs; ++count) {
    const auto id = control->seq_new();
    ASSERT_TRUE(id.has_value());
    ids.push_back(*id);
  }
  EXPECT_FALSE(control->seq_new().has_value());
  ASSERT_EQ(step(*cache_ptr, handle, ids), Error::Ok);
  ASSERT_EQ(step(*cache_ptr, handle, {ids[0]}, 4), Error::Ok);
  auto metrics = kv->metrics();
  EXPECT_EQ(metrics.physical_columns, kDeclaredColumns);
  EXPECT_EQ(metrics.column_resize_count, 0);
  EXPECT_EQ(fake.bound["seq_info"].sizes, (std::vector<int64_t>{kSegments, 4}));
  // The padded step writes the scratch column, and only its own run.
  std::vector<int64_t> cols(4);
  ASSERT_EQ(
      cudaMemcpy(
          cols.data(),
          fake.bound["seq_cols"].data,
          cols.size() * sizeof(int64_t),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(cols, (std::vector<int64_t>{0, kMaxSeqs, kMaxSeqs, kMaxSeqs}));
  std::vector<std::array<int32_t, 4>> expected(kSegments, {0, 0, 0, 0});
  expected[0] = {0, 1, 0, 2};
  EXPECT_EQ(read_info<4>(fake.bound["seq_info"].data, kSegments), expected);
  ASSERT_EQ(step(*cache_ptr, handle, ids), Error::Ok);
  const auto info = read_info<4>(fake.bound["seq_info"].data, kMaxSeqs);
  for (int owner = 0; owner < kMaxSeqs; ++owner) {
    EXPECT_EQ(
        info[owner],
        (std::array<int32_t, 4>{owner, 1, owner, owner == 0 ? 3 : 2}));
  }
  // Closing owners frees no columns.
  for (int owner = 1; owner < kMaxSeqs; ++owner) {
    ASSERT_TRUE(control->seq_rm(ids[owner]));
  }
  EXPECT_EQ(
      kv->compact_columns(0, std::chrono::milliseconds{0}),
      Error::NotSupported);
  EXPECT_TRUE(cu::compact_idle_columns(*kv, std::chrono::milliseconds{0}));
  const auto clone = control->seq_clone(ids[0], 2);
  ASSERT_TRUE(clone.has_value());
  ASSERT_EQ(step(*cache_ptr, handle, {ids[0], *clone}), Error::Ok);
  EXPECT_EQ(
      read_info<4>(fake.bound["seq_info"].data, 2),
      (std::vector<std::array<int32_t, 4>>{{0, 1, 0, 4}, {1, 1, 1, 3}}));
  metrics = kv->metrics();
  EXPECT_EQ(metrics.physical_columns, kDeclaredColumns);
  EXPECT_EQ(metrics.column_resize_count, 0);
  kv->forget_handle(&handle);
  kv->forget_handle(&embedding_handle);
  // Storage allocated at the five-field width cannot serve a four-field
  // program, even once every program is forgotten.
  auto growing = make();
  auto five = container();
  auto five_handle = make_handle(five);
  ASSERT_TRUE(growing->as<cu::CudaKVCache>()->note_handle(&five_handle).get());
  const auto id = growing->as<cache::BatchControl>()->seq_new();
  ASSERT_TRUE(id.has_value());
  ASSERT_EQ(step(*growing, five_handle, {*id}), Error::Ok);
  growing->as<cu::CudaKVCache>()->forget_handle(&five_handle);
  auto late = container(4);
  auto late_handle = make_handle(late);
  EXPECT_EQ(
      growing->as<cu::CudaKVCache>()->note_handle(&late_handle).error(),
      Error::InvalidProgram);
  growing->as<cu::CudaKVCache>()->forget_handle(&late_handle);
}

TEST_F(CudaRuntimeColumnCacheTest, FourFieldDraftQueriesEachOwnersBlock) {
  constexpr int kBlock = 4;
  constexpr int kContext = 2;
  auto cache_ptr = make_draft(kBlock);
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container(4);
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  for (int sessions = 1; sessions <= 5; ++sessions) {
    ids.push_back(control->seq_new().value_or(-1));
    ASSERT_EQ(
        step(*cache_ptr, handle, draft_ids(ids, kContext, kBlock)), Error::Ok);
    EXPECT_EQ(kv->metrics().physical_columns, kDeclaredColumns);
    const auto info = read_info<4>(fake.bound["seq_info"].data, sessions);
    for (int owner = 0; owner < sessions; ++owner) {
      EXPECT_EQ(
          info[owner],
          (std::array<int32_t, 4>{
              owner * kBlock,
              kBlock,
              owner,
              (sessions - owner) * kContext + kBlock}));
    }
  }
  EXPECT_EQ(kv->metrics().column_resize_count, 0);
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, SequenceInfoWidthsCannotMix) {
  for (const int first_width : {4, 5}) {
    SCOPED_TRACE("first_width=" + std::to_string(first_width));
    auto cache_ptr = make();
    auto* kv = cache_ptr->as<cu::CudaKVCache>();
    auto first = container(first_width);
    auto second = container(9 - first_width);
    auto first_handle = make_handle(first);
    auto second_handle = make_handle(second);
    ASSERT_TRUE(kv->note_handle(&first_handle).get());
    EXPECT_EQ(kv->note_handle(&second_handle).error(), Error::InvalidProgram);
    kv->forget_handle(&first_handle);
    kv->forget_handle(&second_handle);
  }
}

TEST_F(CudaRuntimeColumnCacheTest, OtherSequenceInfoWidthsAreRejected) {
  for (const int width : {3, 6}) {
    SCOPED_TRACE("width=" + std::to_string(width));
    auto cache_ptr = make();
    auto* kv = cache_ptr->as<cu::CudaKVCache>();
    auto fake = container(width);
    auto handle = make_handle(fake);
    EXPECT_EQ(kv->note_handle(&handle).error(), Error::InvalidProgram);
    kv->forget_handle(&handle);
  }
}

// A DFlash pair admits as the executor does when either cache was compiled
// with four-field seq_info: the fixed cache keeps its declared width while
// the other grows.
TEST_F(CudaRuntimeColumnCacheTest, PairAdmissionWithAFixedWidthCache) {
  for (const bool fixed_target : {true, false}) {
    SCOPED_TRACE("fixed_target=" + std::to_string(fixed_target));
    auto target = make();
    auto draft = make_draft(4);
    auto* target_kv = target->as<cu::CudaKVCache>();
    auto* draft_kv = draft->as<cu::CudaKVCache>();
    auto target_fake = container(fixed_target ? 4 : 5);
    auto draft_fake = container(fixed_target ? 5 : 4);
    auto target_handle = make_handle(target_fake);
    auto draft_handle = make_handle(draft_fake);
    ASSERT_TRUE(target_kv->note_handle(&target_handle).get());
    ASSERT_TRUE(draft_kv->note_handle(&draft_handle).get());
    auto* fixed_kv = fixed_target ? target_kv : draft_kv;
    auto* growing_kv = fixed_target ? draft_kv : target_kv;
    target_kv->set_max_growth_columns(0);
    for (int32_t id = 0; id < kMaxSeqs; ++id) {
      const auto target_id = cu::admit_first_of_pair(
          target_kv->metrics(),
          draft_kv->metrics(),
          [&](int limit) { target_kv->set_max_growth_columns(limit); },
          [&] { return target->as<cache::BatchControl>()->seq_new(); });
      ASSERT_EQ(target_id.value_or(-1), id);
      draft_kv->set_max_growth_columns(
          static_cast<int>(target_kv->metrics().physical_columns));
      ASSERT_EQ(draft->as<cache::BatchControl>()->seq_new().value_or(-1), id);
      ASSERT_EQ(step(*target, target_handle, {id}), Error::Ok);
      ASSERT_EQ(step(*draft, draft_handle, draft_ids({id}, 1, 4)), Error::Ok);
      EXPECT_EQ(fixed_kv->metrics().physical_columns, kDeclaredColumns);
      EXPECT_GE(growing_kv->metrics().physical_columns, id + 2);
    }
    EXPECT_EQ(fixed_kv->metrics().column_resize_count, 0);
    EXPECT_GT(growing_kv->metrics().column_resize_count, 0);
    EXPECT_EQ(growing_kv->metrics().physical_columns, kDeclaredColumns);
    target_kv->forget_handle(&target_handle);
    draft_kv->forget_handle(&draft_handle);
  }
}

// Admitting the first cache of a pair holds memory only for the second's
// growth, and a second cache at its declared width does not grow.
TEST_F(CudaRuntimeColumnCacheTest, PairAdmissionHoldsNothingForAFixedSecond) {
  constexpr int64_t kColumn = int64_t{1} << 30;
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  cu::OffGraphKVMetrics first;
  first.allocated_bytes = 3 * kColumn;
  first.physical_columns = 3;
  first.declared_columns = 9;
  first.live_sequences = 2;
  for (const bool fixed : {true, false}) {
    SCOPED_TRACE("fixed=" + std::to_string(fixed));
    cu::OffGraphKVMetrics second = first;
    second.physical_columns = fixed ? 9 : 3;
    second.allocated_bytes = second.physical_columns * kColumn;
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
    size_t before = 0, during = 0, total = 0;
    ASSERT_EQ(cudaMemGetInfo(&before, &total), cudaSuccess);
    if (!fixed && before < 4 * static_cast<size_t>(kColumn)) {
      GTEST_SKIP() << "Insufficient free memory for a held pair admission";
    }
    std::vector<int> limits;
    const auto admitted = cu::admit_first_of_pair(
        first,
        second,
        [&](int limit) { limits.push_back(limit); },
        [&]() -> std::optional<int32_t> {
          EXPECT_EQ(cudaMemGetInfo(&during, &total), cudaSuccess);
          return 2;
        });
    EXPECT_EQ(admitted.value_or(-1), 2);
    // Widest-fit growth aims for five columns.
    EXPECT_EQ(limits, std::vector<int>{5});
    if (fixed) {
      EXPECT_LT(before - std::min(before, during), size_t{64} << 20);
    } else {
      // Five of the second's columns, less the three the first frees.
      EXPECT_GE(
          before - std::min(before, during), 2 * static_cast<size_t>(kColumn));
    }
  }
}

TEST_F(CudaRuntimeColumnCacheTest, OwnerReuseKeepsMappingAndBindings) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto first = control->seq_new();
  const auto second = control->seq_new();
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  ASSERT_EQ(step(*cache_ptr, handle, {*first, *second}), Error::Ok);
  seed(fake, 1, 3);
  void* const pointer = fake.bound["flat_k"].data;
  const auto before = read_column(pointer, 1, 3, 1);
  const auto count = kv->metrics().column_resize_count;
  handle.cuda_graph_state.phase = cu::CudaGraphPhase::Warmup;
  handle.cuda_graph_state.warmup_remaining = 0;
  ASSERT_TRUE(control->seq_rm(*first));
  EXPECT_EQ(control->seq_new(), first);
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  EXPECT_EQ(kv->metrics().column_resize_count, count);
  EXPECT_EQ(fake.bound["flat_k"].data, pointer);
  EXPECT_EQ(handle.cuda_graph_state.warmup_remaining, 0);
  EXPECT_EQ(read_column(pointer, 1, 3, 1), before);
  ASSERT_EQ(step(*cache_ptr, handle, {*first, *second}), Error::Ok);
  std::vector<std::array<int32_t, 5>> info(2);
  ASSERT_EQ(
      cudaMemcpy(
          info.data(),
          fake.bound["seq_info"].data,
          info.size() * sizeof(info[0]),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(
      info,
      (std::vector<std::array<int32_t, 5>>{{0, 1, 0, 1, 3}, {1, 1, 1, 2, 3}}));
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, SameWidthCompactionKeepsMappingAndBindings) {
  auto cache_ptr = make_small();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto first = control->seq_new();
  const auto second = control->seq_new();
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  ASSERT_EQ(step(*cache_ptr, handle, {*first, *second}), Error::Ok);
  ASSERT_TRUE(control->seq_rm(*first));
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  ASSERT_EQ(kv->metrics().physical_columns, 2);
  EXPECT_EQ(control->seq_new(), first);
  ASSERT_EQ(step(*cache_ptr, handle, {*first, *second}), Error::Ok);
  ASSERT_EQ(kv->metrics().physical_columns, 3);
  seed_owner(fake, 3, 0, 2);
  seed_owner(fake, 3, 1, 2);
  void* const pointer = fake.bound["flat_k"].data;
  const int updates = fake.updates;
  const auto count = kv->metrics().column_resize_count;
  handle.cuda_graph_state.phase = cu::CudaGraphPhase::Warmup;
  handle.cuda_graph_state.warmup_remaining = 0;
  ASSERT_EQ(
      kv->compact_columns(kMaxSeqs, std::chrono::milliseconds{0}), Error::Ok);
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  EXPECT_EQ(kv->metrics().column_resize_count, count);
  EXPECT_EQ(handle.cuda_graph_state.phase, cu::CudaGraphPhase::Warmup);
  EXPECT_EQ(handle.cuda_graph_state.warmup_remaining, 0);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(fake.updates, updates);
  EXPECT_EQ(fake.bound["flat_k"].data, pointer);
  expect_owner(fake, 3, 0, 0, 2);
  expect_owner(fake, 3, 1, 1, 2);
  ASSERT_EQ(step(*cache_ptr, handle, {*first, *second}), Error::Ok);
  EXPECT_EQ(
      read_info(fake.bound["seq_info"].data, 2),
      (std::vector<std::array<int32_t, 5>>{{0, 1, 1, 2, 3}, {1, 1, 0, 3, 3}}));
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, RegistryGrowsColumnsByDefault) {
  auto cfg = config(kCapacity, 4, kMaxWrite);
  cfg.max_seqs = kMaxSeqs;
  auto built = cache::CacheFactory::global().build(
      cu::kCudaBackendId, cache::kind::kBatchedSequence, flat_and_ring(2), cfg);
  ASSERT_TRUE(built.ok());
  EXPECT_EQ(built.get()->as<cu::CudaKVCache>()->metrics().physical_columns, 2);
  EXPECT_EQ(built.get()->as<cache::BatchControl>()->max_seqs(), kMaxSeqs);
}

TEST_F(CudaRuntimeColumnCacheTest, GrowthAndCloneSurviveDestroyedCallerStream) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto run = [&](const std::vector<int32_t>& ids) {
    cudaStream_t stream = nullptr;
    ASSERT_EQ(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_TRUE(control->declare_step(ids));
    ASSERT_EQ(kv->prepare_step(ids.size(), stream), Error::Ok);
    ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
    ASSERT_EQ(kv->commit_step(ids.size()), Error::Ok);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  };
  const auto first = control->seq_new();
  ASSERT_TRUE(first.has_value());
  run({*first, *first, *first, *first});
  ASSERT_FALSE(HasFatalFailure());
  seed(fake, 4, 2);
  const auto before = read_column(fake.bound["flat_k"].data, 4, 2, 0);
  const auto clone = control->seq_clone(*first, 4);
  ASSERT_TRUE(clone.has_value());
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(read_column(fake.bound["flat_k"].data, 4, 3, 1), before);
  run({*clone});
  ASSERT_FALSE(HasFatalFailure());
  const auto third = control->seq_new();
  ASSERT_TRUE(third.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 5);
  run({*clone});
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_TRUE(control->seq_rm(*first));
  ASSERT_TRUE(control->seq_rm(*third));
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(kv->metrics().physical_columns, 5);
  EXPECT_EQ(read_column(fake.bound["flat_k"].data, 4, 5, 1), before);
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, ColumnGrowthFollowsPendingHistoryWrites) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto first = control->seq_new();
  ASSERT_TRUE(first.has_value());
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_TRUE(control->declare_step({*first, *first, *first, *first}));
  ASSERT_EQ(kv->prepare_step(4, stream), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  constexpr size_t kBytes = 4 * 2 * kRow * sizeof(uint16_t);
  uint16_t* pinned = nullptr;
  ASSERT_EQ(cudaMallocHost(&pinned, kBytes), cudaSuccess);
  std::iota(pinned, pinned + kBytes / sizeof(uint16_t), uint16_t{1});
  ASSERT_EQ(
      cudaLaunchHostFunc(
          stream,
          [](void*) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
          },
          nullptr),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpyAsync(
          fake.bound["flat_k"].data,
          pinned,
          kBytes,
          cudaMemcpyHostToDevice,
          stream),
      cudaSuccess);
  ASSERT_EQ(kv->commit_step(4), Error::Ok);
  ASSERT_TRUE(control->seq_new().has_value());
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(kv->metrics().physical_columns, 3);
  const auto copied = read_column(fake.bound["flat_k"].data, 4, 3, 0);
  for (int row = 0; row < 4; ++row) {
    for (int lane = 0; lane < kRow; ++lane) {
      EXPECT_EQ(copied[row * kRow + lane], pinned[row * 2 * kRow + lane]);
    }
  }
  kv->forget_handle(&handle);
  ASSERT_EQ(cudaFreeHost(pinned), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(
    CudaRuntimeColumnCacheTest,
    CompactionReturnsUnusedReservationToTheDriver) {
  auto geometry = flat_and_ring(32);
  for (auto& layer : geometry.layers) {
    layer.n_kv_heads = 4;
    layer.head_dim = 64;
  }
  // The burst exceeds CUDA pool backing granularity, so retained tiny
  // buffers cannot pin every freed page as they can for a 1K-row pool.
  constexpr int kRows = 8192;
  auto cfg = config(kRows, kRows, 16);
  cfg.max_seqs = 16;
  auto ptr = cu::make_cuda_batched_sequence_kv_cache(geometry, cfg);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  auto layout = [&]() {
    auto fake = container();
    for (size_t index = 0; index < 4; ++index) {
      declare(
          fake,
          fake.fqns[index],
          slimc10::ScalarType::BFloat16,
          {1, (index < 2 ? kRows : 47) * 17, 4, 64});
    }
    declare(fake, fake.fqns[4], slimc10::ScalarType::Long, {16});
    declare(fake, fake.fqns[5], slimc10::ScalarType::Int, {32, 5});
    return fake;
  };
  // A cache allocated directly at `count` + 1 columns: the KV pool's
  // reservation for that layout alone, with nothing retired.
  auto direct = [&](int count) {
    auto fresh = cu::make_cuda_batched_sequence_kv_cache(geometry, cfg);
    auto* fresh_control = fresh->as<cache::BatchControl>();
    auto* fresh_kv = fresh->as<cu::CudaKVCache>();
    auto fresh_fake = layout();
    auto fresh_handle = make_handle(fresh_fake);
    EXPECT_TRUE(fresh_kv->note_handle(&fresh_handle).get());
    std::vector<int32_t> ids;
    for (int i = 0; i < count; ++i) {
      ids.push_back(fresh_control->seq_new().value_or(-1));
    }
    EXPECT_EQ(step(*fresh, fresh_handle, ids), Error::Ok);
    EXPECT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
    const auto metrics = fresh_kv->metrics();
    fresh_kv->forget_handle(&fresh_handle);
    return metrics;
  };
  auto fake = layout();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  // Unused reservation another user leaves in the shared allocator pool.
  // Compaction must keep it.
  constexpr size_t kUnrelatedBytes = 32u << 20;
  auto unrelated = ::executorch::extension::cuda::CudaAllocator::allocate_async(
      kUnrelatedBytes, device, cudaStreamPerThread);
  ASSERT_TRUE(unrelated.ok());
  ::executorch::extension::cuda::CudaAllocator::deallocate_async(
      unrelated.get(), device, cudaStreamPerThread);
  ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  const auto shared_pool =
      ::executorch::extension::cuda::CudaAllocator::pool_for_device(device);
  // Admissions after the first forward grow the columns 2->3->5->9->17; each
  // growth frees the storage it replaces, which a synchronization returns.
  std::vector<int32_t> owners;
  for (int i = 0; i < 16; ++i) {
    const auto owner = control->seq_new();
    ASSERT_TRUE(owner.has_value());
    owners.push_back(*owner);
    if (i == 0) {
      ASSERT_EQ(step(*ptr, handle, owners), Error::Ok);
    }
  }
  ASSERT_EQ(kv->metrics().physical_columns, 17);
  ASSERT_EQ(kv->metrics().column_resize_count, 4);
  ASSERT_EQ(step(*ptr, handle, owners), Error::Ok);
  ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  const auto grown = kv->metrics();
  if (grown.reserved_bytes == 0) {
    kv->forget_handle(&handle);
    GTEST_SKIP() << "CUDA memory pools are unavailable";
  }
  const auto widest = direct(16);
  const auto narrowest = direct(1);
  uint64_t shared_before = 0, shared_after = 0;
  if (shared_pool != nullptr) {
    ASSERT_EQ(
        cudaMemPoolGetAttribute(
            shared_pool, cudaMemPoolAttrReservedMemCurrent, &shared_before),
        cudaSuccess);
  }
  // Beyond what the 17-column layout itself reserves, the KV pool may keep a
  // block that live storage still partly uses, but not the layouts growth
  // retired: the last of them alone held nine columns.
  EXPECT_EQ(grown.allocated_bytes, widest.allocated_bytes);
  const int64_t retired_bytes = 9 * (grown.allocated_bytes / 17);
  EXPECT_LT(grown.reserved_bytes, widest.reserved_bytes + retired_bytes);
  for (size_t i = 0; i + 1 < owners.size(); ++i) {
    ASSERT_TRUE(control->seq_rm(owners[i]));
  }
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  const auto compacted = kv->metrics();
  EXPECT_EQ(compacted.physical_columns, 2);
  EXPECT_EQ(compacted.allocated_bytes, narrowest.allocated_bytes);
  // Everything but the compacted layout went back to the driver.
  EXPECT_GE(compacted.reserved_bytes, compacted.allocated_bytes);
  EXPECT_LE(compacted.reserved_bytes, narrowest.reserved_bytes);
  if (shared_pool != nullptr) {
    ASSERT_EQ(
        cudaMemPoolGetAttribute(
            shared_pool, cudaMemPoolAttrReservedMemCurrent, &shared_after),
        cudaSuccess);
    EXPECT_EQ(shared_after, shared_before);
    EXPECT_GE(shared_after, kUnrelatedBytes);
  }
  EXPECT_EQ(control->pos(owners.back()), 1);
  ASSERT_EQ(step(*ptr, handle, {owners.back()}), Error::Ok);
  EXPECT_EQ(control->pos(owners.back()), 2);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, CompactionRejectsAnInflightForward) {
  auto ptr = make_small();
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto id = control->seq_new();
  ASSERT_TRUE(id.has_value());
  ASSERT_TRUE(control->declare_step({*id}));
  ASSERT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(
      kv->compact_columns(0, std::chrono::milliseconds{0}),
      Error::InvalidState);
  ASSERT_EQ(kv->commit_step(1), Error::Ok);
  EXPECT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  EXPECT_EQ(control->pos(*id), 1);
  EXPECT_EQ(
      kv->compact_columns(-1, std::chrono::milliseconds{0}),
      Error::InvalidArgument);
  EXPECT_EQ(
      kv->compact_columns(0, std::chrono::milliseconds{-1}),
      Error::InvalidArgument);
  EXPECT_EQ(
      kv->compact_columns(kMaxSeqs + 1, std::chrono::milliseconds{0}),
      Error::InvalidArgument);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, CompactionMovesSparseSurvivorsAndRegrows) {
  auto cache_ptr = make_small();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  for (int owner = 0; owner < 8; ++owner) {
    const auto id = control->seq_new();
    ASSERT_TRUE(id.has_value());
    ids.push_back(*id);
  }
  ASSERT_EQ(kv->metrics().physical_columns, 9);
  // Owner i holds i + 1 rows in column i.
  for (int owner = 0; owner < 8; ++owner) {
    ASSERT_EQ(
        step(*cache_ptr, handle, std::vector<int32_t>(owner + 1, ids[owner])),
        Error::Ok);
  }
  for (int owner = 0; owner < 8; ++owner) {
    seed_owner(fake, 9, owner, owner + 1);
  }
  for (const int owner : {0, 2, 3, 5, 7}) {
    ASSERT_TRUE(control->seq_rm(ids[owner]));
  }
  // Three survivors need four columns. Owner 1 is already below the new
  // scratch column and stays; owners 4 and 6 move into the free columns 0
  // and 2.
  const auto before = kv->metrics();
  const int updates = fake.updates;
  handle.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  const auto after = kv->metrics();
  EXPECT_EQ(after.physical_columns, 4);
  EXPECT_EQ(after.live_sequences, 3);
  EXPECT_EQ(after.column_resize_count, before.column_resize_count + 1);
  EXPECT_EQ(after.allocated_bytes * 9, before.allocated_bytes * 4);
  EXPECT_EQ(handle.cuda_graph_state.phase, cu::CudaGraphPhase::Warmup);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(fake.updates, updates + 1);
  expect_owner(fake, 4, 1, 1, 2);
  expect_owner(fake, 4, 0, 4, 5);
  expect_owner(fake, 4, 2, 6, 7);
  const std::vector<int32_t> survivors{ids[1], ids[4], ids[6]};
  ASSERT_EQ(step(*cache_ptr, handle, survivors), Error::Ok);
  auto info = read_info(fake.bound["seq_info"].data, kSegments);
  EXPECT_EQ(info[0], (std::array<int32_t, 5>{0, 1, 1, 3, 4}));
  EXPECT_EQ(info[1], (std::array<int32_t, 5>{1, 1, 0, 6, 4}));
  EXPECT_EQ(info[2], (std::array<int32_t, 5>{2, 1, 2, 8, 4}));
  for (int row = 0; row < kSegments; ++row) {
    EXPECT_EQ(info[row][4], 4);
  }
  // A later burst grows the compacted storage again, carrying the moved
  // histories.
  const auto fresh = control->seq_new();
  ASSERT_TRUE(fresh.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 7);
  EXPECT_EQ(kv->metrics().column_resize_count, after.column_resize_count + 1);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  expect_owner(fake, 7, 1, 1, 2);
  expect_owner(fake, 7, 0, 4, 5);
  expect_owner(fake, 7, 2, 6, 7);
  ASSERT_EQ(
      step(*cache_ptr, handle, {ids[1], ids[4], ids[6], *fresh}), Error::Ok);
  info = read_info(fake.bound["seq_info"].data, kSegments);
  EXPECT_EQ(info[3], (std::array<int32_t, 5>{3, 1, 3, 1, 7}));
  for (int row = 0; row < kSegments; ++row) {
    EXPECT_EQ(info[row][4], 7);
  }
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, IdleCompactionFollowsOccupancyAndQuietInterval) {
  auto cache_ptr = make_small();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  for (int owner = 0; owner < 8; ++owner) {
    const auto id = control->seq_new();
    ASSERT_TRUE(id.has_value());
    ids.push_back(*id);
  }
  ASSERT_EQ(step(*cache_ptr, handle, ids), Error::Ok);
  ASSERT_EQ(kv->metrics().physical_columns, 9);
  for (int owner = 0; owner < 8; ++owner) {
    seed_owner(fake, 9, owner, 1);
  }
  for (const int owner : {0, 1, 2, 3, 4, 5}) {
    ASSERT_TRUE(control->seq_rm(ids[owner]));
  }
  const auto resizes = kv->metrics().column_resize_count;
  // Two owners in nine columns are not below 25% occupancy.
  EXPECT_TRUE(cu::compact_idle_columns(*kv, std::chrono::milliseconds{0}));
  EXPECT_EQ(kv->metrics().physical_columns, 9);
  EXPECT_EQ(kv->metrics().column_resize_count, resizes);
  // One is, but the cache was just mutated.
  ASSERT_TRUE(control->seq_rm(ids[6]));
  EXPECT_TRUE(cu::compact_idle_columns(*kv, std::chrono::hours{1}));
  EXPECT_EQ(kv->metrics().physical_columns, 9);
  // Once quiet, it keeps one spare column per live owner.
  EXPECT_TRUE(cu::compact_idle_columns(*kv, std::chrono::milliseconds{0}));
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  EXPECT_EQ(kv->metrics().column_resize_count, resizes + 1);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  expect_owner(fake, 3, 0, 7, 1);
  // The spare column admits the next owner without a resize, and two owners
  // in three columns are left alone.
  const auto fresh = control->seq_new();
  ASSERT_TRUE(fresh.has_value());
  EXPECT_TRUE(cu::compact_idle_columns(*kv, std::chrono::milliseconds{0}));
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  EXPECT_EQ(kv->metrics().column_resize_count, resizes + 1);
  ASSERT_EQ(step(*cache_ptr, handle, {ids[7], *fresh}), Error::Ok);
  EXPECT_EQ(
      read_info(fake.bound["seq_info"].data, 2),
      (std::vector<std::array<int32_t, 5>>{{0, 1, 0, 2, 3}, {1, 1, 1, 1, 3}}));
  expect_owner(fake, 3, 0, 7, 1);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, GrowthInvalidatesEveryGraphAndBinding) {
  auto cache_ptr = make_small();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto first = storage_container();
  auto second = storage_container();
  auto decode = make_handle(first);
  auto prefill = make_handle(second);
  ASSERT_TRUE(kv->note_handle(&decode).get());
  ASSERT_TRUE(kv->note_handle(&prefill).get());
  const auto a = control->seq_new();
  ASSERT_TRUE(a.has_value());
  ASSERT_EQ(step(*cache_ptr, decode, {*a}), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&prefill), Error::Ok);
  const int first_updates = first.updates;
  const int second_updates = second.updates;
  decode.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
  prefill.cuda_graph_state.phase = cu::CudaGraphPhase::Warmup;
  prefill.cuda_graph_state.warmup_remaining = 0;
  const auto b = control->seq_new();
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  EXPECT_EQ(decode.cuda_graph_state.phase, cu::CudaGraphPhase::Warmup);
  EXPECT_EQ(decode.cuda_graph_state.warmup_remaining, 1);
  EXPECT_EQ(prefill.cuda_graph_state.warmup_remaining, 1);
  ASSERT_EQ(kv->rebind_for_execute(&decode), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&prefill), Error::Ok);
  EXPECT_EQ(first.updates, first_updates + 1);
  EXPECT_EQ(second.updates, second_updates + 1);
  EXPECT_EQ(first.bound["flat_k"].data, second.bound["flat_k"].data);
  kv->forget_handle(&decode);
  kv->forget_handle(&prefill);
}

TEST_F(CudaKVPoolTest, FailedColumnGrowthKeepsOldStorageAndBindingsUsable) {
  constexpr int kDeclaredColumns = 1 << 20;
  constexpr int kHugeDim = 1 << 20;
  // Packed q4 rows are Byte rows to the pool.
  for (const auto dtype :
       {slimc10::ScalarType::BFloat16, slimc10::ScalarType::Byte}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    cu::CudaKVPool pool(
        {{kHeads, kDim, kDeclaredColumns, true, dtype},
         {1, kHugeDim, kDeclaredColumns, true, dtype}},
        {},
        kDeclaredColumns,
        kDeclaredColumns,
        2);
    auto fake = flat_and_ring_container();
    for (size_t index = 0; index < 4; ++index) {
      declare(
          fake,
          fake.fqns[index],
          dtype,
          {1,
           kDeclaredColumns,
           index < 2 ? kHeads : 1,
           index < 2 ? kDim : kHugeDim});
    }
    auto handle = make_handle(fake);
    ASSERT_TRUE(pool.note_handle(&handle).get());
    ASSERT_EQ(pool.prepare(2, 0, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(pool.bind(&handle), Error::Ok);
    std::vector<uint8_t> history(2 * pool.layer_row_bytes(0));
    std::iota(history.begin(), history.end(), uint8_t{1});
    void* old_k = pool.layer_data(0, false);
    ASSERT_EQ(
        cudaMemcpy(
            old_k, history.data(), history.size(), cudaMemcpyHostToDevice),
        cudaSuccess);
    void* old_large_k = pool.layer_data(1, false);
    const auto before_bytes = pool.allocated_bytes();
    const int updates = fake.updates;
    handle.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
    for (int repeat = 0; repeat < 2; ++repeat) {
      EXPECT_EQ(
          pool.resize_columns(
              kDeclaredColumns,
              {{0, 0}},
              /*live_rows=*/1,
              cudaStreamPerThread),
          Error::MemoryAllocationFailed);
      EXPECT_EQ(pool.columns(), 2);
      EXPECT_EQ(pool.column_resize_count(), 0);
      EXPECT_EQ(pool.allocated_bytes(), before_bytes);
      EXPECT_EQ(pool.layer_data(0, false), old_k);
      EXPECT_EQ(pool.layer_data(1, false), old_large_k);
      EXPECT_EQ(handle.cuda_graph_state.phase, cu::CudaGraphPhase::Replay);
      ASSERT_EQ(pool.bind(&handle), Error::Ok);
      EXPECT_EQ(fake.updates, updates);
      std::vector<uint8_t> after(history.size());
      ASSERT_EQ(
          cudaMemcpy(after.data(), old_k, after.size(), cudaMemcpyDeviceToHost),
          cudaSuccess);
      EXPECT_EQ(after, history);
    }
    ASSERT_EQ(pool.prepare(2, 1, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(pool.mark_step_done(pool.stream()), Error::Ok);
    pool.forget_handle(&handle);
  }
}

// A temporary allocation consumes only currently free memory and is released
// before recovery. No allocator policy or production fault hook is needed.
TEST_P(CudaColumnStorageTest, FailedAdmissionKeepsLiveOwnersUsable) {
  auto ptr = make_large(/*max_seqs=*/2);
  ASSERT_NE(ptr, nullptr);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto owner = control->seq_new();
  ASSERT_TRUE(owner.has_value());
  ASSERT_EQ(step(*ptr, handle, {*owner}), Error::Ok);
  seed_owner(fake, 2, 0, 1);
  void* old_k = fake.bound["flat_k"].data;
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
  const size_t kv_slack = replacement_slack(*kv, 2);
  size_t free_bytes = 0, total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
  // KV allocations also draw on the KV pool's unused reservation.
  free_bytes += kv_slack;
  constexpr size_t kMargin = 32 * 1024 * 1024;
  if (free_bytes <= 8 * kMargin) {
    kv->forget_handle(&handle);
    GTEST_SKIP()
        << "Insufficient free memory for a controlled admission failure";
  }
  auto held =
      std::make_unique<DeviceMemoryHold>(kMargin - std::min(kv_slack, kMargin));
  if (!held->held()) {
    kv->forget_handle(&handle);
    GTEST_SKIP() << "Cannot reserve free memory for a controlled failure";
  }
  const auto before = kv->metrics();
  const int updates = fake.updates;
  handle.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
  // Both admission paths must erase their tentative ID after resize fails.
  EXPECT_FALSE(control->seq_new().has_value());
  EXPECT_FALSE(control->seq_clone(*owner, 1).has_value());
  EXPECT_EQ(kv->metrics().physical_columns, before.physical_columns);
  EXPECT_EQ(kv->metrics().column_resize_count, before.column_resize_count);
  EXPECT_EQ(kv->metrics().allocated_bytes, before.allocated_bytes);
  EXPECT_EQ(kv->metrics().live_sequences, 1);
  EXPECT_EQ(control->pos(*owner), 1);
  EXPECT_EQ(handle.cuda_graph_state.phase, cu::CudaGraphPhase::Replay);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(fake.updates, updates);
  EXPECT_EQ(fake.bound["flat_k"].data, old_k);
  expect_owner(fake, 2, 0, 0, 1);
  // Continuing the survivor does not grow rows or columns and writes the
  // original physical width into the metadata sent to attention.
  ASSERT_EQ(step(*ptr, handle, {*owner}), Error::Ok);
  EXPECT_EQ(
      read_info(fake.bound["seq_info"].data, 1)[0],
      (std::array<int32_t, 5>{0, 1, 0, 2, 2}));
  held.reset();
  const auto admitted = control->seq_new();
  ASSERT_TRUE(admitted.has_value());
  EXPECT_EQ(*admitted, 1);
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_TRUE(control->seq_rm(*admitted));
  const auto clone = control->seq_clone(*owner, 1);
  ASSERT_TRUE(clone.has_value());
  EXPECT_EQ(*clone, 1);
  EXPECT_EQ(control->pos(*clone), 1);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  expect_owner(fake, 3, 0, 0, 1);
  expect_owner(fake, 3, 1, 0, 1);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, AdmissionRetriesAtRequiredWidth) {
  constexpr int kMaxOwners = 8;
  // Growing from five columns targets nine. The widest width that fits is
  // kept: with room for eight columns, halving the increment would stop at
  // seven; with room for seven it leaves a spare column; with room for six
  // only the required width fits.
  for (const auto& [clone, fit] : std::vector<std::pair<bool, int>>{
           {false, 8},
           {true, 8},
           {false, 7},
           {true, 7},
           {false, 6},
           {true, 6}}) {
    SCOPED_TRACE(
        "clone=" + std::to_string(clone) + " fit=" + std::to_string(fit));
    auto ptr = make_large(kMaxOwners);
    ASSERT_NE(ptr, nullptr);
    const size_t kMargin = large_bytes(fit, true) + 32 * 1024 * 1024;
    auto* control = ptr->as<cache::BatchControl>();
    auto* kv = ptr->as<cu::CudaKVCache>();
    auto fake = storage_container();
    auto handle = make_handle(fake);
    ASSERT_TRUE(kv->note_handle(&handle).get());
    const auto owner = control->seq_new();
    ASSERT_TRUE(owner.has_value());
    ASSERT_EQ(step(*ptr, handle, {*owner}), Error::Ok);
    for (int count = 1; count < 4; ++count) {
      ASSERT_TRUE(control->seq_new().has_value());
    }
    // Every owner holds two rows, so the resize below copies row 1 at the
    // destination pitch. Owner i sits in column i.
    for (int32_t id = 0; id < 4; ++id) {
      while (control->pos(id) < 2) {
        ASSERT_EQ(step(*ptr, handle, {id}), Error::Ok);
      }
    }
    ASSERT_EQ(kv->metrics().physical_columns, 5);
    ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
    for (int column = 0; column < 4; ++column) {
      seed_owner(fake, 5, column, 2);
    }
    // A clone of owner 0 holds its history.
    auto expect_owners = [&](int live) {
      for (int column = 0; column < live; ++column) {
        expect_owner(fake, fit, column, column < 4 ? column : 0, 2);
      }
    };
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
    const size_t kv_slack = replacement_slack(*kv, 5);
    size_t free_bytes = 0, total_bytes = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
    // KV allocations also draw on the KV pool's unused reservation.
    free_bytes += kv_slack;
    if (free_bytes <= kMargin + 128 * 1024 * 1024) {
      kv->forget_handle(&handle);
      GTEST_SKIP() << "Insufficient free memory for controlled growth fallback";
    }
    auto held = std::make_unique<DeviceMemoryHold>(
        kMargin - std::min(kv_slack, kMargin));
    if (!held->held()) {
      kv->forget_handle(&handle);
      GTEST_SKIP()
          << "Cannot reserve free memory for controlled growth fallback";
    }
    const auto before = kv->metrics();
    held->top_up();
    const auto admitted =
        clone ? control->seq_clone(*owner, 2) : control->seq_new();
    ASSERT_TRUE(admitted.has_value());
    EXPECT_EQ(*admitted, 4);
    EXPECT_EQ(kv->metrics().physical_columns, fit);
    EXPECT_EQ(
        kv->metrics().column_resize_count, before.column_resize_count + 1);
    EXPECT_EQ(kv->metrics().live_sequences, 5);
    EXPECT_EQ(control->pos(*owner), 2);
    EXPECT_EQ(control->pos(*admitted), clone ? 2 : 0);
    ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
    expect_owners(clone ? 5 : 4);
    if (fit > 6) {
      // A spare column admits the next owner under the same reservation
      // without another resize.
      const auto next =
          clone ? control->seq_clone(*owner, 2) : control->seq_new();
      ASSERT_TRUE(next.has_value());
      EXPECT_EQ(*next, 5);
      EXPECT_EQ(kv->metrics().physical_columns, fit);
      EXPECT_EQ(
          kv->metrics().column_resize_count, before.column_resize_count + 1);
      EXPECT_EQ(kv->metrics().live_sequences, 6);
      EXPECT_EQ(control->pos(*next), clone ? 2 : 0);
      ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
      expect_owners(clone ? 6 : 4);
    }
    held.reset();
    kv->forget_handle(&handle);
  }
}

// A DFlash session holds an owner in a target cache and one in a draft cache,
// admitted target first. Here the two caches' columns cost the same, and both
// required widths fit, but the target's widest-fit growth leaves the draft no
// room for its required column; removing the target owner again keeps those
// columns, so every retry fails at the draft. admit_first_of_pair() holds
// what the draft needs beyond the storage the target's resize frees, so the
// target grows only as wide as the draft can then match, and the draft is
// capped at the target's width.
TEST_P(CudaColumnStorageTest, PairAdmissionReservesRequiredWidthsFirst) {
  for (const bool clone : {false, true}) {
    for (const bool limited : {false, true}) {
      SCOPED_TRACE(
          "clone=" + std::to_string(clone) +
          " limited=" + std::to_string(limited));
      // Twice make_large()'s head size, so each column is large next to the
      // idle memory the shared allocator pool may keep.
      PairSide target, draft;
      ASSERT_NO_FATAL_FAILURE(make_side(target, {2, 1 << 25}, {1, 1 << 24}, 8));
      ASSERT_NO_FATAL_FAILURE(make_side(draft, {2, 1 << 25}, {1, 1 << 24}, 8));
      ASSERT_NO_FATAL_FAILURE(seed_pair_side(target));
      ASSERT_NO_FATAL_FAILURE(seed_pair_side(draft));
      const auto forget = [&]() {
        for (PairSide* side : {&target, &draft}) {
          side->kv->forget_handle(&side->handle);
        }
      };
      const auto admit = [&](PairSide& side) {
        return clone ? side.control->seq_clone(0, 2) : side.control->seq_new();
      };
      // Admits the pair as the DFlash executor does.
      const auto admit_pair = [&]() {
        const auto target_id = limited
            ? cu::admit_first_of_pair(
                  target.kv->metrics(),
                  draft.kv->metrics(),
                  [&](int limit) { target.kv->set_max_growth_columns(limit); },
                  [&] { return admit(target); })
            : admit(target);
        if (!target_id) {
          return false;
        }
        if (limited) {
          draft.kv->set_max_growth_columns(
              static_cast<int>(target.kv->metrics().physical_columns));
        }
        if (!admit(draft)) {
          EXPECT_TRUE(target.control->seq_rm(*target_id));
          return false;
        }
        return true;
      };
      const auto expect_histories = [&](int owners) {
        for (PairSide* side : {&target, &draft}) {
          expect_pair_side(*side, owners, clone ? 2 : owners);
        }
      };
      // A third owner needs four columns, and widest-fit growth targets five.
      // A resize holds the old and the new storage, then frees the old. The
      // budget is midway between room for both caches' required growth, one
      // after the other, and room for the draft's after the target took five.
      select(target);
      const size_t r3 = large_bytes(3, true);
      const size_t r4 = large_bytes(4, true);
      const size_t r5 = large_bytes(5, true);
      const size_t low = std::max(r5, 2 * r4 - r3);
      const size_t high = r4 + r5 - r3;
      ASSERT_LT(low, high);
      const size_t budget = (low + high) / 2;
      auto held = hold_all_but(budget, {&target, &draft});
      if (!held) {
        forget();
        GTEST_SKIP() << "Cannot reserve free memory for controlled pair growth";
      }
      const std::array<PairSide*, 2> sides{&target, &draft};
      std::array<int64_t, 2> resizes{};
      for (size_t index = 0; index < sides.size(); ++index) {
        resizes[index] = sides[index]->kv->metrics().column_resize_count;
      }
      if (!limited) {
        for (int attempt = 0; attempt < 3; ++attempt) {
          SCOPED_TRACE("attempt=" + std::to_string(attempt));
          EXPECT_FALSE(admit_pair());
          EXPECT_EQ(target.kv->metrics().physical_columns, 5);
          EXPECT_EQ(draft.kv->metrics().physical_columns, 3);
          EXPECT_EQ(target.kv->metrics().live_sequences, 2);
        }
        EXPECT_EQ(target.kv->metrics().column_resize_count, resizes[0] + 1);
        held.reset();
        forget();
        continue;
      }
      ASSERT_TRUE(admit_pair());
      for (size_t index = 0; index < sides.size(); ++index) {
        const auto metrics = sides[index]->kv->metrics();
        EXPECT_EQ(metrics.physical_columns, 4);
        EXPECT_EQ(metrics.live_sequences, 3);
        EXPECT_EQ(metrics.column_resize_count, resizes[index] + 1);
      }
      expect_histories(3);
      held.reset();
      // With memory to spare, both grow widest-fit to seven columns.
      for (int owners = 4; owners <= 5; ++owners) {
        ASSERT_TRUE(admit_pair());
        for (PairSide* side : sides) {
          EXPECT_EQ(side->kv->metrics().physical_columns, 7);
          EXPECT_EQ(side->kv->metrics().live_sequences, owners);
        }
      }
      expect_histories(5);
      // With owners closed, an admission that fits the current width keeps
      // it: a limit never narrows a cache.
      for (size_t index = 0; index < sides.size(); ++index) {
        resizes[index] = sides[index]->kv->metrics().column_resize_count;
      }
      for (PairSide* side : sides) {
        ASSERT_TRUE(side->control->seq_rm(3));
        ASSERT_TRUE(side->control->seq_rm(4));
      }
      ASSERT_TRUE(admit_pair());
      for (size_t index = 0; index < sides.size(); ++index) {
        const auto metrics = sides[index]->kv->metrics();
        EXPECT_EQ(metrics.physical_columns, 7);
        EXPECT_EQ(metrics.live_sequences, 4);
        EXPECT_EQ(metrics.column_resize_count, resizes[index]);
      }
      expect_histories(4);
      forget();
    }
  }
}

// Before the draft holds storage, its admissions only record a width and
// reserve no memory. Five pairs admitted before the first forward record six
// columns in a draft limited to its required width, but nine in a widest-fit
// target. The target's first allocation, which comes first, then takes the
// widest width that fits and can leave too little for the draft's six, though
// the two required widths fit together. admit_first_of_pair() limits the
// target to its required width until both caches hold storage, so both
// record six and both first allocations fit; after that, a target whose
// storage covers the draft's growth grows widest-fit again, and the cheaper
// draft follows it in one resize.
TEST_P(CudaColumnStorageTest, PairAdmissionBeforeFirstForward) {
  for (const bool limited : {false, true}) {
    SCOPED_TRACE("limited=" + std::to_string(limited));
    // The draft's columns cost a quarter of the target's.
    PairSide target, draft;
    ASSERT_NO_FATAL_FAILURE(make_side(target, {2, 1 << 26}, {1, 1 << 25}, 8));
    ASSERT_NO_FATAL_FAILURE(make_side(draft, {2, 1 << 24}, {1, 1 << 23}, 8));
    const auto forget = [&]() {
      for (PairSide* side : {&target, &draft}) {
        side->kv->forget_handle(&side->handle);
      }
    };
    const auto admit_pair = [&](int32_t id) {
      const auto admit = [&] { return target.control->seq_new(); };
      const auto target_id = limited
          ? cu::admit_first_of_pair(
                target.kv->metrics(),
                draft.kv->metrics(),
                [&](int limit) { target.kv->set_max_growth_columns(limit); },
                admit)
          : admit();
      ASSERT_EQ(target_id.value_or(-1), id);
      draft.kv->set_max_growth_columns(
          limited ? static_cast<int>(target.kv->metrics().physical_columns)
                  : 0);
      ASSERT_EQ(draft.control->seq_new().value_or(-1), id);
    };
    for (int32_t id = 0; id < 5; ++id) {
      ASSERT_NO_FATAL_FAILURE(admit_pair(id));
    }
    EXPECT_EQ(draft.kv->metrics().physical_columns, 6);
    EXPECT_EQ(target.kv->metrics().physical_columns, limited ? 6 : 9);
    EXPECT_EQ(draft.kv->metrics().allocated_bytes, 0);
    EXPECT_EQ(target.kv->metrics().allocated_bytes, 0);
    // The budget fits both caches at six columns, and the target at seven
    // but not eight, which leaves too little for the draft's six.
    select(draft);
    const size_t d6 = large_bytes(6, true);
    select(target);
    const size_t t6 = large_bytes(6, true);
    const size_t t7 = large_bytes(7, true);
    const size_t t8 = large_bytes(8, true);
    const size_t low = std::max(t7, t6 + d6);
    const size_t high = std::min(t8, t7 + d6);
    ASSERT_LT(low, high);
    const size_t budget = (low + high) / 2;
    auto held = hold_all_but(budget, {&target, &draft});
    if (!held) {
      forget();
      GTEST_SKIP() << "Cannot reserve free memory for controlled first growth";
    }
    // The target runs first, as the DFlash executor runs it before drafting.
    ASSERT_EQ(step(*target.cache, target.handle, {0}), Error::Ok);
    if (!limited) {
      EXPECT_EQ(target.kv->metrics().physical_columns, 7);
      EXPECT_NE(step(*draft.cache, draft.handle, {0}), Error::Ok);
      EXPECT_EQ(draft.kv->metrics().allocated_bytes, 0);
      held.reset();
      forget();
      continue;
    }
    EXPECT_EQ(target.kv->metrics().physical_columns, 6);
    ASSERT_EQ(step(*draft.cache, draft.handle, {0}), Error::Ok);
    EXPECT_EQ(draft.kv->metrics().physical_columns, 6);
    EXPECT_GT(draft.kv->metrics().allocated_bytes, 0);
    for (int32_t id = 1; id < 5; ++id) {
      ASSERT_EQ(step(*target.cache, target.handle, {id}), Error::Ok);
      ASSERT_EQ(step(*draft.cache, draft.handle, {id}), Error::Ok);
    }
    held.reset();
    const auto target_resizes = target.kv->metrics().column_resize_count;
    const auto draft_resizes = draft.kv->metrics().column_resize_count;
    ASSERT_NO_FATAL_FAILURE(admit_pair(5));
    EXPECT_EQ(target.kv->metrics().physical_columns, 9);
    EXPECT_EQ(draft.kv->metrics().physical_columns, 9);
    EXPECT_EQ(target.kv->metrics().column_resize_count, target_resizes + 1);
    EXPECT_EQ(draft.kv->metrics().column_resize_count, draft_resizes + 1);
    for (PairSide* side : {&target, &draft}) {
      EXPECT_EQ(side->control->pos(0), 1);
      EXPECT_EQ(side->kv->metrics().live_sequences, 6);
    }
    forget();
  }
}

// After both caches hold storage, with memory another user takes between the
// two admissions: the draft's widest-fit growth, capped at the target's
// width, falls back short of it. A draft that cannot take even its required
// column refuses after the target was admitted; the target owner is removed
// again, the retry costs the target no new column, and it succeeds once
// memory frees up. Histories survive throughout.
TEST_P(CudaColumnStorageTest, PairedGrowthUnderPressure) {
  // The draft's columns cost half of the target's.
  PairSide target, draft;
  ASSERT_NO_FATAL_FAILURE(make_side(target, {2, 1 << 26}, {1, 1 << 25}, 8));
  ASSERT_NO_FATAL_FAILURE(make_side(draft, {2, 1 << 25}, {1, 1 << 24}, 8));
  ASSERT_NO_FATAL_FAILURE(seed_pair_side(target));
  ASSERT_NO_FATAL_FAILURE(seed_pair_side(draft));
  const auto forget = [&]() {
    for (PairSide* side : {&target, &draft}) {
      side->kv->forget_handle(&side->handle);
    }
  };
  const auto resizes = [](PairSide& side) {
    return side.kv->metrics().column_resize_count;
  };
  const auto columns = [](PairSide& side) {
    return static_cast<int>(side.kv->metrics().physical_columns);
  };
  const auto admit_target = [&]() {
    return cu::admit_first_of_pair(
        target.kv->metrics(),
        draft.kv->metrics(),
        [&](int limit) { target.kv->set_max_growth_columns(limit); },
        [&] { return target.control->seq_new(); });
  };
  const auto admit_draft = [&]() {
    draft.kv->set_max_growth_columns(columns(target));
    return draft.control->seq_new();
  };
  // Admits a pair as the DFlash executor does; false when the draft refused
  // and the target owner was removed again.
  const auto admit_pair = [&]() {
    const auto target_id = admit_target();
    EXPECT_TRUE(target_id.has_value());
    if (!target_id) {
      return false;
    }
    if (!admit_draft()) {
      EXPECT_TRUE(target.control->seq_rm(*target_id));
      return false;
    }
    return true;
  };
  // The target's storage covers the draft's growth, so both grow widest-fit
  // to five columns, the draft in one resize.
  const auto draft_resizes = resizes(draft);
  ASSERT_TRUE(admit_pair());
  EXPECT_EQ(columns(target), 5);
  EXPECT_EQ(columns(draft), 5);
  EXPECT_EQ(resizes(draft), draft_resizes + 1);
  ASSERT_TRUE(admit_pair());
  // The fifth target owner grows the target to nine columns. Memory another
  // user then takes leaves the draft room for eight of the nine.
  ASSERT_TRUE(admit_target().has_value());
  EXPECT_EQ(columns(target), 9);
  select(draft);
  const size_t d8 = large_bytes(8, true);
  const size_t d9 = large_bytes(9, true);
  {
    auto held = hold_all_but((d8 + d9) / 2, {&target, &draft});
    if (!held) {
      forget();
      GTEST_SKIP() << "Cannot reserve free memory for controlled draft growth";
    }
    const auto before = resizes(draft);
    ASSERT_EQ(admit_draft().value_or(-1), 4);
    EXPECT_EQ(columns(draft), 8);
    EXPECT_EQ(resizes(draft), before + 1);
    expect_pair_side(draft, 5, 5);
  }
  // Up to eight owners fit both caches without growth.
  for (int owner = 5; owner < 7; ++owner) {
    ASSERT_TRUE(admit_pair());
  }
  EXPECT_EQ(columns(target), 9);
  EXPECT_EQ(columns(draft), 8);
  // The eighth pair needs a ninth draft column; with less than that free, the
  // draft refuses and the target owner is removed again, every time.
  select(draft);
  const size_t d7 = large_bytes(7, true);
  {
    auto held = hold_all_but((d7 + d8) / 2, {&target, &draft});
    if (!held) {
      forget();
      GTEST_SKIP() << "Cannot reserve free memory for controlled draft growth";
    }
    const auto target_before = resizes(target);
    const auto draft_before = resizes(draft);
    for (int attempt = 0; attempt < 2; ++attempt) {
      SCOPED_TRACE("attempt=" + std::to_string(attempt));
      EXPECT_FALSE(admit_pair());
      EXPECT_EQ(columns(target), 9);
      EXPECT_EQ(columns(draft), 8);
      EXPECT_EQ(resizes(target), target_before);
      EXPECT_EQ(resizes(draft), draft_before);
      EXPECT_EQ(target.kv->metrics().live_sequences, 7);
      EXPECT_EQ(draft.kv->metrics().live_sequences, 7);
    }
    expect_pair_side(target, 7, 7);
    expect_pair_side(draft, 7, 7);
  }
  // With memory available the retry succeeds.
  ASSERT_TRUE(admit_pair());
  EXPECT_EQ(columns(target), 9);
  EXPECT_EQ(columns(draft), 9);
  expect_pair_side(target, 8, 8);
  expect_pair_side(draft, 8, 8);
  forget();
}

// Before the first forward, a cache limited to its required width records
// only that width, and keeps it when owners close.
TEST_P(CudaColumnStorageTest, GrowthLimitBeforeFirstForward) {
  auto ptr = make_small();
  ASSERT_NE(ptr, nullptr);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  kv->set_max_growth_columns(0);
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  for (int32_t id = 0; id < 3; ++id) {
    ASSERT_EQ(control->seq_new().value_or(-1), id);
  }
  // Widest-fit growth would have recorded five columns for three owners.
  EXPECT_EQ(kv->metrics().physical_columns, 4);
  ASSERT_TRUE(control->seq_rm(1));
  ASSERT_TRUE(control->seq_rm(2));
  ASSERT_EQ(control->seq_new().value_or(-1), 1);
  EXPECT_EQ(kv->metrics().physical_columns, 4);
  ASSERT_EQ(step(*ptr, handle, {0, 1}), Error::Ok);
  EXPECT_EQ(kv->metrics().physical_columns, 4);
  EXPECT_EQ(kv->metrics().column_resize_count, 0);
  EXPECT_GT(kv->metrics().allocated_bytes, 0);
  // Lifting the limit restores widest-fit growth.
  kv->set_max_growth_columns(std::numeric_limits<int>::max());
  for (int32_t id = 2; id < 4; ++id) {
    ASSERT_EQ(control->seq_new().value_or(-1), id);
  }
  EXPECT_EQ(kv->metrics().physical_columns, 7);
  kv->forget_handle(&handle);
}

// A positive growth cap bounds the width admission growth aims for, but
// never below the required width: at the cap admissions keep the width,
// past it they grow only to what they require, and lifting the cap
// restores geometric growth.
TEST_P(CudaColumnStorageTest, GrowthCapBoundsSpareButNotRequiredWidth) {
  auto ptr = make_small();
  ASSERT_NE(ptr, nullptr);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  kv->set_max_growth_columns(4);
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  // The first owner fits the initial two columns (owner plus scratch)
  // without growth; the second grows geometrically to three. The third
  // would aim for five, and the cap holds it at four, its required width.
  ASSERT_EQ(control->seq_new().value_or(-1), 0);
  EXPECT_EQ(kv->metrics().physical_columns, 2);
  ASSERT_EQ(control->seq_new().value_or(-1), 1);
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_EQ(control->seq_new().value_or(-1), 2);
  EXPECT_EQ(kv->metrics().physical_columns, 4);
  // A fourth owner requires five columns, past the cap: growth follows
  // the requirement, not the cap.
  ASSERT_EQ(control->seq_new().value_or(-1), 3);
  EXPECT_EQ(kv->metrics().physical_columns, 5);
  ASSERT_EQ(step(*ptr, handle, {0, 1, 2, 3}), Error::Ok);
  EXPECT_EQ(kv->metrics().physical_columns, 5);
  // Lifting the cap restores geometric growth (five columns aim for
  // nine on the next admission that needs another owner column).
  kv->set_max_growth_columns(std::numeric_limits<int>::max());
  ASSERT_EQ(control->seq_new().value_or(-1), 4);
  EXPECT_EQ(kv->metrics().physical_columns, 9);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, FirstAllocationFallsBackToTheWidestFit) {
  constexpr int kMaxOwners = 8;
  constexpr int kOwners = 5;
  // Five admissions before the first forward record nine columns without
  // allocating. With room for eight, the first forward allocates eight; with
  // room for six, only the required width.
  for (const int fit : {8, 6}) {
    SCOPED_TRACE("fit=" + std::to_string(fit));
    auto ptr = make_large(kMaxOwners);
    ASSERT_NE(ptr, nullptr);
    // The side buffers are allocated with the layers here, and the allocator
    // pool reserves up to 32 MiB for them.
    const size_t kMargin = large_bytes(fit, true) + 64 * 1024 * 1024;
    auto* control = ptr->as<cache::BatchControl>();
    auto* kv = ptr->as<cu::CudaKVCache>();
    auto fake = storage_container();
    auto handle = make_handle(fake);
    ASSERT_TRUE(kv->note_handle(&handle).get());
    std::vector<int32_t> owners;
    for (int count = 0; count < kOwners; ++count) {
      const auto owner = control->seq_new();
      ASSERT_TRUE(owner.has_value());
      EXPECT_EQ(*owner, count);
      owners.push_back(*owner);
    }
    ASSERT_EQ(kv->metrics().physical_columns, 9);
    ASSERT_EQ(kv->metrics().allocated_bytes, 0);
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
    const size_t kv_slack = kv_pool_slack(*kv);
    size_t free_bytes = 0, total_bytes = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
    // KV allocations also draw on the KV pool's unused reservation.
    free_bytes += kv_slack;
    if (free_bytes <= kMargin + 128 * 1024 * 1024) {
      kv->forget_handle(&handle);
      GTEST_SKIP() << "Insufficient free memory for controlled first fallback";
    }
    auto held = std::make_unique<DeviceMemoryHold>(
        kMargin - std::min(kv_slack, kMargin));
    if (!held->held()) {
      kv->forget_handle(&handle);
      GTEST_SKIP()
          << "Cannot reserve free memory for controlled first fallback";
    }
    // Every owner runs at the narrower width it was allocated at, and the
    // metadata sent to attention carries that width. Each owner holds two
    // rows, so the growth copy below reads row 1 at the fallback pitch.
    for (int round = 1; round <= 2; ++round) {
      for (const int32_t owner : owners) {
        ASSERT_EQ(step(*ptr, handle, {owner}), Error::Ok);
        EXPECT_EQ(kv->metrics().physical_columns, fit);
        EXPECT_EQ(
            read_info(fake.bound["seq_info"].data, 1)[0],
            (std::array<int32_t, 5>{0, 1, owner, round, fit}));
      }
    }
    EXPECT_EQ(kv->metrics().column_resize_count, 0);
    EXPECT_EQ(
        kv->metrics().allocated_bytes, static_cast<int64_t>(large_bytes(fit)));
    EXPECT_EQ(kv->metrics().live_sequences, kOwners);
    for (const int32_t owner : owners) {
      EXPECT_EQ(control->pos(owner), 2);
      // Owner i sits in column i.
      seed_owner(fake, fit, owner, 2);
    }
    held.reset();
    // Growth past the fallback width carries every owner's history.
    while (kv->metrics().physical_columns == fit) {
      ASSERT_TRUE(control->seq_new().has_value());
    }
    EXPECT_EQ(kv->metrics().physical_columns, 9);
    EXPECT_EQ(kv->metrics().column_resize_count, 1);
    ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
    for (const int32_t owner : owners) {
      expect_owner(fake, 9, owner, owner, 2);
    }
    // The last owner continues at the new width.
    ASSERT_TRUE(control->rewind(owners.back(), 1));
    ASSERT_EQ(step(*ptr, handle, {owners.back()}), Error::Ok);
    EXPECT_EQ(
        read_info(fake.bound["seq_info"].data, 1)[0],
        (std::array<int32_t, 5>{0, 1, owners.back(), 2, 9}));
    for (const int32_t owner : owners) {
      EXPECT_EQ(control->pos(owner), 2);
    }
    kv->forget_handle(&handle);
  }
}

// A four-field program addresses every declared column, so its first
// allocation never falls back to a narrower width: it fails, to be retried.
TEST_P(CudaColumnStorageTest, FourFieldFirstAllocationDoesNotFallBack) {
  constexpr int kMaxOwners = 8;
  auto ptr = make_large(kMaxOwners);
  ASSERT_NE(ptr, nullptr);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  auto fake = storage_container(4);
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  for (int32_t owner = 0; owner < 2; ++owner) {
    ASSERT_EQ(control->seq_new().value_or(-1), owner);
  }
  ASSERT_EQ(kv->metrics().physical_columns, kMaxOwners + 1);
  // Room for six columns and the side buffers, not for nine.
  const size_t kMargin = large_bytes(6, true) + 64 * 1024 * 1024;
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
  size_t free_bytes = 0, total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
  if (free_bytes <= kMargin + 128 * 1024 * 1024) {
    kv->forget_handle(&handle);
    GTEST_SKIP()
        << "Insufficient free memory for a controlled first allocation";
  }
  {
    DeviceMemoryHold held(kMargin);
    if (!held.held()) {
      kv->forget_handle(&handle);
      GTEST_SKIP() << "Cannot reserve free memory for a controlled first "
                      "allocation";
    }
    EXPECT_EQ(step(*ptr, handle, {0}), Error::MemoryAllocationFailed);
    EXPECT_EQ(kv->metrics().physical_columns, kMaxOwners + 1);
    EXPECT_EQ(kv->metrics().allocated_bytes, 0);
  }
  ASSERT_EQ(step(*ptr, handle, {1}), Error::Ok);
  EXPECT_EQ(kv->metrics().physical_columns, kMaxOwners + 1);
  EXPECT_EQ(
      kv->metrics().allocated_bytes,
      static_cast<int64_t>(large_bytes(kMaxOwners + 1)));
  EXPECT_EQ(
      read_info<4>(fake.bound["seq_info"].data, 1)[0],
      (std::array<int32_t, 4>{0, 1, 1, 1}));
  EXPECT_EQ(kv->metrics().column_resize_count, 0);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, FirstAllocationKeepsSparseOwnerColumns) {
  constexpr int kMaxOwners = 8;
  // Owners 0 and 4 remain of five admitted before the first forward. Two
  // owners alone need three columns, but owner 4's column and the scratch
  // column need six. With room for four, the first allocation must fail
  // rather than leave owner 4 outside the allocated width. The margin matches
  // FirstAllocationFallsBackToTheWidestFit.
  auto ptr = make_large(kMaxOwners);
  ASSERT_NE(ptr, nullptr);
  const size_t kMargin = large_bytes(4, true) + 64 * 1024 * 1024;
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  for (int count = 0; count < 5; ++count) {
    const auto owner = control->seq_new();
    ASSERT_TRUE(owner.has_value());
    EXPECT_EQ(*owner, count);
  }
  for (int32_t owner = 1; owner < 4; ++owner) {
    ASSERT_TRUE(control->seq_rm(owner));
  }
  ASSERT_EQ(kv->metrics().physical_columns, 9);
  ASSERT_EQ(kv->metrics().allocated_bytes, 0);
  ASSERT_EQ(kv->metrics().live_sequences, 2);
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
  size_t free_bytes = 0, total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
  if (free_bytes <= kMargin + 128 * 1024 * 1024) {
    kv->forget_handle(&handle);
    GTEST_SKIP() << "Insufficient free memory for controlled first fallback";
  }
  auto held = std::make_unique<DeviceMemoryHold>(kMargin);
  if (!held->held()) {
    kv->forget_handle(&handle);
    GTEST_SKIP() << "Cannot reserve free memory for controlled first fallback";
  }
  EXPECT_EQ(step(*ptr, handle, {0}), Error::MemoryAllocationFailed);
  EXPECT_EQ(kv->metrics().physical_columns, 9);
  EXPECT_EQ(kv->metrics().allocated_bytes, 0);
  EXPECT_EQ(kv->metrics().live_sequences, 2);
  EXPECT_EQ(control->pos(0), 0);
  EXPECT_EQ(control->pos(4), 0);
  held.reset();
  // Once memory is available, both owners run in their own columns.
  for (const int32_t owner : {0, 4}) {
    ASSERT_EQ(step(*ptr, handle, {owner}), Error::Ok);
    EXPECT_EQ(
        read_info(fake.bound["seq_info"].data, 1)[0],
        (std::array<int32_t, 5>{0, 1, owner, 1, 9}));
    EXPECT_EQ(control->pos(owner), 1);
  }
  EXPECT_EQ(kv->metrics().physical_columns, 9);
  EXPECT_EQ(kv->metrics().column_resize_count, 0);
  const auto admitted = control->seq_new();
  ASSERT_TRUE(admitted.has_value());
  EXPECT_EQ(*admitted, 1);
  EXPECT_EQ(kv->metrics().physical_columns, 9);
  EXPECT_EQ(kv->metrics().column_resize_count, 0);
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, DraftColumnsGrowOnAdmissionAndKeepContext) {
  constexpr int kBlock = 4;
  constexpr int kContext = 2;
  auto cache_ptr = make_draft(kBlock);
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  int old_columns = 0;
  // Five owners draft 30 of the 32 rows a step can write.
  for (const auto& [sessions, columns] :
       {std::pair{1, 2}, std::pair{2, 3}, std::pair{4, 5}, std::pair{5, 9}}) {
    const int live_rows = ids.empty() ? 0 : control->pos(ids.front());
    std::vector<int> positions;
    for (const int32_t id : ids) {
      positions.push_back(control->pos(id));
    }
    positions.resize(sessions, 0);
    std::vector<std::array<std::vector<uint16_t>, 4>> retained(ids.size());
    if (old_columns != 0) {
      seed(fake, live_rows, old_columns);
      for (size_t owner = 0; owner < retained.size(); ++owner) {
        for (size_t layer = 0; layer < 4; ++layer) {
          retained[owner][layer] = read_column(
              fake.bound[fake.internal_names[layer]].data,
              live_rows,
              old_columns,
              owner);
        }
      }
    }
    while (ids.size() < static_cast<size_t>(sessions)) {
      const auto id = control->seq_new();
      ASSERT_TRUE(id.has_value());
      ids.push_back(*id);
    }
    ASSERT_EQ(
        step(*cache_ptr, handle, draft_ids(ids, kContext, kBlock)), Error::Ok);
    const auto metrics = kv->metrics();
    EXPECT_EQ(metrics.physical_columns, columns);
    EXPECT_EQ(metrics.declared_columns, kDeclaredColumns);
    EXPECT_EQ(metrics.live_sequences, sessions);
    // Each owner's block is queried at the physical pitch, then dropped.
    const auto info = read_info(fake.bound["seq_info"].data, sessions);
    for (int owner = 0; owner < sessions; ++owner) {
      EXPECT_EQ(control->pos(ids[owner]), positions[owner] + kContext);
      EXPECT_EQ(
          info[owner],
          (std::array<int32_t, 5>{
              owner * kBlock,
              kBlock,
              owner,
              positions[owner] + kContext + kBlock,
              columns}));
    }
    for (size_t owner = 0; owner < retained.size(); ++owner) {
      for (size_t layer = 0; layer < 4; ++layer) {
        EXPECT_EQ(
            read_column(
                fake.bound[fake.internal_names[layer]].data,
                live_rows,
                columns,
                owner),
            retained[owner][layer]);
      }
    }
    old_columns = columns;
  }
  // Survivors keep their columns; a clone and a new owner take the lowest
  // free columns without growing.
  for (const int32_t id : ids) {
    if (id != ids[2] && id != ids[4]) {
      ASSERT_TRUE(control->seq_rm(id));
    }
  }
  const auto before = kv->metrics();
  const auto clone = control->seq_clone(ids[4], 2);
  const auto fresh = control->seq_new();
  ASSERT_TRUE(clone && fresh);
  EXPECT_EQ(control->pos(*clone), 2);
  EXPECT_EQ(kv->metrics().physical_columns, before.physical_columns);
  EXPECT_EQ(kv->metrics().column_resize_count, before.column_resize_count);
  ASSERT_EQ(
      step(
          *cache_ptr,
          handle,
          draft_ids({ids[2], ids[4], *clone, *fresh}, kContext, kBlock)),
      Error::Ok);
  const auto info = read_info(fake.bound["seq_info"].data, 4);
  EXPECT_EQ(info[0][2], 2);
  EXPECT_EQ(info[1][2], 4);
  EXPECT_EQ(info[2][2], 0);
  EXPECT_EQ(info[2][3], 2 + kContext + kBlock);
  EXPECT_EQ(info[3][2], 1);
  EXPECT_EQ(info[3][3], kContext + kBlock);
  for (const auto& row : info) {
    EXPECT_EQ(row[4], before.physical_columns);
  }
  kv->forget_handle(&handle);
}

TEST_F(
    CudaRuntimeColumnCacheTest,
    DraftAdmissionIsRefusedWhileABlockIsClaimed) {
  constexpr int kBlock = 4;
  auto cache_ptr = make_draft(kBlock);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto a = control->seq_new();
  ASSERT_TRUE(a.has_value());
  ASSERT_EQ(step(*cache_ptr, handle, draft_ids({*a}, 2, kBlock)), Error::Ok);
  // While a draft forward is prepared, its block rows are claimed and a
  // resize could move them: admission is refused until the commit.
  ASSERT_TRUE(control->declare_step(draft_ids({*a}, 2, kBlock)));
  ASSERT_EQ(kv->prepare_step(2 + kBlock, cudaStreamPerThread), Error::Ok);
  EXPECT_FALSE(control->seq_new().has_value());
  EXPECT_FALSE(control->seq_clone(*a, 2).has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 2);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(kv->commit_step(2 + kBlock), Error::Ok);
  EXPECT_EQ(control->pos(*a), 4);
  const auto b = control->seq_new();
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  const auto clone = control->seq_clone(*a, 4);
  ASSERT_TRUE(clone.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 5);
  EXPECT_EQ(control->pos(*clone), 4);
  ASSERT_EQ(
      step(*cache_ptr, handle, draft_ids({*a, *b, *clone}, 1, kBlock)),
      Error::Ok);
  EXPECT_EQ(control->pos(*a), 5);
  EXPECT_EQ(control->pos(*b), 1);
  EXPECT_EQ(control->pos(*clone), 5);
  // An abandoned draft forward keeps its block claimed until clear().
  ASSERT_TRUE(control->declare_step(draft_ids({*a}, 1, kBlock)));
  ASSERT_EQ(kv->prepare_step(1 + kBlock, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->abort_step(), Error::Ok);
  EXPECT_FALSE(control->seq_new().has_value());
  EXPECT_FALSE(control->seq_clone(*a, 1).has_value());
  EXPECT_EQ(
      kv->compact_columns(0, std::chrono::milliseconds{0}),
      Error::InvalidState);
  EXPECT_NE(step(*cache_ptr, handle, draft_ids({*a}, 1, kBlock)), Error::Ok);
  control->clear();
  const auto fresh = control->seq_new();
  ASSERT_TRUE(fresh.has_value());
  ASSERT_EQ(
      step(*cache_ptr, handle, draft_ids({*fresh}, 3, kBlock)), Error::Ok);
  EXPECT_EQ(control->pos(*fresh), 3);
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, DraftCloneGrowsAndCopiesWrappedRingHistory) {
  constexpr int kBlock = 4;
  auto cache_ptr = make_draft(kBlock);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto source = control->seq_new();
  ASSERT_TRUE(source.has_value());
  ASSERT_EQ(
      step(*cache_ptr, handle, draft_ids({*source}, 28, kBlock)), Error::Ok);
  ASSERT_EQ(
      step(*cache_ptr, handle, draft_ids({*source}, 12, kBlock)), Error::Ok);
  ASSERT_EQ(control->pos(*source), 40);
  // The 33-row ring has wrapped, so the clone copies all of it.
  std::array<std::vector<uint16_t>, 4> expected;
  for (size_t layer = 0; layer < 4; ++layer) {
    const int rows = layer < 2 ? 40 : 33;
    std::vector<uint16_t> values(rows * 2 * kRow);
    for (int row = 0; row < rows; ++row) {
      for (int column = 0; column < 2; ++column) {
        for (int element = 0; element < kRow; ++element) {
          values[(row * 2 + column) * kRow + element] = static_cast<uint16_t>(
              1000 * layer + 100 * row + 20 * column + element);
        }
      }
    }
    ASSERT_EQ(
        cudaMemcpy(
            fake.bound[fake.internal_names[layer]].data,
            values.data(),
            values.size() * sizeof(uint16_t),
            cudaMemcpyHostToDevice),
        cudaSuccess);
    expected[layer] =
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 2, 0);
  }
  const auto clone = control->seq_clone(*source, 40);
  ASSERT_TRUE(clone.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  for (size_t layer = 0; layer < 4; ++layer) {
    const int rows = layer < 2 ? 40 : 33;
    EXPECT_EQ(
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 3, 0),
        expected[layer]);
    EXPECT_EQ(
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 3, 1),
        expected[layer]);
  }
  ASSERT_EQ(
      step(*cache_ptr, handle, draft_ids({*clone}, 1, kBlock)), Error::Ok);
  EXPECT_EQ(control->pos(*clone), 41);
  EXPECT_EQ(
      read_info(fake.bound["seq_info"].data, 1)[0],
      (std::array<int32_t, 5>{0, kBlock, 1, 41 + kBlock, 3}));
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, DraftGrowthInvalidatesEveryGraphAndBinding) {
  constexpr int kBlock = 4;
  auto cache_ptr = make_draft(kBlock);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  // A captured static draft and the uncaptured dynamic one.
  auto first = container();
  auto second = container();
  auto captured = make_handle(first);
  auto dynamic = make_handle(second);
  ASSERT_TRUE(kv->note_handle(&captured).get());
  ASSERT_TRUE(kv->note_handle(&dynamic).get());
  const auto a = control->seq_new();
  ASSERT_TRUE(a.has_value());
  ASSERT_EQ(step(*cache_ptr, captured, draft_ids({*a}, 1, kBlock)), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&dynamic), Error::Ok);
  const int first_updates = first.updates;
  const int second_updates = second.updates;
  captured.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
  const auto b = control->seq_new();
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  EXPECT_EQ(captured.cuda_graph_state.phase, cu::CudaGraphPhase::Warmup);
  EXPECT_EQ(captured.cuda_graph_state.warmup_remaining, 1);
  ASSERT_EQ(kv->rebind_for_execute(&captured), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&dynamic), Error::Ok);
  EXPECT_EQ(first.updates, first_updates + 1);
  EXPECT_EQ(second.updates, second_updates + 1);
  EXPECT_EQ(first.bound["flat_k"].data, second.bound["flat_k"].data);
  ASSERT_EQ(
      step(*cache_ptr, captured, draft_ids({*a, *b}, 1, kBlock)), Error::Ok);
  EXPECT_EQ(read_info(first.bound["seq_info"].data, 2)[1][4], 3);
  kv->forget_handle(&captured);
  kv->forget_handle(&dynamic);
}

TEST_F(CudaRuntimeColumnCacheTest, FailedDraftAdmissionKeepsLiveOwnersUsable) {
  constexpr int kLargeDim = 1 << 23;
  auto cfg = config(/*capacity=*/4, /*initial=*/4, /*max_write=*/2);
  cfg.max_seqs = 2;
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, 1, kLargeDim}};
  geometry.dflash_block_size = 1;
  auto ptr = cu::make_cuda_batched_sequence_kv_cache(geometry, cfg);
  ASSERT_NE(ptr, nullptr);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  FakeContainer fake;
  fake.internal_names = {"flat_k", "flat_v", "seq_cols", "seq_info"};
  fake.fqns = {
      "__et_offgraph_kv_layer_0_k",
      "__et_offgraph_kv_layer_0_v",
      "__et_offgraph_kv_seq_cols",
      "__et_offgraph_kv_seq_info"};
  for (int index = 0; index < 2; ++index) {
    declare(
        fake,
        fake.fqns[index],
        slimc10::ScalarType::BFloat16,
        {1, 12, 1, kLargeDim});
  }
  declare(fake, fake.fqns[2], slimc10::ScalarType::Long, {2});
  declare(fake, fake.fqns[3], slimc10::ScalarType::Int, {4, 5});
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto owner = control->seq_new();
  ASSERT_TRUE(owner.has_value());
  ASSERT_EQ(step(*ptr, handle, draft_ids({*owner}, 1, 1)), Error::Ok);
  const auto history = iota_rows(1);
  void* old_k = fake.bound["flat_k"].data;
  ASSERT_EQ(
      cudaMemcpy(
          old_k,
          history.data(),
          history.size() * sizeof(uint16_t),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
  {
    // Three columns of four rows need 384 MiB at once; keep 32 MiB free.
    DeviceMemoryHold held(size_t{32} << 20);
    if (!held.held()) {
      kv->forget_handle(&handle);
      GTEST_SKIP() << "Cannot reserve free memory for a controlled failure";
    }
    const auto before = kv->metrics();
    const int updates = fake.updates;
    handle.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
    EXPECT_FALSE(control->seq_new().has_value());
    EXPECT_FALSE(control->seq_clone(*owner, 1).has_value());
    EXPECT_EQ(kv->metrics().physical_columns, before.physical_columns);
    EXPECT_EQ(kv->metrics().column_resize_count, before.column_resize_count);
    EXPECT_EQ(kv->metrics().allocated_bytes, before.allocated_bytes);
    EXPECT_EQ(kv->metrics().live_sequences, 1);
    EXPECT_EQ(control->pos(*owner), 1);
    EXPECT_EQ(handle.cuda_graph_state.phase, cu::CudaGraphPhase::Replay);
    ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
    EXPECT_EQ(fake.updates, updates);
    EXPECT_EQ(fake.bound["flat_k"].data, old_k);
    EXPECT_EQ(read_rows(old_k, 1), history);
    // The survivor keeps drafting at the original physical width.
    ASSERT_EQ(step(*ptr, handle, draft_ids({*owner}, 1, 1)), Error::Ok);
    EXPECT_EQ(
        read_info(fake.bound["seq_info"].data, 1)[0],
        (std::array<int32_t, 5>{0, 1, 0, 3, 2}));
    EXPECT_EQ(control->pos(*owner), 2);
  }
  const auto admitted = control->seq_new();
  ASSERT_TRUE(admitted.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_TRUE(control->seq_rm(*admitted));
  const auto clone = control->seq_clone(*owner, 2);
  ASSERT_TRUE(clone.has_value());
  EXPECT_EQ(control->pos(*clone), 2);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(read_rows(fake.bound["flat_k"].data, 1), history);
  EXPECT_EQ(
      read_rows(
          static_cast<uint16_t*>(fake.bound["flat_k"].data) + kLargeDim, 1),
      history);
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, KVAllocationReclaimsSharedAllocatorCache) {
  // Behavior test: KV growth and compaction must reach memory the shared
  // allocator pool holds idle, as AOTI intermediates leave it. It does not
  // tell the two mechanisms apart: the CUDA 13.2 driver releases that memory
  // on its own, and the KV pool's retry does so on drivers that do not.
  constexpr int kLargeDim = 1 << 23;
  constexpr int kMaxOwners = 8;
  // One physical column holds two BF16 rows of K and of V.
  constexpr size_t kColumnBytes = size_t{2} * 2 * kLargeDim * 2;
  constexpr size_t kMargin = 32 * 1024 * 1024;
  auto cfg = config(/*capacity=*/2, /*initial=*/2, /*max_write=*/1);
  cfg.max_seqs = kMaxOwners;
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, 1, kLargeDim}};
  auto ptr = cu::make_cuda_batched_sequence_kv_cache(geometry, cfg);
  ASSERT_NE(ptr, nullptr);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  FakeContainer fake;
  fake.internal_names = {"flat_k", "flat_v", "seq_cols", "seq_info"};
  fake.fqns = {
      "__et_offgraph_kv_layer_0_k",
      "__et_offgraph_kv_layer_0_v",
      "__et_offgraph_kv_seq_cols",
      "__et_offgraph_kv_seq_info"};
  for (int index = 0; index < 2; ++index) {
    declare(
        fake,
        fake.fqns[index],
        slimc10::ScalarType::BFloat16,
        {1, 2 * (kMaxOwners + 1), 1, kLargeDim});
  }
  declare(fake, fake.fqns[2], slimc10::ScalarType::Long, {1});
  declare(fake, fake.fqns[3], slimc10::ScalarType::Int, {2 * kMaxOwners, 5});
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> owners;
  for (int count = 0; count < 4; ++count) {
    const auto owner = control->seq_new();
    ASSERT_TRUE(owner.has_value());
    owners.push_back(*owner);
    ASSERT_EQ(step(*ptr, handle, {*owner}), Error::Ok);
  }
  ASSERT_EQ(kv->metrics().physical_columns, 5);
  if (kv->metrics().reserved_bytes == 0) {
    kv->forget_handle(&handle);
    GTEST_SKIP() << "CUDA memory pools are unavailable";
  }
  const auto history = iota_rows(1);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(
      cudaMemcpy(
          fake.bound["flat_k"].data,
          history.data(),
          history.size() * sizeof(uint16_t),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  // Leaves `idle` bytes cached in the shared allocator pool, as AOTI
  // intermediates do between steps, then takes all but kMargin of what the
  // driver still has free.
  auto squeeze = [&](size_t idle) -> std::unique_ptr<DeviceMemoryHold> {
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
    auto cached = ::executorch::extension::cuda::CudaAllocator::allocate_async(
        idle, device, cudaStreamPerThread);
    if (!cached.ok()) {
      return nullptr;
    }
    ::executorch::extension::cuda::CudaAllocator::deallocate_async(
        cached.get(), device, cudaStreamPerThread);
    EXPECT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
    const auto shared =
        ::executorch::extension::cuda::CudaAllocator::pool_for_device(device);
    uint64_t reserved = 0;
    EXPECT_NE(shared, nullptr);
    EXPECT_EQ(
        cudaMemPoolGetAttribute(
            shared, cudaMemPoolAttrReservedMemCurrent, &reserved),
        cudaSuccess);
    EXPECT_GE(reserved, idle);
    size_t free_bytes = 0, total_bytes = 0;
    EXPECT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
    if (free_bytes <= kMargin + 128 * 1024 * 1024) {
      return nullptr;
    }
    // Up to 96 MiB more stays free: still short of either resize below.
    auto held = std::make_unique<DeviceMemoryHold>(kMargin, size_t{96} << 20);
    return held->held() ? std::move(held) : nullptr;
  };
  {
    // Growing five columns to nine needs 576 MiB at once; only the shared
    // pool's idle 640 MiB can provide it.
    const auto held = squeeze(10 * kColumnBytes);
    if (held == nullptr) {
      kv->forget_handle(&handle);
      GTEST_SKIP() << "Cannot set up shared-pool memory pressure";
    }
    const auto admitted = control->seq_new();
    ASSERT_TRUE(admitted.has_value());
    owners.push_back(*admitted);
    EXPECT_EQ(kv->metrics().physical_columns, 9);
    ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
    EXPECT_EQ(read_rows(fake.bound["flat_k"].data, 1), history);
  }
  for (size_t index = 1; index + 1 < owners.size(); ++index) {
    ASSERT_TRUE(control->seq_rm(owners[index]));
  }
  {
    // Compacting to three columns needs 192 MiB of replacement storage, more
    // than the driver has free outside the shared pool's idle 384 MiB.
    const auto held = squeeze(6 * kColumnBytes);
    if (held == nullptr) {
      kv->forget_handle(&handle);
      GTEST_SKIP() << "Cannot set up shared-pool memory pressure";
    }
    ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
    EXPECT_EQ(kv->metrics().physical_columns, 3);
    ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
    EXPECT_EQ(read_rows(fake.bound["flat_k"].data, 1), history);
  }
  EXPECT_EQ(control->pos(owners.front()), 1);
  EXPECT_EQ(control->pos(owners.back()), 0);
  ASSERT_EQ(step(*ptr, handle, {owners.back()}), Error::Ok);
  EXPECT_EQ(control->pos(owners.back()), 1);
  kv->forget_handle(&handle);
}

TEST_P(CudaColumnStorageTest, FailedContractionPreservesSparseOwners) {
  auto ptr = make_large(/*max_seqs=*/8);
  ASSERT_NE(ptr, nullptr);
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  auto fake = storage_container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> owners;
  for (int index = 0; index < 8; ++index) {
    auto owner = control->seq_new();
    ASSERT_TRUE(owner.has_value());
    owners.push_back(*owner);
  }
  for (const auto owner : owners) {
    ASSERT_EQ(step(*ptr, handle, {owner}), Error::Ok);
  }
  ASSERT_EQ(kv->metrics().physical_columns, 9);
  void* const old_k = fake.bound["flat_k"].data;
  void* const old_ring_v = fake.bound["ring_v"].data;
  for (const int index : {5, 7}) {
    seed_owner(fake, 9, index, 1);
  }
  for (int index = 0; index < 8; ++index) {
    if (index != 5 && index != 7) {
      ASSERT_TRUE(control->seq_rm(owners[index]));
    }
  }
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  // Idle shared-pool memory, such as an earlier test leaves, would also be
  // reachable by the K/V allocations meant to fail below.
  ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
  const size_t kv_slack = replacement_slack(*kv, 9);
  size_t free_bytes = 0, total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
  // KV allocations also draw on the KV pool's unused reservation.
  free_bytes += kv_slack;
  constexpr size_t kMargin = 32 * 1024 * 1024;
  if (free_bytes <= large_bytes(9, true)) {
    kv->forget_handle(&handle);
    GTEST_SKIP()
        << "Insufficient free memory for a controlled contraction failure";
  }
  {
    // With room for four columns, even after a failed attempt, but not five,
    // a contraction keeping two spare columns fails instead of retrying below
    // the requested spare columns.
    const size_t spare_margin =
        (large_bytes(4, true) + large_bytes(5, true)) / 2;
    DeviceMemoryHold spare_hold(
        spare_margin - std::min(kv_slack, spare_margin));
    if (!spare_hold.held()) {
      kv->forget_handle(&handle);
      GTEST_SKIP() << "Cannot reserve free memory for a controlled failure";
    }
    const auto before = kv->metrics();
    EXPECT_EQ(
        kv->compact_columns(2, std::chrono::milliseconds{0}),
        Error::MemoryAllocationFailed);
    const auto failed = kv->metrics();
    EXPECT_EQ(failed.physical_columns, 9);
    EXPECT_EQ(failed.column_resize_count, before.column_resize_count);
    EXPECT_EQ(failed.allocated_bytes, before.allocated_bytes);
    if (before.reserved_bytes != 0) {
      // The attempt reserved some replacement storage before it failed, and
      // the failure gave it back rather than leaving it in the KV pool.
      EXPECT_GT(failed.peak_reserved_bytes, before.reserved_bytes);
      EXPECT_LE(failed.reserved_bytes, before.reserved_bytes);
    }
    spare_hold.release();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
  }
  const size_t kv_slack_after = replacement_slack(*kv, 9);
  auto held = std::make_unique<DeviceMemoryHold>(
      kMargin - std::min(kv_slack_after, kMargin));
  if (!held->held()) {
    kv->forget_handle(&handle);
    GTEST_SKIP() << "Cannot reserve free memory for a controlled failure";
  }
  const auto before = kv->metrics();
  const int updates = fake.updates;
  handle.cuda_graph_state.phase = cu::CudaGraphPhase::Replay;
  EXPECT_EQ(
      kv->compact_columns(0, std::chrono::milliseconds{0}),
      Error::MemoryAllocationFailed);
  EXPECT_EQ(kv->metrics().physical_columns, before.physical_columns);
  EXPECT_EQ(kv->metrics().column_resize_count, before.column_resize_count);
  EXPECT_EQ(kv->metrics().allocated_bytes, before.allocated_bytes);
  EXPECT_EQ(kv->metrics().live_sequences, 2);
  EXPECT_EQ(handle.cuda_graph_state.phase, cu::CudaGraphPhase::Replay);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(fake.updates, updates);
  EXPECT_EQ(fake.bound["flat_k"].data, old_k);
  EXPECT_EQ(fake.bound["ring_v"].data, old_ring_v);
  for (const int index : {5, 7}) {
    EXPECT_EQ(control->pos(owners[index]), 1);
    expect_owner(fake, 9, index, index, 1);
  }
  for (const int index : {5, 7}) {
    ASSERT_EQ(step(*ptr, handle, {owners[index]}), Error::Ok);
    EXPECT_EQ(
        read_info(fake.bound["seq_info"].data, 1)[0],
        (std::array<int32_t, 5>{0, 1, index, 2, 9}));
  }
  held.reset();
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  expect_owner(fake, 3, 0, 5, 1);
  expect_owner(fake, 3, 1, 7, 1);
  ASSERT_TRUE(control->rewind(owners[5], 1));
  ASSERT_TRUE(control->rewind(owners[7], 1));
  for (const int index : {5, 7}) {
    ASSERT_EQ(step(*ptr, handle, {owners[index]}), Error::Ok);
    EXPECT_EQ(
        read_info(fake.bound["seq_info"].data, 1)[0],
        (std::array<int32_t, 5>{0, 1, index == 5 ? 0 : 1, 2, 3}));
  }
  EXPECT_EQ(control->pos(owners[5]), 2);
  EXPECT_EQ(control->pos(owners[7]), 2);
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, CacheMutationsRestartQuietInterval) {
  constexpr std::chrono::milliseconds kQuiet{400};
  constexpr std::chrono::milliseconds kPastQuiet{500};
  enum class Mutation { New, Clone, Remove, Rewind, Step };
  for (const Mutation mutation :
       {Mutation::New,
        Mutation::Clone,
        Mutation::Remove,
        Mutation::Rewind,
        Mutation::Step}) {
    SCOPED_TRACE("mutation=" + std::to_string(static_cast<int>(mutation)));
    auto ptr = make();
    auto* control = ptr->as<cache::BatchControl>();
    auto* kv = ptr->as<cu::CudaKVCache>();
    auto fake = container();
    auto handle = make_handle(fake);
    ASSERT_TRUE(kv->note_handle(&handle).get());
    std::vector<int32_t> owners;
    for (int index = 0; index < 4; ++index) {
      const auto owner = control->seq_new();
      ASSERT_TRUE(owner.has_value());
      owners.push_back(*owner);
    }
    ASSERT_EQ(step(*ptr, handle, {owners[0], owners[1]}), Error::Ok);
    ASSERT_TRUE(control->seq_rm(owners[2]));
    ASSERT_TRUE(control->seq_rm(owners[3]));
    ASSERT_EQ(kv->metrics().physical_columns, 5);
    // Let the interval elapse, so only the mutation below can hold it back.
    std::this_thread::sleep_for(kPastQuiet);
    switch (mutation) {
      case Mutation::New:
        ASSERT_TRUE(control->seq_new().has_value());
        break;
      case Mutation::Clone:
        ASSERT_TRUE(control->seq_clone(owners[0], 1).has_value());
        break;
      case Mutation::Remove:
        ASSERT_TRUE(control->seq_rm(owners[1]));
        break;
      case Mutation::Rewind:
        ASSERT_TRUE(control->rewind(owners[0], 0));
        break;
      case Mutation::Step:
        ASSERT_EQ(step(*ptr, handle, {owners[0]}), Error::Ok);
        break;
    }
    ASSERT_EQ(kv->compact_columns(0, kQuiet), Error::Ok);
    EXPECT_EQ(kv->metrics().physical_columns, 5);
    std::this_thread::sleep_for(kPastQuiet);
    ASSERT_EQ(kv->compact_columns(0, kQuiet), Error::Ok);
    EXPECT_LT(kv->metrics().physical_columns, 5);
    EXPECT_EQ(kv->metrics().physical_columns, kv->metrics().live_sequences + 1);
    kv->forget_handle(&handle);
  }
}

TEST_F(CudaRuntimeColumnCacheTest, DraftCompactionMovesSparseOwnersAndRings) {
  constexpr int kBlock = 4;
  auto cache_ptr = make_draft(kBlock);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  for (int owner = 0; owner < 5; ++owner) {
    const auto id = control->seq_new();
    ASSERT_TRUE(id.has_value());
    ids.push_back(*id);
    ASSERT_EQ(step(*cache_ptr, handle, draft_ids(ids, 2, kBlock)), Error::Ok);
  }
  ASSERT_EQ(kv->metrics().physical_columns, 9);
  for (const int index : {0, 2, 3}) {
    ASSERT_TRUE(control->seq_rm(ids[index]));
  }
  const int32_t first = ids[1];
  const int32_t second = ids[4];
  // The survivors draft past the 33-row ring, so it wraps.
  for (int round = 0; round < 4; ++round) {
    ASSERT_EQ(
        step(*cache_ptr, handle, draft_ids({first, second}, 10, kBlock)),
        Error::Ok);
  }
  const int first_position = control->pos(first);
  const int second_position = control->pos(second);
  ASSERT_EQ(first_position, 48);
  ASSERT_EQ(second_position, 42);
  std::array<std::array<std::vector<uint16_t>, 4>, 2> expected;
  for (size_t layer = 0; layer < 4; ++layer) {
    const int rows = layer < 2 ? first_position : 33;
    std::vector<uint16_t> values(rows * 9 * kRow);
    for (int row = 0; row < rows; ++row) {
      for (int column = 0; column < 9; ++column) {
        for (int element = 0; element < kRow; ++element) {
          values[(row * 9 + column) * kRow + element] = static_cast<uint16_t>(
              1000 * layer + 50 * row + 5 * column + element);
        }
      }
    }
    ASSERT_EQ(
        cudaMemcpy(
            fake.bound[fake.internal_names[layer]].data,
            values.data(),
            values.size() * sizeof(uint16_t),
            cudaMemcpyHostToDevice),
        cudaSuccess);
    expected[0][layer] =
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 9, 1);
    expected[1][layer] =
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 9, 4);
  }
  // A prepared draft forward claims its block; compaction waits for it.
  ASSERT_TRUE(control->declare_step(draft_ids({first}, 1, kBlock)));
  ASSERT_EQ(kv->prepare_step(1 + kBlock, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(
      kv->compact_columns(0, std::chrono::milliseconds{0}),
      Error::InvalidState);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  ASSERT_EQ(kv->commit_step(1 + kBlock), Error::Ok);
  const auto before = kv->metrics();
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  const auto after = kv->metrics();
  EXPECT_EQ(after.physical_columns, 3);
  EXPECT_EQ(after.column_resize_count, before.column_resize_count + 1);
  EXPECT_LT(after.allocated_bytes, before.allocated_bytes);
  EXPECT_EQ(control->pos(first), first_position + 1);
  EXPECT_EQ(control->pos(second), second_position);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  // The owner already below the new scratch column stays; the other moves
  // into free column 0, so its ID (4) is no longer its column.
  for (size_t layer = 0; layer < 4; ++layer) {
    const int rows = layer < 2 ? first_position : 33;
    const int second_rows = layer < 2 ? second_position : 33;
    EXPECT_EQ(
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 3, 1),
        expected[0][layer]);
    EXPECT_EQ(
        read_column(
            fake.bound[fake.internal_names[layer]].data, second_rows, 3, 0),
        std::vector<uint16_t>(
            expected[1][layer].begin(),
            expected[1][layer].begin() + second_rows * kRow));
  }
  ASSERT_EQ(
      step(*cache_ptr, handle, draft_ids({first, second}, 1, kBlock)),
      Error::Ok);
  const auto info = read_info(fake.bound["seq_info"].data, 2);
  EXPECT_EQ(
      info[0],
      (std::array<int32_t, 5>{0, kBlock, 1, first_position + 2 + kBlock, 3}));
  EXPECT_EQ(
      info[1],
      (std::array<int32_t, 5>{
          kBlock, kBlock, 0, second_position + 1 + kBlock, 3}));
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, IdleCompactionAppliesToTheDraftCache) {
  constexpr int kBlock = 4;
  auto cache_ptr = make_draft(kBlock);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  for (int owner = 0; owner < 5; ++owner) {
    const auto id = control->seq_new();
    ASSERT_TRUE(id.has_value());
    ids.push_back(*id);
  }
  ASSERT_EQ(step(*cache_ptr, handle, draft_ids(ids, 2, kBlock)), Error::Ok);
  ASSERT_EQ(kv->metrics().physical_columns, 9);
  for (size_t index = 0; index + 1 < ids.size(); ++index) {
    ASSERT_TRUE(control->seq_rm(ids[index]));
  }
  // One live owner in nine columns is below 25% occupancy, but the cache
  // was just mutated.
  EXPECT_TRUE(cu::compact_idle_columns(*kv, std::chrono::hours{1}));
  EXPECT_EQ(kv->metrics().physical_columns, 9);
  EXPECT_TRUE(cu::compact_idle_columns(*kv, std::chrono::milliseconds{0}));
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  // Two owners in three columns are left alone.
  const auto fresh = control->seq_new();
  ASSERT_TRUE(fresh.has_value());
  const auto resizes = kv->metrics().column_resize_count;
  EXPECT_TRUE(cu::compact_idle_columns(*kv, std::chrono::milliseconds{0}));
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  EXPECT_EQ(kv->metrics().column_resize_count, resizes);
  ASSERT_EQ(
      step(*cache_ptr, handle, draft_ids({ids.back(), *fresh}, 1, kBlock)),
      Error::Ok);
  EXPECT_EQ(control->pos(ids.back()), 3);
  EXPECT_EQ(control->pos(*fresh), 1);
  kv->forget_handle(&handle);
}

TEST_F(CudaBatchedSequenceCacheTest, BuilderRejectsTooSmallDeclaration) {
  const auto geometry = flat_and_ring(kWindow);
  const auto cfg = sequence_config();
  EXPECT_EQ(
      cu::make_cuda_batched_sequence_kv_cache_for_program(
          geometry, cfg, cfg.capacity - 1),
      nullptr);

  auto limited = cfg;
  limited.capacity = kMaxWrite - 1;
  EXPECT_EQ(
      cu::make_cuda_batched_sequence_kv_cache_for_program(
          geometry, limited, limited.capacity),
      nullptr);
  EXPECT_EQ(
      cu::make_cuda_batched_sequence_kv_cache(geometry, limited), nullptr);
  EXPECT_NE(
      cu::make_cuda_batched_sequence_kv_cache_for_program(
          geometry, limited, kMaxWrite),
      nullptr);
}

TEST_F(CudaBatchedSequenceCacheTest, BuilderValidatesAndIsRegistered) {
  auto no_seqs = sequence_config();
  no_seqs.max_seqs.reset();
  EXPECT_EQ(
      cu::make_cuda_batched_sequence_kv_cache(flat_and_ring(kWindow), no_seqs),
      nullptr);
  auto no_write = sequence_config();
  no_write.max_write.reset();
  EXPECT_EQ(
      cu::make_cuda_batched_sequence_kv_cache(flat_and_ring(kWindow), no_write),
      nullptr);
  auto built = cache::CacheFactory::global().build(
      cu::kCudaBackendId,
      cache::kind::kBatchedSequence,
      flat_and_ring(kWindow),
      sequence_config());
  ASSERT_TRUE(built.ok());
  EXPECT_NE(built.get()->as<cache::BatchControl>(), nullptr);
  EXPECT_NE(built.get()->as<cu::CudaKVCache>(), nullptr);
}

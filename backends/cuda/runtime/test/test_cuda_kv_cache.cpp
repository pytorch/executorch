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
#include <executorch/backends/cuda/runtime/cuda_virtual_buffer.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/extension/llm/cache/paged_cache.h>
#include <executorch/runtime/core/evalue.h>
#include <gtest/gtest.h>
#include <array>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <numeric>
#include <random>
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
  // Layer 0 grows first and fits (4 MiB, so where the pool grows in place it
  // spans two granules and maps the second); layer 1 is sized so its growth
  // cannot be allocated on any device (tens of GB per row times tens of
  // thousands of rows), so the failure lands after one layer has already
  // grown.
  constexpr int kHugeDim = 1 << 22;
  cache::CacheGeometry geometry;
  geometry.layers = {
      {{cache::LayerPolicy::Kind::Flat, 0}, kHeads, 2 * kDim},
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
  if (cu::CudaVirtualBuffer::granularity(0) > 0) {
    EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0) % (1 << 20), 0u);
  }

  // And the cache is still usable: a step that fits runs, and a modest growth
  // succeeds.
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(1), Error::Ok);
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  // Copying growth doubles; mapping adds an eighth (nothing here, at 4 rows)
  // and layer 1's 8 MiB rows map exactly.
  EXPECT_EQ(
      kv.metrics().flat_capacity,
      cu::CudaVirtualBuffer::granularity(0) > 0 ? 5 : 8);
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
        slimc10::ScalarType::BFloat16,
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

TEST_F(CudaKVPoolTest, CompiledSizeRoundedUpBy64IsAccepted) {
  // AOTI reports constant bytes rounded up to 64 when the program also holds
  // CPU constants: a 16-byte read_len buffer reads as 64. Its serialized
  // shape still matches what the pool declares.
  cu::CudaKVPool pool(
      {{kHeads, kDim, kDeclaredRows, /*growable=*/true}},
      {{"__et_offgraph_kv_read_len", slimc10::ScalarType::Long, {2}}},
      slimc10::ScalarType::BFloat16,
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
      slimc10::ScalarType::BFloat16,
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
      slimc10::ScalarType::BFloat16,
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
      {{kHugeHeads, kHugeDim, kRows, /*growable=*/true}},
      {{"__et_offgraph_kv_side", slimc10::ScalarType::Byte, {kSideBytes}}},
      slimc10::ScalarType::BFloat16,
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

TEST_F(CudaBatchedSequenceCacheTest, PendingDFlashOwnerCanClose) {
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
  ASSERT_TRUE(control->seq_rm(*id));
  EXPECT_EQ(kv->commit_step(3), Error::Ok);
  EXPECT_EQ(control->seq_new(), id);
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

  static std::vector<std::array<int32_t, 5>> read_info(void* data, int rows) {
    std::vector<std::array<int32_t, 5>> info(rows);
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
    std::vector<uint16_t> out(rows * kRow);
    EXPECT_EQ(
        cudaMemcpy2D(
            out.data(),
            kRow * sizeof(uint16_t),
            static_cast<uint16_t*>(data) + column * kRow,
            columns * kRow * sizeof(uint16_t),
            kRow * sizeof(uint16_t),
            rows,
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    return out;
  }

  static void seed(FakeContainer& fake, int rows, int columns) {
    for (size_t layer = 0; layer < 4; ++layer) {
      std::vector<uint16_t> values(rows * columns * kRow);
      for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
          for (int element = 0; element < kRow; ++element) {
            values[(row * columns + column) * kRow + element] =
                static_cast<uint16_t>(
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

  // Distinct history for logical row `row` of the owner in `column`.
  static std::vector<uint16_t> owner_history(int column, int row) {
    std::vector<uint16_t> values = iota_rows(1);
    for (uint16_t& value : values) {
      value = static_cast<uint16_t>(value + 100 * (2 * column + row + 1));
    }
    return values;
  }

  // Logical row `row` of `column` in a flat layer `width` columns wide whose
  // rows hold `dim` elements per column.
  static uint16_t*
  logical_row(void* data, int64_t dim, int width, int column, int row) {
    return static_cast<uint16_t*>(data) +
        (static_cast<int64_t>(row) * width + column) * dim;
  }

  // Writes rows 0 and 1 of the first `owners` columns.
  static void write_history(void* data, int64_t dim, int width, int owners) {
    for (int column = 0; column < owners; ++column) {
      for (int row = 0; row < 2; ++row) {
        const auto values = owner_history(column, row);
        EXPECT_EQ(
            cudaMemcpy(
                logical_row(data, dim, width, column, row),
                values.data(),
                values.size() * sizeof(uint16_t),
                cudaMemcpyHostToDevice),
            cudaSuccess);
      }
    }
  }

  // Rows 0 and 1 of `column` hold the history written for `source`. Row 1
  // sits one pitch past row 0, so this checks the physical width.
  static void
  expect_history(void* data, int64_t dim, int width, int column, int source) {
    for (int row = 0; row < 2; ++row) {
      EXPECT_EQ(
          read_rows(logical_row(data, dim, width, column, row), 1),
          owner_history(source, row))
          << "column " << column << " row " << row;
    }
  }
};

} // namespace

TEST_F(CudaRuntimeColumnCacheTest, AdmissionWithoutGrowthKeepsSparseColumns) {
  // Owners 2 and 3 survive in columns 2 and 3 of five. An admission that needs
  // no growth copies nothing, so it must not move them onto a closed owner's
  // column.
  for (const bool clone : {false, true}) {
    SCOPED_TRACE("clone=" + std::to_string(clone));
    auto cache_ptr = make();
    ASSERT_NE(cache_ptr, nullptr);
    auto* control = cache_ptr->as<cache::BatchControl>();
    auto* kv = cache_ptr->as<cu::CudaKVCache>();
    auto fake = container();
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
    seed(fake, 1, 5);
    std::array<std::array<std::vector<uint16_t>, 4>, 5> retained;
    for (const int column : {2, 3}) {
      for (size_t layer = 0; layer < 4; ++layer) {
        retained[column][layer] = read_column(
            fake.bound[fake.internal_names[layer]].data, 1, 5, column);
      }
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
    for (const auto& [column, origin] : std::vector<std::pair<int64_t, int>>{
             {cols[0], 2}, {cols[1], 3}, {cols[2], clone ? 2 : -1}}) {
      if (origin < 0) {
        continue;
      }
      for (size_t layer = 0; layer < 4; ++layer) {
        EXPECT_EQ(
            read_column(
                fake.bound[fake.internal_names[layer]].data,
                1,
                5,
                static_cast<int>(column)),
            retained[origin][layer])
            << "layer " << layer << " column " << column;
      }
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

TEST_F(CudaRuntimeColumnCacheTest, GrowthAndSparseIdCompactionPreserveAllKV) {
  auto cache_ptr = make();
  ASSERT_NE(cache_ptr, nullptr);
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  std::vector<int32_t> ids;
  int old_columns = 0;
  for (const int sessions : {1, 2, 4, 8, 16}) {
    const int live_rows = ids.empty() ? 0 : control->pos(ids.front());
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
    ASSERT_EQ(step(*cache_ptr, handle, ids), Error::Ok);
    const auto metrics = kv->metrics();
    EXPECT_EQ(metrics.physical_columns, sessions + 1);
    EXPECT_EQ(metrics.declared_columns, kDeclaredColumns);
    EXPECT_EQ(metrics.live_sequences, sessions);
    EXPECT_EQ(control->max_seqs(), kMaxSeqs);
    EXPECT_EQ(
        fake.bound["flat_k"].sizes,
        std::vector<int64_t>({1, kCapacity * kDeclaredColumns, kHeads, kDim}));
    if (old_columns != 0) {
      for (size_t owner = 0; owner < retained.size(); ++owner) {
        for (size_t layer = 0; layer < 4; ++layer) {
          EXPECT_EQ(
              read_column(
                  fake.bound[fake.internal_names[layer]].data,
                  live_rows,
                  sessions + 1,
                  owner),
              retained[owner][layer]);
        }
      }
    }
    old_columns = sessions + 1;
  }

  // Preserve a nonzero logical ID while compacting it into physical column 0.
  const int32_t survivor = ids[5];
  const int rows = control->pos(survivor);
  seed(fake, rows, old_columns);
  std::array<std::vector<uint16_t>, 4> retained;
  for (size_t layer = 0; layer < 4; ++layer) {
    retained[layer] = read_column(
        fake.bound[fake.internal_names[layer]].data, rows, old_columns, 5);
  }
  const int position = control->pos(survivor);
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
  EXPECT_EQ(control->pos(survivor), position);
  EXPECT_LT(after.allocated_bytes, before.allocated_bytes);
  EXPECT_EQ(after.allocated_bytes * 17, before.allocated_bytes * 2);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  for (size_t layer = 0; layer < 4; ++layer) {
    EXPECT_EQ(
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 2, 0),
        retained[layer]);
  }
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
  std::vector<int32_t> info(kSegments * 5);
  ASSERT_EQ(
      cudaMemcpy(
          info.data(),
          fake.bound["seq_info"].data,
          info.size() * sizeof(int32_t),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(info[2], 0);
  EXPECT_EQ(info[3], position + 1);
  for (int row = 0; row < kSegments; ++row) {
    EXPECT_EQ(info[row * 5 + 4], 2);
  }
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, CloneAndContractionCopyWrappedRingHistory) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto source = control->seq_new();
  ASSERT_TRUE(source.has_value());
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(32, *source)), Error::Ok);
  ASSERT_EQ(
      step(*cache_ptr, handle, std::vector<int32_t>(8, *source)), Error::Ok);
  std::array<std::vector<uint16_t>, 4> expected;
  for (size_t layer = 0; layer < 4; ++layer) {
    const int rows = layer < 2 ? 40 : 33;
    std::vector<uint16_t> values(rows * 2 * kRow);
    for (int row = 0; row < rows; ++row) {
      for (int column = 0; column < 2; ++column) {
        for (int element = 0; element < kRow; ++element) {
          const uint16_t value =
              1000 * layer + 100 * row + 20 * column + element;
          values[(row * 2 + column) * kRow + element] = value;
          if (column == 0) {
            expected[layer].push_back(value);
          }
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
  }
  const auto clone = control->seq_clone(*source, 40);
  ASSERT_TRUE(clone.has_value());
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  for (size_t layer = 0; layer < 4; ++layer) {
    const int rows = layer < 2 ? 40 : 33;
    EXPECT_EQ(
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 3, 0),
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 3, 1));
  }
  ASSERT_TRUE(control->seq_rm(*source));
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  EXPECT_EQ(control->pos(*clone), 40);
  for (size_t layer = 0; layer < 4; ++layer) {
    const int rows = layer < 2 ? 40 : 33;
    EXPECT_EQ(
        read_column(fake.bound[fake.internal_names[layer]].data, rows, 2, 0),
        expected[layer]);
  }
  ASSERT_EQ(step(*cache_ptr, handle, {*clone}), Error::Ok);
  EXPECT_EQ(control->pos(*clone), 41);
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

TEST_F(
    CudaRuntimeColumnCacheTest,
    AdmissionsGrowGeometricallyAndStepsKeepWidth) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container();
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
  ASSERT_TRUE(control->declare_step({*id}));
  ASSERT_EQ(kv->prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv->commit_step(1), Error::Ok);
  EXPECT_EQ(control->pos(*id), 2);
  ASSERT_TRUE(control->seq_rm(*id));
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, FourFieldSequenceInfoIsRejected) {
  auto cache_ptr = make();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto fake = container(4);
  auto handle = make_handle(fake);
  EXPECT_EQ(kv->note_handle(&handle).error(), Error::InvalidProgram);
  kv->forget_handle(&handle);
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

TEST_F(CudaRuntimeColumnCacheTest, SameWidthCompactionKeepsMappingAndBindings) {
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
  ASSERT_TRUE(control->seq_rm(*first));
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  ASSERT_EQ(kv->metrics().physical_columns, 2);
  EXPECT_EQ(control->seq_new(), first);
  ASSERT_EQ(step(*cache_ptr, handle, {*first, *second}), Error::Ok);
  ASSERT_EQ(kv->metrics().physical_columns, 3);
  seed(fake, 2, 3);
  const auto before = read_column(fake.bound["flat_k"].data, 2, 3, 0);
  void* const pointer = fake.bound["flat_k"].data;
  const auto count = kv->metrics().column_resize_count;
  handle.cuda_graph_state.phase = cu::CudaGraphPhase::Warmup;
  handle.cuda_graph_state.warmup_remaining = 0;
  ASSERT_EQ(
      kv->compact_columns(kMaxSeqs, std::chrono::milliseconds{0}), Error::Ok);
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  EXPECT_EQ(kv->metrics().column_resize_count, count);
  EXPECT_EQ(fake.bound["flat_k"].data, pointer);
  EXPECT_EQ(handle.cuda_graph_state.phase, cu::CudaGraphPhase::Warmup);
  EXPECT_EQ(handle.cuda_graph_state.warmup_remaining, 0);
  EXPECT_EQ(read_column(pointer, 2, 3, 0), before);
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

TEST_F(CudaRuntimeColumnCacheTest, CompactionRejectsAnInflightForward) {
  auto ptr = make();
  auto* control = ptr->as<cache::BatchControl>();
  auto* kv = ptr->as<cu::CudaKVCache>();
  auto fake = container();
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

TEST_F(CudaRuntimeColumnCacheTest, GrowthInvalidatesEveryGraphAndBinding) {
  auto cache_ptr = make();
  auto* control = cache_ptr->as<cache::BatchControl>();
  auto* kv = cache_ptr->as<cu::CudaKVCache>();
  auto first = container();
  auto second = container();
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
  cu::CudaKVPool pool(
      {{kHeads, kDim, kDeclaredColumns, true},
       {1, kHugeDim, kDeclaredColumns, true}},
      {},
      slimc10::ScalarType::BFloat16,
      kDeclaredColumns,
      kDeclaredColumns,
      2);
  auto fake = flat_and_ring_container();
  for (size_t index = 0; index < 4; ++index) {
    declare(
        fake,
        fake.fqns[index],
        slimc10::ScalarType::BFloat16,
        {1,
         kDeclaredColumns,
         index < 2 ? kHeads : 1,
         index < 2 ? kDim : kHugeDim});
  }
  auto handle = make_handle(fake);
  ASSERT_TRUE(pool.note_handle(&handle).get());
  ASSERT_EQ(pool.prepare(2, 0, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(pool.bind(&handle), Error::Ok);
  const auto history = iota_rows(2);
  ASSERT_EQ(
      cudaMemcpy(
          pool.layer_data(0, false),
          history.data(),
          history.size() * sizeof(uint16_t),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  void* old_k = pool.layer_data(0, false);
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
    EXPECT_EQ(read_rows(old_k, 2), history);
  }
  ASSERT_EQ(pool.prepare(2, 1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(pool.mark_step_done(pool.stream()), Error::Ok);
  pool.forget_handle(&handle);
}

// A temporary allocation consumes only currently free memory and is released
// before recovery. No allocator policy or production fault hook is needed.
TEST_F(CudaRuntimeColumnCacheTest, FailedAdmissionKeepsLiveOwnersUsable) {
  constexpr int kLargeDim = 1 << 23;
  auto cfg = config(/*capacity=*/2, /*initial=*/2, /*max_write=*/1);
  cfg.max_seqs = 2;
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
        {1, 6, 1, kLargeDim});
  }
  declare(fake, fake.fqns[2], slimc10::ScalarType::Long, {1});
  declare(fake, fake.fqns[3], slimc10::ScalarType::Int, {4, 5});
  auto handle = make_handle(fake);
  ASSERT_TRUE(kv->note_handle(&handle).get());
  const auto owner = control->seq_new();
  ASSERT_TRUE(owner.has_value());
  ASSERT_EQ(step(*ptr, handle, {*owner}), Error::Ok);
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
  const size_t kv_slack = kv_pool_slack(*kv);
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
  EXPECT_EQ(read_rows(old_k, 1), history);
  // Continuing the survivor does not grow rows or columns and writes the
  // original physical width into the metadata sent to attention.
  ASSERT_EQ(step(*ptr, handle, {*owner}), Error::Ok);
  std::array<int32_t, 5> info;
  ASSERT_EQ(
      cudaMemcpy(
          info.data(),
          fake.bound["seq_info"].data,
          sizeof(info),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  const std::array<int32_t, 5> expected_info{0, 1, 0, 2, 2};
  EXPECT_EQ(info, expected_info);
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
  EXPECT_EQ(read_rows(fake.bound["flat_k"].data, 1), history);
  EXPECT_EQ(
      read_rows(
          static_cast<uint16_t*>(fake.bound["flat_k"].data) + kLargeDim, 1),
      history);
  kv->forget_handle(&handle);
}

TEST_F(CudaRuntimeColumnCacheTest, AdmissionRetriesAtRequiredWidth) {
  constexpr int kLargeDim = 1 << 23;
  constexpr int kMaxOwners = 8;
  // One physical column holds two BF16 rows of K and of V.
  constexpr size_t kColumnBytes = size_t{2} * 2 * kLargeDim * 2;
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
    const size_t kMargin = fit * kColumnBytes + 32 * 1024 * 1024;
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
    write_history(fake.bound["flat_k"].data, kLargeDim, 5, 4);
    // A clone of owner 0 holds its history.
    auto expect_owners = [&](int live) {
      for (int column = 0; column < live; ++column) {
        expect_history(
            fake.bound["flat_k"].data,
            kLargeDim,
            fit,
            column,
            column < 4 ? column : 0);
      }
    };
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

TEST_F(CudaRuntimeColumnCacheTest, FirstAllocationFallsBackToTheWidestFit) {
  constexpr int kLargeDim = 1 << 23;
  constexpr int kMaxOwners = 8;
  constexpr int kOwners = 5;
  // One physical column holds two BF16 rows of K and of V.
  constexpr size_t kColumnBytes = size_t{2} * 2 * kLargeDim * 2;
  // Five admissions before the first forward record nine columns without
  // allocating. With room for eight, the first forward allocates eight; with
  // room for six, only the required width.
  for (const int fit : {8, 6}) {
    SCOPED_TRACE("fit=" + std::to_string(fit));
    // The side buffers are allocated with the layers here, and the allocator
    // pool reserves up to 32 MiB for them.
    const size_t kMargin = fit * kColumnBytes + 64 * 1024 * 1024;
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
    auto read_info = [&]() {
      std::array<int32_t, 5> info;
      EXPECT_EQ(
          cudaMemcpy(
              info.data(),
              fake.bound["seq_info"].data,
              sizeof(info),
              cudaMemcpyDeviceToHost),
          cudaSuccess);
      return info;
    };
    // Every owner runs at the narrower width it was allocated at, and the
    // metadata sent to attention carries that width. Each owner holds two
    // rows, so the growth copy below reads row 1 at the fallback pitch.
    for (int round = 1; round <= 2; ++round) {
      for (const int32_t owner : owners) {
        ASSERT_EQ(step(*ptr, handle, {owner}), Error::Ok);
        EXPECT_EQ(kv->metrics().physical_columns, fit);
        const std::array<int32_t, 5> expected{0, 1, owner, round, fit};
        EXPECT_EQ(read_info(), expected);
      }
    }
    EXPECT_EQ(kv->metrics().column_resize_count, 0);
    EXPECT_EQ(
        kv->metrics().allocated_bytes,
        static_cast<int64_t>(fit * kColumnBytes));
    EXPECT_EQ(kv->metrics().live_sequences, kOwners);
    for (const int32_t owner : owners) {
      EXPECT_EQ(control->pos(owner), 2);
    }
    // Owner i sits in column i.
    write_history(fake.bound["flat_k"].data, kLargeDim, fit, kOwners);
    held.reset();
    // Growth past the fallback width carries every owner's history.
    while (kv->metrics().physical_columns == fit) {
      ASSERT_TRUE(control->seq_new().has_value());
    }
    EXPECT_EQ(kv->metrics().physical_columns, 9);
    EXPECT_EQ(kv->metrics().column_resize_count, 1);
    ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
    for (const int32_t owner : owners) {
      expect_history(fake.bound["flat_k"].data, kLargeDim, 9, owner, owner);
    }
    // The last owner continues at the new width.
    ASSERT_TRUE(control->rewind(owners.back(), 1));
    ASSERT_EQ(step(*ptr, handle, {owners.back()}), Error::Ok);
    const std::array<int32_t, 5> expected{0, 1, owners.back(), 2, 9};
    EXPECT_EQ(read_info(), expected);
    for (const int32_t owner : owners) {
      EXPECT_EQ(control->pos(owner), 2);
    }
    kv->forget_handle(&handle);
  }
}

TEST_F(CudaRuntimeColumnCacheTest, FirstAllocationKeepsSparseOwnerColumns) {
  constexpr int kLargeDim = 1 << 23;
  constexpr int kMaxOwners = 8;
  // One physical column holds two BF16 rows of K and of V.
  constexpr size_t kColumnBytes = size_t{2} * 2 * kLargeDim * 2;
  // Owners 0 and 4 remain of five admitted before the first forward. Two
  // owners alone need three columns, but owner 4's column and the scratch
  // column need six. With room for four, the first allocation must fail
  // rather than leave owner 4 outside the allocated width. The margin matches
  // FirstAllocationFallsBackToTheWidestFit.
  const size_t kMargin = 4 * kColumnBytes + 64 * 1024 * 1024;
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
    std::array<int32_t, 5> info;
    ASSERT_EQ(
        cudaMemcpy(
            info.data(),
            fake.bound["seq_info"].data,
            sizeof(info),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    const std::array<int32_t, 5> expected{0, 1, owner, 1, 9};
    EXPECT_EQ(info, expected);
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

TEST_F(CudaRuntimeColumnCacheTest, FailedContractionPreservesSparseOwners) {
  constexpr int kLargeDim = 1 << 21;
  auto cfg = config(/*capacity=*/2, /*initial=*/2, /*max_write=*/1);
  cfg.max_seqs = 8;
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
        {1, 18, 1, kLargeDim});
  }
  declare(fake, fake.fqns[2], slimc10::ScalarType::Long, {1});
  declare(fake, fake.fqns[3], slimc10::ScalarType::Int, {16, 5});
  auto handle = make_handle(fake);
  auto noted = kv->note_handle(&handle);
  ASSERT_TRUE(noted.ok()) << static_cast<int>(noted.error());
  ASSERT_TRUE(noted.get());
  std::vector<int32_t> owners;
  for (int index = 0; index < 8; ++index) {
    auto owner = control->seq_new();
    ASSERT_TRUE(owner.has_value());
    owners.push_back(*owner);
  }
  for (const auto owner : owners) {
    ASSERT_EQ(step(*ptr, handle, {owner}), Error::Ok);
  }
  auto* old_k = static_cast<uint16_t*>(fake.bound["flat_k"].data);
  auto* old_v = static_cast<uint16_t*>(fake.bound["flat_v"].data);
  std::array<std::vector<uint16_t>, 8> history_k, history_v;
  for (const int index : {5, 7}) {
    history_k[index] = iota_rows(1);
    history_v[index] = iota_rows(1);
    for (size_t element = 0; element < history_k[index].size(); ++element) {
      history_k[index][element] += 100 * index;
      history_v[index][element] += 1000 * index;
    }
    for (const auto& [base, history] :
         {std::pair{old_k, &history_k[index]},
          std::pair{old_v, &history_v[index]}}) {
      ASSERT_EQ(
          cudaMemcpy(
              base + index * size_t{kLargeDim},
              history->data(),
              history->size() * sizeof(uint16_t),
              cudaMemcpyHostToDevice),
          cudaSuccess);
    }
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
  const size_t kv_slack = kv_pool_slack(*kv);
  size_t free_bytes = 0, total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
  // KV allocations also draw on the KV pool's unused reservation.
  free_bytes += kv_slack;
  constexpr size_t kMargin = 32 * 1024 * 1024;
  if (free_bytes <= 8 * kMargin) {
    kv->forget_handle(&handle);
    GTEST_SKIP()
        << "Insufficient free memory for a controlled contraction failure";
  }
  {
    // With room for three columns (48 MiB of K+V), even after a failed
    // attempt, but not five (80 MiB), a contraction keeping two spare columns
    // fails instead of retrying below the requested spare columns.
    constexpr size_t kColumnBytes = size_t{2} * 2 * kLargeDim * 2;
    constexpr size_t kSpareMargin = 9 * kColumnBytes / 2;
    DeviceMemoryHold spare_hold(
        kSpareMargin - std::min(kv_slack, kSpareMargin));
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
      // The attempt reserved replacement K before V failed, and the failure
      // gave it back rather than leaving it in the KV pool.
      EXPECT_GT(failed.peak_reserved_bytes, before.reserved_bytes);
      EXPECT_LE(failed.reserved_bytes, before.reserved_bytes);
    }
    spare_hold.release();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ::executorch::extension::cuda::CudaAllocator::release_cached_memory(device);
  }
  // KV allocations also draw on the KV pool's unused reservation.
  const size_t kv_slack_after = kv_pool_slack(*kv);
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
  EXPECT_EQ(fake.bound["flat_v"].data, old_v);
  for (const int index : {5, 7}) {
    EXPECT_EQ(control->pos(owners[index]), 1);
    EXPECT_EQ(
        read_rows(old_k + index * size_t{kLargeDim}, 1), history_k[index]);
    EXPECT_EQ(
        read_rows(old_v + index * size_t{kLargeDim}, 1), history_v[index]);
  }
  for (const int index : {5, 7}) {
    ASSERT_EQ(step(*ptr, handle, {owners[index]}), Error::Ok);
    std::array<int32_t, 5> info{};
    ASSERT_EQ(
        cudaMemcpy(
            info.data(),
            fake.bound["seq_info"].data,
            sizeof(info),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(info, (std::array<int32_t, 5>{0, 1, index, 2, 9}));
  }
  held.reset();
  ASSERT_EQ(kv->compact_columns(0, std::chrono::milliseconds{0}), Error::Ok);
  EXPECT_EQ(kv->metrics().physical_columns, 3);
  ASSERT_EQ(kv->rebind_for_execute(&handle), Error::Ok);
  auto* compacted_k = static_cast<uint16_t*>(fake.bound["flat_k"].data);
  auto* compacted_v = static_cast<uint16_t*>(fake.bound["flat_v"].data);
  for (const int index : {5, 7}) {
    const size_t column = index == 5 ? 0 : 1;
    EXPECT_EQ(read_rows(compacted_k + column * kLargeDim, 1), history_k[index]);
    EXPECT_EQ(read_rows(compacted_v + column * kLargeDim, 1), history_v[index]);
  }
  ASSERT_TRUE(control->rewind(owners[5], 1));
  ASSERT_TRUE(control->rewind(owners[7], 1));
  for (const int index : {5, 7}) {
    ASSERT_EQ(step(*ptr, handle, {owners[index]}), Error::Ok);
    std::array<int32_t, 5> info{};
    ASSERT_EQ(
        cudaMemcpy(
            info.data(),
            fake.bound["seq_info"].data,
            sizeof(info),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(info, (std::array<int32_t, 5>{0, 1, index == 5 ? 0 : 1, 2, 3}));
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

// Layers spanning several mapping granules grow by mapping more of their
// reservation: the storage, its bindings and a captured graph all stay, and
// the rows already written are never copied.
TEST_F(CudaKVCacheTest, GrowthInPlaceKeepsBindingsAndCapturedGraphs) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  constexpr int kWideHeads = 8;
  constexpr int kWideDim = 128;
  constexpr size_t kRowBytes = kWideHeads * kWideDim * sizeof(uint16_t);
  const int64_t granule_rows = static_cast<int64_t>(granule / kRowBytes);
  const int capacity = static_cast<int>(4 * granule_rows);
  cache::CacheGeometry geometry;
  geometry.layers = {
      {{cache::LayerPolicy::Kind::Flat, 0}, kWideHeads, kWideDim}};
  auto cache_ptr =
      make_cache(geometry, config(capacity, 4, static_cast<int>(granule_rows)));
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  FakeContainer container{
      {"flat_k", "flat_v"},
      {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
      {},
      0};
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());

  // Four rows asked for, a whole granule held.
  ASSERT_EQ(kv.prepare_step(3, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(kv.metrics().flat_capacity, granule_rows);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  void* const flat_k = container.bound["flat_k"].data;
  std::vector<uint8_t> history(3 * kRowBytes);
  for (size_t index = 0; index < history.size(); ++index) {
    history[index] = static_cast<uint8_t>(index * 7 + 1);
  }
  ASSERT_EQ(
      cudaMemcpy(
          flat_k, history.data(), history.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  auto& graph = handle.cuda_graph_state;
  graph.phase = cu::CudaGraphPhase::Replay;
  void* static_input = nullptr;
  ASSERT_EQ(cudaMalloc(&static_input, 16), cudaSuccess);
  graph.static_input_ptrs = {static_input};
  graph.static_input_nbytes = {16};
  graph.static_input_sizes = {{4}};
  ASSERT_EQ(kv.commit_step(3), Error::Ok);
  ASSERT_EQ(kv.prepare_step(granule_rows - 3, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(granule_rows - 3), Error::Ok);
  EXPECT_EQ(kv.metrics().growth_count, 0);

  const int updates = container.updates;
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&handle), Error::Ok);
  const auto grown = kv.metrics();
  EXPECT_EQ(grown.growth_count, 1);
  EXPECT_EQ(grown.flat_capacity, 2 * granule_rows);
  EXPECT_EQ(
      grown.allocated_bytes,
      static_cast<int64_t>(2 * 2 * granule_rows * kRowBytes));
  EXPECT_EQ(container.updates, updates);
  EXPECT_EQ(container.bound["flat_k"].data, flat_k);
  EXPECT_EQ(graph.phase, cu::CudaGraphPhase::Replay);
  EXPECT_EQ(graph.static_input_ptrs.size(), 1);

  std::vector<uint8_t> read(history.size());
  ASSERT_EQ(
      cudaMemcpy(read.data(), flat_k, read.size(), cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(read, history);
  // The newly mapped rows are usable up to the last one held.
  auto* last = static_cast<uint8_t*>(flat_k) +
      (2 * granule_rows - 1) * static_cast<int64_t>(kRowBytes);
  ASSERT_EQ(
      cudaMemcpy(last, history.data(), kRowBytes, cudaMemcpyHostToDevice),
      cudaSuccess);
  std::vector<uint8_t> row(kRowBytes);
  ASSERT_EQ(
      cudaMemcpy(row.data(), last, kRowBytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_TRUE(std::equal(row.begin(), row.end(), history.begin()));
  ASSERT_EQ(kv.commit_step(1), Error::Ok);
  kv.forget_handle(&handle);
  EXPECT_EQ(cudaFree(static_input), cudaSuccess);
}

// A pool kept on the copying path moves its storage as it grows even where
// it could grow in place.
TEST_F(CudaKVPoolTest, CopyingGrowthCanBeChosenForLargeLayers) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  constexpr int kWideHeads = 8;
  constexpr int kWideDim = 128;
  const int64_t rows =
      static_cast<int64_t>(2 * granule / (kWideHeads * kWideDim * 2));
  for (const bool in_place : {true, false}) {
    cu::CudaKVPool pool(
        {{kWideHeads, kWideDim, rows, /*growable=*/true}},
        {},
        slimc10::ScalarType::BFloat16,
        4);
    pool.set_in_place_growth(in_place);
    FakeContainer container{
        {"k", "v"},
        {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
        {},
        0};
    for (const char* fqn :
         {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
      declare(
          container,
          fqn,
          slimc10::ScalarType::BFloat16,
          {1, rows, kWideHeads, kWideDim});
    }
    auto handle = make_handle(container);
    ASSERT_TRUE(pool.note_handle(&handle).get());
    ASSERT_EQ(pool.prepare(4, 0, cudaStreamPerThread), Error::Ok);
    EXPECT_EQ(pool.grows_in_place(), in_place);
    EXPECT_EQ(pool.rows(), in_place ? rows / 2 : 4);
    void* const k = pool.layer_data(0, false);
    ASSERT_EQ(pool.mark_step_done(cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(pool.prepare(rows, 4, cudaStreamPerThread), Error::Ok);
    EXPECT_EQ(pool.rows(), rows);
    EXPECT_EQ(pool.growth_count(), 1);
    EXPECT_EQ(pool.layer_data(0, false) == k, in_place);
    pool.forget_handle(&handle);
  }
}

// In a pool that grows in place, a growable layer within one granule is
// allocated whole and never grows; the layer spanning several granules maps
// more as the shared rows grow, and neither moves.
TEST_F(CudaKVPoolTest, SmallGrowableLayersAreHeldWholeBesideMappedOnes) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  constexpr int kWideHeads = 8;
  constexpr int kWideDim = 128;
  constexpr int64_t kWideRowBytes = kWideHeads * kWideDim * 2;
  const int64_t granule_rows = static_cast<int64_t>(granule) / kWideRowBytes;
  cu::CudaKVPool pool(
      {{kWideHeads, kWideDim, 4 * granule_rows, /*growable=*/true},
       {kHeads, kDim, kDeclaredRows, /*growable=*/true}},
      {},
      slimc10::ScalarType::BFloat16,
      4);
  FakeContainer container{
      {"wide_k", "wide_v", "small_k", "small_v"},
      {"__et_offgraph_kv_layer_0_k",
       "__et_offgraph_kv_layer_0_v",
       "__et_offgraph_kv_layer_1_k",
       "__et_offgraph_kv_layer_1_v"},
      {},
      0};
  const auto bf16 = slimc10::ScalarType::BFloat16;
  for (const char* fqn :
       {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
    declare(container, fqn, bf16, {1, 4 * granule_rows, kWideHeads, kWideDim});
  }
  for (const char* fqn :
       {"__et_offgraph_kv_layer_1_k", "__et_offgraph_kv_layer_1_v"}) {
    declare(container, fqn, bf16, {1, kDeclaredRows, kHeads, kDim});
  }
  auto handle = make_handle(container);
  ASSERT_TRUE(pool.note_handle(&handle).get());
  ASSERT_EQ(pool.prepare(4, 0, cudaStreamPerThread), Error::Ok);
  EXPECT_TRUE(pool.grows_in_place());
  EXPECT_EQ(pool.rows(), granule_rows);
  const int64_t small_bytes = 2 * kDeclaredRows * kRow * 2;
  EXPECT_EQ(
      pool.allocated_bytes(), 2 * static_cast<int64_t>(granule) + small_bytes);
  void* const wide = pool.layer_data(0, false);
  void* const small = pool.layer_data(1, true);
  ASSERT_EQ(pool.mark_step_done(cudaStreamPerThread), Error::Ok);

  ASSERT_EQ(
      pool.prepare(granule_rows + 1, granule_rows, cudaStreamPerThread),
      Error::Ok);
  EXPECT_EQ(pool.rows(), 2 * granule_rows);
  EXPECT_EQ(pool.growth_count(), 1);
  EXPECT_EQ(
      pool.allocated_bytes(), 4 * static_cast<int64_t>(granule) + small_bytes);
  EXPECT_EQ(pool.layer_data(0, false), wide);
  EXPECT_EQ(pool.layer_data(1, true), small);
  pool.forget_handle(&handle);
}

// A page pool: storage FQNs named by model layer, a [rows, H, D] declaration,
// side buffers in one block, growth toward a target with a fallback to what is
// needed, and a trim that gives back the tail without moving anything.
TEST_F(CudaKVPoolTest, PagePoolMapsAheadAndTrimsInPlace) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  constexpr int64_t kRowBytes = kRow * 2;
  const int64_t granule_rows = static_cast<int64_t>(granule) / kRowBytes;
  const int64_t declared = 8 * granule_rows;
  cu::CudaKVPool pool(
      {{kHeads, kDim, declared, /*growable=*/true, /*fqn_id=*/3}},
      {{"__et_offgraph_kv_seq_info", slimc10::ScalarType::Int, {6, 5}},
       {"__et_offgraph_kv_seq_cols", slimc10::ScalarType::Long, {3}}},
      slimc10::ScalarType::BFloat16,
      granule_rows);
  FakeContainer container{
      {"k", "v", "info", "cols"},
      {"__et_offgraph_kv_layer_3_k",
       "__et_offgraph_kv_layer_3_v",
       "__et_offgraph_kv_seq_info",
       "__et_offgraph_kv_seq_cols"},
      {},
      0};
  const auto bf16 = slimc10::ScalarType::BFloat16;
  for (const char* fqn :
       {"__et_offgraph_kv_layer_3_k", "__et_offgraph_kv_layer_3_v"}) {
    declare(container, fqn, bf16, {declared, kHeads, kDim});
  }
  declare(
      container, "__et_offgraph_kv_seq_info", slimc10::ScalarType::Int, {6, 5});
  declare(
      container, "__et_offgraph_kv_seq_cols", slimc10::ScalarType::Long, {3});
  auto handle = make_handle(container);
  ASSERT_TRUE(pool.note_handle(&handle).get());
  ASSERT_EQ(pool.validate(), Error::Ok);
  ASSERT_EQ(
      pool.ensure_rows(10, 2 * granule_rows, cudaStreamPerThread), Error::Ok);
  EXPECT_TRUE(pool.grows_in_place());
  EXPECT_EQ(pool.rows(), 2 * granule_rows);
  // One block, the second buffer aligned after the first.
  EXPECT_EQ(pool.side_buffer(0), pool.side_block());
  EXPECT_EQ(
      static_cast<uint8_t*>(pool.side_buffer(1)) -
          static_cast<uint8_t*>(pool.side_block()),
      static_cast<ptrdiff_t>(pool.side_offset(1)));
  EXPECT_EQ(pool.side_offset(1) % 256, 0u);
  ASSERT_EQ(pool.bind(&handle), Error::Ok);
  EXPECT_EQ(
      container.bound["k"].sizes,
      (std::vector<int64_t>{declared, kHeads, kDim}));
  void* const k = container.bound["k"].data;
  const int updates = container.updates;

  // Needed rows already held: a pool that maps grows ahead anyway.
  ASSERT_EQ(
      pool.ensure_rows(2 * granule_rows, 4 * granule_rows, cudaStreamPerThread),
      Error::Ok);
  EXPECT_EQ(pool.rows(), 4 * granule_rows);
  ASSERT_EQ(pool.bind(&handle), Error::Ok);
  EXPECT_EQ(container.updates, updates);
  EXPECT_EQ(pool.layer_data(0, false), k);
  // A target no device holds falls back to what is needed.
  ASSERT_EQ(
      pool.ensure_rows(5 * granule_rows, declared * 1024, cudaStreamPerThread),
      Error::Ok);
  EXPECT_GE(pool.rows(), 5 * granule_rows);
  const int64_t held = pool.allocated_bytes();
  ASSERT_EQ(pool.synchronize(true), Error::Ok);
  ASSERT_EQ(pool.trim_in_place(granule_rows), Error::Ok);
  EXPECT_LT(pool.allocated_bytes(), held);
  EXPECT_GE(pool.rows(), granule_rows);
  EXPECT_EQ(pool.layer_data(0, false), k);
  // The rows kept are still mapped and writable.
  std::vector<uint16_t> row(kRow, 7);
  ASSERT_EQ(
      cudaMemcpy(
          static_cast<uint8_t*>(k) + (granule_rows - 1) * kRowBytes,
          row.data(),
          kRowBytes,
          cudaMemcpyHostToDevice),
      cudaSuccess);
  // Growing again reuses the arena's chunks.
  ASSERT_EQ(
      pool.ensure_rows(3 * granule_rows, 3 * granule_rows, cudaStreamPerThread),
      Error::Ok);
  EXPECT_GE(pool.rows(), 3 * granule_rows);
  EXPECT_EQ(pool.layer_data(0, false), k);
  pool.forget_handle(&handle);
}

using VmmFaults = cu::CudaVirtualBuffer::FaultInjection;
VmmFaults fail_create_from(int nth) {
  VmmFaults faults;
  faults.fail_create_from = nth;
  return faults;
}
VmmFaults fail_map_from(int nth) {
  VmmFaults faults;
  faults.fail_map_from = nth;
  return faults;
}
VmmFaults fail_reserve() {
  VmmFaults faults;
  faults.fail_reserve = true;
  return faults;
}
VmmFaults fail_set_access() {
  VmmFaults faults;
  faults.fail_set_access = true;
  return faults;
}
VmmFaults no_vmm() {
  VmmFaults faults;
  faults.no_vmm = true;
  return faults;
}

// Fault injection resets itself, so a failing check cannot leak it into later
// tests.
struct InjectedFaults {
  explicit InjectedFaults(const VmmFaults& faults) {
    cu::CudaVirtualBuffer::set_fault_injection(faults);
  }
  ~InjectedFaults() {
    cu::CudaVirtualBuffer::set_fault_injection({});
  }
};

// A wide pool layer (several granules) over one flat model layer, with its
// container: what the in-place tests below grow.
struct WidePool {
  static constexpr int kWideHeads = 8;
  static constexpr int kWideDim = 128;
  static constexpr int64_t kWideRowBytes = kWideHeads * kWideDim * 2;
  int64_t granule_rows;
  int64_t declared;
  std::unique_ptr<cu::CudaKVPool> pool;
  FakeContainer container;
  cu::CudaDelegateHandle handle;

  WidePool(size_t granule, int64_t granules)
      : granule_rows(static_cast<int64_t>(granule) / kWideRowBytes),
        declared(granules * granule_rows) {
    pool = std::make_unique<cu::CudaKVPool>(
        std::vector<cu::CudaKVPool::Layer>{
            {kWideHeads, kWideDim, declared, /*growable=*/true}},
        std::vector<cu::CudaKVPool::SideBuffer>{},
        slimc10::ScalarType::BFloat16,
        4);
    container = FakeContainer{
        {"k", "v"},
        {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"},
        {},
        0};
    for (const char* fqn :
         {"__et_offgraph_kv_layer_0_k", "__et_offgraph_kv_layer_0_v"}) {
      declare(
          container,
          fqn,
          slimc10::ScalarType::BFloat16,
          {1, declared, kWideHeads, kWideDim});
    }
    handle = make_handle(container);
  }
  ~WidePool() {
    pool->forget_handle(&handle);
  }
};

// A map() that fails gives back what it took: chunks it took from the arena
// return to it, and chunks it created go back to the driver instead of
// filling the arena with memory no other allocator could then use.
TEST(CudaVirtualBufferTest, FailedMapRestoresTheArenaAndReleasesFreshChunks) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  cu::CudaVirtualBuffer::release_arena(0);
  auto keeper = cu::CudaVirtualBuffer::reserve(0, granule);
  ASSERT_TRUE(keeper.ok()); // keeps the arena alive between buffers
  {
    // One spare chunk of two granules in the arena.
    auto donor = cu::CudaVirtualBuffer::reserve(0, 2 * granule);
    ASSERT_TRUE(donor.ok());
    ASSERT_EQ(donor.get()->map(2 * granule), Error::Ok);
    donor.get()->truncate(0);
  }
  const size_t arena = cu::CudaVirtualBuffer::arena_bytes(0);
  ASSERT_EQ(arena, 2 * granule);
  auto buffer = cu::CudaVirtualBuffer::reserve(0, size_t{512} << 20);
  ASSERT_TRUE(buffer.ok());
  const size_t created = cu::CudaVirtualBuffer::chunks_created();
  const size_t released = cu::CudaVirtualBuffer::chunks_released();
  {
    // 160 MiB: the spare chunk, then 64 MiB chunks; the third creation and
    // every later one (the retry included) run out of memory.
    InjectedFaults faults(fail_create_from(3));
    bool reclaimed = false;
    cu::CudaVirtualBuffer::MapOptions options;
    options.reclaim = [&] { reclaimed = true; };
    EXPECT_EQ(
        buffer.get()->map(size_t{160} << 20, options),
        Error::MemoryAllocationFailed);
    EXPECT_TRUE(reclaimed);
  }
  EXPECT_EQ(buffer.get()->mapped_bytes(), 0u);
  EXPECT_EQ(cu::CudaVirtualBuffer::chunks_created() - created, 2u);
  EXPECT_EQ(cu::CudaVirtualBuffer::chunks_released() - released, 2u);
  EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), arena);
  // A mapping the driver refuses (not out of memory) rolls back the same way.
  {
    InjectedFaults faults(fail_map_from(2));
    EXPECT_EQ(buffer.get()->map(size_t{160} << 20), Error::Internal);
  }
  EXPECT_EQ(buffer.get()->mapped_bytes(), 0u);
  EXPECT_EQ(
      cu::CudaVirtualBuffer::chunks_created(),
      cu::CudaVirtualBuffer::chunks_released() - released + created);
  EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), arena);
  // And it still maps once the faults are gone.
  ASSERT_EQ(buffer.get()->map(4 * granule), Error::Ok);
  EXPECT_EQ(buffer.get()->mapped_bytes(), 4 * granule);
}

// A quiet map (mapping ahead) never reclaims, and refuses what the device's
// free memory cannot hold without asking the driver.
TEST(CudaVirtualBufferTest, QuietMapNeitherReclaimsNorProbes) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  cu::CudaVirtualBuffer::release_arena(0);
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
  auto buffer = cu::CudaVirtualBuffer::reserve(0, total_bytes);
  ASSERT_TRUE(buffer.ok());
  bool reclaimed = false;
  cu::CudaVirtualBuffer::MapOptions quiet;
  quiet.quiet = true;
  quiet.reclaim = [&] { reclaimed = true; };
  {
    InjectedFaults faults(VmmFaults{});
    EXPECT_EQ(
        buffer.get()->map(free_bytes + (size_t{1} << 30), quiet),
        Error::MemoryAllocationFailed);
    EXPECT_EQ(cu::CudaVirtualBuffer::create_attempts(), 0);
  }
  {
    InjectedFaults faults(fail_create_from(1));
    EXPECT_EQ(
        buffer.get()->map(4 * granule, quiet), Error::MemoryAllocationFailed);
    EXPECT_EQ(cu::CudaVirtualBuffer::create_attempts(), 1); // no retry
  }
  EXPECT_FALSE(reclaimed);
  EXPECT_EQ(buffer.get()->mapped_bytes(), 0u);
}

// The arena keeps spare chunks up to its limit and releases the rest, and it
// empties once the last buffer on the device is gone.
TEST(CudaVirtualBufferTest, ArenaHoldsUpToItsLimitAndGoesWithTheLastBuffer) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  cu::CudaVirtualBuffer::release_arena(0);
  cu::CudaVirtualBuffer::set_arena_limit(0, 2 * granule);
  {
    auto a = cu::CudaVirtualBuffer::reserve(0, 2 * granule);
    auto b = cu::CudaVirtualBuffer::reserve(0, 2 * granule);
    ASSERT_TRUE(a.ok() && b.ok());
    ASSERT_EQ(a.get()->map(2 * granule), Error::Ok);
    ASSERT_EQ(b.get()->map(2 * granule), Error::Ok);
    const size_t released = cu::CudaVirtualBuffer::chunks_released();
    a.get()->truncate(0);
    EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), 2 * granule);
    b.get()->truncate(0); // past the limit: released, not kept
    EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), 2 * granule);
    EXPECT_EQ(cu::CudaVirtualBuffer::chunks_released() - released, 1u);
    // b maps again from the arena.
    ASSERT_EQ(b.get()->map(2 * granule), Error::Ok);
    EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), 0u);
    b.get()->truncate(0);
    EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), 2 * granule);
  }
  // Both buffers gone: nothing on the device can map the spare chunk.
  EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), 0u);
  cu::CudaVirtualBuffer::set_arena_limit(
      0, cu::CudaVirtualBuffer::kDefaultArenaLimitBytes);
}

// A virtual-memory failure other than running out of memory at the first
// allocation (no address space, a refused mapping) falls back to copying
// growth instead of failing the pool; running out of memory does not.
TEST_F(CudaKVPoolTest, VirtualMemoryFailureFallsBackToCopyingGrowth) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  for (const VmmFaults& faults :
       {fail_reserve(), fail_map_from(1), fail_set_access(), no_vmm()}) {
    WidePool wide(granule, 4);
    ASSERT_TRUE(wide.pool->note_handle(&wide.handle).get());
    {
      InjectedFaults injected(faults);
      ASSERT_EQ(wide.pool->prepare(4, 0, cudaStreamPerThread), Error::Ok);
    }
    EXPECT_FALSE(wide.pool->grows_in_place());
    EXPECT_EQ(wide.pool->rows(), 4);
    ASSERT_EQ(wide.pool->mark_step_done(cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(
        wide.pool->prepare(wide.granule_rows + 1, 4, cudaStreamPerThread),
        Error::Ok);
    EXPECT_GE(wide.pool->rows(), wide.granule_rows + 1);
  }
  WidePool wide(granule, 4);
  ASSERT_TRUE(wide.pool->note_handle(&wide.handle).get());
  {
    InjectedFaults injected(fail_create_from(1));
    EXPECT_EQ(
        wide.pool->prepare(4, 0, cudaStreamPerThread),
        Error::MemoryAllocationFailed);
    EXPECT_FALSE(wide.pool->allocated());
  }
  ASSERT_EQ(wide.pool->prepare(4, 0, cudaStreamPerThread), Error::Ok);
  EXPECT_TRUE(wide.pool->grows_in_place());
}

// Mapping ahead that fails is quiet and backs off: the step still gets what it
// needs, and the next steps do not try again until memory frees up (here, a
// trim fills the arena).
TEST_F(CudaKVPoolTest, FailedMapAheadBacksOffUntilMemoryFreesUp) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  cu::CudaVirtualBuffer::release_arena(0);
  WidePool wide(granule, 16);
  ASSERT_TRUE(wide.pool->note_handle(&wide.handle).get());
  const int64_t g = wide.granule_rows;
  auto& pool = *wide.pool;
  ASSERT_EQ(pool.ensure_rows(g, g, cudaStreamPerThread), Error::Ok);
  ASSERT_TRUE(pool.grows_in_place());
  {
    // Every creation fails: the needed growth (one granule more) still fails
    // loudly, but first the quiet map ahead fails once.
    InjectedFaults injected(fail_create_from(1));
    EXPECT_EQ(pool.ensure_rows(g, 4 * g, cudaStreamPerThread), Error::Ok);
    EXPECT_EQ(pool.rows(), g);
    EXPECT_EQ(cu::CudaVirtualBuffer::create_attempts(), 1);
    // Blocked: neither a map ahead nor a needed growth's map ahead tries again.
    EXPECT_EQ(pool.ensure_rows(g, 4 * g, cudaStreamPerThread), Error::Ok);
    EXPECT_EQ(cu::CudaVirtualBuffer::create_attempts(), 1);
  }
  // A needed growth is not blocked, and takes only what it needs.
  ASSERT_EQ(pool.ensure_rows(2 * g, 8 * g, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(pool.rows(), 2 * g);
  // A trim fills the arena, which lifts the block.
  ASSERT_EQ(pool.synchronize(true), Error::Ok);
  ASSERT_EQ(pool.trim_in_place(g), Error::Ok);
  EXPECT_GT(pool.arena_bytes(), 0);
  ASSERT_EQ(pool.ensure_rows(g, 4 * g, cudaStreamPerThread), Error::Ok);
  EXPECT_EQ(pool.rows(), 4 * g);
  EXPECT_GE(pool.reserved_bytes(), pool.allocated_bytes());
  EXPECT_GE(pool.peak_reserved_bytes(), pool.reserved_bytes());
}

// Chunks created minus chunks released, process-wide: what VMM growth holds.
long long net_chunks() {
  return static_cast<long long>(cu::CudaVirtualBuffer::chunks_created()) -
      static_cast<long long>(cu::CudaVirtualBuffer::chunks_released());
}

// A quiet map ahead that maps K and then fails on V undoes K too, and the
// chunks K created go back to the driver: the arena ends as it was and no
// chunk stays held. The step still gets what it needs.
TEST_F(CudaKVPoolTest, FailedMapAheadAcrossBuffersHoldsNoNewChunks) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  cu::CudaVirtualBuffer::release_arena(0);
  WidePool wide(granule, 256);
  ASSERT_TRUE(wide.pool->note_handle(&wide.handle).get());
  const int64_t g = wide.granule_rows;
  auto& pool = *wide.pool;
  ASSERT_EQ(pool.ensure_rows(g, g, cudaStreamPerThread), Error::Ok);
  const size_t arena = cu::CudaVirtualBuffer::arena_bytes(0);
  const long long held = net_chunks();
  const int64_t allocated = pool.allocated_bytes();
  {
    // 128 granules ahead: K takes four fresh 64 MiB chunks, V's first
    // creation (the fifth) fails.
    InjectedFaults injected(fail_create_from(5));
    EXPECT_EQ(pool.ensure_rows(g, 129 * g, cudaStreamPerThread), Error::Ok);
    EXPECT_EQ(cu::CudaVirtualBuffer::create_attempts(), 5);
  }
  EXPECT_EQ(pool.rows(), g);
  EXPECT_EQ(pool.allocated_bytes(), allocated);
  EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), arena);
  EXPECT_EQ(net_chunks(), held);
}

// A growth the step needs that fails after its map ahead failed leaves nothing
// behind either: the step fails, the pool stays as it was, and every chunk
// either attempt created is released.
TEST_F(CudaKVPoolTest, FailedNeededGrowthHoldsNoNewChunks) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  cu::CudaVirtualBuffer::release_arena(0);
  WidePool wide(granule, 256);
  ASSERT_TRUE(wide.pool->note_handle(&wide.handle).get());
  const int64_t g = wide.granule_rows;
  auto& pool = *wide.pool;
  ASSERT_EQ(pool.prepare(4, 0, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(pool.mark_step_done(cudaStreamPerThread), Error::Ok);
  const int64_t rows = pool.rows();
  const long long held = net_chunks();
  {
    InjectedFaults injected(fail_create_from(5));
    EXPECT_EQ(
        pool.prepare(128 * g, 4, cudaStreamPerThread),
        Error::MemoryAllocationFailed);
  }
  EXPECT_EQ(pool.rows(), rows);
  EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), 0u);
  EXPECT_EQ(net_chunks(), held);
  ASSERT_EQ(pool.prepare(128 * g, 4, cudaStreamPerThread), Error::Ok);
  EXPECT_GE(pool.rows(), 128 * g);
}

// A first allocation that fails part way releases the chunks it created even
// while another pool keeps the device's arena alive, rather than parking them
// there.
TEST_F(CudaKVPoolTest, FailedFirstAllocationHoldsNoNewChunks) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  WidePool other(granule, 4);
  ASSERT_TRUE(other.pool->note_handle(&other.handle).get());
  ASSERT_EQ(other.pool->prepare(4, 0, cudaStreamPerThread), Error::Ok);
  ASSERT_TRUE(other.pool->grows_in_place());
  cu::CudaVirtualBuffer::release_arena(0);
  const long long held = net_chunks();
  WidePool wide(granule, 256);
  ASSERT_TRUE(wide.pool->note_handle(&wide.handle).get());
  const int64_t g = wide.granule_rows;
  {
    InjectedFaults injected(fail_create_from(5));
    EXPECT_EQ(
        wide.pool->prepare(128 * g, 0, cudaStreamPerThread),
        Error::MemoryAllocationFailed);
  }
  EXPECT_FALSE(wide.pool->allocated());
  EXPECT_EQ(cu::CudaVirtualBuffer::arena_bytes(0), 0u);
  EXPECT_EQ(net_chunks(), held);
}

// A quiet growth checks what all its buffers take against the device's free
// memory at once: K alone would fit, K and V together do not, so neither is
// mapped and the driver is never asked.
TEST_F(CudaKVPoolTest, MapAheadChecksItsWholeExtensionFirst) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  cu::CudaVirtualBuffer::release_arena(0);
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
  const int64_t granules = static_cast<int64_t>(free_bytes / granule * 3 / 5);
  WidePool wide(granule, granules);
  ASSERT_TRUE(wide.pool->note_handle(&wide.handle).get());
  const int64_t g = wide.granule_rows;
  auto& pool = *wide.pool;
  ASSERT_EQ(pool.ensure_rows(g, g, cudaStreamPerThread), Error::Ok);
  {
    InjectedFaults injected(VmmFaults{});
    EXPECT_EQ(
        pool.ensure_rows(g, granules * g, cudaStreamPerThread), Error::Ok);
    EXPECT_EQ(cu::CudaVirtualBuffer::create_attempts(), 0);
  }
  EXPECT_EQ(pool.rows(), g);
}

// After a failed map ahead, a pool whose own growth keeps the device's free
// memory down still maps ahead again within a few steps, rather than growing
// by just what each step needs from then on.
TEST_F(CudaKVPoolTest, MapAheadResumesAfterBackingOff) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  cu::CudaVirtualBuffer::release_arena(0);
  WidePool wide(granule, 64);
  ASSERT_TRUE(wide.pool->note_handle(&wide.handle).get());
  const int64_t g = wide.granule_rows;
  auto& pool = *wide.pool;
  ASSERT_EQ(pool.ensure_rows(g, g, cudaStreamPerThread), Error::Ok);
  {
    InjectedFaults injected(fail_create_from(1));
    ASSERT_EQ(pool.ensure_rows(g, 8 * g, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(pool.rows(), g);
  }
  // Each step needs a quarter granule more and asks for 8 granules ahead.
  int64_t needed = g;
  for (int step = 0; step < 16; ++step) {
    needed += g / 4;
    ASSERT_EQ(
        pool.ensure_rows(needed, needed + 8 * g, cudaStreamPerThread),
        Error::Ok);
  }
  EXPECT_GE(pool.rows(), needed + 4 * g);
}

// A pool held whole (every layer within one granule) counts only the rows it
// holds, however far past them a step asks to map ahead.
TEST_F(CudaKVPoolTest, WholePoolRowsStopAtTheDeclaredRows) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  WidePool wide(granule, 1);
  ASSERT_TRUE(wide.pool->note_handle(&wide.handle).get());
  const int64_t declared = wide.declared;
  ASSERT_EQ(
      wide.pool->ensure_rows(declared / 2, 4 * declared, cudaStreamPerThread),
      Error::Ok);
  EXPECT_FALSE(wide.pool->grows_in_place());
  EXPECT_EQ(wide.pool->rows(), declared);
  EXPECT_EQ(
      wide.pool->allocated_bytes(), 2 * declared * WidePool::kWideRowBytes);
}

// A real captured CUDA graph that reads and writes the pool's storage keeps
// replaying, at the same addresses, after the pool grows in place.
TEST_F(CudaKVPoolTest, CapturedGraphReplaysAfterGrowthInPlace) {
  const size_t granule = cu::CudaVirtualBuffer::granularity(0);
  if (granule == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  WidePool wide(granule, 8);
  auto& pool = *wide.pool;
  ASSERT_TRUE(pool.note_handle(&wide.handle).get());
  ASSERT_EQ(pool.prepare(4, 0, cudaStreamPerThread), Error::Ok);
  ASSERT_TRUE(pool.grows_in_place());
  ASSERT_EQ(pool.mark_step_done(cudaStreamPerThread), Error::Ok);
  auto* k = static_cast<uint8_t*>(pool.layer_data(0, false));
  const size_t row = WidePool::kWideRowBytes;
  void* out = nullptr;
  ASSERT_EQ(cudaMalloc(&out, row), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  // The graph writes row 1 and copies it to `out`.
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
      cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(k + row, 0x5a, row, stream), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpyAsync(out, k + row, row, cudaMemcpyDeviceToDevice, stream),
      cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  // Grow by several granules, in place.
  const int64_t rows = 5 * wide.granule_rows;
  ASSERT_EQ(pool.prepare(rows, 4, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(pool.growth_count(), 1);
  ASSERT_GE(pool.rows(), rows);
  ASSERT_EQ(pool.layer_data(0, false), k);
  ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  ASSERT_EQ(cudaMemset(k, 0, 2 * row), cudaSuccess);
  // The new rows are usable, and the graph replays over the same storage.
  ASSERT_EQ(cudaMemset(k + (rows - 1) * row, 0x33, row), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint8_t> got(row);
  ASSERT_EQ(
      cudaMemcpy(got.data(), out, row, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(got, std::vector<uint8_t>(row, 0x5a));
  ASSERT_EQ(
      cudaMemcpy(got.data(), k + (rows - 1) * row, row, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(got, std::vector<uint8_t>(row, 0x33));
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(out), cudaSuccess);
}

// Not a check: the cost of growing a sequence pool from 512 rows to 127k in
// 4096-row prefill chunks, in place and by copying, with the Muse Glimmer 30B
// geometry (52 layers of 2 KV heads, every fourth keeping its whole history
// and the rest a 2048-token window, NVFP4 and BF16 rows). A copying pool also
// drops every captured graph at each growth, which this does not count.
// Disabled, so it neither runs nor skips by default; run it with
// --gtest_also_run_disabled_tests --gtest_filter='*GrowthCostToALongContext'.
TEST_F(CudaKVPoolTest, DISABLED_GrowthCostToALongContext) {
  constexpr int kLayers = 52;
  constexpr int64_t kDeclared = 131072;
  constexpr int64_t kPrompt = 127000;
  constexpr int64_t kChunk = 4096;
  constexpr int64_t kRing = 2048 + kChunk - 1;
  struct Storage {
    const char* name;
    int64_t head_dim;
    slimc10::ScalarType dtype;
  };
  for (const Storage& storage :
       {Storage{"nvfp4", 72, slimc10::ScalarType::Byte},
        Storage{"bf16", 128, slimc10::ScalarType::BFloat16}}) {
    for (const bool in_place : {true, false}) {
      std::vector<cu::CudaKVPool::Layer> layers;
      FakeContainer container;
      for (int layer = 0; layer < kLayers; ++layer) {
        const int64_t rows = layer % 4 == 3 ? kDeclared : kRing;
        layers.push_back({kHeads, storage.head_dim, rows, /*growable=*/true});
        for (const char* suffix : {"k", "v"}) {
          const std::string fqn = cu::offgraph_kv_layer_fqn(layer, suffix);
          container.internal_names.push_back(fqn);
          container.fqns.push_back(fqn);
          declare(
              container,
              fqn,
              storage.dtype,
              {1, rows, kHeads, storage.head_dim});
        }
      }
      size_t free_before = 0;
      size_t total = 0;
      ASSERT_EQ(cudaMemGetInfo(&free_before, &total), cudaSuccess);
      size_t peak_used = 0;
      {
        cu::CudaKVPool pool(std::move(layers), {}, storage.dtype, 512);
        pool.set_in_place_growth(in_place);
        auto handle = make_handle(container);
        ASSERT_TRUE(pool.note_handle(&handle).get());
        double growth_ms = 0;
        double worst_ms = 0;
        for (int64_t start_row = 0; start_row < kPrompt; start_row += kChunk) {
          const int64_t end = std::min(start_row + kChunk, kPrompt);
          const int64_t before = pool.growth_count();
          const auto start = std::chrono::steady_clock::now();
          ASSERT_EQ(
              pool.prepare(end, start_row, cudaStreamPerThread), Error::Ok);
          ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
          const double ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
          ASSERT_EQ(pool.mark_step_done(cudaStreamPerThread), Error::Ok);
          size_t free_now = 0;
          ASSERT_EQ(cudaMemGetInfo(&free_now, &total), cudaSuccess);
          peak_used = std::max(peak_used, free_before - free_now);
          if (pool.growth_count() > before) {
            growth_ms += ms;
            worst_ms = std::max(worst_ms, ms);
          }
        }
        printf(
            "%s %s: %lld growths, %.3f ms total, %.3f ms worst, %.1f MiB held, "
            "%.1f MiB peak device use\n",
            storage.name,
            in_place ? "in place" : "copying",
            static_cast<long long>(pool.growth_count()),
            growth_ms,
            worst_ms,
            pool.allocated_bytes() / 1048576.0,
            peak_used / 1048576.0);
        pool.forget_handle(&handle);
      }
      cu::CudaVirtualBuffer::release_arena(0);
      cu::CudaAllocator::release_cached_memory(-1);
    }
  }
}

namespace {

// A paged program over one flat layer and one sliding-window layer, and the
// device side of a forward emulated from the host: each token's K/V row goes
// where the uploaded page tables say, exactly as the lowered graph addresses
// it (page_table[s][p / 64] * 64 + p % 64, the ring table at (p / 64) % Pr).
class CudaPagedCacheTest : public CudaKVCacheTest {
 protected:
  static constexpr int kPagedHeads = 8;
  static constexpr int kPagedDim = 128;
  static constexpr int kRowElems = kPagedHeads * kPagedDim;
  static constexpr int kRowBytes = kRowElems * 2;

  struct Program {
    std::shared_ptr<cache::Cache> cache;
    cache::PagedCache* paged{nullptr};
    cu::CudaKVCache* kv{nullptr};
    FakeContainer container;
    cu::CudaDelegateHandle handle;
    // The page group of each model layer.
    std::vector<cache::PageGroup> layer_groups;
  };

  static cache::CacheGeometry paged_geometry(int window, bool flat, bool ring) {
    cache::CacheGeometry geometry;
    if (flat) {
      geometry.layers.push_back(
          {{cache::LayerPolicy::Kind::Flat, 0}, kPagedHeads, kPagedDim});
    }
    if (ring) {
      geometry.layers.push_back(
          {{cache::LayerPolicy::Kind::Ring, window}, kPagedHeads, kPagedDim});
    }
    return geometry;
  }

  static cache::CacheConfig paged_config(
      int capacity,
      int max_seqs,
      int max_write,
      std::optional<int> rollback = std::nullopt) {
    cache::CacheConfig cfg = config(capacity, 64, max_write);
    cfg.max_seqs = max_seqs;
    cfg.rollback_margin = rollback;
    return cfg;
  }

  static std::unique_ptr<Program> make_program(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg,
      bool in_place = true) {
    auto program = std::make_unique<Program>();
    program->cache = cu::make_cuda_paged_kv_cache(geometry, cfg, in_place);
    if (!program->cache) {
      return nullptr;
    }
    program->paged = program->cache->as<cache::PagedStepper>() != nullptr
        ? static_cast<cache::PagedCache*>(
              program->cache->as<cache::BatchControl>())
        : nullptr;
    program->kv = program->cache->as<cu::CudaKVCache>();
    const cache::PagedShape shape = *cache::paged_shape(geometry, cfg);
    FakeContainer& container = program->container;
    const auto bf16 = slimc10::ScalarType::BFloat16;
    for (size_t layer = 0; layer < geometry.layers.size(); ++layer) {
      const auto group =
          geometry.layers[layer].policy.kind == cache::LayerPolicy::Kind::Ring
          ? cache::PageGroup::Ring
          : cache::PageGroup::Global;
      program->layer_groups.push_back(group);
      const int64_t rows = int64_t{shape.max_pages(group)} * cache::kPageTokens;
      for (const char* suffix : {"k", "v"}) {
        const std::string fqn = cu::offgraph_kv_layer_fqn(layer, suffix);
        container.internal_names.push_back(fqn);
        container.fqns.push_back(fqn);
        declare(
            container,
            fqn,
            bf16,
            {rows,
             geometry.layers[layer].n_kv_heads,
             geometry.layers[layer].head_dim});
      }
    }
    auto side = [&](const std::string& fqn,
                    slimc10::ScalarType dtype,
                    std::initializer_list<int64_t> sizes) {
      container.internal_names.push_back(fqn);
      container.fqns.push_back(fqn);
      declare(container, fqn, dtype, sizes);
    };
    side(
        "__et_offgraph_kv_seq_info",
        slimc10::ScalarType::Int,
        {2 * shape.max_seqs, 5});
    side(
        "__et_offgraph_kv_seq_cols",
        slimc10::ScalarType::Long,
        {shape.max_write});
    for (const auto group :
         {cache::PageGroup::Global, cache::PageGroup::Ring}) {
      if (shape.has(group)) {
        side(
            cu::paged_kv_table_fqn(group),
            slimc10::ScalarType::Int,
            {shape.table_rows(), shape.table_width(group)});
      }
    }
    program->handle = make_handle(container);
    return program;
  }

  static std::vector<int32_t> read_ints(void* device, size_t count) {
    std::vector<int32_t> values(count);
    EXPECT_EQ(
        cudaMemcpy(
            values.data(),
            device,
            count * sizeof(int32_t),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    return values;
  }

  static std::vector<uint16_t> row_of(int64_t value) {
    std::vector<uint16_t> row(kRowElems);
    for (int index = 0; index < kRowElems; ++index) {
      row[index] = static_cast<uint16_t>(value * 131 + index * 7 + 1);
    }
    return row;
  }

  // Where the device tables put position `p` of row `s`, per group.
  struct Tables {
    std::vector<int32_t> global;
    std::vector<int32_t> ring;
    int global_width{0};
    int ring_width{0};
    int64_t slot(cache::PageGroup group, int s, int p) const {
      const int l = p / cache::kPageTokens;
      const int32_t page = group == cache::PageGroup::Global
          ? global.at(static_cast<size_t>(s) * global_width + l)
          : ring.at(static_cast<size_t>(s) * ring_width + l % ring_width);
      return int64_t{page} * cache::kPageTokens + p % cache::kPageTokens;
    }
  };

  static Tables read_tables(Program& program) {
    const cache::PagedShape& shape = program.paged->shape();
    Tables tables;
    if (shape.has_global) {
      tables.global_width = shape.table_width(cache::PageGroup::Global);
      tables.global = read_ints(
          program.container.bound["__et_offgraph_kv_page_table_global"].data,
          static_cast<size_t>(shape.table_rows()) * tables.global_width);
    }
    if (shape.has_ring) {
      tables.ring_width = shape.table_width(cache::PageGroup::Ring);
      tables.ring = read_ints(
          program.container.bound["__et_offgraph_kv_page_table_ring"].data,
          static_cast<size_t>(shape.table_rows()) * tables.ring_width);
    }
    return tables;
  }

  static void* storage(Program& program, size_t layer, bool value) {
    return program.container
        .bound[cu::offgraph_kv_layer_fqn(layer, value ? "v" : "k")]
        .data;
  }

  // The forward: writes each declared token's row into every layer through
  // the uploaded tables. Padding rows go through the padding row.
  static void emulate_writes(
      Program& program,
      const std::vector<int32_t>& rows,
      const std::vector<int32_t>& positions,
      const std::vector<int64_t>& values,
      int width) {
    const Tables tables = read_tables(program);
    const cache::PagedShape& shape = program.paged->shape();
    const auto& layers = program.layer_groups;
    for (int t = 0; t < width; ++t) {
      const bool pad = t >= static_cast<int>(rows.size());
      const int s = pad ? shape.max_seqs : rows[t];
      const int p = pad ? 0 : positions[t];
      const auto row = row_of(pad ? -1 : values[t]);
      for (size_t layer = 0; layer < layers.size(); ++layer) {
        const int64_t slot = tables.slot(layers[layer], s, p);
        for (const bool value : {false, true}) {
          ASSERT_EQ(
              cudaMemcpy(
                  static_cast<uint8_t*>(storage(program, layer, value)) +
                      slot * kRowBytes,
                  row.data(),
                  kRowBytes,
                  cudaMemcpyHostToDevice),
              cudaSuccess);
        }
      }
    }
  }

  // Every live sequence reads back its history through the device tables:
  // all of it in the flat layer, its window in the ring layer.
  static void expect_history(
      Program& program,
      const std::map<int32_t, std::vector<int64_t>>& reference) {
    const Tables tables = read_tables(program);
    const cache::PagedShape& shape = program.paged->shape();
    const auto& layers = program.layer_groups;
    for (const auto& [id, values] : reference) {
      const int len = static_cast<int>(values.size());
      ASSERT_EQ(program.paged->pos(id), len);
      for (size_t layer = 0; layer < layers.size(); ++layer) {
        const int first = layers[layer] == cache::PageGroup::Ring
            ? std::max(0, len - shape.window + 1)
            : 0;
        for (int p = first; p < len; ++p) {
          std::vector<uint16_t> row(kRowElems);
          ASSERT_EQ(
              cudaMemcpy(
                  row.data(),
                  static_cast<uint8_t*>(storage(program, layer, true)) +
                      tables.slot(layers[layer], id, p) * kRowBytes,
                  kRowBytes,
                  cudaMemcpyDeviceToHost),
              cudaSuccess);
          ASSERT_EQ(row, row_of(values[p]))
              << "seq " << id << " layer " << layer << " position " << p;
        }
      }
    }
  }
};

} // namespace

TEST_F(CudaPagedCacheTest, BuilderValidatesAndIsRegistered) {
  EXPECT_EQ(
      cu::make_cuda_paged_kv_cache(
          paged_geometry(128, true, true), config(1024, 64, 64)),
      nullptr); // no max_seqs
  // A DFlash draft is served when the rollback margin holds its block.
  auto dflash = paged_geometry(128, true, true);
  dflash.dflash_block_size = 16;
  EXPECT_NE(
      cu::make_cuda_paged_kv_cache(dflash, paged_config(1024, 2, 64)), nullptr);
  EXPECT_EQ(
      cu::make_cuda_paged_kv_cache(dflash, paged_config(1024, 2, 64, 15)),
      nullptr);
  auto built = cache::CacheFactory::global().build(
      cu::kCudaBackendId,
      cache::kind::kBatchedPaged,
      paged_geometry(128, true, true),
      paged_config(1024, 2, 64));
  ASSERT_TRUE(built.ok());
  EXPECT_NE(built.get()->as<cache::BatchControl>(), nullptr);
  EXPECT_NE(built.get()->as<cache::PagedStepper>(), nullptr);
  EXPECT_NE(built.get()->as<cu::CudaKVCache>(), nullptr);
  // The ring pool must hold every sequence's window and rollback margin at
  // once. Pr = ceil((128 + 64 - 1) / 64) + 1 = 4; the default margin (one
  // page) needs 2 * (4 + 1) + 1 ring pages, a 128-position margin one more
  // page per sequence.
  auto declared = paged_config(1024, 2, 64);
  declared.max_pages_ring = cache::paged_ring_pool_pages(2, 4, 64);
  EXPECT_EQ(*declared.max_pages_ring, 11);
  EXPECT_NE(
      cu::make_cuda_paged_kv_cache(paged_geometry(128, true, true), declared),
      nullptr);
  declared.rollback_margin = 128;
  EXPECT_EQ(
      cu::make_cuda_paged_kv_cache(paged_geometry(128, true, true), declared),
      nullptr);
  declared.max_pages_ring = 13;
  EXPECT_NE(
      cu::make_cuda_paged_kv_cache(paged_geometry(128, true, true), declared),
      nullptr);
}

// seq_info, seq_cols and the page tables arrive together, and a forward that
// writes where they say leaves every sequence's history readable -- across
// clones that copy shared pages only when a second writer needs to, rewinds,
// a failed forward, and the ring letting go of pages behind its window.
TEST_F(CudaPagedCacheTest, StepsClonesAndRewindsKeepDeviceHistory) {
  constexpr int kWindow = 96;
  const auto geometry = paged_geometry(kWindow, true, true);
  const auto cfg = paged_config(1024, 4, 80, 40);
  compiled() = Compiled{geometry, cfg};
  auto program = make_program(geometry, cfg);
  ASSERT_NE(program, nullptr);
  auto& kv = *program->kv;
  auto& ctl = *program->cache->as<cache::BatchControl>();
  ASSERT_TRUE(kv.note_handle(&program->handle).get());

  std::map<int32_t, std::vector<int64_t>> reference;
  int64_t next_value = 1;
  std::mt19937 rng(7);
  auto step = [&](const std::vector<int32_t>& ids, int width, bool fail) {
    ASSERT_TRUE(ctl.declare_step(ids));
    std::map<int32_t, int> next;
    std::vector<int32_t> positions;
    for (const int32_t id : ids) {
      if (next.count(id) == 0) {
        next[id] = ctl.pos(id);
      }
      positions.push_back(next[id]++);
    }
    ASSERT_EQ(kv.prepare_step(width, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
    ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
    // One upload: seq_cols names each token's row, padding the padding row.
    const auto cols = [&] {
      std::vector<int64_t> values(width);
      EXPECT_EQ(
          cudaMemcpy(
              values.data(),
              program->container.bound["__et_offgraph_kv_seq_cols"].data,
              width * sizeof(int64_t),
              cudaMemcpyDeviceToHost),
          cudaSuccess);
      return values;
    }();
    for (int t = 0; t < width; ++t) {
      EXPECT_EQ(
          cols[t], t < static_cast<int>(ids.size()) ? ids[t] : 4 /*padding*/);
    }
    const auto info = read_ints(
        program->container.bound["__et_offgraph_kv_seq_info"].data, 8 * 5);
    EXPECT_EQ(info[2], ids[0]);
    EXPECT_EQ(info[4], 5); // table rows
    std::vector<int64_t> values;
    for (size_t i = 0; i < ids.size(); ++i) {
      values.push_back(next_value++);
    }
    emulate_writes(*program, ids, positions, values, width);
    if (fail) {
      ASSERT_EQ(kv.abort_step(), Error::Ok);
      return;
    }
    ASSERT_EQ(kv.commit_step(width), Error::Ok);
    for (size_t i = 0; i < ids.size(); ++i) {
      reference[ids[i]].push_back(values[i]);
    }
  };

  const auto a = ctl.seq_new();
  const auto b = ctl.seq_new();
  ASSERT_TRUE(a && b);
  reference[*a];
  reference[*b];
  step(std::vector<int32_t>(70, *a), 80, false);
  step({*b, *b, *b, *a}, 4, false);
  expect_history(*program, reference);

  // A clone shares; the source writing past the fill copies nothing.
  const auto c = ctl.seq_clone(*a, std::nullopt);
  ASSERT_TRUE(c);
  reference[*c] = reference[*a];
  const auto before = kv.metrics();
  step({*a}, 1, false);
  EXPECT_EQ(kv.metrics().cow_copies, before.cow_copies);
  // The clone writing inside the shared fill copies its page, on device.
  step({*c, *c}, 2, false);
  EXPECT_EQ(kv.metrics().cow_copies, before.cow_copies + 2);
  expect_history(*program, reference);

  // A failed forward leaves every sequence where it stood.
  step({*a, *c, *b}, 4, true);
  expect_history(*program, reference);

  // Random traffic across the ring window, with rewinds inside the margin.
  for (int round = 0; round < 40; ++round) {
    std::vector<int32_t> ids;
    for (const auto& [id, values] : reference) {
      const int count = std::uniform_int_distribution<int>(0, 25)(rng);
      if (static_cast<int>(values.size()) + count < 1000 &&
          static_cast<int>(ids.size()) + count <= 80) {
        ids.insert(ids.end(), count, id);
      }
    }
    if (!ids.empty()) {
      step(
          ids,
          round % 3 == 0 ? 80 : static_cast<int>(ids.size()),
          round % 11 == 5);
    }
    if (round % 7 == 3) {
      auto& history = reference[*b];
      const int target = std::max<int>(0, history.size() - 30);
      ASSERT_TRUE(ctl.rewind(*b, target));
      history.resize(target);
    }
    expect_history(*program, reference);
  }
  // Beyond the margin a rewind and a clone are refused -- a safe miss: every
  // sequence keeps its history and its length, and no sequence is handed out.
  int refused = 0;
  for (const auto& [id, values] : reference) {
    const int oldest = program->paged->retained_from(id);
    if (oldest < cache::kPageTokens) {
      continue;
    }
    EXPECT_FALSE(ctl.rewind(id, oldest - cache::kPageTokens));
    EXPECT_FALSE(ctl.seq_clone(id, oldest - cache::kPageTokens).has_value());
    EXPECT_EQ(ctl.pos(id), static_cast<int>(values.size()));
    ++refused;
  }
  EXPECT_GT(refused, 0);
  EXPECT_EQ(kv.metrics().live_sequences, 3);
  expect_history(*program, reference);
  // The ring kept only window + margin of pages per sequence.
  const auto metrics = kv.metrics();
  EXPECT_LT(
      program->paged->live_pages(cache::PageGroup::Ring),
      program->paged->live_pages(cache::PageGroup::Global));
  EXPECT_GT(metrics.upload_bytes_total, 0);
  EXPECT_EQ(metrics.live_sequences, 3);
  kv.forget_handle(&program->handle);
}

// The pools grow by mapping, so a graph captured before growth keeps
// replaying: no rebinding, no recapture, the same addresses.
TEST_F(CudaPagedCacheTest, GraphReplaysAcrossGrowthWithoutRecapture) {
  if (cu::CudaVirtualBuffer::granularity(0) == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  const auto geometry = paged_geometry(128, true, true);
  const auto cfg = paged_config(8192, 4, 256);
  compiled() = Compiled{geometry, cfg};
  for (const bool in_place : {true, false}) {
    auto program = make_program(geometry, cfg, in_place);
    ASSERT_NE(program, nullptr);
    auto& kv = *program->kv;
    auto& ctl = *program->cache->as<cache::BatchControl>();
    ASSERT_TRUE(kv.note_handle(&program->handle).get());
    const auto a = ctl.seq_new();
    ASSERT_TRUE(ctl.declare_step({*a}));
    ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
    ASSERT_EQ(kv.commit_step(1), Error::Ok);
    auto& graph = program->handle.cuda_graph_state;
    graph.phase = cu::CudaGraphPhase::Replay;
    void* static_input = nullptr;
    ASSERT_EQ(cudaMalloc(&static_input, 16), cudaSuccess);
    graph.static_input_ptrs = {static_input};
    graph.static_input_nbytes = {16};
    graph.static_input_sizes = {{4}};
    const int updates = program->container.updates;
    void* const k = storage(*program, 0, false);
    void* const table =
        program->container.bound["__et_offgraph_kv_page_table_global"].data;
    const auto start = kv.metrics();
    // 8000 tokens: 125 pages a group, many granules past the first mapping.
    for (int i = 0; i < 32; ++i) {
      ASSERT_TRUE(ctl.declare_step(std::vector<int32_t>(250, *a)));
      ASSERT_EQ(kv.prepare_step(256, cudaStreamPerThread), Error::Ok);
      ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
      ASSERT_EQ(kv.commit_step(256), Error::Ok);
    }
    const auto grown = kv.metrics();
    EXPECT_GT(grown.growth_count, start.growth_count);
    EXPECT_GT(grown.mapped_pages, start.mapped_pages);
    EXPECT_GE(grown.mapped_pages, grown.live_pages);
    EXPECT_EQ(
        program->container.bound["__et_offgraph_kv_page_table_global"].data,
        table);
    if (in_place) {
      EXPECT_EQ(program->container.updates, updates);
      EXPECT_EQ(storage(*program, 0, false), k);
      EXPECT_EQ(graph.phase, cu::CudaGraphPhase::Replay);
    } else {
      // Without VMM the storage moves: rebind and recapture, which releases
      // the graph's static inputs.
      EXPECT_GT(program->container.updates, updates);
      EXPECT_EQ(graph.phase, cu::CudaGraphPhase::Warmup);
      EXPECT_TRUE(graph.static_input_ptrs.empty());
    }
    kv.forget_handle(&program->handle);
    if (in_place) {
      EXPECT_EQ(cudaFree(static_input), cudaSuccess);
    }
  }
}

// Idle release unmaps the pages past the last one in use, without moving
// anything; the next growth maps them again from the arena.
TEST_F(CudaPagedCacheTest, IdleReleaseUnmapsTheFreedTail) {
  if (cu::CudaVirtualBuffer::granularity(0) == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  const auto geometry = paged_geometry(128, true, true);
  const auto cfg = paged_config(16384, 4, 512);
  compiled() = Compiled{geometry, cfg};
  auto program = make_program(geometry, cfg);
  ASSERT_NE(program, nullptr);
  auto& kv = *program->kv;
  auto& ctl = *program->cache->as<cache::BatchControl>();
  ASSERT_TRUE(kv.note_handle(&program->handle).get());
  const auto keep = ctl.seq_new();
  const auto big = ctl.seq_new();
  ASSERT_TRUE(ctl.declare_step({*keep}));
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
  ASSERT_EQ(kv.commit_step(1), Error::Ok);
  void* const k = storage(*program, 0, false);
  for (int i = 0; i < 30; ++i) {
    ASSERT_TRUE(ctl.declare_step(std::vector<int32_t>(512, *big)));
    ASSERT_EQ(kv.prepare_step(512, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.commit_step(512), Error::Ok);
  }
  const auto full = kv.metrics();
  // Quiet interval not yet over: nothing happens.
  ASSERT_EQ(kv.release_idle_memory(std::chrono::hours(1)), Error::Ok);
  EXPECT_EQ(kv.metrics().allocated_bytes, full.allocated_bytes);
  ASSERT_TRUE(ctl.seq_rm(*big));
  ASSERT_EQ(kv.release_idle_memory(std::chrono::milliseconds(0)), Error::Ok);
  const auto idle = kv.metrics();
  EXPECT_LT(idle.allocated_bytes, full.allocated_bytes * 2 / 3);
  EXPECT_LT(idle.mapped_pages, full.mapped_pages);
  EXPECT_EQ(idle.live_pages, 2);
  ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
  EXPECT_EQ(storage(*program, 0, false), k);
  // And the cache carries on, growing back into the same range.
  const auto again = ctl.seq_new();
  ASSERT_TRUE(ctl.declare_step(std::vector<int32_t>(512, *again)));
  ASSERT_EQ(kv.prepare_step(512, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(512), Error::Ok);
  EXPECT_EQ(storage(*program, 0, false), k);
  kv.forget_handle(&program->handle);
}

// A step declared wider than the program that runs it is refused before it
// is placed, so nothing is left placed and the next declaration replaces it.
TEST_F(CudaPagedCacheTest, StepWiderThanTheProgramIsRefusedBeforePlacing) {
  const auto geometry = paged_geometry(128, true, true);
  const auto cfg = paged_config(1024, 2, 64);
  compiled() = Compiled{geometry, cfg};
  auto program = make_program(geometry, cfg);
  ASSERT_NE(program, nullptr);
  auto& kv = *program->kv;
  auto& ctl = *program->cache->as<cache::BatchControl>();
  ASSERT_TRUE(kv.note_handle(&program->handle).get());
  const auto a = ctl.seq_new();
  ASSERT_TRUE(ctl.declare_step({*a, *a, *a, *a, *a}));
  EXPECT_EQ(kv.prepare_step(4, cudaStreamPerThread), Error::InvalidArgument);
  EXPECT_EQ(ctl.pos(*a), 0);
  EXPECT_EQ(program->paged->live_pages(cache::PageGroup::Global), 0);
  // Not stuck: the next declaration places and commits.
  ASSERT_TRUE(ctl.declare_step({*a, *a, *a, *a}));
  ASSERT_EQ(kv.prepare_step(4, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(4), Error::Ok);
  EXPECT_EQ(ctl.pos(*a), 4);
  kv.forget_handle(&program->handle);
}

// A DFlash draft step declares each owner's new context then its block. Only
// the blocks are queried, packed owner by owner, and commit drops them: each
// owner ends at its context, keeps its history and window, and holds no page
// past it. A step without a whole block per owner is refused before anything
// is placed, and the cache stays usable.
// Prefix capture on device: a prompt that retains its history leaves a
// snapshot that a request sharing only part of it clones max_write - 1
// positions back, reading the right rows through the device tables; the hit
// writing into the shared partial page copies it on device and leaves the
// snapshot's rows as they were. The same match on a prompt that did not
// retain is refused, and removing the sequences gives every page back.
TEST_F(CudaPagedCacheTest, RetainedPromptSnapshotServesShorterMatches) {
  constexpr int kWindow = 96;
  constexpr int kWrite = 80;
  constexpr int kMargin = 16;
  const auto geometry = paged_geometry(kWindow, true, true);
  const auto cfg = paged_config(2048, 5, kWrite, kMargin);
  compiled() = Compiled{geometry, cfg};
  auto program = make_program(geometry, cfg);
  ASSERT_NE(program, nullptr);
  auto& kv = *program->kv;
  auto& ctl = *program->cache->as<cache::BatchControl>();
  ASSERT_TRUE(kv.note_handle(&program->handle).get());
  std::map<int32_t, std::vector<int64_t>> reference;
  int64_t next_value = 1;
  auto step = [&](const std::vector<int32_t>& ids) {
    ASSERT_TRUE(ctl.declare_step(ids));
    std::map<int32_t, int> next;
    std::vector<int32_t> positions;
    std::vector<int64_t> values;
    for (const int32_t id : ids) {
      if (next.count(id) == 0) {
        next[id] = ctl.pos(id);
      }
      positions.push_back(next[id]++);
      values.push_back(next_value++);
    }
    const int width = static_cast<int>(ids.size());
    ASSERT_EQ(kv.prepare_step(width, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
    emulate_writes(*program, ids, positions, values, width);
    ASSERT_EQ(kv.commit_step(width), Error::Ok);
    for (size_t i = 0; i < ids.size(); ++i) {
      reference[ids[i]].push_back(values[i]);
    }
  };
  const auto retained = ctl.seq_new();
  const auto plain = ctl.seq_new();
  ASSERT_TRUE(retained && plain);
  ctl.retain_history(*retained, true);
  for (int i = 0; i < 10; ++i) {
    step(std::vector<int32_t>(64, *retained));
    step(std::vector<int32_t>(64, *plain));
  }
  const int len = 640;
  const auto snapshot = ctl.seq_clone(*retained, std::nullopt);
  ASSERT_TRUE(snapshot);
  reference[*snapshot] = reference[*retained];
  ctl.retain_history(*retained, false);
  const int match = len - (kWrite - 1);
  EXPECT_FALSE(ctl.seq_clone(*plain, match).has_value());
  const auto hit = ctl.seq_clone(*snapshot, match);
  ASSERT_TRUE(hit);
  reference[*hit].assign(
      reference[*snapshot].begin(), reference[*snapshot].begin() + match);
  // Tables reach the device with the next step's upload.
  const auto copies = kv.metrics().cow_copies;
  step({*hit, *hit});
  EXPECT_GT(kv.metrics().cow_copies, copies);
  expect_history(*program, reference);
  // The source decodes on with its own margin only.
  step({*retained});
  EXPECT_EQ(
      ctl.retained_from(*retained),
      (len + 1 - kWindow + 1 - kMargin) / cache::kPageTokens *
              cache::kPageTokens +
          kWindow - 1);
  for (const auto id : {*hit, *snapshot, *retained, *plain}) {
    ASSERT_TRUE(ctl.seq_rm(id));
  }
  EXPECT_EQ(kv.metrics().live_pages, 0);
  kv.forget_handle(&program->handle);
}

// The same for a DFlash draft cache: a retaining owner's context, drafted
// block by block, is snapshotted and cloned at a shorter match, and the clone
// reads its history back through the draft's tables.
TEST_F(CudaPagedCacheTest, RetainedDraftSnapshotServesShorterMatches) {
  constexpr int kBlock = 16;
  constexpr int kWindow = 96;
  auto geometry = paged_geometry(kWindow, true, true);
  geometry.dflash_block_size = kBlock;
  const auto cfg = paged_config(2048, 3, 96, kBlock);
  compiled() = Compiled{geometry, cfg};
  auto program = make_program(geometry, cfg);
  ASSERT_NE(program, nullptr);
  auto& kv = *program->kv;
  auto& ctl = *program->cache->as<cache::BatchControl>();
  ASSERT_TRUE(kv.note_handle(&program->handle).get());
  const auto a = ctl.seq_new();
  ASSERT_TRUE(a);
  ctl.retain_history(*a, true);
  std::map<int32_t, std::vector<int64_t>> reference{{*a, {}}};
  int64_t next_value = 0;
  for (int round = 0; round < 12; ++round) {
    constexpr int kContext = 48;
    std::vector<int32_t> ids, positions;
    std::vector<int64_t> values;
    const int len = static_cast<int>(reference[*a].size());
    for (int j = 0; j < kContext + kBlock; ++j) {
      ids.push_back(*a);
      positions.push_back(len + j);
      values.push_back(j < kContext ? next_value++ : -2 - j);
    }
    const int width = static_cast<int>(ids.size());
    ASSERT_TRUE(ctl.declare_step(ids));
    ASSERT_EQ(kv.prepare_step(width, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
    emulate_writes(*program, ids, positions, values, width);
    ASSERT_EQ(kv.commit_step(width), Error::Ok);
    reference[*a].insert(
        reference[*a].end(), values.begin(), values.begin() + kContext);
  }
  const int len = static_cast<int>(reference[*a].size());
  const auto snapshot = ctl.seq_clone(*a, std::nullopt);
  ASSERT_TRUE(snapshot);
  ctl.retain_history(*a, false);
  // Beyond the draft's block margin, within max_write - 1.
  const int match = len - 80;
  const auto hit = ctl.seq_clone(*snapshot, match);
  ASSERT_TRUE(hit);
  EXPECT_FALSE(ctl.seq_clone(*a, match).has_value());
  reference[*snapshot] = reference[*a];
  reference[*hit].assign(reference[*a].begin(), reference[*a].begin() + match);
  // The hit drafts once (its tables reach the device with that step).
  {
    constexpr int kContext = 8;
    std::vector<int32_t> ids, positions;
    std::vector<int64_t> values;
    for (int j = 0; j < kContext + kBlock; ++j) {
      ids.push_back(*hit);
      positions.push_back(match + j);
      values.push_back(j < kContext ? next_value++ : -2 - j);
    }
    const int width = static_cast<int>(ids.size());
    ASSERT_TRUE(ctl.declare_step(ids));
    ASSERT_EQ(kv.prepare_step(width, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
    emulate_writes(*program, ids, positions, values, width);
    ASSERT_EQ(kv.commit_step(width), Error::Ok);
    reference[*hit].insert(
        reference[*hit].end(), values.begin(), values.begin() + kContext);
  }
  expect_history(*program, reference);
  for (const auto id : {*hit, *snapshot, *a}) {
    ASSERT_TRUE(ctl.seq_rm(id));
  }
  EXPECT_EQ(kv.metrics().live_pages, 0);
  kv.forget_handle(&program->handle);
}

// Device-memory pressure drops retention too: with physical chunk creation
// failing, a step whose pages lie past what is mapped is admitted once the
// retained pages it can reuse are given back, instead of refused while they
// are held. One ring layer of 128 KiB rows makes a page 8 MiB per buffer, so
// the step's three pages cannot come from mapping slack.
TEST_F(CudaPagedCacheTest, MapFailureDropsRetentionBeforeRefusing) {
  if (cu::CudaVirtualBuffer::granularity(0) == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  constexpr int kWindow = 128;
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Ring, kWindow}, 1, 1 << 16}};
  const auto cfg = paged_config(4096, 2, 256, 64);
  compiled() = Compiled{geometry, cfg};
  auto program = make_program(geometry, cfg);
  ASSERT_NE(program, nullptr);
  auto& kv = *program->kv;
  auto& ctl = *program->cache->as<cache::BatchControl>();
  ASSERT_TRUE(kv.note_handle(&program->handle).get());
  const auto a = ctl.seq_new();
  ASSERT_TRUE(a);
  ctl.retain_history(*a, true);
  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(ctl.declare_step(std::vector<int32_t>(64, *a)));
    ASSERT_EQ(kv.prepare_step(64, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.commit_step(64), Error::Ok);
  }
  const int held = program->paged->live_pages(cache::PageGroup::Ring);
  cu::CudaVirtualBuffer::release_arena(0);
  cu::CudaVirtualBuffer::FaultInjection faults;
  faults.fail_create_from = 1;
  cu::CudaVirtualBuffer::set_fault_injection(faults);
  const bool admitted = ctl.declare_step(std::vector<int32_t>(192, *a));
  Error prepared = Error::Internal;
  if (admitted) {
    prepared = kv.prepare_step(192, cudaStreamPerThread);
  }
  cu::CudaVirtualBuffer::set_fault_injection({});
  EXPECT_TRUE(admitted);
  ASSERT_EQ(prepared, Error::Ok);
  ASSERT_EQ(kv.commit_step(192), Error::Ok);
  EXPECT_EQ(ctl.pos(*a), 16 * 64 + 192);
  EXPECT_EQ(
      ctl.retained_from(*a),
      (16 * 64 + 192 - kWindow + 1 - 64) / cache::kPageTokens *
              cache::kPageTokens +
          kWindow - 1);
  EXPECT_LT(program->paged->live_pages(cache::PageGroup::Ring), held + 3);
  kv.forget_handle(&program->handle);
  cu::CudaVirtualBuffer::release_arena(0);
}

TEST_F(CudaPagedCacheTest, DFlashDraftStepsQueryOnlyBlocksAndDropThem) {
  constexpr int kBlock = 16;
  auto geometry = paged_geometry(128, true, true);
  geometry.dflash_block_size = kBlock;
  const auto cfg = paged_config(1024, 3, 96);
  compiled() = Compiled{geometry, cfg};
  auto program = make_program(geometry, cfg);
  ASSERT_NE(program, nullptr);
  auto& kv = *program->kv;
  auto& ctl = *program->cache->as<cache::BatchControl>();
  ASSERT_TRUE(kv.note_handle(&program->handle).get());
  const auto a = ctl.seq_new();
  const auto b = ctl.seq_new();
  std::map<int32_t, std::vector<int64_t>> reference{{*a, {}}, {*b, {}}};
  std::mt19937 rng(7);
  int64_t next_value = 0;
  for (int round = 0; round < 24; ++round) {
    const std::vector<std::pair<int32_t, int>> owners{
        {*a, static_cast<int>(rng() % 41)}, {*b, static_cast<int>(rng() % 25)}};
    std::vector<int32_t> ids, rows, positions;
    std::vector<int64_t> values;
    for (const auto& [id, context] : owners) {
      const int len = static_cast<int>(reference[id].size());
      for (int j = 0; j < context + kBlock; ++j) {
        ids.push_back(id);
        rows.push_back(id);
        positions.push_back(len + j);
        // Block rows hold values no history keeps.
        values.push_back(j < context ? next_value++ : -2 - j);
      }
    }
    const int width = static_cast<int>(ids.size());
    ASSERT_TRUE(ctl.declare_step(ids));
    ASSERT_EQ(kv.prepare_step(width, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
    ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
    const auto info = read_ints(
        program->container.bound["__et_offgraph_kv_seq_info"].data, 2 * 5);
    for (size_t i = 0; i < owners.size(); ++i) {
      const auto& [id, context] = owners[i];
      EXPECT_EQ(info[5 * i + 0], static_cast<int32_t>(i) * kBlock);
      EXPECT_EQ(info[5 * i + 1], kBlock);
      EXPECT_EQ(info[5 * i + 2], id);
      EXPECT_EQ(
          info[5 * i + 3],
          static_cast<int32_t>(reference[id].size()) + context + kBlock);
    }
    emulate_writes(*program, rows, positions, values, width);
    ASSERT_EQ(kv.commit_step(width), Error::Ok);
    size_t at = 0;
    for (const auto& [id, context] : owners) {
      reference[id].insert(
          reference[id].end(),
          values.begin() + at,
          values.begin() + at + context);
      at += context + kBlock;
    }
    expect_history(*program, reference);
    for (const auto& [id, history] : reference) {
      EXPECT_EQ(
          program->paged->pages_of(id, cache::PageGroup::Global).size(),
          (history.size() + cache::kPageTokens - 1) / cache::kPageTokens);
    }
  }
  // Short of a block, or two runs of one owner: refused at admission, before
  // any page is mapped or placed.
  for (const std::vector<int32_t>& bad :
       {std::vector<int32_t>(kBlock - 1, *a), [&] {
          std::vector<int32_t> ids(kBlock, *a);
          ids.insert(ids.end(), kBlock, *b);
          ids.insert(ids.end(), kBlock, *a);
          return ids;
        }()}) {
    const auto mapped = kv.metrics().mapped_pages;
    EXPECT_FALSE(ctl.declare_step(bad));
    EXPECT_EQ(kv.metrics().mapped_pages, mapped);
    expect_history(*program, reference);
  }
  std::vector<int32_t> ids(kBlock, *a);
  ASSERT_TRUE(ctl.declare_step(ids));
  ASSERT_EQ(kv.prepare_step(kBlock, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(kBlock), Error::Ok);
  expect_history(*program, reference);
  kv.forget_handle(&program->handle);
}

// Each group's pool decides alone. A one-head sliding-window layer's pool is
// allocated whole (static), and does not keep the wide global pool from
// growing in place, mapping at admission and releasing idle pages.
TEST_F(CudaPagedCacheTest, SmallRingPoolDoesNotHoldBackTheGlobalPool) {
  if (cu::CudaVirtualBuffer::granularity(0) == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  cache::CacheGeometry geometry;
  geometry.layers = {
      {{cache::LayerPolicy::Kind::Flat, 0}, kPagedHeads, kPagedDim},
      {{cache::LayerPolicy::Kind::Ring, 128}, 1, kPagedDim}};
  const auto cfg = paged_config(16384, 4, 512);
  compiled() = Compiled{geometry, cfg};
  auto program = make_program(geometry, cfg);
  ASSERT_NE(program, nullptr);
  auto& kv = *program->kv;
  auto& ctl = *program->cache->as<cache::BatchControl>();
  ASSERT_TRUE(kv.note_handle(&program->handle).get());
  const auto keep = ctl.seq_new();
  const auto big = ctl.seq_new();
  ASSERT_TRUE(ctl.declare_step({*keep}));
  ASSERT_EQ(kv.prepare_step(1, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
  ASSERT_EQ(kv.commit_step(1), Error::Ok);
  void* const flat_k = storage(*program, 0, false);
  void* const ring_k = storage(*program, 1, false);
  const int updates = program->container.updates;
  const auto start = kv.metrics();
  for (int i = 0; i < 30; ++i) {
    ASSERT_TRUE(ctl.declare_step(std::vector<int32_t>(512, *big)));
    ASSERT_EQ(kv.prepare_step(512, cudaStreamPerThread), Error::Ok);
    ASSERT_EQ(kv.rebind_for_execute(&program->handle), Error::Ok);
    ASSERT_EQ(kv.commit_step(512), Error::Ok);
  }
  const auto full = kv.metrics();
  // The global pool grew in place; the ring pool never grew; nothing moved.
  EXPECT_GT(full.growth_count, start.growth_count);
  EXPECT_EQ(program->container.updates, updates);
  EXPECT_EQ(storage(*program, 0, false), flat_k);
  EXPECT_EQ(storage(*program, 1, false), ring_k);
  // Idle release still unmaps the global pool's freed tail.
  ASSERT_TRUE(ctl.seq_rm(*big));
  ASSERT_EQ(kv.release_idle_memory(std::chrono::milliseconds(0)), Error::Ok);
  EXPECT_LT(kv.metrics().allocated_bytes, full.allocated_bytes * 2 / 3);
  EXPECT_LT(kv.metrics().mapped_pages, full.mapped_pages);
  kv.forget_handle(&program->handle);
}

// A step whose pages the device cannot hold is refused at admission, and the
// cache stays usable for steps that fit.
TEST_F(CudaPagedCacheTest, StepBeyondDeviceMemoryIsRefusedAtAdmission) {
  if (cu::CudaVirtualBuffer::granularity(0) == 0) {
    GTEST_SKIP() << "no CUDA virtual memory management";
  }
  // One flat layer whose page holds 64 rows of 8 MiB: 512 MiB per page per
  // buffer.
  cache::CacheGeometry geometry;
  geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, 1, 1 << 22}};
  // A step of `tokens` needs 16 MiB of K and V per token: more than twice
  // what this device holds, whatever the device.
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
  constexpr int64_t kTokenBytes = int64_t{16} << 20;
  const int tokens = static_cast<int>(std::max<int64_t>(
      8192,
      (2 * static_cast<int64_t>(total_bytes) / kTokenBytes / 64 + 1) * 64));
  auto cfg = paged_config(2 * tokens, 1, tokens);
  compiled() = Compiled{geometry, cfg};
  auto cache_ptr = cu::make_cuda_paged_kv_cache(geometry, cfg);
  ASSERT_NE(cache_ptr, nullptr);
  auto& kv = *cache_ptr->as<cu::CudaKVCache>();
  auto& ctl = *cache_ptr->as<cache::BatchControl>();
  const cache::PagedShape shape = *cache::paged_shape(geometry, cfg);
  FakeContainer container;
  for (const char* suffix : {"k", "v"}) {
    const std::string fqn = cu::offgraph_kv_layer_fqn(0, suffix);
    container.internal_names.push_back(fqn);
    container.fqns.push_back(fqn);
    declare(
        container,
        fqn,
        slimc10::ScalarType::BFloat16,
        {int64_t{shape.max_pages(cache::PageGroup::Global)} * 64, 1, 1 << 22});
  }
  for (const auto& [fqn, dtype, sizes] :
       {std::tuple{
            std::string("__et_offgraph_kv_seq_info"),
            slimc10::ScalarType::Int,
            std::vector<int64_t>{2, 5}},
        std::tuple{
            std::string("__et_offgraph_kv_seq_cols"),
            slimc10::ScalarType::Long,
            std::vector<int64_t>{tokens}},
        std::tuple{
            cu::paged_kv_table_fqn(cache::PageGroup::Global),
            slimc10::ScalarType::Int,
            std::vector<int64_t>{
                2, shape.table_width(cache::PageGroup::Global)}}}) {
    container.internal_names.push_back(fqn);
    container.fqns.push_back(fqn);
    size_t bytes = slimc10::elementSize(dtype);
    for (const int64_t size : sizes) {
      bytes *= static_cast<size_t>(size);
    }
    container.declared[fqn] = {static_cast<int32_t>(dtype), bytes};
    container.shapes[fqn] = sizes;
  }
  auto handle = make_handle(container);
  ASSERT_TRUE(kv.note_handle(&handle).get());
  const auto a = ctl.seq_new();
  ASSERT_TRUE(ctl.declare_step(std::vector<int32_t>(64, *a)));
  ASSERT_EQ(kv.prepare_step(64, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(64), Error::Ok);
  const auto before = kv.metrics();
  EXPECT_FALSE(ctl.declare_step(std::vector<int32_t>(tokens, *a)));
  EXPECT_EQ(ctl.pos(*a), 64);
  // Nothing of the refused step stays mapped; under that pressure the cache
  // also gave back what it had mapped ahead.
  EXPECT_LE(kv.metrics().allocated_bytes, before.allocated_bytes);
  EXPECT_GE(kv.metrics().mapped_pages, kv.metrics().live_pages);
  // Still serving.
  ASSERT_TRUE(ctl.declare_step(std::vector<int32_t>(64, *a)));
  ASSERT_EQ(kv.prepare_step(64, cudaStreamPerThread), Error::Ok);
  ASSERT_EQ(kv.commit_step(64), Error::Ok);
  EXPECT_EQ(ctl.pos(*a), 128);
  kv.forget_handle(&handle);
  cu::CudaVirtualBuffer::release_arena(0);
}

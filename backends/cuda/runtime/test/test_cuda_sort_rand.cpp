/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Runs the sort and rand shims on whatever device is present. They are the
// callers of the allocator's stream-ordered scratch path (thrust's temporary
// storage, sort's transpose buffers, rand's generator state), which the other
// runtime tests never reach; on a device without memory pools that is the
// cudaMalloc fallback.

#include <gtest/gtest.h>

#include <executorch/extension/cuda/runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <vector>

#include <executorch/backends/aoti/slim/c10/core/DeviceType.h>
#include <executorch/backends/aoti/slim/c10/core/ScalarType.h>
#include <executorch/backends/cuda/runtime/shims/cuda_guard.h>
#include <executorch/backends/cuda/runtime/shims/memory.h>
#include <executorch/backends/cuda/runtime/shims/rand.h>
#include <executorch/backends/cuda/runtime/shims/sort.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/platform/platform.h>

using executorch::backends::cuda::aoti_torch_cuda_rand;
using executorch::backends::cuda::aoti_torch_cuda_randint_low_out;
using executorch::backends::cuda::aoti_torch_cuda_sort_stable;
using executorch::backends::cuda::aoti_torch_delete_tensor_object;
using executorch::backends::cuda::aoti_torch_empty_strided;
using executorch::backends::cuda::clearCurrentCUDAStream;
using executorch::backends::cuda::setCurrentCUDAStream;
using executorch::extension::cuda::CudaAllocator;
using executorch::runtime::Error;
using Tensor = executorch::backends::aoti::slim::SlimTensor;
namespace slim_c10 = executorch::backends::aoti::slim::c10;

namespace {
uint64_t pool_attribute(cudaMemPool_t pool, cudaMemPoolAttr attribute) {
  uint64_t value = 0;
  EXPECT_EQ(cudaMemPoolGetAttribute(pool, attribute, &value), cudaSuccess);
  return value;
}

// Resets the pool's high watermark of used memory to its current use.
void reset_used_high(cudaMemPool_t pool) {
  uint64_t zero = 0;
  EXPECT_EQ(
      cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero),
      cudaSuccess);
}

// Rows of `cols` values with many ties, so only a stable sort gives the
// expected indices.
std::vector<float> rows_with_ties(int64_t rows, int64_t cols) {
  std::vector<float> input(rows * cols);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i * 7919) % 13) - 6.0f;
  }
  return input;
}

// Checks a stable descending sort of every row against a host sort.
void expect_rows_sorted_descending(
    const std::vector<float>& input,
    const std::vector<float>& values,
    const std::vector<int64_t>& indices,
    int64_t rows,
    int64_t cols) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* row = input.data() + r * cols;
    std::vector<int64_t> expected_indices(cols);
    std::iota(expected_indices.begin(), expected_indices.end(), 0);
    std::stable_sort(
        expected_indices.begin(),
        expected_indices.end(),
        [&](int64_t a, int64_t b) { return row[a] > row[b]; });
    std::vector<float> expected(cols);
    for (int64_t i = 0; i < cols; ++i) {
      expected[i] = row[expected_indices[i]];
    }
    ASSERT_EQ(
        std::vector<float>(
            values.begin() + r * cols, values.begin() + (r + 1) * cols),
        expected)
        << "row " << r;
    ASSERT_EQ(
        std::vector<int64_t>(
            indices.begin() + r * cols, indices.begin() + (r + 1) * cols),
        expected_indices)
        << "indices of row " << r;
  }
}
} // namespace

class CudaSortRandTest : public testing::Test {
 protected:
  void SetUp() override {
    et_pal_init();
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      // The Windows job sets this to run these on its GPU without memory
      // pools; skipping there would leave the fallback untested.
      if (std::getenv("EXECUTORCH_CUDA_TEST_REQUIRE_NO_MEMORY_POOLS") !=
          nullptr) {
        FAIL() << "this job expects a CUDA device, but none is available";
      }
      GTEST_SKIP() << "CUDA not available";
    }
  }

  Tensor* float_tensor(const std::vector<int64_t>& sizes) {
    Tensor* tensor = nullptr;
    EXPECT_EQ(
        aoti_torch_empty_strided(
            static_cast<int64_t>(sizes.size()),
            sizes.data(),
            nullptr,
            static_cast<int32_t>(slim_c10::ScalarType::Float),
            static_cast<int32_t>(slim_c10::DeviceType::CUDA),
            0,
            &tensor),
        Error::Ok);
    return tensor;
  }

  template <typename T>
  std::vector<T> to_host(const Tensor* tensor) {
    std::vector<T> host(tensor->numel());
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(
        cudaMemcpy(
            host.data(),
            tensor->data_ptr(),
            host.size() * sizeof(T),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    return host;
  }
};

// Sorting along dim 0 of a 2-D tensor transposes through two scratch buffers;
// sorting along the last dim uses thrust's scratch. Both are checked against a
// host sort.
TEST_F(CudaSortRandTest, SortMatchesHost) {
  constexpr int64_t kRows = 64;
  constexpr int64_t kCols = 32;
  std::vector<float> input(kRows * kCols);
  for (size_t i = 0; i < input.size(); ++i) {
    // Modulo 7, so every slice repeats values and a sort that is not stable
    // gives different indices.
    input[i] = static_cast<float>((i * 7919) % 7) - 3.0f;
  }
  Tensor* self = float_tensor({kRows, kCols});
  ASSERT_NE(self, nullptr);
  ASSERT_EQ(
      cudaMemcpy(
          self->data_ptr(),
          input.data(),
          input.size() * sizeof(float),
          cudaMemcpyHostToDevice),
      cudaSuccess);

  for (int64_t dim : {0, 1}) {
    int32_t stable = 1;
    Tensor* values = nullptr;
    Tensor* indices = nullptr;
    ASSERT_EQ(
        aoti_torch_cuda_sort_stable(
            self, &stable, dim, /*descending=*/0, &values, &indices),
        Error::Ok)
        << "sort along dim " << dim << " failed";
    const std::vector<float> got = to_host<float>(values);
    const std::vector<int64_t> got_indices = to_host<int64_t>(indices);
    const int64_t outer = dim == 0 ? kCols : kRows;
    const int64_t length = dim == 0 ? kRows : kCols;
    for (int64_t o = 0; o < outer; ++o) {
      std::vector<float> slice(length), actual(length);
      std::vector<int64_t> actual_indices(length);
      for (int64_t i = 0; i < length; ++i) {
        const int64_t at = dim == 0 ? i * kCols + o : o * kCols + i;
        slice[i] = input[at];
        actual[i] = got[at];
        actual_indices[i] = got_indices[at];
      }
      // The input repeats values, so a stable sort is what makes the indices
      // unique: equal values keep their original order.
      std::vector<int64_t> expected_indices(length);
      std::iota(expected_indices.begin(), expected_indices.end(), 0);
      std::stable_sort(
          expected_indices.begin(),
          expected_indices.end(),
          [&](int64_t a, int64_t b) { return slice[a] < slice[b]; });
      std::vector<float> expected(length);
      for (int64_t i = 0; i < length; ++i) {
        expected[i] = slice[expected_indices[i]];
      }
      ASSERT_EQ(actual, expected) << "slice " << o << " along dim " << dim;
      ASSERT_EQ(actual_indices, expected_indices)
          << "indices of slice " << o << " along dim " << dim;
    }
    EXPECT_EQ(aoti_torch_delete_tensor_object(values), Error::Ok);
    EXPECT_EQ(aoti_torch_delete_tensor_object(indices), Error::Ok);
  }
  EXPECT_EQ(aoti_torch_delete_tensor_object(self), Error::Ok);
}

// Sampling sorts every row of the vocabulary on each decode step, and thrust
// allocates and frees temporary storage for every row. That storage comes from
// the allocator's retaining pool: the device default pool returns its memory at
// each synchronization and maps it again on the next allocation, which took up
// to hundreds of milliseconds per call on WSL. Two rounds with a
// synchronization between them, so the second one runs on memory the pool kept.
TEST_F(CudaSortRandTest, SortScratchComesFromTheRetainingPool) {
  if (!CudaAllocator::memory_pools_supported(0)) {
    GTEST_SKIP() << "needs memory pools";
  }
  constexpr int64_t kRows = 8;
  constexpr int64_t kCols = 4096;
  const std::vector<float> input = rows_with_ties(kRows, kCols);
  Tensor* self = float_tensor({kRows, kCols});
  ASSERT_NE(self, nullptr);
  ASSERT_EQ(
      cudaMemcpy(
          self->data_ptr(),
          input.data(),
          input.size() * sizeof(float),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  // A copy from pageable memory can still be in flight when cudaMemcpy
  // returns, and the sort runs on a non-blocking stream.
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  cudaMemPool_t owned = CudaAllocator::pool_for_device(0);
  ASSERT_NE(owned, nullptr);
  cudaMemPool_t default_pool = nullptr;
  ASSERT_EQ(cudaDeviceGetDefaultMemPool(&default_pool, 0), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(setCurrentCUDAStream(stream, 0), Error::Ok);

  uint64_t reserved_after_first = 0;
  for (int round = 0; round < 2; ++round) {
    SCOPED_TRACE(round);
    const uint64_t default_used =
        pool_attribute(default_pool, cudaMemPoolAttrUsedMemCurrent);
    reset_used_high(default_pool);
    reset_used_high(owned);
    int32_t stable = 1;
    Tensor* values = nullptr;
    Tensor* indices = nullptr;
    ASSERT_EQ(
        aoti_torch_cuda_sort_stable(
            self, &stable, 1, /*descending=*/1, &values, &indices),
        Error::Ok);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(
        pool_attribute(default_pool, cudaMemPoolAttrUsedMemHigh), default_used)
        << "thrust's scratch came from the device default pool";
    // The outputs are still live and the scratch is freed, so only the scratch
    // lifts the high watermark above the current use.
    EXPECT_GT(
        pool_attribute(owned, cudaMemPoolAttrUsedMemHigh),
        pool_attribute(owned, cudaMemPoolAttrUsedMemCurrent))
        << "thrust's scratch did not come from the allocator's pool";
    expect_rows_sorted_descending(
        input, to_host<float>(values), to_host<int64_t>(indices), kRows, kCols);
    EXPECT_EQ(aoti_torch_delete_tensor_object(values), Error::Ok);
    EXPECT_EQ(aoti_torch_delete_tensor_object(indices), Error::Ok);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    const uint64_t reserved =
        pool_attribute(owned, cudaMemPoolAttrReservedMemCurrent);
    if (round == 0) {
      reserved_after_first = reserved;
    } else {
      EXPECT_LE(reserved, reserved_after_first)
          << "the pool did not keep the first round's memory";
    }
  }
  clearCurrentCUDAStream(0);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(aoti_torch_delete_tensor_object(self), Error::Ok);
}

// A sort recorded into a CUDA graph allocates and frees its scratch inside the
// graph, and a launch of the graph sorts.
TEST_F(CudaSortRandTest, SortRecordsIntoACudaGraph) {
  if (!CudaAllocator::memory_pools_supported(0)) {
    GTEST_SKIP() << "CUDA graphs need memory pools";
  }
  constexpr int64_t kRows = 4;
  constexpr int64_t kCols = 1024;
  const std::vector<float> input = rows_with_ties(kRows, kCols);
  Tensor* self = float_tensor({kRows, kCols});
  ASSERT_NE(self, nullptr);
  ASSERT_EQ(
      cudaMemcpy(
          self->data_ptr(),
          input.data(),
          input.size() * sizeof(float),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(setCurrentCUDAStream(stream, 0), Error::Ok);
  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  int32_t stable = 1;
  Tensor* values = nullptr;
  Tensor* indices = nullptr;
  const Error sorted = aoti_torch_cuda_sort_stable(
      self, &stable, 1, /*descending=*/1, &values, &indices);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(sorted, Error::Ok);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  expect_rows_sorted_descending(
      input, to_host<float>(values), to_host<int64_t>(indices), kRows, kCols);
  EXPECT_EQ(aoti_torch_delete_tensor_object(values), Error::Ok);
  EXPECT_EQ(aoti_torch_delete_tensor_object(indices), Error::Ok);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  clearCurrentCUDAStream(0);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(aoti_torch_delete_tensor_object(self), Error::Ok);
}

// rand allocates its generator state on first use.
TEST_F(CudaSortRandTest, RandProducesUnitInterval) {
  std::vector<int64_t> sizes = {16, 16};
  int32_t dtype = static_cast<int32_t>(slim_c10::ScalarType::Float);
  Tensor* out = nullptr;
  ASSERT_EQ(
      aoti_torch_cuda_rand(
          sizes.data(),
          static_cast<int64_t>(sizes.size()),
          &dtype,
          /*layout=*/nullptr,
          /*device=*/nullptr,
          /*device_index_=*/0,
          /*pin_memory=*/nullptr,
          &out),
      Error::Ok);
  ASSERT_NE(out, nullptr);
  for (float value : to_host<float>(out)) {
    ASSERT_GE(value, 0.0f);
    ASSERT_LT(value, 1.0f);
  }
  EXPECT_EQ(aoti_torch_delete_tensor_object(out), Error::Ok);
}

// A method loaded on device 1 runs rand on the stream installed for device 1,
// so a capture of that stream records its kernels. Device 1 gets its own
// generator state, used by eager rand and randint calls and by a launch of the
// captured graph. Device 0 still uses its own state, in a capture and outside.
TEST_F(CudaSortRandTest, RandOnDevice1RunsOnItsStream) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) {
    GTEST_SKIP() << "needs two CUDA devices";
  }
  std::vector<int64_t> sizes = {16};
  int32_t dtype = static_cast<int32_t>(slim_c10::ScalarType::Float);
  const auto rand_on = [&](int32_t device, Tensor** out) {
    return aoti_torch_cuda_rand(
        sizes.data(),
        static_cast<int64_t>(sizes.size()),
        &dtype,
        /*layout=*/nullptr,
        /*device=*/nullptr,
        device,
        /*pin_memory=*/nullptr,
        out);
  };
  // First on device 0, so that device 1 is not the first device to get a state.
  Tensor* out = nullptr;
  ASSERT_EQ(rand_on(0, &out), Error::Ok);
  EXPECT_EQ(aoti_torch_delete_tensor_object(out), Error::Ok);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(setCurrentCUDAStream(stream, 1), Error::Ok);
  // Outside the capture too, so the state for device 1 is set up.
  ASSERT_EQ(rand_on(1, &out), Error::Ok);
  const std::vector<float> values = to_host<float>(out);
  for (float value : values) {
    ASSERT_GE(value, 0.0f);
    ASSERT_LT(value, 1.0f);
  }
  // Zeros are in range too; different values show that the kernel wrote them.
  ASSERT_FALSE(std::all_of(values.begin(), values.end(), [&](float value) {
    return value == values[0];
  }));
  EXPECT_EQ(aoti_torch_delete_tensor_object(out), Error::Ok);
  Tensor* ints = nullptr;
  ASSERT_EQ(
      aoti_torch_empty_strided(
          static_cast<int64_t>(sizes.size()),
          sizes.data(),
          nullptr,
          static_cast<int32_t>(slim_c10::ScalarType::Long),
          static_cast<int32_t>(slim_c10::DeviceType::CUDA),
          1,
          &ints),
      Error::Ok);
  // From 1, so memory that randint left unwritten fails the range check.
  ASSERT_EQ(
      aoti_torch_cuda_randint_low_out(
          ints, 1, 100, sizes.data(), static_cast<int64_t>(sizes.size())),
      Error::Ok);
  for (int64_t value : to_host<int64_t>(ints)) {
    ASSERT_GE(value, 1);
    ASSERT_LT(value, 100);
  }
  EXPECT_EQ(aoti_torch_delete_tensor_object(ints), Error::Ok);
  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  EXPECT_EQ(rand_on(1, &out), Error::Ok);
  EXPECT_EQ(aoti_torch_delete_tensor_object(out), Error::Ok);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  size_t node_count = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &node_count), cudaSuccess);
  std::vector<cudaGraphNode_t> nodes(node_count);
  ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &node_count), cudaSuccess);
  const auto kernels =
      std::count_if(nodes.begin(), nodes.end(), [](cudaGraphNode_t node) {
        cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
        return cudaGraphNodeGetType(node, &type) == cudaSuccess &&
            type == cudaGraphNodeTypeKernel;
      });
  EXPECT_GT(kernels, 0) << "rand ran on another stream";
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  clearCurrentCUDAStream(1);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);

  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(setCurrentCUDAStream(stream, 0), Error::Ok);
  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  EXPECT_EQ(rand_on(0, &out), Error::Ok);
  EXPECT_EQ(aoti_torch_delete_tensor_object(out), Error::Ok);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  clearCurrentCUDAStream(0);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  ASSERT_EQ(rand_on(0, &out), Error::Ok);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(aoti_torch_delete_tensor_object(out), Error::Ok);
}

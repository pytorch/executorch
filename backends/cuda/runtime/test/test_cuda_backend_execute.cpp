/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cuda/runtime/backend_options.h>
#include <executorch/backends/cuda/runtime/cuda_delegate_handle.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/platform/platform.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

namespace aoti = ::executorch::backends::aoti;
using namespace ::executorch::runtime;
using namespace ::executorch::backends::cuda;

namespace {

bool program_ran = false;

Error one_tensor(aoti::AOTInductorModelContainerHandle, size_t* count) {
  *count = 1;
  return Error::Ok;
}

// Stands in for the compiled program. Like the real one, it takes ownership of
// the input handles; it leaves the output handles in place.
Error fake_run(
    aoti::AOTInductorModelContainerHandle,
    aoti::Tensor** inputs,
    size_t num_inputs,
    aoti::Tensor**,
    size_t,
    aoti::AOTInductorStreamHandle,
    aoti::AOTIProxyExecutorHandle) {
  program_ran = true;
  for (size_t i = 0; i < num_inputs; ++i) {
    delete reinterpret_cast<aoti::slim::SlimTensor*>(inputs[i]);
  }
  return Error::Ok;
}

std::atomic<bool> graph_released{false};

// Holds a graph until the test releases it, or for at most ten seconds, so a
// replay that waited for its graph returns only after the hold times out.
void CUDART_CB hold_until_released(void*) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!graph_released.load() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
}

class CudaBackendExecuteTest : public ::testing::Test {
 protected:
  void SetUp() override {
    et_pal_init();
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "CUDA not available";
    }
    backend_ = get_backend_class(kCudaBackendId);
    ASSERT_NE(backend_, nullptr);
    handle_.get_num_inputs = one_tensor;
    handle_.get_num_outputs = one_tensor;
    handle_.run = fake_run;
    ASSERT_EQ(cudaMalloc(&input_, sizeof(float) * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&output_, sizeof(float) * 4), cudaSuccess);
    program_ran = false;
  }

  void TearDown() override {
    cudaFree(input_);
    cudaFree(output_);
  }

  Error execute(void* input_data, void* output_data) {
    etensor::TensorImpl::SizesType sizes[] = {4};
    etensor::TensorImpl::DimOrderType dim_order[] = {0};
    etensor::TensorImpl::StridesType strides[] = {1};
    etensor::TensorImpl input_impl(
        etensor::ScalarType::Float,
        1,
        sizes,
        input_data,
        dim_order,
        strides,
        TensorShapeDynamism::STATIC,
        etensor::DeviceType::CUDA);
    etensor::TensorImpl output_impl(
        etensor::ScalarType::Float,
        1,
        sizes,
        output_data,
        dim_order,
        strides,
        TensorShapeDynamism::STATIC,
        etensor::DeviceType::CUDA);
    EValue input{etensor::Tensor(&input_impl)};
    EValue output{etensor::Tensor(&output_impl)};
    EValue* args[] = {&input, &output};
    BackendExecutionContext context;
    return backend_->execute(context, &handle_, Span<EValue*>(args, 2));
  }

  BackendInterface* backend_ = nullptr;
  CudaDelegateHandle handle_{};
  void* input_ = nullptr;
  void* output_ = nullptr;
};

// An output that is not memory planned has no buffer until the caller sets
// one. Running without it has to fail the call, not abort the process.
TEST_F(CudaBackendExecuteTest, OutputWithoutBufferIsAnError) {
  EXPECT_EQ(execute(input_, nullptr), Error::InvalidArgument);
  EXPECT_FALSE(program_ran);
}

TEST_F(CudaBackendExecuteTest, InputWithoutBufferIsAnError) {
  EXPECT_EQ(execute(nullptr, output_), Error::InvalidArgument);
  EXPECT_FALSE(program_ran);
}

TEST_F(CudaBackendExecuteTest, InputInHostMemoryIsAnError) {
  float host_input[4] = {};
  EXPECT_EQ(execute(host_input, output_), Error::InvalidArgument);
  EXPECT_FALSE(program_ran);
}

TEST_F(CudaBackendExecuteTest, OutputWithBufferRuns) {
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_TRUE(program_ran);
}

// A replay returns with its graph still queued, as an eager run does, and the
// output copy that follows it is ordered behind the graph.
TEST_F(CudaBackendExecuteTest, ReplayReturnsBeforeItsGraphFinishes) {
  constexpr size_t kBytes = sizeof(float) * 4;
  void* static_input = nullptr;
  void* static_output = nullptr;
  ASSERT_EQ(cudaMalloc(&static_input, kBytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&static_output, kBytes), cudaSuccess);
  cudaStream_t capture = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&capture, cudaStreamNonBlocking), cudaSuccess);
  auto& graph = handle_.cuda_graph_state;
  ASSERT_EQ(
      cudaStreamBeginCapture(capture, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  ASSERT_EQ(
      cudaLaunchHostFunc(capture, hold_until_released, nullptr), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(static_output, 0x3f, kBytes, capture), cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(capture, &graph.graph), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(capture), cudaSuccess);
  ASSERT_EQ(
      cudaGraphInstantiate(&graph.graph_exec, graph.graph, 0), cudaSuccess);
  graph.phase = CudaGraphPhase::Replay;
  graph.static_input_ptrs = {static_input};
  graph.static_input_nbytes = {kBytes};
  graph.static_input_sizes = {{4}};
  graph.static_output_ptrs = {static_output};
  graph.static_output_nbytes = {kBytes};
  ASSERT_EQ(cudaMemset(output_, 0, kBytes), cudaSuccess);

  graph_released = false;
  const Error replayed = execute(input_, output_);
  const cudaError_t pending = cudaStreamQuery(cudaStreamPerThread);
  graph_released = true;
  ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  EXPECT_EQ(replayed, Error::Ok);
  EXPECT_EQ(pending, cudaErrorNotReady);
  EXPECT_FALSE(program_ran);

  unsigned char result[kBytes];
  ASSERT_EQ(
      cudaMemcpy(result, output_, kBytes, cudaMemcpyDeviceToHost), cudaSuccess);
  unsigned char expected[kBytes];
  std::memset(expected, 0x3f, kBytes);
  EXPECT_EQ(std::memcmp(result, expected, kBytes), 0);
  graph.release();
  cudaFree(static_output);
}

} // namespace

TEST_F(CudaBackendExecuteTest, OffGraphKVInPlaceGrowthOptionIsABoolean) {
  BackendOptionContext context;
  BackendOptions<1> not_bool;
  ASSERT_EQ(not_bool.set_option("offgraph_kv_in_place_growth", 1), Error::Ok);
  EXPECT_EQ(
      backend_->set_option(context, not_bool.view()), Error::InvalidArgument);
  for (const bool allowed : {false, true}) {
    BackendOptions<1> options;
    ASSERT_EQ(
        options.set_option("offgraph_kv_in_place_growth", allowed), Error::Ok);
    EXPECT_EQ(backend_->set_option(context, options.view()), Error::Ok);
  }
}

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cuda/runtime/backend_options.h>
#include <executorch/backends/cuda/runtime/cuda_delegate_handle.h>
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/platform/platform.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>

namespace aoti = ::executorch::backends::aoti;
using namespace ::executorch::runtime;
using namespace ::executorch::backends::cuda;

namespace {

bool program_ran = false;
bool single_threaded_ran = false;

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

Error fake_run_single_threaded(
    aoti::AOTInductorModelContainerHandle container,
    aoti::Tensor** inputs,
    size_t num_inputs,
    aoti::Tensor** outputs,
    size_t num_outputs,
    aoti::AOTInductorStreamHandle stream,
    aoti::AOTIProxyExecutorHandle proxy) {
  single_threaded_ran = true;
  return fake_run(
      container, inputs, num_inputs, outputs, num_outputs, stream, proxy);
}

#if !defined(EXECUTORCH_USE_HIP)
// The first call of a pair sets a flag on the GPU and the second copies it
// back, so the second sees it set only if its work ran after the first's.
int* gpu_flag = nullptr;
int* seen_flag = nullptr;
int started_runs = 0;
bool fail_marking_run = false;
std::atomic<bool> gate_open{false};

// Holds back a stream until the test opens the gate, or for at most 10 s, so
// that work queued after it on that stream cannot run before later calls.
void CUDART_CB wait_for_gate(void*) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!gate_open.load() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// A program that queues work on the GPU, and fails after queueing it when
// fail_marking_run is set.
Error fake_marking_run(
    aoti::AOTInductorModelContainerHandle container,
    aoti::Tensor** inputs,
    size_t num_inputs,
    aoti::Tensor** outputs,
    size_t num_outputs,
    aoti::AOTInductorStreamHandle stream,
    aoti::AOTIProxyExecutorHandle proxy) {
  const auto cuda_stream = static_cast<cudaStream_t>(stream);
  const cudaError_t queued = started_runs++ == 0
      ? cudaMemsetAsync(gpu_flag, 1, sizeof(int), cuda_stream)
      : cudaMemcpyAsync(
            seen_flag,
            gpu_flag,
            sizeof(int),
            cudaMemcpyDeviceToHost,
            cuda_stream);
  if (queued != cudaSuccess) {
    return Error::Internal;
  }
  const Error status = fake_run(
      container, inputs, num_inputs, outputs, num_outputs, stream, proxy);
  return fail_marking_run ? Error::Internal : status;
}
#endif // !EXECUTORCH_USE_HIP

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
    ASSERT_EQ(cudaGetDevice(&handle_.run_device), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&input_, sizeof(float) * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&output_, sizeof(float) * 4), cudaSuccess);
    program_ran = false;
    single_threaded_ran = false;
  }

  void TearDown() override {
    cudaFree(input_);
    cudaFree(output_);
    if (handle_.last_run_done != nullptr) {
      cudaEventDestroy(handle_.last_run_done);
    }
  }

  // Runs one call inside a capture on a new stream, and returns its status.
  Error execute_during_capture() {
    cudaStream_t stream = nullptr;
    EXPECT_EQ(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    EXPECT_EQ(
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
        cudaSuccess);
    Error status = Error::Ok;
    {
      executorch::extension::cuda::CallerStreamGuard guard(stream);
      status = execute(input_, output_);
    }
    cudaGraph_t graph = nullptr;
    EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
    cudaStreamDestroy(stream);
    return status;
  }

#if !defined(EXECUTORCH_USE_HIP)
  // Calls the method on a stream held back by the gate, then on another
  // stream, and then opens the gate. Returns whether the second call's work
  // saw the first call's work.
  bool second_call_saw_first(Error first_status) {
    EXPECT_EQ(cudaMalloc(&gpu_flag, sizeof(int)), cudaSuccess);
    EXPECT_EQ(cudaMemset(gpu_flag, 0, sizeof(int)), cudaSuccess);
    EXPECT_EQ(cudaMallocHost(&seen_flag, sizeof(int)), cudaSuccess);
    *seen_flag = 0;
    started_runs = 0;
    handle_.run_single_threaded = fake_marking_run;
    cudaStream_t streams[2] = {};
    for (auto& stream : streams) {
      EXPECT_EQ(
          cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          cudaSuccess);
    }
    gate_open = false;
    EXPECT_EQ(
        cudaLaunchHostFunc(streams[0], wait_for_gate, nullptr), cudaSuccess);
    fail_marking_run = first_status != Error::Ok;
    {
      executorch::extension::cuda::CallerStreamGuard guard(streams[0]);
      EXPECT_EQ(execute(input_, output_), first_status);
    }
    fail_marking_run = false;
    {
      executorch::extension::cuda::CallerStreamGuard guard(streams[1]);
      EXPECT_EQ(execute(input_, output_), Error::Ok);
    }
    gate_open = true;
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (auto* stream : streams) {
      cudaStreamDestroy(stream);
    }
    const bool saw = *seen_flag != 0;
    cudaFree(gpu_flag);
    cudaFreeHost(seen_flag);
    return saw;
  }
#endif // !EXECUTORCH_USE_HIP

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

// Without the single-threaded entry point a call uses run(), whose completion
// event a capture would take into the graph.
TEST_F(CudaBackendExecuteTest, CaptureWithoutSingleThreadedRunIsRefused) {
  EXPECT_EQ(execute_during_capture(), Error::NotSupported);
  EXPECT_FALSE(program_ran);
}

// run() leaves the container's one model pending, and the single-threaded
// entry point cannot follow it, so a direct call uses it too.
TEST_F(CudaBackendExecuteTest, EveryCallUsesTheSingleThreadedEntryPoint) {
  handle_.run_single_threaded = fake_run_single_threaded;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_TRUE(single_threaded_ran);
}

// The method's container, completion event and memory are on the device it
// was loaded on, also inside a capture. Loaded on the next device here, so
// one GPU is enough.
TEST_F(CudaBackendExecuteTest, CallOnAnotherDeviceIsRefused) {
  handle_.run_single_threaded = fake_run;
  ++handle_.run_device;
  EXPECT_EQ(execute(input_, output_), Error::NotSupported);
  EXPECT_EQ(execute_during_capture(), Error::NotSupported);
  EXPECT_FALSE(program_ran);
}

// The capture would take the cache's step event into its graph.
TEST_F(CudaBackendExecuteTest, CaptureOfAMethodWithAnOffGraphKVCacheIsRefused) {
  handle_.run_single_threaded = fake_run;
  // Never used: the call is refused before the cache is touched.
  alignas(void*) char cache[64] = {};
  handle_.kv_cache = reinterpret_cast<CudaKVCache*>(cache);
  const Error status = execute_during_capture();
  handle_.kv_cache = nullptr;
  EXPECT_EQ(status, Error::NotSupported);
  EXPECT_FALSE(program_ran);
}

// Without memory pools the run's first allocation inside the capture would
// abort the process. Runs where the device has none, such as a data-center
// GPU in TCC mode on Windows.
TEST_F(CudaBackendExecuteTest, CaptureWithoutMemoryPoolsIsRefused) {
  if (executorch::extension::cuda::CudaAllocator::memory_pools_supported(0)) {
    GTEST_SKIP() << "device 0 supports memory pools";
  }
  handle_.run_single_threaded = fake_run;
  EXPECT_EQ(execute_during_capture(), Error::NotSupported);
  EXPECT_FALSE(program_ran);
}

#if !defined(EXECUTORCH_USE_HIP)
// The entry point does not wait for the previous run, as run() did, so the
// backend orders a call after the previous one, which ran on another stream.
TEST_F(CudaBackendExecuteTest, CallsOnTwoStreamsRunInOrder) {
  EXPECT_TRUE(second_call_saw_first(Error::Ok))
      << "the second call's work ran before the first call's";
}

// A call that fails after it queued work still orders the next call after
// that work.
TEST_F(CudaBackendExecuteTest, CallAfterAFailedCallRunsInOrder) {
  EXPECT_TRUE(second_call_saw_first(Error::Internal))
      << "the call after the failed one ran before its work";
}

// A run inside a capture that already failed would reach AOTI's first
// allocation, which aborts the process when it fails.
TEST_F(CudaBackendExecuteTest, CaptureThatAlreadyFailedIsRefused) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  // A query is not allowed during a capture, so it ends the capture.
  EXPECT_NE(cudaStreamQuery(stream), cudaSuccess);
  (void)cudaGetLastError();
  Error status = Error::Ok;
  {
    executorch::extension::cuda::CallerStreamGuard guard(stream);
    status = execute(input_, output_);
  }
  cudaGraph_t graph = nullptr;
  EXPECT_EQ(
      cudaStreamEndCapture(stream, &graph), cudaErrorStreamCaptureInvalidated);
  (void)cudaGetLastError();
  cudaStreamDestroy(stream);
  EXPECT_EQ(status, Error::Internal);
  EXPECT_FALSE(program_ran);
}

#endif // !EXECUTORCH_USE_HIP

} // namespace

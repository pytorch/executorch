/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/aoti/slim/factory/from_blob.h>
#include <executorch/backends/cuda/runtime/backend_options.h>
#include <executorch/backends/cuda/runtime/cuda_delegate_handle.h>
#if defined(EXECUTORCH_BUILD_EXTENSION_LLM)
#include <executorch/backends/cuda/runtime/cuda_kv_cache.h>
#endif
#include <executorch/backends/cuda/runtime/shims/memory.h>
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
Error program_error = Error::Ok;
bool single_threaded_ran = false;
int device_during_run = -1;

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
  return program_error;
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

// A program that returns its own output, a view of output_view_data with
// these sizes and strides.
void* output_view_data = nullptr;
std::vector<int64_t> output_view_sizes;
std::vector<int64_t> output_view_strides;

Error fake_view_output_run(
    aoti::AOTInductorModelContainerHandle container,
    aoti::Tensor** inputs,
    size_t num_inputs,
    aoti::Tensor** outputs,
    size_t num_outputs,
    aoti::AOTInductorStreamHandle stream,
    aoti::AOTIProxyExecutorHandle proxy) {
  outputs[0] = reinterpret_cast<aoti::Tensor*>(
      new aoti::slim::SlimTensor(aoti::slim::from_blob(
          output_view_data,
          aoti::slim::makeArrayRef(output_view_sizes),
          aoti::slim::makeArrayRef(output_view_strides),
          aoti::slim::c10::ScalarType::Float,
          aoti::slim::DEFAULT_CUDA_DEVICE)));
  return fake_run(
      container, inputs, num_inputs, outputs, num_outputs, stream, proxy);
}

#if !defined(EXECUTORCH_USE_HIP)
// A program that takes a scratch buffer from the backend's allocator, as
// compiled code does, writes it on the run stream and frees it again.
Error fake_scratch_run(
    aoti::AOTInductorModelContainerHandle container,
    aoti::Tensor** inputs,
    size_t num_inputs,
    aoti::Tensor** outputs,
    size_t num_outputs,
    aoti::AOTInductorStreamHandle stream,
    aoti::AOTIProxyExecutorHandle proxy) {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return Error::Internal;
  }
  const int64_t size = 16;
  const int64_t stride = 1;
  aoti::slim::SlimTensor* scratch = nullptr;
  if (executorch::backends::cuda::aoti_torch_empty_strided(
          1,
          &size,
          &stride,
          static_cast<int32_t>(aoti::slim::c10::ScalarType::Float),
          static_cast<int32_t>(aoti::slim::c10::DeviceType::CUDA),
          device,
          &scratch) != Error::Ok) {
    return Error::Internal;
  }
  const cudaError_t queued = cudaMemsetAsync(
      scratch->data_ptr(),
      0x7f,
      sizeof(float) * 16,
      static_cast<cudaStream_t>(stream));
  executorch::backends::cuda::aoti_torch_delete_tensor_object(scratch);
  if (queued != cudaSuccess) {
    return Error::Internal;
  }
  return fake_run(
      container, inputs, num_inputs, outputs, num_outputs, stream, proxy);
}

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
    ASSERT_EQ(cudaMalloc(&output_, sizeof(float) * 16), cudaSuccess);
    program_ran = false;
    program_error = Error::Ok;
    single_threaded_ran = false;
  }

  void TearDown() override {
    cudaFree(input_);
    cudaFree(output_);
    cudaFree(output_view_data);
    output_view_data = nullptr;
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
    // A dynamic-shape output at its [2, 8] upper bound, as before a call
    // resizes it.
    etensor::TensorImpl::SizesType bound_sizes[] = {2, 8};
    etensor::TensorImpl::DimOrderType bound_dim_order[] = {0, 1};
    etensor::TensorImpl::StridesType bound_strides[] = {8, 1};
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
        bounded_output_ ? 2 : 1,
        bounded_output_ ? bound_sizes : sizes,
        output_data,
        bounded_output_ ? bound_dim_order : dim_order,
        bounded_output_ ? bound_strides : strides,
        bounded_output_ ? TensorShapeDynamism::DYNAMIC_BOUND
                        : TensorShapeDynamism::STATIC,
        etensor::DeviceType::CUDA);
    EValue input{etensor::Tensor(&input_impl)};
    EValue output{etensor::Tensor(&output_impl)};
    EValue* args[] = {&input, &output};
    BackendExecutionContext context;
    return backend_->execute(context, &handle_, Span<EValue*>(args, 2));
  }

  // The program returns a view with these sizes and strides as its output.
  void use_output_view(
      std::vector<int64_t> sizes,
      std::vector<int64_t> strides) {
    ASSERT_EQ(cudaMalloc(&output_view_data, sizeof(float) * 16), cudaSuccess);
    output_view_sizes = std::move(sizes);
    output_view_strides = std::move(strides);
    handle_.run_single_threaded = fake_view_output_run;
  }

  BackendInterface* backend_ = nullptr;
  CudaDelegateHandle handle_{};
  void* input_ = nullptr;
  void* output_ = nullptr;
  bool bounded_output_ = false;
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
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  program_ran = false;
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
// was loaded on, so a call selects that device and gives the caller's back.
TEST_F(CudaBackendExecuteTest, CallRunsOnTheDeviceTheMethodWasLoadedOn) {
  handle_.run_single_threaded = [](auto... args) {
    EXPECT_EQ(cudaGetDevice(&device_during_run), cudaSuccess);
    return fake_run(args...);
  };
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  // A device that cannot be selected fails the call before it runs.
  handle_.run_device = count;
  EXPECT_NE(execute(input_, output_), Error::Ok);
  EXPECT_FALSE(program_ran);
  if (count < 2) {
    GTEST_SKIP() << "needs two CUDA devices";
  }
  handle_.run_device = 0;
  int current = -1;
  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_EQ(device_during_run, 0);
  EXPECT_EQ(cudaGetDevice(&current), cudaSuccess);
  EXPECT_EQ(current, 1);
  // The capture is on a stream of device 1, where the run cannot go.
  program_ran = false;
  EXPECT_EQ(execute_during_capture(), Error::NotSupported);
  EXPECT_FALSE(program_ran);
  EXPECT_EQ(cudaGetDevice(&current), cudaSuccess);
  EXPECT_EQ(current, 1);
  // cudaStreamPerThread names a stream of the current device: device 1's,
  // where the caller captures, and device 0's, where the method would run.
  for (const int capture_device : {1, 0}) {
    SCOPED_TRACE(capture_device);
    ASSERT_EQ(cudaSetDevice(capture_device), cudaSuccess);
    ASSERT_EQ(
        cudaStreamBeginCapture(
            cudaStreamPerThread, cudaStreamCaptureModeRelaxed),
        cudaSuccess);
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    program_ran = false;
    EXPECT_EQ(execute(input_, output_), Error::NotSupported);
    EXPECT_FALSE(program_ran);
    ASSERT_EQ(cudaSetDevice(capture_device), cudaSuccess);
    cudaGraph_t graph = nullptr;
    EXPECT_EQ(cudaStreamEndCapture(cudaStreamPerThread, &graph), cudaSuccess);
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
  }
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
}

// A launch on a stream of another device fails with a CUDA error that does not
// name the mismatch.
TEST_F(CudaBackendExecuteTest, CallerStreamOfAnotherDeviceIsRefused) {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 13000
  GTEST_SKIP() << "needs cudaStreamGetDevice, from CUDA 13 builds";
#endif
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) {
    GTEST_SKIP() << "needs two CUDA devices";
  }
  handle_.run_single_threaded = fake_run;
  handle_.run_device = 1;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  Error status = Error::Ok;
  {
    executorch::extension::cuda::CallerStreamGuard guard(stream);
    status = execute(input_, output_);
  }
  cudaStreamDestroy(stream);
  EXPECT_EQ(status, Error::NotSupported);
  EXPECT_FALSE(program_ran);
  int current = -1;
  EXPECT_EQ(cudaGetDevice(&current), cudaSuccess);
  EXPECT_EQ(current, 0);
}

// The capture would take the cache's step event into its graph.
TEST_F(CudaBackendExecuteTest, CaptureOfAMethodWithAnOffGraphKVCacheIsRefused) {
  handle_.run_single_threaded = fake_run;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  program_ran = false;
  // Never used: the call is refused before the cache is touched.
  alignas(void*) char cache[64] = {};
  handle_.kv_cache = reinterpret_cast<CudaKVCache*>(cache);
  const Error status = execute_during_capture();
  handle_.kv_cache = nullptr;
  EXPECT_EQ(status, Error::NotSupported);
  EXPECT_FALSE(program_ran);
}

// A graph would keep the torch.cond branch the recorded call took on a flag in
// host memory.
TEST_F(CudaBackendExecuteTest, CaptureOfAMethodWithHostConstantsIsRefused) {
  if (!executorch::extension::cuda::CudaAllocator::memory_pools_supported(0)) {
    GTEST_SKIP() << "a call inside a capture needs memory pools";
  }
  handle_.run_single_threaded = fake_run;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  program_ran = false;
  handle_.host_constants = "constant 'flag' is in host memory";
  EXPECT_EQ(execute_during_capture(), Error::NotSupported);
  EXPECT_FALSE(program_ran);
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_TRUE(program_ran);
}

// Such an output is copied through host memory with a stream sync, which
// would end the caller's capture, so the call is refused and the capture goes
// on. A call outside a capture still copies it.
TEST_F(CudaBackendExecuteTest, CaptureOfAnOutputInAnotherLayoutIsRefused) {
  if (!executorch::extension::cuda::CudaAllocator::memory_pools_supported(0)) {
    GTEST_SKIP() << "a call inside a capture needs memory pools";
  }
  use_output_view({4}, {2});
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  program_ran = false;
  EXPECT_EQ(execute_during_capture(), Error::NotSupported);
  EXPECT_TRUE(program_ran);
}

// The copy first resizes the output to the program's shape, so the layout is
// judged at that shape: a [2, 4] view with row stride 8 is refused, although
// its strides match the output at its [2, 8] upper bound.
TEST_F(CudaBackendExecuteTest, CaptureOfAShrinkingViewIsRefused) {
  if (!executorch::extension::cuda::CudaAllocator::memory_pools_supported(0)) {
    GTEST_SKIP() << "a call inside a capture needs memory pools";
  }
  bounded_output_ = true;
  use_output_view({2, 4}, {8, 1});
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  program_ran = false;
  EXPECT_EQ(execute_during_capture(), Error::NotSupported);
  EXPECT_TRUE(program_ran);
}

// A contiguous output that shrinks a dynamic-shape output is copied as it is,
// also inside a capture.
TEST_F(CudaBackendExecuteTest, CaptureOfAShrinkingContiguousOutputRuns) {
  if (!executorch::extension::cuda::CudaAllocator::memory_pools_supported(0)) {
    GTEST_SKIP() << "a call inside a capture needs memory pools";
  }
  bounded_output_ = true;
  use_output_view({2, 4}, {4, 1});
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_EQ(execute_during_capture(), Error::Ok);
}

// Its replay ends with a stream sync, which would end the capture. Captured
// on the per-thread stream the method runs on, with no stream selected.
TEST_F(CudaBackendExecuteTest, CaptureOfAMethodWithItsOwnCudaGraphIsRefused) {
  handle_.run_single_threaded = fake_run;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  program_ran = false;
  handle_.cuda_graph_state.phase = CudaGraphPhase::Warmup;
  handle_.cuda_graph_state.warmup_remaining = 1;
  ASSERT_EQ(
      cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  const Error status = execute(input_, output_);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  EXPECT_EQ(cudaStreamIsCapturing(cudaStreamPerThread, &capture), cudaSuccess);
  cudaGraph_t graph = nullptr;
  EXPECT_EQ(cudaStreamEndCapture(cudaStreamPerThread, &graph), cudaSuccess);
  if (graph != nullptr) {
    cudaGraphDestroy(graph);
  }
  handle_.cuda_graph_state.phase = CudaGraphPhase::Disabled;
  EXPECT_EQ(status, Error::NotSupported);
  EXPECT_EQ(capture, cudaStreamCaptureStatusActive);
  EXPECT_FALSE(program_ran);
}

// AOTI's first run folds the constants and waits on an event, which ends a
// capture, so a call has to succeed outside one first.
TEST_F(CudaBackendExecuteTest, FirstCallInsideACaptureIsRefused) {
  if (!executorch::extension::cuda::CudaAllocator::memory_pools_supported(0)) {
    GTEST_SKIP() << "a call inside a capture needs memory pools";
  }
  handle_.run_single_threaded = fake_run;
  EXPECT_EQ(execute_during_capture(), Error::NotSupported);
  EXPECT_FALSE(program_ran);
  // A failed run may not have folded the constants, so it does not count.
  handle_.run_single_threaded = [](auto... args) {
    fake_run(args...);
    return Error::Internal;
  };
  EXPECT_EQ(execute(input_, output_), Error::Internal);
  EXPECT_EQ(execute_during_capture(), Error::NotSupported);
  handle_.run_single_threaded = fake_run;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_EQ(execute_during_capture(), Error::Ok);
}

// Without memory pools the run's first allocation inside the capture would
// abort the process. Runs where the device has none, such as a data-center
// GPU in TCC mode on Windows.
TEST_F(CudaBackendExecuteTest, CaptureWithoutMemoryPoolsIsRefused) {
  if (executorch::extension::cuda::CudaAllocator::memory_pools_supported(0)) {
    GTEST_SKIP() << "device 0 supports memory pools";
  }
  handle_.run_single_threaded = fake_run;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  program_ran = false;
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

// The next call cannot wait for a run whose end was not recorded, so the call
// waits for its run instead. An event of device 1 cannot be recorded on a
// stream of device 0.
TEST_F(CudaBackendExecuteTest, CallWhoseEndCannotBeRecordedWaitsForItsRun) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) {
    GTEST_SKIP() << "needs two CUDA devices";
  }
  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  ASSERT_EQ(
      cudaEventCreateWithFlags(&handle_.last_run_done, cudaEventDisableTiming),
      cudaSuccess);
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  // Opens the gate while the first call waits for its run.
  std::thread opener([] {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    gate_open = true;
  });
  const bool saw = second_call_saw_first(Error::Ok);
  opener.join();
  EXPECT_TRUE(saw) << "the second call's work ran before the first call's";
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

// A failed capture query fails the call before it queues any work. Querying
// the legacy stream fails while a blocking stream captures.
TEST_F(CudaBackendExecuteTest, FailedCaptureQueryIsAnError) {
  handle_.run_single_threaded = fake_run;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  Error status = Error::Ok;
  {
    executorch::extension::cuda::CallerStreamGuard guard(cudaStreamLegacy);
    status = execute(input_, output_);
  }
  // A failed query left pending would be reported by the next launch check.
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  cudaGraph_t graph = nullptr;
  (void)cudaStreamEndCapture(stream, &graph);
  if (graph != nullptr) {
    cudaGraphDestroy(graph);
  }
  (void)cudaGetLastError();
  cudaStreamDestroy(stream);
  EXPECT_EQ(status, Error::Internal);
  EXPECT_FALSE(program_ran);
}

// The scratch memory of a call recorded into a caller's graph has to be taken
// and given back inside the graph, or every replay writes memory the pool has
// already handed to someone else. The allocator looks up the run stream by
// device, so this checks a method on device 1.
TEST_F(CudaBackendExecuteTest, CaptureOnDevice1RecordsTheScratchMemory) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) {
    GTEST_SKIP() << "needs two CUDA devices";
  }
  if (!executorch::extension::cuda::CudaAllocator::memory_pools_supported(1)) {
    GTEST_SKIP() << "a call inside a capture needs memory pools";
  }
  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  void* input = nullptr;
  void* output = nullptr;
  ASSERT_EQ(cudaMalloc(&input, sizeof(float) * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&output, sizeof(float) * 16), cudaSuccess);
  handle_.run_single_threaded = fake_scratch_run;
  handle_.run_device = 1;
  EXPECT_EQ(execute(input, output), Error::Ok);
  for (const auto mode :
       {cudaStreamCaptureModeRelaxed, cudaStreamCaptureModeGlobal}) {
    SCOPED_TRACE(mode);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCapture(stream, mode), cudaSuccess);
    Error status = Error::Ok;
    {
      executorch::extension::cuda::CallerStreamGuard guard(stream);
      status = execute(input, output);
    }
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    EXPECT_EQ(status, Error::Ok);
    size_t num_nodes = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &num_nodes), cudaSuccess);
    int allocs = 0;
    int frees = 0;
    for (auto node : nodes) {
      cudaGraphNodeType type;
      ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
      allocs += type == cudaGraphNodeTypeMemAlloc;
      frees += type == cudaGraphNodeTypeMemFree;
    }
    EXPECT_EQ(allocs, 1);
    EXPECT_EQ(frees, 1);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  // The completion event belongs to device 1.
  cudaEventDestroy(handle_.last_run_done);
  handle_.last_run_done = nullptr;
  cudaFree(input);
  cudaFree(output);
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
}

#endif // !EXECUTORCH_USE_HIP

float constant_data[1] = {};
aoti::slim::SlimTensor device_constant = aoti::slim::from_blob(
    constant_data,
    {1},
    aoti::slim::c10::ScalarType::Float,
    aoti::slim::DEFAULT_CUDA_DEVICE);
aoti::slim::SlimTensor host_constant = aoti::slim::from_blob(
    constant_data,
    {1},
    aoti::slim::c10::ScalarType::Float);
std::vector<aoti::AOTInductorConstantMapEntry> constant_entries;

Error fake_extract_constants_map_entries(
    aoti::AOTInductorModelContainerHandle,
    const aoti::AOTInductorConstantMapEntry** entries,
    size_t* num_entries,
    bool) {
  *entries = constant_entries.data();
  *num_entries = constant_entries.size();
  return Error::Ok;
}

// A MinGW-built AOTI library fills the map with another C++ standard library's
// layout, which corrupts the MSVC runtime's map.
Error refuse_extract_constants_map(
    aoti::AOTInductorModelContainerHandle,
    aoti::AOTInductorConstantMapHandle,
    bool) {
  ADD_FAILURE() << "a std::unordered_map was passed to the AOTI library";
  return Error::Internal;
}

#ifndef _WIN32
// As a library from torch older than 2.13, which has only the map call.
Error fake_extract_constants_map(
    aoti::AOTInductorModelContainerHandle,
    aoti::AOTInductorConstantMapHandle map,
    bool) {
  auto* constants = reinterpret_cast<
      std::unordered_map<std::string, aoti::AtenTensorHandle>*>(map);
  for (const auto& entry : constant_entries) {
    constants->emplace(entry.name, entry.handle);
  }
  return Error::Ok;
}
#endif

TEST(DescribeHostConstantsTest, ListsConstantsWithoutPassingAMap) {
  CudaDelegateHandle handle;
  handle.extract_constants_map = refuse_extract_constants_map;
  handle.extract_constants_map_entries = fake_extract_constants_map_entries;
  constant_entries = {
      {"weight", reinterpret_cast<aoti::AtenTensorHandle>(&device_constant)}};
  EXPECT_EQ(describe_host_constants(handle), "");

  constant_entries.push_back(
      {"flag", reinterpret_cast<aoti::AtenTensorHandle>(&host_constant)});
  EXPECT_EQ(
      describe_host_constants(handle), "constant 'flag' is in host memory");
}

TEST(DescribeHostConstantsTest, OlderLibraryUsesTheMapOffWindows) {
  const char* reexport =
      "its constants could not be listed (re-export the model with torch "
      "2.13 or newer)";
  CudaDelegateHandle handle;
  constant_entries = {
      {"weight", reinterpret_cast<aoti::AtenTensorHandle>(&device_constant)}};
#ifdef _WIN32
  handle.extract_constants_map = refuse_extract_constants_map;
  EXPECT_EQ(describe_host_constants(handle), reexport);
#else
  handle.extract_constants_map = fake_extract_constants_map;
  EXPECT_EQ(describe_host_constants(handle), "");
  constant_entries.push_back(
      {"flag", reinterpret_cast<aoti::AtenTensorHandle>(&host_constant)});
  EXPECT_EQ(
      describe_host_constants(handle), "constant 'flag' is in host memory");
#endif

  handle.extract_constants_map = nullptr;
  EXPECT_EQ(describe_host_constants(handle), reexport);
}

TEST_F(
    CudaBackendExecuteTest,
    GraphMetricsCountCapturesAndReplayAcrossRecapture) {
  handle_.run_single_threaded = fake_run;
  if (!handle_.cuda_graph_state.start_warmup()) {
    GTEST_SKIP() << "CUDA graph allocator unavailable";
  }
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(execute(input_, output_), Error::Ok);
  }
  const auto first = handle_.cuda_graph_state.metrics;
  EXPECT_EQ(first.captures, 1);
  EXPECT_GT(first.replays, first.captures);
  EXPECT_EQ(first.capture_failures, 0);
  handle_.cuda_graph_state.recapture();
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(execute(input_, output_), Error::Ok);
  }
  EXPECT_EQ(handle_.cuda_graph_state.metrics.captures, 2);
  EXPECT_GT(handle_.cuda_graph_state.metrics.replays, first.replays);
  EXPECT_EQ(handle_.cuda_graph_state.metrics.capture_failures, 0);
}

TEST(CudaGraphStateTest, MetricsSurviveMoveAndResourceRelease) {
  CudaGraphState source;
  source.metrics = {2, 11, 1};
  CudaGraphState moved(std::move(source));
  EXPECT_EQ(source.metrics.captures, 0);
  EXPECT_EQ(moved.metrics.captures, 2);
  moved.release();
  EXPECT_EQ(moved.metrics.replays, 11);
  CudaGraphState assigned;
  assigned = std::move(moved);
  EXPECT_EQ(moved.metrics.replays, 0);
  EXPECT_EQ(assigned.metrics.captures, 2);
  EXPECT_EQ(assigned.metrics.replays, 11);
  EXPECT_EQ(assigned.metrics.capture_failures, 1);
}

#if defined(EXECUTORCH_BUILD_EXTENSION_LLM)
class PreparedCache final : public CudaKVCache {
 public:
  Result<bool> note_handle(CudaDelegateHandle*) override {
    return false;
  }
  void forget_handle(CudaDelegateHandle*) override {}
  Error rebind_for_execute(CudaDelegateHandle*) override {
    return rebind_error;
  }
  Error prepare_step(int64_t width, cudaStream_t) override {
    ++prepares;
    EXPECT_EQ(width, 4);
    if (prepared) {
      return Error::InvalidState;
    }
    prepared = prepare_error == Error::Ok;
    return prepare_error;
  }
  Error commit_step(int64_t width) override {
    ++commits;
    EXPECT_EQ(width, 4);
    if (commit_error == Error::Ok) {
      prepared = false;
    }
    return commit_error;
  }
  Error abort_step() override {
    ++aborts;
    if (abort_error == Error::Ok) {
      prepared = false;
    }
    return abort_error;
  }
  OffGraphKVMetrics metrics() const override {
    return {};
  }

  bool prepared = false;
  int prepares = 0;
  int commits = 0;
  int aborts = 0;
  Error prepare_error = Error::Ok;
  Error rebind_error = Error::Ok;
  Error commit_error = Error::Ok;
  Error abort_error = Error::Ok;
};

TEST_F(CudaBackendExecuteTest, FailedPreparationDoesNotAbort) {
  PreparedCache cache;
  handle_.kv_cache = &cache;
  cache.prepare_error = Error::MemoryAllocationFailed;
  EXPECT_EQ(execute(input_, output_), Error::MemoryAllocationFailed);
  EXPECT_FALSE(program_ran);
  EXPECT_FALSE(cache.prepared);
  EXPECT_EQ(cache.prepares, 1);
  EXPECT_EQ(cache.commits, 0);
  EXPECT_EQ(cache.aborts, 0);
}

TEST_F(CudaBackendExecuteTest, FailedRebindAbortsAndAllowsNextForward) {
  PreparedCache cache;
  handle_.kv_cache = &cache;
  cache.rebind_error = Error::InvalidArgument;
  EXPECT_EQ(execute(input_, output_), Error::InvalidArgument);
  EXPECT_FALSE(program_ran);
  EXPECT_FALSE(cache.prepared);
  EXPECT_EQ(cache.aborts, 1);
  EXPECT_EQ(cache.commits, 0);

  cache.rebind_error = Error::Ok;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_TRUE(program_ran);
  EXPECT_FALSE(cache.prepared);
  EXPECT_EQ(cache.prepares, 2);
  EXPECT_EQ(cache.commits, 1);
  EXPECT_EQ(cache.aborts, 1);
}

TEST_F(CudaBackendExecuteTest, FailedProgramAbortsAndAllowsNextForward) {
  PreparedCache cache;
  handle_.kv_cache = &cache;
  program_error = Error::Internal;
  EXPECT_EQ(execute(input_, output_), Error::Internal);
  EXPECT_TRUE(program_ran);
  EXPECT_FALSE(cache.prepared);
  EXPECT_EQ(cache.commits, 0);
  EXPECT_EQ(cache.aborts, 1);

  program_error = Error::Ok;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_FALSE(cache.prepared);
  EXPECT_EQ(cache.prepares, 2);
  EXPECT_EQ(cache.commits, 1);
  EXPECT_EQ(cache.aborts, 1);
}

TEST_F(CudaBackendExecuteTest, FailedCommitAbortsAndAllowsNextForward) {
  PreparedCache cache;
  handle_.kv_cache = &cache;
  cache.commit_error = Error::Internal;
  EXPECT_EQ(execute(input_, output_), Error::Internal);
  EXPECT_TRUE(program_ran);
  EXPECT_FALSE(cache.prepared);
  EXPECT_EQ(cache.commits, 1);
  EXPECT_EQ(cache.aborts, 1);

  cache.commit_error = Error::Ok;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_FALSE(cache.prepared);
  EXPECT_EQ(cache.prepares, 2);
  EXPECT_EQ(cache.commits, 2);
  EXPECT_EQ(cache.aborts, 1);
}

TEST_F(CudaBackendExecuteTest, SuccessfulForwardCommitsWithoutAbort) {
  PreparedCache cache;
  handle_.kv_cache = &cache;
  EXPECT_EQ(execute(input_, output_), Error::Ok);
  EXPECT_TRUE(program_ran);
  EXPECT_FALSE(cache.prepared);
  EXPECT_EQ(cache.prepares, 1);
  EXPECT_EQ(cache.commits, 1);
  EXPECT_EQ(cache.aborts, 0);
}

TEST_F(CudaBackendExecuteTest, FailedAbortPreservesOriginalError) {
  PreparedCache cache;
  handle_.kv_cache = &cache;
  cache.rebind_error = Error::InvalidArgument;
  cache.abort_error = Error::Internal;
  EXPECT_EQ(execute(input_, output_), Error::InvalidArgument);
  EXPECT_FALSE(program_ran);
  EXPECT_TRUE(cache.prepared);
  EXPECT_EQ(cache.aborts, 1);
}
#endif

} // namespace

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef EXECUTORCH_PYBINDINGS_CUDA
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/cuda/device_guard.h>
#include <executorch/extension/cuda/runtime_api.h>
#endif

namespace executorch::extension::pybindings {

#ifdef EXECUTORCH_PYBINDINGS_CUDA
// A failed query counts as no capture, so the call goes on as it would outside
// one.
inline cudaStreamCaptureStatus caller_stream_capture_status() {
  const auto stream = executorch::extension::cuda::getCallerStream();
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (stream.has_value() &&
      cudaStreamIsCapturing(*stream, &capture) != cudaSuccess) {
    (void)cudaGetLastError();
    return cudaStreamCaptureStatusNone;
  }
  return capture;
}
#endif

// Whether the stream selected with executorch.runtime.cuda.stream() is
// capturing a CUDA graph. Nothing runs during a capture, so the boundary has
// nothing to wait for: the capture orders a call after the work recorded on
// that stream before it, and before the work recorded after it. A device wait
// would also end the capture.
inline bool caller_stream_is_capturing() {
#ifdef EXECUTORCH_PYBINDINGS_CUDA
  return caller_stream_capture_status() != cudaStreamCaptureStatusNone;
#else
  return false;
#endif
}

// Whether that capture still records into a graph. Unlike
// caller_stream_is_capturing(), false for an invalidated capture: the bindings
// still refuse calls during one, but it makes no graph.
inline bool caller_stream_capture_is_active() {
#ifdef EXECUTORCH_PYBINDINGS_CUDA
  return caller_stream_capture_status() == cudaStreamCaptureStatusActive;
#else
  return false;
#endif
}

// The capture orders only work on the selected stream's device, so a GPU tensor
// on another device would need a wait, which would end the capture. Selecting a
// stream on another device is refused where CUDA can tell, so the capture is
// taken to be on device 0.
inline void refuse_other_device_during_capture(int index) {
  if (index != 0 && caller_stream_is_capturing()) {
    throw std::runtime_error(
        "A tensor on CUDA device " + std::to_string(index) +
        " needs a wait for that device, which the CUDA graph capture on the "
        "selected stream does not allow. During a capture, use only CPU "
        "tensors and tensors on CUDA device 0");
  }
}

#if defined(EXECUTORCH_PYBINDINGS_CUDA) && !defined(EXECUTORCH_USE_HIP)
// Memory of dropped results that another library got, through __dlpack__ or as
// a method output returned without a copy. That library may still use it on a
// stream the default stream does not wait for, such as a torch side stream, and
// the pool would hand it out again at once, so it is freed only after the next
// wait for its device. A drop runs on whatever thread lets go of the last
// reference, and a device wait there would end a CUDA graph capture on another
// thread, so the drop only records it.
struct DroppedCudaBlock {
  void* data;
  int device;
  // Frees memory that does not come from the CUDA allocator's pool, such as a
  // method output, which a CUDA graph kept. Null for pool memory.
  void (*free)(void*, int);
};

struct DroppedCudaResults {
  std::mutex mutex;
  std::vector<DroppedCudaBlock> blocks;
};

inline DroppedCudaResults& dropped_cuda_results() {
  // Never destroyed: results can still be dropped while the process exits.
  static auto* dropped = new DroppedCudaResults();
  return *dropped;
}

inline bool has_dropped_cuda_results(int index) {
  auto& dropped = dropped_cuda_results();
  const std::lock_guard<std::mutex> lock(dropped.mutex);
  for (const auto& block : dropped.blocks) {
    if (block.device == index) {
      return true;
    }
  }
  return false;
}

// Waits for device `index`, which must be selected, then frees the memory of
// results dropped before the wait started. Results dropped during the wait
// stay recorded for the next one. If the wait fails, the memory stays recorded
// and the error is cleared, so the next CUDA call, even in another library,
// does not report it.
inline cudaError_t synchronize_and_free_dropped_cuda_results(int index) {
  auto& dropped = dropped_cuda_results();
  std::vector<DroppedCudaBlock> pending;
  {
    const std::lock_guard<std::mutex> lock(dropped.mutex);
    // One pass, since a loop that shares and drops results can record many
    // blocks.
    auto& blocks = dropped.blocks;
    const auto first_pending = std::partition(
        blocks.begin(), blocks.end(), [index](const DroppedCudaBlock& block) {
          return block.device != index;
        });
    pending.assign(first_pending, blocks.end());
    blocks.erase(first_pending, blocks.end());
  }
  const auto status = cudaDeviceSynchronize();
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    const std::lock_guard<std::mutex> lock(dropped.mutex);
    dropped.blocks.insert(dropped.blocks.end(), pending.begin(), pending.end());
    return status;
  }
  if (pending.empty()) {
    return cudaSuccess;
  }
  for (const auto& block : pending) {
    if (block.free != nullptr) {
      block.free(block.data, block.device);
    } else {
      executorch::extension::cuda::CudaAllocator::deallocate_async(
          block.data, index, nullptr);
    }
  }
  // A cudaMalloc, such as one from torch, and a trim of the pool can use the
  // memory only once these frees have run.
  const auto freed_status = cudaStreamSynchronize(nullptr);
  if (freed_status != cudaSuccess) {
    (void)cudaGetLastError();
  }
  return freed_status;
}

inline void record_dropped_cuda_result(
    void* data,
    int index,
    void (*free)(void*, int) = nullptr) {
  auto& dropped = dropped_cuda_results();
  const std::lock_guard<std::mutex> lock(dropped.mutex);
  dropped.blocks.push_back({data, index, free});
}

// Memory of a result that no other library got is used only by these bindings:
// by copies on the legacy default stream, and by method calls, which wait for
// the device before they return. So its drop frees it at once on
// cudaStreamPerThread, which runs after work on the legacy default stream but,
// unlike that stream, does not wait for other blocking streams, one of which
// may be capturing a CUDA graph. The drop then waits for that stream, so that a
// cudaMalloc, such as one from torch, can use the memory, as it could after the
// cudaFree this replaced. In relaxed mode, these calls do not end a CUDA graph
// capture on another thread.
inline void free_unshared_cuda_result(void* data, int index) {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  (void)cudaThreadExchangeStreamCaptureMode(&mode);
  {
    auto guard = executorch::extension::cuda::CUDAGuard::create(index);
    // While this thread captures a CUDA graph on cudaStreamPerThread, a free
    // and a wait there would end the capture, so the next wait for the device
    // frees the memory instead.
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (guard.ok() &&
        cudaStreamIsCapturing(cudaStreamPerThread, &capture) == cudaSuccess &&
        capture == cudaStreamCaptureStatusNone) {
      executorch::extension::cuda::CudaAllocator::deallocate_async(
          data, index, cudaStreamPerThread);
      (void)cudaStreamSynchronize(cudaStreamPerThread);
    } else {
      record_dropped_cuda_result(data, index);
    }
    (void)cudaGetLastError();
  }
  (void)cudaThreadExchangeStreamCaptureMode(&mode);
}

// CUDA runs this on a thread of its own, which must not call CUDA, once the
// graph that kept the memory, and every graph made from it, is destroyed.
inline void CUDART_CB record_memory_kept_by_graph(void* block) {
  const std::unique_ptr<DroppedCudaBlock> kept(
      static_cast<DroppedCudaBlock*>(block));
  record_dropped_cuda_result(kept->data, kept->device, kept->free);
}

// For memory dropped while the selected stream captures a CUDA graph. A replay
// of the graph may still use it, so the graph keeps it until the graph and
// every graph made from it are destroyed, and then it is freed with `free`,
// after the next wait for its device. A failed capture makes no graph, so the
// memory is only recorded for that wait.
inline void keep_cuda_memory_during_capture(
    void* data,
    int index,
    void (*free)(void*, int)) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaGraph_t graph = nullptr;
  if (cudaStreamGetCaptureInfo(
          executorch::extension::cuda::getCallerStream().value_or(nullptr),
          &status,
          nullptr,
          &graph) != cudaSuccess) {
    (void)cudaGetLastError();
    ET_LOG(
        Error,
        "GPU memory was dropped during a CUDA graph capture, and CUDA could "
        "not report the capture; the memory is not freed");
    return;
  }
  if (status != cudaStreamCaptureStatusActive) {
    record_dropped_cuda_result(data, index, free);
    return;
  }
  auto block =
      std::make_unique<DroppedCudaBlock>(DroppedCudaBlock{data, index, free});
  cudaUserObject_t owner = nullptr;
  if (cudaUserObjectCreate(
          &owner,
          block.get(),
          record_memory_kept_by_graph,
          1,
          cudaUserObjectNoDestructorSync) == cudaSuccess) {
    block.release();
    if (cudaGraphRetainUserObject(graph, owner, 1, cudaGraphUserObjectMove) ==
        cudaSuccess) {
      return;
    }
  }
  (void)cudaGetLastError();
  ET_LOG(
      Error,
      "GPU memory was dropped during a CUDA graph capture, and the graph "
      "could not keep it; the memory is not freed");
}

// Frees memory from allocate_cuda_result when its last owner drops it.
inline void release_cuda_result(void* data, int index, bool shared) {
  if (caller_stream_is_capturing()) {
    keep_cuda_memory_during_capture(data, index, nullptr);
    return;
  }
  if (shared) {
    record_dropped_cuda_result(data, index);
    return;
  }
  free_unshared_cuda_result(data, index);
}

// The deleter of memory from allocate_cuda_result.
struct CudaResultRelease {
  explicit CudaResultRelease(int index) : index(index) {}
  CudaResultRelease(const CudaResultRelease& other)
      : index(other.index), shared(other.shared.load()) {}

  void operator()(void* data) const {
    release_cuda_result(data, index, shared.load());
  }

  int index;
  // Set once another library can get the memory, through __dlpack__ or as a
  // method output returned without a copy.
  std::atomic<bool> shared{false};
};

// Memory for allocate_cuda_result, on the default stream, which the copies
// into and out of results use. A device wait would end a CUDA graph capture on
// another thread, so the memory of dropped shared results is taken back only
// when the pool cannot grow without it.
inline executorch::runtime::Result<void*> allocate_result_memory(
    size_t nbytes,
    int index) {
  using executorch::extension::cuda::CudaAllocator;
  auto allocation = CudaAllocator::allocate_async(nbytes, index, nullptr);
  if (allocation.ok() || !has_dropped_cuda_results(index)) {
    return allocation;
  }
  const auto status = synchronize_and_free_dropped_cuda_results(index);
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("Failed to synchronize CUDA device ") +
        std::to_string(index) + ": " + cudaGetErrorString(status));
  }
  return CudaAllocator::allocate_async(nbytes, index, nullptr);
}
#endif

// Marks memory from allocate_cuda_result as got by another library, so its
// drop waits for the next wait for its device. Other memory is left alone.
inline void mark_cuda_result_shared(const std::shared_ptr<void>& memory) {
#if defined(EXECUTORCH_PYBINDINGS_CUDA) && !defined(EXECUTORCH_USE_HIP)
  if (auto* release = std::get_deleter<CudaResultRelease>(memory)) {
    release->shared = true;
  }
#else
  (void)memory;
#endif
}

// Memory for uploads, clones and DLPack copies. Callers make and drop these on
// every call, and cudaMalloc and cudaFree can each wait in the driver behind
// other processes, so on a device with memory pools they use the CUDA
// allocator's pool, which keeps freed memory for later allocations. ROCm builds
// keep cudaMalloc and cudaFree, since the ROCm allocator has no fallback for a
// device without memory pools.
inline std::shared_ptr<void> allocate_cuda_result(size_t nbytes, int index) {
  if (caller_stream_is_capturing()) {
    throw std::runtime_error(
        "An ExecuTorchResult needs new GPU memory during a CUDA graph capture "
        "on the selected stream, and the graph could keep using that memory "
        "after the result is freed. Make uploads and copies before the "
        "capture");
  }
#if defined(EXECUTORCH_PYBINDINGS_CUDA) && !defined(EXECUTORCH_USE_HIP)
  // The allocator serves the pool of the current device, so this also keeps the
  // memory on the requested device.
  auto guard = executorch::extension::cuda::CUDAGuard::create(index);
  if (!guard.ok()) {
    (void)cudaGetLastError();
    throw std::runtime_error(
        "Failed to select CUDA device " + std::to_string(index));
  }
  auto allocation = allocate_result_memory(nbytes, index);
  if (!allocation.ok()) {
    throw std::runtime_error(
        "Failed to allocate CUDA memory for an ExecuTorchResult");
  }
  return std::shared_ptr<void>(allocation.get(), CudaResultRelease(index));
#elif defined(EXECUTORCH_PYBINDINGS_CUDA) && defined(EXECUTORCH_USE_HIP)
  const auto type = executorch::runtime::etensor::DeviceType::CUDA;
  auto* allocator = executorch::runtime::get_device_allocator(type);
  if (allocator == nullptr) {
    // The CUDA delegate registers the allocator, and may not be linked.
    allocator = &executorch::extension::cuda::CudaAllocator::instance();
  }
  auto allocation = allocator->allocate(nbytes, index);
  if (!allocation.ok()) {
    throw std::runtime_error(
        "Failed to allocate CUDA memory for an ExecuTorchResult");
  }
  return std::shared_ptr<void>(
      allocation.get(), [allocator, index](void* data) {
        // As in release_cuda_result, the graph may still use the memory.
        if (caller_stream_is_capturing()) {
          ET_LOG(
              Error,
              "An ExecuTorchResult was dropped during a CUDA graph capture; "
              "its memory is not freed");
          return;
        }
        allocator->deallocate(data, index);
      });
#else
  (void)nbytes;
  (void)index;
  throw std::runtime_error(
      "CUDA tensor interchange requires bindings built with CUDA support");
#endif
}

// Allocates host memory pinned for DMA, so copies between it and a device
// transfer at pinned rather than pageable speed. Returns an empty pointer
// when this build has no CUDA support or pinning fails; the caller then
// falls back to ordinary host memory, which only loses speed.
inline std::shared_ptr<void> allocate_pinned_host_buffer(size_t nbytes) {
#ifdef EXECUTORCH_PYBINDINGS_CUDA
  void* data = nullptr;
  const auto status = cudaMallocHost(&data, nbytes);
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  return std::shared_ptr<void>(
      data, [](void* pointer) { (void)cudaFreeHost(pointer); });
#else
  (void)nbytes;
  return nullptr;
#endif
}

// A device wait cannot finish while the selected stream captures a graph, and
// the failed wait would end the capture, so the call is refused with what to
// change instead.
inline void refuse_device_wait_during_capture() {
  if (caller_stream_is_capturing()) {
    throw std::runtime_error(
        "This call has to wait for the GPU, which the CUDA graph capture on "
        "the selected stream does not allow. Converting a torch input into "
        "the exported layout waits, so pass inputs in that layout. "
        "ExecuTorchResult.to_host(), get_attribute(), torch.from_dlpack() and "
        "other __dlpack__() calls without stream=-1 wait too, so make them "
        "outside the capture");
  }
}

// A tensor handed across the Python boundary carries no readiness event, and
// another library may write it on any stream, so the boundary waits for the
// whole device, even inside an executorch.runtime.cuda stream block. While that
// block's stream captures a CUDA graph, the wait is refused instead.
inline void synchronize_cuda_device(int index) {
#ifdef EXECUTORCH_PYBINDINGS_CUDA
  refuse_device_wait_during_capture();
  auto guard = executorch::extension::cuda::CUDAGuard::create(index);
  if (!guard.ok()) {
    throw std::runtime_error(
        "Failed to select CUDA device " + std::to_string(index));
  }
#ifndef EXECUTORCH_USE_HIP
  const auto status = synchronize_and_free_dropped_cuda_results(index);
#else
  const auto status = cudaDeviceSynchronize();
#endif
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("Failed to synchronize CUDA tensor storage: ") +
        cudaGetErrorString(status));
  }
#else
  (void)index;
  throw std::runtime_error(
      "CUDA tensor interchange requires bindings built with CUDA support");
#endif
}

// Gives memory the CUDA allocator's pools hold but no result uses back to the
// GPU, for other processes, as torch.cuda.empty_cache() does for torch.
inline void empty_cuda_cache() {
#if defined(EXECUTORCH_PYBINDINGS_CUDA) && !defined(EXECUTORCH_USE_HIP)
  refuse_device_wait_during_capture();
  std::vector<int> devices;
  {
    auto& dropped = dropped_cuda_results();
    const std::lock_guard<std::mutex> lock(dropped.mutex);
    for (const auto& block : dropped.blocks) {
      devices.push_back(block.device);
    }
  }
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    (void)cudaGetLastError();
    count = 0;
  }
  for (int device = 0; device < count; ++device) {
    if (executorch::extension::cuda::CudaAllocator::pool_for_device(device) !=
        nullptr) {
      devices.push_back(device);
    }
  }
  std::sort(devices.begin(), devices.end());
  devices.erase(std::unique(devices.begin(), devices.end()), devices.end());
  // One failing device does not keep the others from giving memory back.
  std::string failure;
  for (const int device : devices) {
    try {
      synchronize_cuda_device(device);
    } catch (const std::runtime_error& error) {
      if (failure.empty()) {
        failure = error.what();
      }
      continue;
    }
    auto* pool =
        executorch::extension::cuda::CudaAllocator::pool_for_device(device);
    if (pool == nullptr) {
      continue;
    }
    const auto status = cudaMemPoolTrimTo(pool, 0);
    if (status != cudaSuccess) {
      (void)cudaGetLastError();
      if (failure.empty()) {
        failure = std::string("Failed to release cached CUDA memory: ") +
            cudaGetErrorString(status);
      }
    }
  }
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }

#endif
}

// Checked before selecting the device: a failed selection leaves an error
// pending that the next CUDA call, even in another library, would report.
inline void require_cuda_device(int index) {
#ifdef EXECUTORCH_PYBINDINGS_CUDA
  int count = 0;
  const auto status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(
        std::string("Failed to query CUDA devices: ") +
        cudaGetErrorString(status));
  }
  if (index < 0 || index >= count) {
    throw std::invalid_argument(
        "CUDA device " + std::to_string(index) + " is not available; " +
        std::to_string(count) + " CUDA devices are visible");
  }
#else
  (void)index;
  throw std::runtime_error(
      "CUDA tensor interchange requires bindings built with CUDA support");
#endif
}

// Values match cudaMemcpyKind, so a direction converts to it directly.
enum class CudaCopy {
  HostToDevice = 1,
  DeviceToHost = 2,
  DeviceToDevice = 3,
};

// Runs `function` with CUDA device `index` current, then restores the previous
// device. Some DLPack producers export a CUDA tensor only while its device is
// the current one.
template <typename Function>
auto with_cuda_device(int index, Function&& function) {
#ifdef EXECUTORCH_PYBINDINGS_CUDA
  require_cuda_device(index);
  auto guard = executorch::extension::cuda::CUDAGuard::create(index);
  if (!guard.ok()) {
    throw std::runtime_error(
        "Failed to select CUDA device " + std::to_string(index));
  }
  return function();
#else
  // Without CUDA support, using the capsule fails later with a clear error.
  (void)index;
  return function();
#endif
}

// Copies on the legacy default stream. A copy to the host returns once it has
// finished. A copy to the device may still be in flight when this returns, but
// it runs before anything queued afterwards on a blocking stream, including the
// delegates' cudaStreamPerThread; a result holding such memory still waits for
// the device before another library or a call reads it.
inline void copy_cuda_storage(
    void* destination,
    const void* source,
    size_t nbytes,
    int index,
    CudaCopy direction = CudaCopy::DeviceToDevice) {
#ifdef EXECUTORCH_PYBINDINGS_CUDA
  auto guard = executorch::extension::cuda::CUDAGuard::create(index);
  if (!guard.ok()) {
    throw std::runtime_error(
        "Failed to select CUDA device " + std::to_string(index));
  }
  const auto status = cudaMemcpy(
      destination, source, nbytes, static_cast<cudaMemcpyKind>(direction));
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("Failed to copy CUDA tensor storage: ") +
        cudaGetErrorString(status));
  }
#else
  (void)destination;
  (void)source;
  (void)nbytes;
  (void)index;
  (void)direction;
  throw std::runtime_error(
      "CUDA tensor interchange requires bindings built with CUDA support");
#endif
}

} // namespace executorch::extension::pybindings

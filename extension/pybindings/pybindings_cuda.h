/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef EXECUTORCH_PYBINDINGS_CUDA
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/cuda/device_guard.h>
#include <executorch/extension/cuda/runtime_api.h>
#endif

namespace executorch::extension::pybindings {

#if defined(EXECUTORCH_PYBINDINGS_CUDA) && !defined(EXECUTORCH_USE_HIP)
// The stream that frees dropped results on the current device `index`. It is
// made with the device's first result, while the GPU still has memory: a
// thread's cudaStreamPerThread is made at its first use, which fails when the
// GPU is full. Like that stream, it runs after work on the legacy default
// stream but does not wait for other blocking streams, one of which may be
// capturing a CUDA graph, and nothing captures on it. Drops can come until the
// process exits, so neither the stream nor this table is ever destroyed.
inline cudaError_t cuda_result_free_stream(int index, cudaStream_t* stream) {
  static auto* mutex = new std::mutex();
  static auto* streams = new std::vector<cudaStream_t>();
  const std::lock_guard<std::mutex> lock(*mutex);
  if (static_cast<size_t>(index) >= streams->size()) {
    streams->resize(index + 1, nullptr);
  }
  cudaStream_t& slot = (*streams)[index];
  cudaError_t status = cudaSuccess;
  if (slot == nullptr) {
    status = cudaStreamCreate(&slot);
    if (status != cudaSuccess) {
      (void)cudaGetLastError();
      slot = nullptr;
    }
  }
  *stream = slot;
  return status;
}

// Memory of a result that no other library got is used only by these bindings:
// by copies on the legacy default stream, and by method calls, which wait for
// the device before they return. So its drop frees it at once on the device's
// free stream and waits for that, so that a cudaMalloc, such as one from torch,
// can use the memory. In relaxed mode, these calls do not end a CUDA graph
// capture on any thread.
inline void free_unshared_cuda_result(void* data, int index) {
  using executorch::extension::cuda::CudaAllocator;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  (void)cudaThreadExchangeStreamCaptureMode(&mode);
  {
    auto guard = executorch::extension::cuda::CUDAGuard::create(index);
    cudaStream_t stream = nullptr;
    cudaError_t status = guard.ok() ? cuda_result_free_stream(index, &stream)
                                    : cudaErrorInvalidDevice;
    if (status == cudaSuccess) {
      CudaAllocator::deallocate_async(data, index, stream);
      status = cudaStreamSynchronize(stream);
      if (status != cudaSuccess) {
        ET_LOG(
            Error,
            "Failed to free the memory of a dropped ExecuTorchResult on CUDA "
            "device %d: %s",
            index,
            cudaGetErrorString(status));
      }
    } else {
      ET_LOG(
          Error,
          "Could not free the memory of a dropped ExecuTorchResult on CUDA "
          "device %d at once, so it is freed after the next device wait: %s",
          index,
          cudaGetErrorString(status));
      CudaAllocator::deallocate_after_device_wait(data, index);
    }
    (void)cudaGetLastError();
  }
  (void)cudaThreadExchangeStreamCaptureMode(&mode);
}

// Frees memory from allocate_cuda_result when its last owner drops it. Memory
// another library got, through __dlpack__ or as a method output returned
// without a copy, may still be used on a stream the default stream does not
// wait for, such as a torch side stream, and the pool would hand it out again
// at once. Only a wait for the whole device makes that safe for work on that
// device, and such a wait here, on whatever thread drops the result, would end
// a CUDA graph capture on another thread. So the allocator frees it after the
// next device wait.
inline void release_cuda_result(void* data, int index, bool shared) {
  if (shared) {
    executorch::extension::cuda::CudaAllocator::deallocate_after_device_wait(
        data, index);
    return;
  }
  free_unshared_cuda_result(data, index);
}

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

#endif

// Marks memory from allocate_cuda_result as got by another library, so its
// drop leaves it to the next device wait. Other memory is left alone.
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
// keep cudaMalloc and cudaFree, since the allocator there cannot free memory
// another library got after a device wait.
inline std::shared_ptr<void> allocate_cuda_result(size_t nbytes, int index) {
#if defined(EXECUTORCH_PYBINDINGS_CUDA) && !defined(EXECUTORCH_USE_HIP)
  // The allocator serves the pool of the current device, so this also keeps the
  // memory on the requested device.
  auto guard = executorch::extension::cuda::CUDAGuard::create(index);
  if (!guard.ok()) {
    (void)cudaGetLastError();
    throw std::runtime_error(
        "Failed to select CUDA device " + std::to_string(index));
  }
  // Made now, while the GPU has memory, for the drop.
  cudaStream_t free_stream = nullptr;
  (void)cuda_result_free_stream(index, &free_stream);
  // On the default stream, which the copies into and out of results use.
  auto allocation = executorch::extension::cuda::CudaAllocator::allocate_async(
      nbytes, index, nullptr);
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
      allocation.get(),
      [allocator, index](void* data) { allocator->deallocate(data, index); });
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

// A tensor handed across the Python boundary carries no readiness event, and
// another library may write it on any stream, so the boundary waits for the
// whole device, even inside an executorch.runtime.cuda stream block.
inline void synchronize_cuda_device(int index) {
#ifdef EXECUTORCH_PYBINDINGS_CUDA
  auto guard = executorch::extension::cuda::CUDAGuard::create(index);
  if (!guard.ok()) {
    throw std::runtime_error(
        "Failed to select CUDA device " + std::to_string(index));
  }
#ifndef EXECUTORCH_USE_HIP
  const auto status =
      executorch::extension::cuda::CudaAllocator::synchronize_device(index);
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
  using executorch::extension::cuda::CudaAllocator;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    (void)cudaGetLastError();
    count = 0;
  }
  // One failing device does not keep the others from giving memory back.
  std::string failure;
  for (int device = 0; device < count; ++device) {
    if (CudaAllocator::pool_for_device(device) == nullptr &&
        !CudaAllocator::has_memory_after_device_wait(device)) {
      continue;
    }
    try {
      synchronize_cuda_device(device);
    } catch (const std::runtime_error& error) {
      if (failure.empty()) {
        failure = error.what();
      }
      continue;
    }
    CudaAllocator::release_cached_memory(device);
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

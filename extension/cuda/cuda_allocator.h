/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/cuda/export.h>
#include <executorch/extension/cuda/runtime_api.h>
#include <executorch/runtime/core/device_allocator.h>

namespace executorch::extension::cuda {

/**
 * CUDA implementation of DeviceAllocator.
 *
 * Uses cudaMalloc/cudaFree for allocation and cudaMemcpy for host-device
 * transfers. The CUDA backend registers instance() with the
 * DeviceAllocatorRegistry when it is linked. Linking only this library does
 * not register it.
 *
 * All CUDA memory operations in the CUDA backend should go through this
 * allocator for consistent memory management.
 */
class EXECUTORCH_EXTENSION_CUDA_API CudaAllocator final
    : public executorch::runtime::DeviceAllocator {
 public:
  /**
   * Allocates device memory aligned to `alignment`, a power of two. Above 256
   * bytes, the one cudaMalloc call reserves alignment minus one extra bytes
   * and the result is rounded up. Free the result with deallocate(), not
   * cudaFree() or deallocate_async(), since it may not be the pointer
   * cudaMalloc returned.
   */
  executorch::runtime::Result<void*> allocate(
      size_t nbytes,
      executorch::runtime::etensor::DeviceIndex index,
      size_t alignment = kDefaultAlignment) override;

  void deallocate(void* ptr, executorch::runtime::etensor::DeviceIndex index)
      override;

  executorch::runtime::Error copy_host_to_device(
      void* dst,
      const void* src,
      size_t nbytes,
      executorch::runtime::etensor::DeviceIndex index) override;

  executorch::runtime::Error copy_device_to_host(
      void* dst,
      const void* src,
      size_t nbytes,
      executorch::runtime::etensor::DeviceIndex index) override;

  executorch::runtime::etensor::DeviceType device_type() const override;

  /**
   * Waits for the stream that copies use: the caller stream when one is set,
   * otherwise the default stream of the device.
   */
  executorch::runtime::Error synchronize(
      executorch::runtime::etensor::DeviceIndex index) override;

  /// Returns the global CudaAllocator singleton.
  static CudaAllocator& instance();

  // --- Async (stream-based) operations for SlimTensor/Storage layer ---

  /**
   * Allocate device memory asynchronously on the given CUDA stream, from this
   * allocator's pool for the device. On a device without memory pools it falls
   * back to cudaMalloc, which the caller's stream ordering still covers, and
   * refuses while `stream` is capturing a CUDA graph.
   */
  static executorch::runtime::Result<void*> allocate_async(
      size_t nbytes,
      executorch::runtime::etensor::DeviceIndex index,
      cudaStream_t stream);

  /**
   * Deallocate device memory asynchronously on the given CUDA stream. Memory on
   * a device without memory pools is released with cudaFree instead, except
   * while `stream` is capturing a CUDA graph, when it is kept because the graph
   * may still use it.
   */
  static void deallocate_async(
      void* ptr,
      executorch::runtime::etensor::DeviceIndex index,
      cudaStream_t stream);

#if !defined(EXECUTORCH_USE_HIP)
  /**
   * Frees memory from allocate_async() once all work on its device has
   * finished, for memory that other code may still use on streams this
   * allocator cannot see. The memory is freed by the next
   * synchronize_device() for its device, or by an allocation on that device
   * that runs out of memory: allocate(), allocate_async() and
   * allocate_stream_ordered() then wait for the device and try once more,
   * unless their stream captures a CUDA graph. A caller that cannot wait for
   * the whole device itself uses this: such a wait ends a CUDA graph capture
   * on another stream or thread, and then fails, so the memory stays queued
   * and the allocation fails.
   *
   * Not declared on ROCm, where the allocator keeps no pool to hand the memory
   * out again early.
   *
   * @param free Frees `ptr` instead of deallocate_stream_ordered(), for
   *     memory that did not come from allocate_async(). Runs after the device
   *     wait, on the waiting thread, with the device current, in relaxed
   *     capture mode, and while the wait holds a lock for the device. It has
   *     to finish its free before it returns, since nothing waits for it
   *     afterwards. It must not call cudaDeviceSynchronize() or use the legacy
   *     default stream, which ends a capture another thread began after the
   *     wait, though cudaFree is allowed in relaxed mode. It must not call
   *     synchronize_device() for the device, directly or through an allocation
   *     here that runs out of memory. It cannot report a failure, so memory it
   *     fails to free is not queued again.
   */
  static void deallocate_after_device_wait(
      void* ptr,
      executorch::runtime::etensor::DeviceIndex index,
      void (*free)(void*) = nullptr);

  /**
   * Waits for all work on a device, then frees the memory passed to
   * deallocate_after_device_wait() for it before the wait started: pool memory
   * on deallocation_stream_for_device(), then waiting for it, and other memory
   * with cudaFree. A capture another thread began on a blocking stream after
   * the device wait stays intact. Memory stays queued if the wait or its free
   * fails, and the last error is cleared. A sticky error, such as a fault in a
   * kernel, still fails later CUDA calls.
   *
   * @param index The device, which this switches to for the wait.
   * @return The result of the wait, or of the wait for the frees.
   */
  static cudaError_t synchronize_device(
      executorch::runtime::etensor::DeviceIndex index);

  /**
   * Whether memory passed to deallocate_after_device_wait() for a device is
   * still queued. Memory that a free pass in progress has taken off the queue
   * does not count.
   */
  static bool has_memory_after_device_wait(
      executorch::runtime::etensor::DeviceIndex index);
#endif // !EXECUTORCH_USE_HIP

  /**
   * Whether this allocator uses memory pools on a device; if not, it falls back
   * to cudaMalloc and CUDA graphs are off. A first call can make the device's
   * deallocation stream, and a failure lasts. Always true on ROCm.
   *
   * @param index Device to query, or a negative value for the current one.
   */
  static bool memory_pools_supported(
      executorch::runtime::etensor::DeviceIndex index);

  /**
   * Stream-ordered scratch from the device default pool, which is what
   * cudaMallocAsync on `stream` gives, for callers that do not want this
   * allocator's retaining pool. On a device without memory pools it falls back
   * to cudaMalloc, and refuses while `stream` is capturing a CUDA graph, since
   * a synchronous allocation cannot be recorded into one.
   *
   * @param index The device `stream` belongs to.
   */
  static executorch::runtime::Result<void*> allocate_stream_ordered(
      size_t nbytes,
      executorch::runtime::etensor::DeviceIndex index,
      cudaStream_t stream);

  /**
   * Frees memory from allocate_stream_ordered on the same device and stream.
   * Returns Error::Internal when the free fails (cudaFreeAsync, or cudaFree on
   * a device without memory pools), and Error::NotSupported when such a device
   * keeps the block because `stream` is capturing a CUDA graph.
   */
  static executorch::runtime::Error deallocate_stream_ordered(
      void* ptr,
      executorch::runtime::etensor::DeviceIndex index,
      cudaStream_t stream);

  /**
   * Return unused memory from this allocator's shared pools to the driver.
   *
   * All delegates using this allocator share its pools and retention threshold.
   * Trimming may release any delegate's cached blocks, making its next
   * allocation slower. Live allocations and the device default pool are
   * unaffected. Unused graph memory is trimmed device-wide only on devices
   * this allocator has a pool entry for.
   *
   * Call after device work has finished. This function does not synchronize;
   * only frees already observed by the driver can be released. The CUDA
   * backend calls it when its last handle is destroyed, even if other
   * delegates still use the allocator.
   *
   * Does nothing on ROCm. HIP has equivalents for all of these calls; this
   * repository's CUDA-to-HIP compatibility header does not alias them yet.
   *
   * @param index Device to release on, or a negative value to release every
   *     device this allocator has a pool entry for. This means every device,
   * not the current one, which is what a negative value means elsewhere in this
   *     class: a delegate is often torn down from a thread that is not current
   *     on the device it ran on, so releasing only the current device would
   * leave that memory held.
   */
  static void release_cached_memory(
      executorch::runtime::etensor::DeviceIndex index);

#if !defined(EXECUTORCH_USE_HIP)
  /**
   * The shared memory pool this allocator uses on a device, or nullptr if it
   * has not allocated there or the pool could not be created.
   *
   * Exposed so a caller can observe this pool alone, which is not visible
   * through the device default pool. The KV pool uses it to return unused
   * memory to the driver before retrying a failed K/V allocation.
   *
   * Not declared on ROCm: the pool code is compiled out there, so there is
   * nothing to observe and the pool type needs no HIP alias.
   *
   * @param index Device to query, or a negative value for the current one.
   */
  static cudaMemPool_t pool_for_device(
      executorch::runtime::etensor::DeviceIndex index);

  /**
   * The blocking stream that synchronize_device() frees queued memory on, made
   * when the allocator first checks the device for memory pools, usually at
   * its first allocation, and kept until the process exits. It runs after work
   * on the legacy default stream but does not wait for other blocking streams.
   * Callers may only free this allocator's memory on it and wait for it. They
   * must not capture on it, queue other work on it, or destroy it. Returns
   * nullptr if the device cannot be determined or selected or the stream cannot
   * be made. A later call tries again. A device without memory pools never
   * makes it, and a failed first check keeps memory_pools_supported() false.
   *
   * @param index The device, or a negative value for the current one.
   */
  static cudaStream_t deallocation_stream_for_device(
      executorch::runtime::etensor::DeviceIndex index);
#endif // !EXECUTORCH_USE_HIP

  /**
   * Copy memory asynchronously on the given CUDA stream.
   * The caller supplies the copy direction.
   */
  static executorch::runtime::Error memcpy_async(
      void* dst,
      const void* src,
      size_t nbytes,
      cudaMemcpyKind direction,
      cudaStream_t stream);

 private:
  CudaAllocator() = default;
  CudaAllocator(const CudaAllocator&) = delete;
  CudaAllocator& operator=(const CudaAllocator&) = delete;
  CudaAllocator(CudaAllocator&&) = delete;
  CudaAllocator& operator=(CudaAllocator&&) = delete;
};

} // namespace executorch::extension::cuda

namespace executorch::backends::cuda {
// Preserve source compatibility for callers of the former backend header.
using ::executorch::extension::cuda::CudaAllocator;
} // namespace executorch::backends::cuda

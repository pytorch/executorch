/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cuda/runtime/cuda_virtual_buffer.h>

#include <algorithm>

#if !defined(EXECUTORCH_USE_HIP)
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/cuda/device_guard.h>
#include <executorch/runtime/platform/log.h>
#endif

namespace executorch::backends::cuda {

using ::executorch::runtime::Error;

#if defined(EXECUTORCH_USE_HIP)

size_t CudaVirtualBuffer::granularity(int) {
  return 0;
}

runtime::Result<std::unique_ptr<CudaVirtualBuffer>> CudaVirtualBuffer::reserve(
    int,
    size_t) {
  return Error::NotSupported;
}

CudaVirtualBuffer::~CudaVirtualBuffer() = default;

Error CudaVirtualBuffer::map(size_t) {
  return Error::NotSupported;
}

void CudaVirtualBuffer::truncate(size_t) {}

#else

namespace {

// Resolved through the runtime (CUDA 12.5 or later), so the backend needs no
// link against the driver library. All null when the driver lacks any of
// them.
struct DriverApi {
  PFN_cuDeviceGet_v2000 device_get{nullptr};
  PFN_cuDeviceGetAttribute_v2000 device_attribute{nullptr};
  PFN_cuDeviceTotalMem_v3020 total_memory{nullptr};
  PFN_cuMemGetAllocationGranularity_v10020 granularity{nullptr};
  PFN_cuMemAddressReserve_v10020 address_reserve{nullptr};
  PFN_cuMemAddressFree_v10020 address_free{nullptr};
  PFN_cuMemCreate_v10020 create{nullptr};
  PFN_cuMemRelease_v10020 release{nullptr};
  PFN_cuMemMap_v10020 map{nullptr};
  PFN_cuMemUnmap_v10020 unmap{nullptr};
  PFN_cuMemSetAccess_v10020 set_access{nullptr};
};

template <typename Fn>
bool resolve(const char* symbol, Fn& out) {
  cudaDriverEntryPointQueryResult status{};
  void* fn = nullptr;
  if (cudaGetDriverEntryPointByVersion(
          symbol, &fn, 12000, cudaEnableDefault, &status) != cudaSuccess ||
      status != cudaDriverEntryPointSuccess) {
    return false;
  }
  out = reinterpret_cast<Fn>(fn);
  return true;
}

const DriverApi* driver_api() {
  static const DriverApi* api = []() -> const DriverApi* {
    static DriverApi table;
    const bool ok = resolve("cuDeviceGet", table.device_get) &&
        resolve("cuDeviceGetAttribute", table.device_attribute) &&
        resolve("cuDeviceTotalMem", table.total_memory) &&
        resolve("cuMemGetAllocationGranularity", table.granularity) &&
        resolve("cuMemAddressReserve", table.address_reserve) &&
        resolve("cuMemAddressFree", table.address_free) &&
        resolve("cuMemCreate", table.create) &&
        resolve("cuMemRelease", table.release) &&
        resolve("cuMemMap", table.map) && resolve("cuMemUnmap", table.unmap) &&
        resolve("cuMemSetAccess", table.set_access);
    return ok ? &table : nullptr;
  }();
  return api;
}

CUmemAllocationProp device_memory(int device) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}

size_t round_up(size_t bytes, size_t granularity) {
  return (bytes + granularity - 1) / granularity * granularity;
}

} // namespace

size_t CudaVirtualBuffer::granularity(int device) {
  const DriverApi* api = driver_api();
  CUdevice handle{};
  int supported = 0;
  if (api == nullptr || api->device_get(&handle, device) != CUDA_SUCCESS ||
      api->device_attribute(
          &supported,
          CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
          handle) != CUDA_SUCCESS ||
      supported == 0) {
    return 0;
  }
  const CUmemAllocationProp prop = device_memory(device);
  size_t granularity = 0;
  if (api->granularity(
          &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) !=
      CUDA_SUCCESS) {
    return 0;
  }
  return granularity;
}

runtime::Result<std::unique_ptr<CudaVirtualBuffer>> CudaVirtualBuffer::reserve(
    int device,
    size_t max_bytes) {
  const size_t granularity = CudaVirtualBuffer::granularity(device);
  ET_CHECK_OR_RETURN_ERROR(
      granularity > 0,
      NotSupported,
      "CudaVirtualBuffer: device %d has no virtual memory management",
      device);
  const DriverApi* api = driver_api();
  CUdevice handle{};
  size_t device_bytes = 0;
  ET_CHECK_OR_RETURN_ERROR(
      api->device_get(&handle, device) == CUDA_SUCCESS &&
          api->total_memory(&device_bytes, handle) == CUDA_SUCCESS,
      Internal,
      "CudaVirtualBuffer: cannot query device %d",
      device);
  const size_t reserved = round_up(std::max<size_t>(max_bytes, 1), granularity);
  std::unique_ptr<CudaVirtualBuffer> buffer(
      new CudaVirtualBuffer(device, granularity, reserved, device_bytes));
  const CUresult result =
      api->address_reserve(&buffer->base_, reserved, granularity, 0, 0);
  if (result != CUDA_SUCCESS) {
    buffer->base_ = 0;
    ET_LOG(
        Error,
        "CudaVirtualBuffer: cannot reserve %zu bytes of address space: %d",
        reserved,
        static_cast<int>(result));
    return Error::MemoryAllocationFailed;
  }
  return buffer;
}

CudaVirtualBuffer::CudaVirtualBuffer(
    int device,
    size_t granularity,
    size_t reserved,
    size_t device_bytes)
    : device_(device),
      granularity_(granularity),
      reserved_(reserved),
      device_bytes_(device_bytes) {}

CudaVirtualBuffer::~CudaVirtualBuffer() {
  if (base_ == 0) {
    return;
  }
  const DriverApi* api = driver_api();
  if (mapped_ > 0) {
    (void)api->unmap(base_, mapped_);
  }
  (void)api->address_free(base_, reserved_);
}

// Each extension is its own physical allocation. Its handle is released once
// mapped: the mapping keeps the memory alive until it is unmapped.
// An extension larger than the device is refused up front: where device
// memory can be oversubscribed (WSL), the driver may take minutes to fail it.
// Out of memory, it retries once after the CUDA allocator's pool, which keeps
// what it frees, gives that memory back.
Error CudaVirtualBuffer::map(size_t bytes) {
  const size_t target = std::min(reserved_, round_up(bytes, granularity_));
  if (target <= mapped_) {
    return Error::Ok;
  }
  const DriverApi* api = driver_api();
  const size_t extension = target - mapped_;
  ET_CHECK_OR_RETURN_ERROR(
      extension <= device_bytes_,
      MemoryAllocationFailed,
      "CudaVirtualBuffer: %zu bytes exceed device %d",
      extension,
      device_);
  const CUdeviceptr at = base_ + mapped_;
  const CUmemAllocationProp prop = device_memory(device_);
  CUmemGenericAllocationHandle handle{};
  CUresult result = api->create(&handle, extension, &prop, 0);
  if (result == CUDA_ERROR_OUT_OF_MEMORY) {
    const auto guard =
        ::executorch::extension::cuda::CUDAGuard::create(device_);
    (void)guard;
    (void)cudaDeviceSynchronize();
    ::executorch::extension::cuda::CudaAllocator::release_cached_memory(
        device_);
    result = api->create(&handle, extension, &prop, 0);
  }
  if (result != CUDA_SUCCESS) {
    ET_LOG(
        Error,
        "CudaVirtualBuffer: cannot allocate %zu bytes on device %d: %d",
        extension,
        device_,
        static_cast<int>(result));
    return Error::MemoryAllocationFailed;
  }
  result = api->map(at, extension, 0, handle, 0);
  if (result == CUDA_SUCCESS) {
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    result = api->set_access(at, extension, &access, 1);
    if (result != CUDA_SUCCESS) {
      (void)api->unmap(at, extension);
    }
  }
  (void)api->release(handle);
  if (result != CUDA_SUCCESS) {
    ET_LOG(
        Error,
        "CudaVirtualBuffer: cannot map %zu bytes on device %d: %d",
        extension,
        device_,
        static_cast<int>(result));
    return result == CUDA_ERROR_OUT_OF_MEMORY ? Error::MemoryAllocationFailed
                                              : Error::Internal;
  }
  mapped_ = target;
  extension_ends_.push_back(target);
  return Error::Ok;
}

void CudaVirtualBuffer::truncate(size_t bytes) {
  const DriverApi* api = driver_api();
  while (!extension_ends_.empty()) {
    const size_t begin = extension_ends_.size() > 1
        ? extension_ends_[extension_ends_.size() - 2]
        : 0;
    if (begin < bytes) {
      break;
    }
    (void)api->unmap(base_ + begin, extension_ends_.back() - begin);
    extension_ends_.pop_back();
    mapped_ = begin;
  }
}

#endif // EXECUTORCH_USE_HIP

} // namespace executorch::backends::cuda

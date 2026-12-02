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

#include <atomic>
#include <map>
#include <mutex>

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

void CudaVirtualBuffer::set_arena_limit(int, size_t) {}

size_t CudaVirtualBuffer::arena_bytes(int) {
  return 0;
}

void CudaVirtualBuffer::release_arena(int) {}

void CudaVirtualBuffer::release_all_arenas() {}

void CudaVirtualBuffer::set_fault_injection(const FaultInjection&) {}

size_t CudaVirtualBuffer::chunks_created() {
  return 0;
}

size_t CudaVirtualBuffer::chunks_released() {
  return 0;
}

int CudaVirtualBuffer::create_attempts() {
  return 0;
}

CudaVirtualBuffer::~CudaVirtualBuffer() = default;

Error CudaVirtualBuffer::map(size_t, const MapOptions&) {
  return Error::NotSupported;
}

Error CudaVirtualBuffer::map(size_t) {
  return Error::NotSupported;
}

void CudaVirtualBuffer::commit() {}

void CudaVirtualBuffer::truncate(size_t) {}

void CudaVirtualBuffer::rollback_to(size_t) {}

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
#if CUDART_VERSION >= 12000
  cudaDriverEntryPointQueryResult status{};
  void* fn = nullptr;
#if CUDART_VERSION >= 12050
  const cudaError_t error = cudaGetDriverEntryPointByVersion(
      symbol, &fn, 12000, cudaEnableDefault, &status);
#else
  const cudaError_t error =
      cudaGetDriverEntryPoint(symbol, &fn, cudaEnableDefault, &status);
#endif
  if (error != cudaSuccess || status != cudaDriverEntryPointSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  out = reinterpret_cast<Fn>(fn);
  return true;
#else
  // Older runtimes: no virtual memory management, so pools copy to grow.
  (void)symbol;
  (void)out;
  return false;
#endif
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

// Spare physical chunks per device, by size. Shared by every buffer on the
// device, so memory one pool trims is what another pool grows into.
struct Arena {
  std::multimap<size_t, CUmemGenericAllocationHandle> spare;
  size_t bytes = 0;
  size_t limit = CudaVirtualBuffer::kDefaultArenaLimitBytes;
  // Live buffers on the device; the arena empties when the last one goes.
  int buffers = 0;
};

// Test-only faults, and the counts they are checked against. Leaked, like the
// arena table below, so buffers destroyed during static destruction still
// find them.
struct Faults {
  std::mutex mutex;
  CudaVirtualBuffer::FaultInjection config;
  // Whether any fault is configured; production never sets it, so the hooks
  // below never take the mutex: inject() costs a relaxed fetch_add (the
  // attempt count) and a relaxed load of this flag, inject_flag() the load.
  std::atomic<bool> armed{false};
  std::atomic<int> creates{0};
  std::atomic<int> maps{0};
};

Faults& faults() {
  static Faults* table = new Faults();
  return *table;
}

std::atomic<size_t> created_chunks{0};
std::atomic<size_t> released_chunks{0};

// Whether the next creation (or mapping) is to fail by injection.
bool inject(
    int CudaVirtualBuffer::FaultInjection::*from,
    std::atomic<int> Faults::*count) {
  Faults& f = faults();
  const int nth = (f.*count).fetch_add(1, std::memory_order_relaxed) + 1;
  if (!f.armed.load(std::memory_order_relaxed)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(f.mutex);
  return f.config.*from > 0 && nth >= f.config.*from;
}

bool inject_flag(bool CudaVirtualBuffer::FaultInjection::*flag) {
  Faults& f = faults();
  if (!f.armed.load(std::memory_order_relaxed)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(f.mutex);
  return f.config.*flag;
}

CUresult create_chunk(
    CUmemGenericAllocationHandle* handle,
    size_t bytes,
    const CUmemAllocationProp* prop) {
  if (inject(
          &CudaVirtualBuffer::FaultInjection::fail_create_from,
          &Faults::creates)) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  const CUresult result = driver_api()->create(handle, bytes, prop, 0);
  if (result == CUDA_SUCCESS) {
    created_chunks.fetch_add(1, std::memory_order_relaxed);
  }
  return result;
}

void release_chunk(CUmemGenericAllocationHandle handle) {
  released_chunks.fetch_add(1, std::memory_order_relaxed);
  (void)driver_api()->release(handle);
}

std::mutex& arena_mutex() {
  static std::mutex* mutex = new std::mutex();
  return *mutex;
}

std::map<int, Arena>& arenas() {
  static auto* table = new std::map<int, Arena>();
  return *table;
}

// The largest spare chunk no larger than `most`; false = none.
bool take_spare(
    int device,
    size_t most,
    CUmemGenericAllocationHandle& handle,
    size_t& bytes) {
  std::lock_guard<std::mutex> lock(arena_mutex());
  Arena& arena = arenas()[device];
  auto it = arena.spare.upper_bound(most);
  if (it == arena.spare.begin()) {
    return false;
  }
  --it;
  bytes = it->first;
  handle = it->second;
  arena.bytes -= bytes;
  arena.spare.erase(it);
  return true;
}

// Keeps an unmapped chunk for reuse, or releases it beyond the limit.
void give_back(int device, CUmemGenericAllocationHandle handle, size_t bytes) {
  {
    std::lock_guard<std::mutex> lock(arena_mutex());
    Arena& arena = arenas()[device];
    if (arena.bytes + bytes <= arena.limit) {
      arena.spare.emplace(bytes, handle);
      arena.bytes += bytes;
      return;
    }
  }
  release_chunk(handle);
}

void trim_arena(int device, size_t limit) {
  std::vector<CUmemGenericAllocationHandle> released;
  {
    std::lock_guard<std::mutex> lock(arena_mutex());
    Arena& arena = arenas()[device];
    while (arena.bytes > limit && !arena.spare.empty()) {
      auto largest = std::prev(arena.spare.end());
      arena.bytes -= largest->first;
      released.push_back(largest->second);
      arena.spare.erase(largest);
    }
  }
  for (const auto handle : released) {
    release_chunk(handle);
  }
}

} // namespace

void CudaVirtualBuffer::set_fault_injection(const FaultInjection& config) {
  Faults& f = faults();
  std::lock_guard<std::mutex> lock(f.mutex);
  f.config = config;
  f.creates.store(0, std::memory_order_relaxed);
  f.maps.store(0, std::memory_order_relaxed);
  f.armed.store(
      config.no_vmm || config.fail_reserve || config.fail_create_from > 0 ||
          config.fail_map_from > 0 || config.fail_set_access,
      std::memory_order_relaxed);
}

size_t CudaVirtualBuffer::chunks_created() {
  return created_chunks.load(std::memory_order_relaxed);
}

size_t CudaVirtualBuffer::chunks_released() {
  return released_chunks.load(std::memory_order_relaxed);
}

int CudaVirtualBuffer::create_attempts() {
  return faults().creates.load(std::memory_order_relaxed);
}

size_t CudaVirtualBuffer::granularity(int device) {
  if (inject_flag(&FaultInjection::no_vmm)) {
    return 0;
  }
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

void CudaVirtualBuffer::set_arena_limit(int device, size_t bytes) {
  if (driver_api() == nullptr) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(arena_mutex());
    arenas()[device].limit = bytes;
  }
  trim_arena(device, bytes);
}

size_t CudaVirtualBuffer::arena_bytes(int device) {
  std::lock_guard<std::mutex> lock(arena_mutex());
  const auto it = arenas().find(device);
  return it == arenas().end() ? 0 : it->second.bytes;
}

void CudaVirtualBuffer::release_arena(int device) {
  if (driver_api() != nullptr) {
    trim_arena(device, 0);
  }
}

void CudaVirtualBuffer::release_all_arenas() {
  if (driver_api() == nullptr) {
    return;
  }
  std::vector<int> devices;
  {
    std::lock_guard<std::mutex> lock(arena_mutex());
    for (const auto& [device, arena] : arenas()) {
      devices.push_back(device);
    }
  }
  for (const int device : devices) {
    trim_arena(device, 0);
  }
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
  const CUresult result = inject_flag(&FaultInjection::fail_reserve)
      ? CUDA_ERROR_OUT_OF_MEMORY
      : api->address_reserve(&buffer->base_, reserved, granularity, 0, 0);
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
      device_bytes_(device_bytes) {
  std::lock_guard<std::mutex> lock(arena_mutex());
  ++arenas()[device_].buffers;
}

// The last buffer on a device takes the arena with it: nothing on the device
// can map its chunks any more, and other allocators can use that memory.
CudaVirtualBuffer::~CudaVirtualBuffer() {
  if (base_ != 0) {
    rollback_to(0);
    (void)driver_api()->address_free(base_, reserved_);
  }
  bool last = false;
  {
    std::lock_guard<std::mutex> lock(arena_mutex());
    last = --arenas()[device_].buffers == 0;
  }
  if (last) {
    trim_arena(device_, 0);
  }
}

// An extension larger than the device is refused up front: where device
// memory can be oversubscribed (WSL), the driver may take minutes to fail it.
// A quiet extension is also refused when it exceeds the device's free memory
// plus the arena, since nobody waits for it. Otherwise, out of memory, it
// retries once after the arena's spare chunks, and whatever `reclaim` gives
// back, are released.
Error CudaVirtualBuffer::map(size_t bytes, const MapOptions& options) {
  const size_t target = std::min(reserved_, round_up(bytes, granularity_));
  if (target <= mapped_) {
    return Error::Ok;
  }
  const DriverApi* api = driver_api();
  const size_t extension = target - mapped_;
  if (extension > device_bytes_) {
    if (!options.quiet) {
      ET_LOG(
          Error,
          "CudaVirtualBuffer: %zu bytes exceed device %d",
          extension,
          device_);
    }
    return Error::MemoryAllocationFailed;
  }
  if (options.quiet) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    const auto guard =
        ::executorch::extension::cuda::CUDAGuard::create(device_);
    (void)guard;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
      if (extension > free_bytes + arena_bytes(device_)) {
        return Error::MemoryAllocationFailed;
      }
    } else {
      (void)cudaGetLastError();
    }
  }
  const CUmemAllocationProp prop = device_memory(device_);
  const size_t largest =
      std::max(granularity_, kMaxChunkBytes / granularity_ * granularity_);
  const size_t first_new = chunks_.size();
  size_t offset = mapped_;
  CUresult result = CUDA_SUCCESS;
  bool retried = options.quiet;
  // Back where it came from: the arena for a spare chunk, the driver for one
  // this call created.
  auto drop = [&](const Chunk& chunk) {
    if (chunk.fresh) {
      release_chunk(chunk.handle);
    } else {
      give_back(device_, chunk.handle, chunk.bytes);
    }
  };
  while (offset < target) {
    const size_t remaining = target - offset;
    Chunk chunk{0, 0, false};
    if (!take_spare(device_, remaining, chunk.handle, chunk.bytes)) {
      chunk.bytes = std::min(remaining, largest);
      chunk.fresh = true;
      result = create_chunk(&chunk.handle, chunk.bytes, &prop);
      if (result == CUDA_ERROR_OUT_OF_MEMORY && !retried) {
        retried = true;
        release_arena(device_);
        if (options.reclaim) {
          options.reclaim();
        }
        result = create_chunk(&chunk.handle, chunk.bytes, &prop);
      }
      if (result != CUDA_SUCCESS) {
        break;
      }
    }
    result = inject(&FaultInjection::fail_map_from, &Faults::maps)
        ? CUDA_ERROR_INVALID_VALUE
        : api->map(base_ + offset, chunk.bytes, 0, chunk.handle, 0);
    if (result != CUDA_SUCCESS) {
      drop(chunk);
      break;
    }
    chunks_.push_back(chunk);
    offset += chunk.bytes;
  }
  if (result == CUDA_SUCCESS) {
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    result = inject_flag(&FaultInjection::fail_set_access)
        ? CUDA_ERROR_INVALID_VALUE
        : api->set_access(base_ + mapped_, offset - mapped_, &access, 1);
  }
  if (result != CUDA_SUCCESS) {
    // All or nothing: what this call mapped goes back, unread.
    while (chunks_.size() > first_new) {
      const Chunk chunk = chunks_.back();
      offset -= chunk.bytes;
      (void)api->unmap(base_ + offset, chunk.bytes);
      drop(chunk);
      chunks_.pop_back();
    }
    if (!options.quiet) {
      ET_LOG(
          Error,
          "CudaVirtualBuffer: cannot map %zu bytes on device %d: %d",
          extension,
          device_,
          static_cast<int>(result));
    }
    return result == CUDA_ERROR_OUT_OF_MEMORY ? Error::MemoryAllocationFailed
                                              : Error::Internal;
  }
  mapped_ = target;
  return Error::Ok;
}

Error CudaVirtualBuffer::map(size_t bytes) {
  return map(bytes, MapOptions{});
}

void CudaVirtualBuffer::commit() {
  for (Chunk& chunk : chunks_) {
    chunk.fresh = false;
  }
}

void CudaVirtualBuffer::truncate(size_t bytes) {
  unmap_from(bytes, /*release_fresh=*/false);
}

void CudaVirtualBuffer::rollback_to(size_t bytes) {
  unmap_from(bytes, /*release_fresh=*/true);
}

void CudaVirtualBuffer::unmap_from(size_t bytes, bool release_fresh) {
  const DriverApi* api = driver_api();
  while (!chunks_.empty() && mapped_ - chunks_.back().bytes >= bytes) {
    const Chunk chunk = chunks_.back();
    mapped_ -= chunk.bytes;
    (void)api->unmap(base_ + mapped_, chunk.bytes);
    if (release_fresh && chunk.fresh) {
      release_chunk(chunk.handle);
    } else {
      give_back(device_, chunk.handle, chunk.bytes);
    }
    chunks_.pop_back();
  }
}

#endif // EXECUTORCH_USE_HIP

} // namespace executorch::backends::cuda

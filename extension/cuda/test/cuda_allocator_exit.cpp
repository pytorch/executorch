/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/cuda/cuda_allocator.h>

#include <cstdio>
#include <cstdlib>

using namespace executorch::extension::cuda;

namespace {
// The memory of the device is three of these, as on a Jetson AGX Thor.
constexpr size_t kThird = size_t{41} << 30;
// The driver rounds the limit of a pool up, by less than 32 MiB.
constexpr size_t kLimit = kThird + 32 * 1024 * 1024;
alignas(4096) char storage[8192];
void* rounded = nullptr;
executorch::runtime::DeviceAllocator* allocator = nullptr;
int frees = 0;
int trims = 0;
int granted_peers = 0;
int pools_created = 0;
int second_pool_blocks = 0;
bool pool_is_full = false;
bool wait_frees_enough = true;
bool second_pool_is_full = false;
bool second_pool_is_refused = false;
cudaError_t full_pool_error = cudaErrorMemoryAllocation;
bool stream_captures = false;
bool integrated = true;
uint64_t first_pool_held = 0;
cudaError_t last_error = cudaSuccess;
const auto fake_pool = reinterpret_cast<cudaMemPool_t>(storage + 256);
const auto second_pool = reinterpret_cast<cudaMemPool_t>(storage + 512);
const auto own_stream = reinterpret_cast<cudaStream_t>(storage + 768);

void fail(const char* message) {
  std::fprintf(stderr, "%s\n", message);
  std::_Exit(1);
}

// Delegates free memory and trim pools from their own static destructors, so
// the allocator and both of its tables must outlive every exit handler.
void free_at_exit() {
  frees = 0;
  // Through the base class, as the device allocator registry calls it.
  allocator->deallocate(rounded, -1);
  if (frees != 1) {
    fail("late deallocation did not free the original block");
  }
  CudaAllocator::release_cached_memory(-1);
  if (trims != 1) {
    fail("late trim did not reach the pool");
  }
}
} // namespace

// Stand-ins keep the test independent of GPU packing and driver teardown order.
extern "C" {
cudaError_t cudaGetDevice(int* device) {
  *device = 0;
  return cudaSuccess;
}

cudaError_t cudaGetDeviceCount(int* count) {
  *count = 2;
  return cudaSuccess;
}

cudaError_t cudaDeviceCanAccessPeer(int* can_access, int, int) {
  *can_access = 1;
  return cudaSuccess;
}

cudaError_t cudaMalloc(void** ptr, size_t) {
  *ptr = storage + 256;
  return cudaSuccess;
}

cudaError_t cudaFree(void* ptr) {
  if (ptr != storage + 256) {
    fail("late deallocation lost the original block");
  }
  ++frees;
  return cudaSuccess;
}

cudaError_t cudaMemPoolCreate(
    cudaMemPool_t* pool,
    const cudaMemPoolProps* props) {
  if (props->location.id != 0) {
    fail("a pool was made for the wrong device");
  }
  if (second_pool_is_refused) {
    return cudaErrorMemoryAllocation;
  }
  *pool = ++pools_created == 1 ? fake_pool : second_pool;
  return cudaSuccess;
}

cudaError_t
cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr, void* value) {
  const bool keeps_freed_memory = *static_cast<uint64_t*>(value) != 0;
  if (keeps_freed_memory != (pool == fake_pool)) {
    fail("the wrong pool keeps freed memory");
  }
  return cudaSuccess;
}

cudaError_t cudaMemPoolSetAccess(
    cudaMemPool_t pool,
    const cudaMemAccessDesc* access,
    size_t count) {
  if ((pool != fake_pool && pool != second_pool) || count != 1 ||
      access->location.type != cudaMemLocationTypeDevice ||
      access->location.id != 1 ||
      access->flags != cudaMemAccessFlagsProtReadWrite) {
    fail("the pool granted the wrong access");
  }
  ++granted_peers;
  return cudaSuccess;
}

cudaError_t cudaMallocFromPoolAsync(
    void** ptr,
    size_t nbytes,
    cudaMemPool_t pool,
    cudaStream_t stream) {
  if (pool == fake_pool ? pool_is_full : second_pool_is_full) {
    last_error = full_pool_error;
    return last_error;
  }
  if (pool != fake_pool) {
    if (pool != second_pool || (nbytes != kLimit && nbytes != 1024) ||
        stream != own_stream) {
      fail("the wrong memory came from the second pool");
    }
    ++second_pool_blocks;
  }
  *ptr = storage + 4096;
  return cudaSuccess;
}

cudaError_t cudaMallocAsync(void**, size_t, cudaStream_t) {
  fail("the memory came from the device default pool");
  return cudaSuccess;
}

cudaError_t cudaGetLastError() {
  const cudaError_t error = last_error;
  last_error = cudaSuccess;
  return error;
}

const char* cudaGetErrorString(cudaError_t) {
  return "stand-in error";
}

cudaError_t cudaThreadExchangeStreamCaptureMode(cudaStreamCaptureMode*) {
  return cudaSuccess;
}

// The wait frees the queued memory, which can give the pool room again.
cudaError_t cudaDeviceSynchronize() {
  pool_is_full = pool_is_full && !wait_frees_enough;
  return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t) {
  return cudaSuccess;
}

cudaError_t cudaStreamIsCapturing(
    cudaStream_t stream,
    cudaStreamCaptureStatus* status) {
  *status = stream_captures && stream == own_stream
      ? cudaStreamCaptureStatusActive
      : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}

cudaError_t cudaFreeAsync(void*, cudaStream_t) {
  return cudaSuccess;
}

cudaError_t cudaMemPoolTrimTo(cudaMemPool_t pool, size_t) {
  if (pool != fake_pool) {
    fail("a trim reached the wrong pool");
  }
  ++trims;
  return cudaSuccess;
}

cudaError_t cudaDeviceGraphMemTrim(int) {
  return cudaSuccess;
}

// Every device has memory pools. `integrated` says whether the GPU shares its
// memory with the CPU.
cudaError_t
cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device) {
  if (device != 0) {
    fail("another device was asked");
  }
  *value = attribute != cudaDevAttrIntegrated || integrated;
  return cudaSuccess;
}

cudaError_t cudaMemGetInfo(size_t* available, size_t* total) {
  *available = 0;
  *total = 3 * kThird;
  return cudaSuccess;
}

cudaError_t cudaMemPoolGetAttribute(
    cudaMemPool_t pool,
    cudaMemPoolAttr attribute,
    void* value) {
  if (stream_captures) {
    fail("the size of a pool was asked during a CUDA graph capture");
  }
  // What the pool holds now can be less, when another thread trims it.
  if (pool != fake_pool || attribute != cudaMemPoolAttrReservedMemHigh) {
    fail("the wrong memory of a pool counts");
  }
  *static_cast<uint64_t*>(value) = first_pool_held;
  return cudaSuccess;
}
}

int main() {
  // Registered before the allocator's state exists, so this handler runs after
  // the destructors of anything built later.
  if (std::atexit(free_at_exit) != 0) {
    return 1;
  }
  allocator = &CudaAllocator::instance();
  auto result = allocator->allocate(1024, -1, 4096);
  if (!result.ok() || result.get() != storage + 4096) {
    fail("allocate did not round the block up");
  }
  rounded = result.get();

  auto pooled = CudaAllocator::allocate_async(1024, -1, nullptr);
  if (!pooled.ok()) {
    fail("allocate_async did not create the pool");
  }
  // Pool memory is reachable from a peer device only after this grant.
  if (granted_peers != 1) {
    fail("the new pool did not grant the peer device access");
  }
  CudaAllocator::deallocate_async(pooled.get(), -1, nullptr);

  pool_is_full = true;
  first_pool_held = kLimit;
  if (CudaAllocator::allocate_async(kLimit + 1, -1, own_stream).ok()) {
    fail("a second pool gave more than a third of the memory");
  }
  integrated = false;
  if (CudaAllocator::allocate_async(1024, -1, own_stream).ok()) {
    fail("a GPU with its own memory got a second pool");
  }
  integrated = true;
  full_pool_error = cudaErrorStreamCaptureUnsupported;
  (void)CudaAllocator::allocate_async(1024, -1, own_stream);
  if (pools_created != 1) {
    fail("a second pool came during a CUDA graph capture on another thread");
  }
  full_pool_error = cudaErrorMemoryAllocation;
  second_pool_is_refused = true;
  if (CudaAllocator::allocate_async(1024, -1, own_stream).ok()) {
    fail("the memory came from a pool that the driver refused");
  }
  // The driver can refuse a pool for a moment only.
  second_pool_is_refused = false;
  // The driver counts what other threads ask for before the pool shows it.
  first_pool_held = 0;
  for (const size_t nbytes : {size_t{1024}, kLimit}) {
    auto block = CudaAllocator::allocate_async(nbytes, -1, own_stream);
    if (!block.ok() || block.get() != storage + 4096) {
      fail("the full pool got no second pool");
    }
    first_pool_held = kLimit;
  }
  if (pools_created != 2 || granted_peers != 2) {
    fail("the second pool was not made once and for the peer device too");
  }
  if (last_error != cudaSuccess) {
    fail("the full pool left its error behind");
  }
  CudaAllocator::deallocate_after_device_wait(storage, -1);
  if (!CudaAllocator::allocate_async(kLimit, -1, own_stream).ok() ||
      second_pool_blocks != 2) {
    fail("the first pool did not serve again after a wait gave it room");
  }
  pool_is_full = true;
  wait_frees_enough = false;
  CudaAllocator::deallocate_after_device_wait(storage, -1);
  if (!CudaAllocator::allocate_async(1024, -1, own_stream).ok()) {
    fail("a wait that freed too little kept the second pool from serving");
  }
  stream_captures = true;
  if (CudaAllocator::allocate_async(1024, -1, own_stream).ok()) {
    fail("the second pool gave memory during a CUDA graph capture");
  }
  stream_captures = false;
  second_pool_is_full = true;
  if (CudaAllocator::allocate_async(1024, -1, own_stream).ok() ||
      last_error != cudaSuccess) {
    fail("two full pools gave memory or left their error behind");
  }
  second_pool_is_full = false;
  // More than a third, so that is not the limit of a pool here.
  first_pool_held = kLimit + 1;
  if (CudaAllocator::allocate_async(1024, -1, own_stream).ok()) {
    fail("the second pool gave memory although the first one can grow");
  }
  if (CudaAllocator::pool_for_device(0) != fake_pool) {
    fail("callers that trim the shared pool got the second one");
  }
  return 0;
}

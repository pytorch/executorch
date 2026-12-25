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
alignas(4096) char storage[8192];
void* rounded = nullptr;
executorch::runtime::DeviceAllocator* allocator = nullptr;
int frees = 0;
int trims = 0;
int granted_peers = 0;
int current_device = 0;
constexpr size_t kDeviceMemory = size_t{5} << 30;
const auto fake_pool = reinterpret_cast<cudaMemPool_t>(storage + 256);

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
  if (trims != 3) {
    fail("late trim did not reach every pool");
  }
}
} // namespace

// Stand-ins keep the test independent of GPU packing and driver teardown order.
extern "C" {
cudaError_t cudaGetDevice(int* device) {
  *device = current_device;
  return cudaSuccess;
}

cudaError_t cudaGetDeviceCount(int* count) {
  *count = 2;
  return cudaSuccess;
}

cudaError_t cudaDeviceCanAccessPeer(int* can_access, int, int owner) {
  *can_access = owner == 0;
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

// Device 0 is an integrated GPU, device 1 is not, and the query of device 2
// fails.
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties, int device) {
  properties->integrated = device != 1;
  properties->totalGlobalMem = kDeviceMemory;
  return device == 2 ? cudaErrorInvalidDevice : cudaSuccess;
}

cudaError_t cudaMemPoolCreate(
    cudaMemPool_t* pool,
    const cudaMemPoolProps* props) {
  if (props->maxSize != (props->location.id == 0 ? kDeviceMemory : 0)) {
    fail("the new pool has the wrong maximum size");
  }
  *pool = fake_pool;
  return cudaSuccess;
}

cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t, cudaMemPoolAttr, void*) {
  return cudaSuccess;
}

cudaError_t cudaMemPoolSetAccess(
    cudaMemPool_t pool,
    const cudaMemAccessDesc* access,
    size_t count) {
  if (pool != fake_pool || count != 1 ||
      access->location.type != cudaMemLocationTypeDevice ||
      access->location.id != 1 ||
      access->flags != cudaMemAccessFlagsProtReadWrite) {
    fail("the pool granted the wrong access");
  }
  ++granted_peers;
  return cudaSuccess;
}

cudaError_t
cudaMallocFromPoolAsync(void** ptr, size_t, cudaMemPool_t, cudaStream_t) {
  *ptr = storage + 4096;
  return cudaSuccess;
}

cudaError_t cudaFreeAsync(void*, cudaStream_t) {
  return cudaSuccess;
}

cudaError_t cudaMemPoolTrimTo(cudaMemPool_t pool, size_t) {
  if (pool != fake_pool) {
    fail("late trim lost the pool");
  }
  ++trims;
  return cudaSuccess;
}

cudaError_t cudaDeviceGraphMemTrim(int) {
  return cudaSuccess;
}

// The pooled path, whatever the machine's device reports.
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr, int) {
  *value = 1;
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

  // Only the pool of device 0 may have a maximum size.
  for (int device : {1, 2}) {
    current_device = device;
    if (!CudaAllocator::allocate_async(1024, -1, nullptr).ok()) {
      fail("allocate_async did not create the pool of another device");
    }
  }
  return 0;
}

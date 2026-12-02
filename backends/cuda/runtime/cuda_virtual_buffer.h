/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/result.h>

namespace executorch::backends::cuda {

// Device memory that grows in place: a virtual address range reserved once at
// its largest size, backed by physical memory mapped on demand through CUDA's
// virtual memory management. data() never moves, so kernels, bound constants
// and captured CUDA graphs that hold it stay valid across growth, and growing
// copies nothing.
//
// Physical memory comes in chunks of whole granules, at most kMaxChunkBytes
// each, so a large growth costs a bounded number of driver calls and a
// truncation can give back the tail at chunk granularity. Unmapped chunks go
// to a per-device arena of spare handles, up to a limit, and later growth maps
// them again before creating new ones: fresh physical memory is what spikes,
// occasionally by tens of milliseconds. The arena is emptied when the last
// buffer on its device is destroyed, and on demand (release_arena).
//
// A caller growing several buffers as one unit maps each, then commit()s them
// all, or on failure rolls each back to its earlier mapped_bytes() with
// rollback_to(): chunks created since the last commit go back to the driver
// rather than into the arena, so an undone growth holds no memory.
//
// Mapping is not stream-ordered: it only adds memory past what any queued
// work may touch. Unmapping and destruction are not either, so the caller
// must have drained every use of what they unmap first.
//
// Not built for ROCm yet: there granularity() is 0 and reserve() NotSupported.
class CudaVirtualBuffer final {
 public:
  // The largest physical chunk one map() creates.
  static constexpr size_t kMaxChunkBytes = size_t{64} << 20;
  // Spare chunks the arena keeps per device unless told otherwise.
  static constexpr size_t kDefaultArenaLimitBytes = size_t{256} << 20;

  // The mapping granularity on `device`, or 0 when the driver or the device
  // lacks virtual memory management.
  static size_t granularity(int device);

  // Reserves `max_bytes` of address space on `device`, rounded up to the
  // granularity, mapping none of it. NotSupported when granularity() is 0.
  static runtime::Result<std::unique_ptr<CudaVirtualBuffer>> reserve(
      int device,
      size_t max_bytes);

  // The most spare physical memory the arena keeps for `device`; chunks
  // returned beyond it are released. Lowering it releases the excess.
  static void set_arena_limit(int device, size_t bytes);
  // Spare physical memory the arena holds for `device`.
  static size_t arena_bytes(int device);
  // Releases every spare chunk the arena holds for `device`.
  static void release_arena(int device);
  // The same for every device.
  static void release_all_arenas();

  // How map() treats running out of memory.
  struct MapOptions {
    // For memory mapped ahead of need, whose failure the caller ignores: no
    // reclaim and retry, no error log, and an extension larger than the
    // device's free memory plus the arena is refused without asking the
    // driver.
    bool quiet{false};
    // Otherwise, an out-of-memory creation releases the arena, calls this
    // (when set) to give back memory another allocator caches, and retries
    // once.
    std::function<void()> reclaim;
  };

  // Test-only fault injection; counts start when it is set. Reset with {}.
  // Unarmed (the default), the hooks take no mutex: the chunk creation and
  // mapping hooks cost one relaxed fetch_add (the attempt count) and one
  // relaxed load each, the others one relaxed load.
  struct FaultInjection {
    // granularity() reports 0, as on a device without VMM.
    bool no_vmm{false};
    // Reserving address space fails.
    bool fail_reserve{false};
    // From the Nth physical chunk creation on (1 = the next), every creation
    // runs out of memory. 0 = never.
    int fail_create_from{0};
    // From the Nth mapping on, every cuMemMap fails (not out of memory).
    int fail_map_from{0};
    // Granting access fails (not out of memory).
    bool fail_set_access{false};
  };
  static void set_fault_injection(const FaultInjection& faults);
  // Physical chunks created (not taken from the arena) and released since
  // the process started, for tests that check nothing leaks.
  static size_t chunks_created();
  static size_t chunks_released();
  // Physical chunk creations attempted since the fault injection was set.
  static int create_attempts();

  CudaVirtualBuffer(const CudaVirtualBuffer&) = delete;
  CudaVirtualBuffer& operator=(const CudaVirtualBuffer&) = delete;
  CudaVirtualBuffer(CudaVirtualBuffer&&) = delete;
  CudaVirtualBuffer& operator=(CudaVirtualBuffer&&) = delete;

  // Rolls back to 0 (see rollback_to), then frees the address range.
  ~CudaVirtualBuffer();

  // Makes at least the first `bytes` accessible, rounded up to the
  // granularity and capped at the reservation. All or nothing: on failure the
  // buffer keeps what it had mapped before, chunks this call took from the
  // arena go back to it, and chunks it created are released, so a failure
  // leaves the arena as it found it and holds no memory other allocators
  // could use. On success the chunks it created count as fresh until
  // commit(). MemoryAllocationFailed when the device is out of memory,
  // Internal for other driver failures.
  runtime::Error map(size_t bytes, const MapOptions& options);
  runtime::Error map(size_t bytes);

  // Keeps every chunk mapped so far: none counts as fresh any more, so a later
  // rollback_to() or destruction gives it to the arena like truncate().
  void commit();

  // Unmaps every chunk lying wholly at or past `bytes`, so passing an earlier
  // mapped_bytes() restores it exactly. A chunk straddling `bytes` stays.
  // Every unmapped chunk goes to the arena.
  void truncate(size_t bytes);

  // As truncate(), but a chunk created since the last commit() is released to
  // the driver instead; one taken from the arena goes back to it. Undoing a
  // growth this way leaves the arena as the growth found it.
  void rollback_to(size_t bytes);

  void* data() const {
    return reinterpret_cast<void*>(base_);
  }
  size_t mapped_bytes() const {
    return mapped_;
  }
  size_t reserved_bytes() const {
    return reserved_;
  }
  size_t granule() const {
    return granularity_;
  }

 private:
  struct Chunk {
    unsigned long long handle;
    size_t bytes;
    // Created by map() since the last commit() rather than taken from the
    // arena.
    bool fresh;
  };

  CudaVirtualBuffer(
      int device,
      size_t granularity,
      size_t reserved,
      size_t device_bytes);
  // Unmaps the chunks wholly at or past `bytes`; fresh ones are released when
  // `release_fresh`, the rest go to the arena.
  void unmap_from(size_t bytes, bool release_fresh);

  int device_;
  size_t granularity_;
  size_t reserved_;
  size_t device_bytes_;
  size_t mapped_{0};
  // Mapped chunks in address order, the first starting at base_.
  std::vector<Chunk> chunks_;
  unsigned long long base_{0};
};

} // namespace executorch::backends::cuda

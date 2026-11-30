/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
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
// Mapping is not stream-ordered: it only adds memory past what any queued
// work may touch. Unmapping and destruction are not either, so the caller
// must have drained every use of what they unmap first.
//
// Not built for ROCm yet: there granularity() is 0 and reserve() NotSupported.
class CudaVirtualBuffer final {
 public:
  // The mapping granularity on `device`, or 0 when the driver or the device
  // lacks virtual memory management.
  static size_t granularity(int device);

  // Reserves `max_bytes` of address space on `device`, rounded up to the
  // granularity, mapping none of it. NotSupported when granularity() is 0.
  static runtime::Result<std::unique_ptr<CudaVirtualBuffer>> reserve(
      int device,
      size_t max_bytes);

  CudaVirtualBuffer(const CudaVirtualBuffer&) = delete;
  CudaVirtualBuffer& operator=(const CudaVirtualBuffer&) = delete;
  CudaVirtualBuffer(CudaVirtualBuffer&&) = delete;
  CudaVirtualBuffer& operator=(CudaVirtualBuffer&&) = delete;

  ~CudaVirtualBuffer();

  // Makes at least the first `bytes` accessible, rounded up to the
  // granularity and capped at the reservation. On failure the buffer keeps
  // what it had mapped before.
  runtime::Error map(size_t bytes);

  // Unmaps, and frees, every extension map() added that starts at or past
  // `bytes`, so passing an earlier mapped_bytes() restores it exactly.
  void truncate(size_t bytes);

  void* data() const {
    return reinterpret_cast<void*>(base_);
  }
  size_t mapped_bytes() const {
    return mapped_;
  }
  size_t reserved_bytes() const {
    return reserved_;
  }

 private:
  CudaVirtualBuffer(
      int device,
      size_t granularity,
      size_t reserved,
      size_t device_bytes);

  int device_;
  size_t granularity_;
  size_t reserved_;
  size_t device_bytes_;
  size_t mapped_{0};
  // Where each map() extension ends: unmapping works on whole extensions.
  std::vector<size_t> extension_ends_;
  unsigned long long base_{0};
};

} // namespace executorch::backends::cuda

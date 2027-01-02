/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include "token_mask_kernel.h"

namespace executorch::backends::cuda::batching {
namespace {
constexpr int kThreads = 256;
constexpr int kTile = 4 * kThreads;

template <typename T>
__global__ void mask_kernel(
    const T* logits,
    T* result,
    const int32_t* words,
    uint32_t* status,
    int rows,
    int vocab,
    T neg_inf) {
  const size_t stride = (size_t(vocab) + 31) / 32;
  const T sign = T{1} << (8 * sizeof(T) - 1);
  const T inf = neg_inf ^ sign;
  for (size_t r = blockIdx.y; r < rows; r += gridDim.y) {
    const int32_t* mask = words + r * stride;
    bool finite = false, invalid = false;
#pragma unroll
    for (int part = 0; part < kTile; part += kThreads) {
      const size_t v = size_t(blockIdx.x) * kTile + threadIdx.x + part;
      if (v < vocab) {
        const size_t i = r * vocab + v;
        const T value = logits[i];
        if ((uint32_t(mask[v / 32]) >> (v % 32)) & 1) {
          result[i] = value;
          finite |= (value & ~sign) < inf;
          invalid |= (value & ~sign) >= inf && value != neg_inf;
        } else {
          result[i] = neg_inf;
        }
      }
    }
    const bool has_finite = __syncthreads_or(finite);
    const bool has_invalid = __syncthreads_or(invalid);
    if (threadIdx.x == 0 && (has_finite || has_invalid)) {
      atomicOr(status + r, uint32_t(has_finite | (has_invalid << 1)));
    }
  }
}
} // namespace

bool launch_token_mask(
    const void* logits,
    void* result,
    const int32_t* words,
    uint32_t* status,
    int rows,
    int vocab,
    int element_bytes,
    uint32_t negative_infinity,
    cudaStream_t stream) {
  const dim3 grid(
      (size_t(vocab) + kTile - 1) / kTile, rows > 65535 ? 65535 : rows);
  if (element_bytes == 4) {
    mask_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const uint32_t*>(logits),
        static_cast<uint32_t*>(result),
        words,
        status,
        rows,
        vocab,
        negative_infinity);
  } else {
    mask_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const uint16_t*>(logits),
        static_cast<uint16_t*>(result),
        words,
        status,
        rows,
        vocab,
        uint16_t(negative_infinity));
  }
  return cudaGetLastError() == cudaSuccess;
}
} // namespace executorch::backends::cuda::batching

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <stdexcept>

#include <mlx/mlx.h>

#include <executorch/extension/llm/cache/cache.h>

namespace executorch {
namespace backends {
namespace mlx {

// Emulated quantized KV storage: K/V rows along the last axis rounded through
// the storage type's quantize and dequantize, as kv_codec.h defines them, and
// returned in FP32 for the cache to cast to its kv_dtype. MLX has no packed
// path, so this is how every quantized layer is stored. FP32 is a no-op.
inline ::mlx::core::array emulate_kv_storage(
    const ::mlx::core::array& x,
    ::executorch::extension::llm::cache::KVStorage storage,
    ::mlx::core::StreamOrDevice s) {
  namespace mx = ::mlx::core;
  using ::executorch::extension::llm::cache::KVStorage;
  if (storage == KVStorage::FP32) {
    return x;
  }
  if (storage != KVStorage::Q4_1 && storage != KVStorage::Q4_GS32_ZPF16) {
    throw std::runtime_error("mlx cache: unsupported KV storage");
  }
  if (x.ndim() != 4) {
    throw std::runtime_error("mlx cache: K/V must be [B, H, T, D]");
  }
  const int dim = x.shape(3);
  if (dim % 32 != 0) {
    throw std::runtime_error(
        "mlx cache: quantized KV storage needs head_dim divisible by 32");
  }
  mx::Shape grouped = x.shape();
  grouped[2] *= dim / 32;
  grouped[3] = 32;
  const mx::array g = mx::reshape(mx::astype(x, mx::float32, s), grouped, s);
  const auto through_half = [&](const mx::array& a) {
    return mx::astype(mx::astype(a, mx::float16, s), mx::float32, s);
  };
  if (storage == KVStorage::Q4_GS32_ZPF16) {
    // kv_codec.h's Q4_GS32_ZPF16: zero point in units of the scale, ties to
    // even, the result rounded to BF16.
    const mx::array lo =
        mx::add(mx::min(g, -1, /*keepdims=*/true, s), mx::array(0.0f), s);
    const mx::array hi = mx::max(g, -1, /*keepdims=*/true, s);
    mx::array span = mx::subtract(hi, lo, s);
    span = mx::where(
        mx::greater(span, mx::array(0.0f), s), span, mx::abs(hi, s), s);
    const mx::array scale = through_half(mx::maximum(
        mx::multiply(span, mx::array(0x1.111112p-4f), s),
        mx::array(0x1p-24f),
        s));
    const mx::array zp = through_half(mx::divide(lo, scale, s));
    const mx::array q = mx::clip(
        mx::round(mx::subtract(mx::divide(g, scale, s), zp, s), 0, s),
        mx::array(0.0f),
        mx::array(15.0f),
        s);
    const mx::array y =
        mx::astype(mx::multiply(mx::add(q, zp, s), scale, s), mx::bfloat16, s);
    return mx::reshape(mx::astype(y, mx::float32, s), x.shape(), s);
  }
  // ggml's quantize_row_q4_1_ref: FP32 min and range pick the codes (rounded
  // half up; codes are never negative, so floor(x + 0.5)), FP16 d and min
  // decode them as q * d + min.
  const mx::array lo = mx::min(g, -1, /*keepdims=*/true, s);
  const mx::array hi = mx::max(g, -1, /*keepdims=*/true, s);
  const mx::array d = mx::divide(mx::subtract(hi, lo, s), mx::array(15.0f), s);
  const mx::array id = mx::where(
      mx::not_equal(d, mx::array(0.0f), s),
      mx::divide(mx::array(1.0f), d, s),
      mx::array(0.0f),
      s);
  const mx::array q = mx::clip(
      mx::floor(
          mx::add(
              mx::multiply(mx::subtract(g, lo, s), id, s), mx::array(0.5f), s),
          s),
      mx::array(0.0f),
      mx::array(15.0f),
      s);
  const mx::array d16 = through_half(d);
  const mx::array m16 = through_half(lo);
  return mx::reshape(mx::add(mx::multiply(q, d16, s), m16, s), x.shape(), s);
}

} // namespace mlx
} // namespace backends
} // namespace executorch

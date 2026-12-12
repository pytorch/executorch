/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <stdexcept>
#include <utility>

#include <mlx/fast.h>
#include <mlx/mlx.h>

#include <executorch/extension/llm/cache/cache.h>
#include <executorch/runtime/platform/log.h>

namespace executorch {
namespace backends {
namespace mlx {

// The sequence caches keep a full-attention layer's quantized K/V compressed
// under kv_quant_impl = auto; every other quantized layer, and every layer
// under kv_quant_impl = emulated, is emulated. Says which once per process.
inline void note_kv_storage(
    const ::executorch::extension::llm::cache::CacheConfig& cfg,
    bool compresses_full_attention) {
  using ::executorch::extension::llm::cache::KVQuantImpl;
  static std::atomic<bool> noted{false};
  if (cfg.uses_quantized_storage() && !noted.exchange(true)) {
    if (compresses_full_attention && cfg.kv_quant_impl == KVQuantImpl::Auto) {
      ET_LOG(
          Info,
          "mlx cache: quantized full-attention K/V layers are stored "
          "compressed; other quantized layers are emulated, rounded through "
          "their format and stored as kv_dtype");
    } else {
      ET_LOG(
          Info,
          "mlx cache: quantized K/V layers are emulated, rounded through their "
          "format and stored as kv_dtype, with no memory saving");
    }
  }
}

namespace detail {

namespace kvq {
namespace mx = ::mlx::core;
using ::executorch::extension::llm::cache::KVStorage;

// A quantized format's codes for values grouped [..., 32] in FP32: q in
// [0, 15] as FP32 (NaN where kv_codec.h's code is undefined, a NaN group of
// Q4_GS32_ZPF16), and the group's two FP16 parameters p0, p1 [..., 1] in FP32
// (Q4_GS32_ZPF16: scale and zero point; Q4_1: d and minimum).
struct GroupCodes {
  mx::array q, p0, p1;
};

inline void check(KVStorage storage) {
  if (storage != KVStorage::Q4_1 && storage != KVStorage::Q4_GS32_ZPF16) {
    throw std::runtime_error("mlx cache: unsupported KV storage");
  }
}

inline mx::array through_half(const mx::array& a, mx::StreamOrDevice s) {
  return mx::astype(mx::astype(a, mx::float16, s), mx::float32, s);
}

inline GroupCodes
quantize(const mx::array& g, KVStorage storage, mx::StreamOrDevice s) {
  check(storage);
  if (storage == KVStorage::Q4_GS32_ZPF16) {
    // kv_codec.h's Q4_GS32_ZPF16: zero point in units of the scale, ties to
    // even.
    const mx::array lo =
        mx::add(mx::min(g, -1, /*keepdims=*/true, s), mx::array(0.0f), s);
    const mx::array hi = mx::max(g, -1, /*keepdims=*/true, s);
    mx::array span = mx::subtract(hi, lo, s);
    span = mx::where(
        mx::greater(span, mx::array(0.0f), s), span, mx::abs(hi, s), s);
    mx::array scale = through_half(
        mx::maximum(
            mx::multiply(span, mx::array(0x1.111112p-4f), s),
            mx::array(0x1p-24f),
            s),
        s);
    // A zero point beyond FP16's range takes the smallest FP16 scale that
    // keeps |lo / scale| <= 65504, as kv_codec.h does.
    const mx::array alo = mx::abs(lo, s);
    mx::array fit =
        mx::astype(mx::divide(alo, mx::array(65504.0f), s), mx::float16, s);
    fit = mx::where(
        mx::less(
            mx::multiply(
                mx::astype(fit, mx::float32, s), mx::array(65504.0f), s),
            alo,
            s),
        mx::view(
            mx::add(mx::view(fit, mx::uint16, s), mx::array(1, mx::uint16), s),
            mx::float16,
            s),
        fit,
        s);
    scale = mx::where(
        mx::isinf(mx::astype(mx::divide(lo, scale, s), mx::float16, s), s),
        mx::astype(fit, mx::float32, s),
        scale,
        s);
    const mx::array zp = through_half(mx::divide(lo, scale, s), s);
    const mx::array q = mx::clip(
        mx::round(mx::subtract(mx::divide(g, scale, s), zp, s), 0, s),
        mx::array(0.0f),
        mx::array(15.0f),
        s);
    return {q, scale, zp};
  }
  // ggml's quantize_row_q4_1_ref: FP32 min and range pick the codes (rounded
  // half up; codes are never negative, so floor(x + 0.5)), FP16 d and min
  // decode them as q * d + min. The extrema start from -/+FLT_MAX and skip
  // NaN, and a NaN code (a NaN input, or a range whose reciprocal overflows)
  // is 0, as in kv_codec.h.
  const mx::array nan = mx::isnan(g, s);
  const mx::array lo = mx::minimum(
      mx::min(mx::where(nan, mx::array(FLT_MAX), g, s), -1, true, s),
      mx::array(FLT_MAX),
      s);
  const mx::array hi = mx::maximum(
      mx::max(mx::where(nan, mx::array(-FLT_MAX), g, s), -1, true, s),
      mx::array(-FLT_MAX),
      s);
  const mx::array d = mx::divide(mx::subtract(hi, lo, s), mx::array(15.0f), s);
  const mx::array id = mx::where(
      mx::not_equal(d, mx::array(0.0f), s),
      mx::divide(mx::array(1.0f), d, s),
      mx::array(0.0f),
      s);
  mx::array q = mx::clip(
      mx::floor(
          mx::add(
              mx::multiply(mx::subtract(g, lo, s), id, s), mx::array(0.5f), s),
          s),
      mx::array(0.0f),
      mx::array(15.0f),
      s);
  q = mx::where(mx::isnan(q, s), mx::array(0.0f), q, s);
  return {q, through_half(d, s), through_half(lo, s)};
}

// The values the format decodes codes to, in FP32: Q4_GS32_ZPF16 rounds
// (q + zero point) * scale to BF16; Q4_1 is q * d + min as a separate
// multiply and add.
inline mx::array
dequantize(const GroupCodes& c, KVStorage storage, mx::StreamOrDevice s) {
  if (storage == KVStorage::Q4_GS32_ZPF16) {
    const mx::array y = mx::astype(
        mx::multiply(mx::add(c.q, c.p1, s), c.p0, s), mx::bfloat16, s);
    return mx::astype(y, mx::float32, s);
  }
  return mx::add(mx::multiply(c.q, c.p0, s), c.p1, s);
}

// x [B, H, T, D] as FP32 groups [B, H, T, D / 32, 32].
inline mx::array groups(const mx::array& x, mx::StreamOrDevice s) {
  if (x.ndim() != 4) {
    throw std::runtime_error("mlx cache: K/V must be [B, H, T, D]");
  }
  if (x.shape(3) % 32 != 0) {
    throw std::runtime_error(
        "mlx cache: quantized KV storage needs head_dim divisible by 32");
  }
  mx::Shape shape = x.shape();
  shape.back() /= 32;
  shape.push_back(32);
  return mx::reshape(mx::astype(x, mx::float32, s), shape, s);
}

} // namespace kvq

} // namespace detail

// Emulated quantized KV storage: K/V rows along the last axis rounded through
// the storage type's quantize and dequantize, as kv_codec.h defines them, and
// returned in FP32 for the cache to cast to its kv_dtype. FP32 is a no-op.
inline ::mlx::core::array emulate_kv_storage(
    const ::mlx::core::array& x,
    ::executorch::extension::llm::cache::KVStorage storage,
    ::mlx::core::StreamOrDevice s) {
  namespace kvq = detail::kvq;
  if (storage == kvq::KVStorage::FP32) {
    return x;
  }
  kvq::check(storage);
  const auto g = kvq::groups(x, s);
  return ::mlx::core::reshape(
      kvq::dequantize(kvq::quantize(g, storage, s), storage, s), x.shape(), s);
}

// Compressed quantized K/V rows: `codes` [B, H, T, D / 2] uint8, value 2j of
// a row in the low nibble of byte j and 2j + 1 in the high one, and `params`
// [B, H, T, D / 16] float16, each group of 32's two parameters in head-dim
// order (Q4_GS32_ZPF16: scale, zero point; Q4_1: d, minimum). They hold
// kv_codec.h's values in this byte order: decompress_kv_storage of them is
// emulate_kv_storage of the rows they came from.
struct CompressedKV {
  ::mlx::core::array codes, params;
};

inline CompressedKV compress_kv_storage(
    const ::mlx::core::array& x,
    ::executorch::extension::llm::cache::KVStorage storage,
    ::mlx::core::StreamOrDevice s) {
  namespace mx = ::mlx::core;
  namespace kvq = detail::kvq;
  kvq::check(storage);
  const kvq::GroupCodes c = kvq::quantize(kvq::groups(x, s), storage, s);
  // A NaN group's code is undefined; its parameters decode it to NaN.
  const mx::array q = mx::astype(
      mx::where(mx::isnan(c.q, s), mx::array(0.0f), c.q, s), mx::uint8, s);
  mx::Shape pairs = x.shape();
  pairs.back() /= 2;
  pairs.push_back(2);
  const mx::array halves = mx::reshape(q, pairs, s);
  const int n = static_cast<int>(pairs.size());
  const auto half = [&](int i) {
    mx::Shape start(n, 0), stop = pairs;
    start.back() = i;
    stop.back() = i + 1;
    return mx::squeeze(mx::slice(halves, start, stop, s), n - 1, s);
  };
  const mx::array codes = mx::bitwise_or(
      half(0), mx::left_shift(half(1), mx::array(4, mx::uint8), s), s);
  mx::Shape params = x.shape();
  params.back() /= 16;
  return {
      codes,
      mx::reshape(
          mx::astype(mx::concatenate({c.p0, c.p1}, -1, s), mx::float16, s),
          params,
          s)};
}

namespace detail {
namespace kvq {

// compress_kv_storage's Q4_GS32_ZPF16 in one launch over K and V: a SIMD group
// per group of 32 values runs quantize's arithmetic in the same order (MLX
// compiles it in safe math mode, as it builds its own kernels).
inline constexpr const char* kQ4Gs32Zpf16WriteSource = R"(
    uint e = thread_position_in_grid.x;
    uint n = uint(k_shape[0] * k_shape[1] * k_shape[2] * k_shape[3]);
    bool second = e >= n;
    uint i = second ? e - n : e;
    float x = float(second ? v[i] : k[i]);
    // MLX's min and max reductions return NaN for a group holding one.
    bool nan_group = simd_any(x != x);
    float lo = nan_group ? NAN : simd_min(x);
    float hi = nan_group ? NAN : simd_max(x);
    lo = lo + 0.0f;
    float span = hi - lo;
    span = span > 0.0f ? span : metal::abs(hi);
    float t = span * 0x1.111112p-4f;
    float scale = float(half(isnan(t) ? t : (t > 0x1p-24f ? t : 0x1p-24f)));
    float alo = metal::abs(lo);
    half fit = half(alo / 65504.0f);
    if (float(fit) * 65504.0f < alo) {
      fit = as_type<half>(ushort(as_type<ushort>(fit) + 1));
    }
    if (isinf(half(lo / scale))) {
      scale = float(fit);
    }
    float zp = float(half(lo / scale));
    float q = metal::rint(x / scale - zp);
    q = isnan(q) ? q : (q > 0.0f ? q : 0.0f);
    q = isnan(q) ? 0.0f : (q < 15.0f ? q : 15.0f);
    uint code = uint(q);
    uint odd = simd_shuffle_down(code, 1);
    uint lane = thread_index_in_simdgroup;
    device uchar* codes = second ? vc : kc;
    device half* params = second ? vp : kp;
    if ((lane & 1) == 0) {
      codes[i / 2] = uchar(code | (odd << 4));
    }
    if (lane == 0) {
      params[i / 16] = half(scale);
      params[i / 16 + 1] = half(zp);
    }
)";

// decompress_kv_storage's Q4_GS32_ZPF16 in one launch over K and V: a thread
// decodes 8 consecutive values of a row, reading the planes through their
// strides, each value bf16((code + zero point) * scale) in float32.
inline constexpr const char* kQ4Gs32Zpf16ReadSource = R"(
    uint e = thread_position_in_grid.x;
    uint heads = kc_shape[1], d = 2 * kc_shape[3], words = d / 8;
    uint offset = uint(range[0]), n = uint(range[1]);
    uint per = heads * n * words;
    bool second = e >= per;
    uint w = second ? e - per : e;
    uint j = (w % words) * 8;
    uint t = offset + (w / words) % n, h = w / words / n;
    const device uint8_t* codes = second ? vc : kc;
    const device half* params = second ? vp : kp;
    const constant int64_t* cs = second ? vc_strides : kc_strides;
    const constant int64_t* ps = second ? vp_strides : kp_strides;
    int64_t crow = h * cs[1] + t * cs[2];
    int64_t prow = h * ps[1] + t * ps[2];
    float scale = float(params[prow + 2 * (j / 32) * ps[3]]);
    float zp = float(params[prow + (2 * (j / 32) + 1) * ps[3]]);
    vec<T, 4> out[2];
    for (int c = 0; c < 4; ++c) {
      uint byte = codes[crow + (j / 2 + c) * cs[3]];
      float lo = float(bfloat16_t((float(byte & 15) + zp) * scale));
      float hi = float(bfloat16_t((float(byte >> 4) + zp) * scale));
      out[c / 2][(c % 2) * 2] = static_cast<T>(lo);
      out[c / 2][(c % 2) * 2 + 1] = static_cast<T>(hi);
    }
    device vec<T, 4>* dst =
        (device vec<T, 4>*)((second ? vo : ko) + (w / words) * d + j);
    dst[0] = out[0];
    dst[1] = out[1];
)";

} // namespace kvq
} // namespace detail

// compress_kv_storage of `k` and of `v`. Q4_GS32_ZPF16 rows of the same shape
// and floating dtype on the GPU take one Metal launch for both, byte for byte
// the same codes and parameters; anything else takes the MLX ops.
inline std::pair<CompressedKV, CompressedKV> compress_kv_pair(
    const ::mlx::core::array& k,
    const ::mlx::core::array& v,
    ::executorch::extension::llm::cache::KVStorage storage,
    ::mlx::core::StreamOrDevice s) {
  namespace mx = ::mlx::core;
  namespace kvq = detail::kvq;
  const auto dtype_ok = [](mx::Dtype d) {
    return d == mx::float32 || d == mx::float16 || d == mx::bfloat16;
  };
  if (storage != kvq::KVStorage::Q4_GS32_ZPF16 || k.ndim() != 4 ||
      k.shape() != v.shape() || k.dtype() != v.dtype() ||
      !dtype_ok(k.dtype()) || k.shape(3) % 32 != 0 || k.size() == 0 ||
      k.size() >= (size_t{1} << 30) ||
      mx::to_stream(s).device.type != mx::Device::gpu) {
    return {
        compress_kv_storage(k, storage, s), compress_kv_storage(v, storage, s)};
  }
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "q4_gs32_zpf16_kv_write",
      {"k", "v"},
      {"kc", "kp", "vc", "vp"},
      kvq::kQ4Gs32Zpf16WriteSource);
  mx::Shape codes = k.shape();
  codes.back() /= 2;
  mx::Shape params = k.shape();
  params.back() /= 16;
  const int threads = 2 * static_cast<int>(k.size());
  const std::vector<mx::array> out = kernel(
      {k, v},
      {codes, params, codes, params},
      {mx::uint8, mx::float16, mx::uint8, mx::float16},
      {threads, 1, 1},
      {std::min(threads, 256), 1, 1},
      {},
      std::nullopt,
      false,
      s);
  return {CompressedKV{out[0], out[1]}, CompressedKV{out[2], out[3]}};
}

// The rows' values in `dtype`, [B, H, T, D]: emulate_kv_storage of the rows
// compress_kv_storage made them from.
inline ::mlx::core::array decompress_kv_storage(
    const ::mlx::core::array& codes,
    const ::mlx::core::array& params,
    ::executorch::extension::llm::cache::KVStorage storage,
    ::mlx::core::Dtype dtype,
    ::mlx::core::StreamOrDevice s) {
  namespace mx = ::mlx::core;
  namespace kvq = detail::kvq;
  kvq::check(storage);
  mx::Shape grouped = codes.shape();
  const int dim = 2 * grouped.back();
  grouped.back() = dim / 32;
  grouped.push_back(32);
  const mx::array lo = mx::bitwise_and(codes, mx::array(15, mx::uint8), s);
  const mx::array hi = mx::right_shift(codes, mx::array(4, mx::uint8), s);
  const mx::array q = mx::reshape(
      mx::astype(mx::stack({lo, hi}, -1, s), mx::float32, s), grouped, s);
  mx::Shape pair = grouped;
  pair.back() = 2;
  const mx::array p = mx::reshape(mx::astype(params, mx::float32, s), pair, s);
  const int n = static_cast<int>(pair.size());
  const auto param = [&](int i) {
    mx::Shape start(n, 0), stop = pair;
    start.back() = i;
    stop.back() = i + 1;
    return mx::slice(p, start, stop, s);
  };
  mx::Shape shape = codes.shape();
  shape.back() = dim;
  return mx::astype(
      mx::reshape(
          kvq::dequantize({q, param(0), param(1)}, storage, s), shape, s),
      dtype,
      s);
}

// decompress_kv_storage of tokens [offset, offset + n) of K's and V's planes,
// [1, H, slots, D / 2] codes and [1, H, slots, D / 16] parameters. Under
// Q4_GS32_ZPF16 on the GPU one Metal launch decodes both, value for value;
// anything else slices the planes and takes the MLX ops.
inline std::pair<::mlx::core::array, ::mlx::core::array> decompress_kv_pair(
    const CompressedKV& k,
    const CompressedKV& v,
    int offset,
    int n,
    ::executorch::extension::llm::cache::KVStorage storage,
    ::mlx::core::Dtype dtype,
    ::mlx::core::StreamOrDevice s) {
  namespace mx = ::mlx::core;
  namespace kvq = detail::kvq;
  const auto dtype_ok = [](mx::Dtype d) {
    return d == mx::float32 || d == mx::float16 || d == mx::bfloat16;
  };
  const mx::Shape& shape = k.codes.shape();
  const bool planes_ok = k.codes.ndim() == 4 && shape[0] == 1 &&
      v.codes.shape() == shape && k.params.shape() == v.params.shape() &&
      k.params.ndim() == 4 && k.params.shape(0) == shape[0] &&
      k.params.shape(1) == shape[1] && k.params.shape(2) == shape[2] &&
      k.params.shape(3) * 8 == shape[3] && shape[3] % 16 == 0 &&
      k.codes.dtype() == mx::uint8 && v.codes.dtype() == mx::uint8 &&
      k.params.dtype() == mx::float16 && v.params.dtype() == mx::float16;
  if (storage != kvq::KVStorage::Q4_GS32_ZPF16 || !planes_ok ||
      !dtype_ok(dtype) || n <= 0 || offset < 0 || offset + n > shape[2] ||
      static_cast<int64_t>(shape[1]) * n * shape[3] > (int64_t{1} << 30) ||
      mx::to_stream(s).device.type != mx::Device::gpu) {
    const auto tokens = [&](const mx::array& a) {
      mx::Shape start(a.ndim(), 0), stop = a.shape();
      start[2] = offset;
      stop[2] = offset + n;
      return mx::slice(a, start, stop, s);
    };
    return {
        decompress_kv_storage(
            tokens(k.codes), tokens(k.params), storage, dtype, s),
        decompress_kv_storage(
            tokens(v.codes), tokens(v.params), storage, dtype, s)};
  }
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "q4_gs32_zpf16_kv_read",
      {"kc", "kp", "vc", "vp", "range"},
      {"ko", "vo"},
      kvq::kQ4Gs32Zpf16ReadSource,
      "",
      /*ensure_row_contiguous=*/false);
  const mx::Shape out{1, shape[1], n, 2 * shape[3]};
  const int threads = 2 * shape[1] * n * (shape[3] / 4);
  const std::vector<mx::array> decoded = kernel(
      {k.codes, k.params, v.codes, v.params, mx::array({offset, n})},
      {out, out},
      {dtype, dtype},
      {threads, 1, 1},
      {std::min(threads, 256), 1, 1},
      {{"T", dtype}},
      std::nullopt,
      false,
      s);
  return {decoded[0], decoded[1]};
}

} // namespace mlx
} // namespace backends
} // namespace executorch

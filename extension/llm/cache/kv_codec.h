// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

// Reference codecs for quantized KV storage: what a cache stores per row of
// head_dim values, and the exact quantize-on-write / dequantize-on-read each
// storage type defines. Backends may use faster kernels, but they are checked
// against these. FP32 storage has no codec: the cache stores values as they
// are, in CacheConfig::kv_dtype.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

#include <executorch/extension/llm/cache/cache.h>
#include <executorch/runtime/core/portable_type/bfloat16.h>
#include <executorch/runtime/core/portable_type/half.h>

namespace executorch::extension::llm::cache {

// Bytes one encoded row of head_dim values takes; nullopt for FP32, an
// unknown type or a head_dim that does not fill whole groups.
ET_EXPERIMENTAL inline std::optional<size_t> encoded_row_bytes(
    KVStorage storage,
    int head_dim) {
  const std::optional<KVStorageTraits> traits = kv_storage_traits(storage);
  if (!traits || traits->group_bytes == 0 ||
      !fills_storage_groups(storage, head_dim)) {
    return std::nullopt;
  }
  return static_cast<size_t>(head_dim / traits->group_size) *
      static_cast<size_t>(traits->group_bytes);
}

namespace detail {

using runtime::etensor::Half;

// FP16 values are stored little-endian, whatever the host.
inline void put_half(uint8_t* out, Half h) {
  out[0] = static_cast<uint8_t>(h.x & 0xFF);
  out[1] = static_cast<uint8_t>(h.x >> 8);
}

inline Half get_half(const uint8_t* in) {
  return Half(
      static_cast<unsigned short>(in[0] | (in[1] << 8)), Half::from_bits());
}

// Q4_GS32_ZPF16 row: head_dim / 2 bytes of 4-bit codes (value 2m in the low
// nibble of byte m), then per group of 32 values its FP16 scale and FP16 zero
// point zp, little-endian. Per group, in FP32: low = min + 0 (so a -0 minimum
// stores +0), span = max - low (|max| when 0), scale = fp16(max(span *
// fl32(1/15), 2^-24)), zp = fp16(low / scale), code = clamp(rint(x / scale -
// zp), 0, 15), with IEEE division and ties to even. A group whose zp would
// overflow FP16 (low far from 0 next to a tiny span) takes instead the
// smallest FP16 scale that keeps |low / scale| <= 65504. A NaN anywhere in a
// group makes its scale and zero point NaN, so the whole group decodes to NaN.
// Decoding rounds (code + zp) * scale to BF16.
inline void
encode_q4_gs32_zpf16_row(const float* x, uint8_t* out, int head_dim) {
  constexpr float kRcp15 = 0x1.111112p-4f; // fl32(1 / 15)
  constexpr float kMinScale = 0x1p-24f;
  constexpr float kMaxHalf = 65504.0f;
  uint8_t* pairs = out + head_dim / 2;
  for (int g = 0; g < head_dim / 32; ++g) {
    const float* v = x + g * 32;
    float lo = v[0];
    float hi = v[0];
    bool nan = std::isnan(v[0]);
    for (int j = 1; j < 32; ++j) {
      lo = std::min(lo, v[j]);
      hi = std::max(hi, v[j]);
      nan = nan || std::isnan(v[j]);
    }
    if (nan) {
      lo = hi = NAN;
    }
    lo += 0.0f;
    float span = hi - lo;
    if (!(span > 0.0f)) {
      span = std::fabs(hi);
    }
    Half scale16(std::max(span * kRcp15, kMinScale));
    Half zp16(lo / static_cast<float>(scale16));
    if (std::isinf(static_cast<float>(zp16))) {
      scale16 = Half(std::fabs(lo) / kMaxHalf);
      if (static_cast<float>(scale16) * kMaxHalf < std::fabs(lo)) {
        scale16 =
            Half(static_cast<unsigned short>(scale16.x + 1), Half::from_bits());
      }
      zp16 = Half(lo / static_cast<float>(scale16));
    }
    const float scale = static_cast<float>(scale16);
    const float zp = static_cast<float>(zp16);
    for (int j = 0; j < 32; j += 2) {
      uint8_t codes[2];
      for (int k = 0; k < 2; ++k) {
        const float c = std::nearbyint(v[j + k] / scale - zp);
        codes[k] = static_cast<uint8_t>(
            c >= 15.0f ? 15 : (c > 0.0f ? static_cast<int>(c) : 0));
      }
      out[(g * 32 + j) / 2] = static_cast<uint8_t>(codes[0] | (codes[1] << 4));
    }
    put_half(pairs + 4 * g, scale16);
    put_half(pairs + 4 * g + 2, zp16);
  }
}

inline void
decode_q4_gs32_zpf16_row(const uint8_t* in, float* y, int head_dim) {
  const uint8_t* pairs = in + head_dim / 2;
  for (int d = 0; d < head_dim; ++d) {
    const int g = d / 32;
    const float scale = static_cast<float>(get_half(pairs + 4 * g));
    const float zp = static_cast<float>(get_half(pairs + 4 * g + 2));
    const uint8_t byte = in[d / 2];
    const float code = static_cast<float>(d % 2 == 0 ? byte & 0xF : byte >> 4);
    y[d] = static_cast<float>(runtime::etensor::BFloat16((code + zp) * scale));
  }
}

// NVFP4 row at a unit global scale: head_dim / 2 bytes of E2M1 codes (value 2m
// in the low nibble of byte m), then one E4M3 scale byte per group of 16
// values. Per group, in FP32: scale = e4m3(clamp(amax * fl32(1/6), 0, 448))
// rounded to nearest even (amax / 6 as PyTorch computes it on CUDA), code =
// e2m1(x * (1 / scale)) rounded to nearest even and saturating at 6, the
// reciprocal IEEE-rounded; a negative value keeps its sign bit, and a group
// whose scale is 0 stores +0 codes. Decoding is e2m1(code) * scale, exact in
// FP32 (and in BF16).
inline uint8_t encode_e4m3_nonneg(float v) {
  if (!(v == v)) {
    return 0x7F;
  }
  if (v < 0x1p-6f) {
    return static_cast<uint8_t>(std::nearbyint(v * 512.0f));
  }
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  const int code =
      static_cast<int>((u + 0x7FFFF + ((u >> 20) & 1)) >> 20) - (120 << 3);
  return static_cast<uint8_t>(std::min(code, 0x7E));
}

inline float decode_e4m3(uint8_t b) {
  const int e = (b >> 3) & 15;
  const int m = b & 7;
  const float mag = e == 0
      ? static_cast<float>(m) * 0x1p-9f
      : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
  return (b & 0x80) ? -mag : mag;
}

inline uint8_t encode_e2m1(float v) {
  const float a = std::fabs(v);
  uint8_t c = a > 0.25f;
  c = a >= 0.75f ? 2 : c;
  c = a > 1.25f ? 3 : c;
  c = a >= 1.75f ? 4 : c;
  c = a > 2.5f ? 5 : c;
  c = a >= 3.5f ? 6 : c;
  c = a > 5.0f ? 7 : c;
  return static_cast<uint8_t>(c | (std::signbit(v) ? 8 : 0));
}

inline float decode_e2m1(uint8_t c) {
  constexpr float kValues[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float mag = kValues[c & 7];
  return (c & 8) ? -mag : mag;
}

inline void encode_nvfp4_row(const float* x, uint8_t* out, int head_dim) {
  constexpr float kSixth = 1.0f / 6.0f; // fl32(1 / 6)
  uint8_t* scales = out + head_dim / 2;
  for (int g = 0; g < head_dim / 16; ++g) {
    const float* v = x + g * 16;
    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) {
      amax = std::max(amax, std::fabs(v[j]));
    }
    const uint8_t scale_byte =
        encode_e4m3_nonneg(std::min(std::max(amax * kSixth, 0.0f), 448.0f));
    const float scale = decode_e4m3(scale_byte);
    const float rcp = scale > 0.0f ? 1.0f / scale : 0.0f;
    for (int j = 0; j < 16; j += 2) {
      const uint8_t lo = scale > 0.0f ? encode_e2m1(v[j] * rcp) : 0;
      const uint8_t hi = scale > 0.0f ? encode_e2m1(v[j + 1] * rcp) : 0;
      out[(g * 16 + j) / 2] = static_cast<uint8_t>(lo | (hi << 4));
    }
    scales[g] = scale_byte;
  }
}

inline void decode_nvfp4_row(const uint8_t* in, float* y, int head_dim) {
  const uint8_t* scales = in + head_dim / 2;
  for (int d = 0; d < head_dim; ++d) {
    const uint8_t byte = in[d / 2];
    const uint8_t code = d % 2 == 0 ? byte & 0xF : byte >> 4;
    y[d] = decode_e2m1(code) * decode_e4m3(scales[d / 16]);
  }
}

// ggml's block_q4_1, byte for byte: FP16 d, FP16 m, then 16 bytes whose low
// nibbles hold values 0-15 and high nibbles values 16-31. Quantization is
// ggml's quantize_row_q4_1_ref: FP32 min and range pick the codes, rounded
// half up; d and m are stored as FP16. A code that comes out NaN (a range
// whose reciprocal overflows, or a non-finite input) is stored as 0, where
// ggml's int8 cast is undefined. Dequantization is q * d + m in FP32, as a
// separate multiply and add (no fused multiply-add).
inline void encode_q4_1_block(const float* x, uint8_t* out) {
  float lo = FLT_MAX;
  float hi = -FLT_MAX;
  for (int j = 0; j < 32; ++j) {
    lo = std::min(lo, x[j]);
    hi = std::max(hi, x[j]);
  }
  const float d = (hi - lo) / 15.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  put_half(out, Half(d));
  put_half(out + 2, Half(lo));
  // Truncation, as ggml's cast does for codes in [0, 16).
  const auto code = [](float q) -> uint8_t {
    return q >= 0.0f ? static_cast<uint8_t>(std::min(q, 15.0f)) : 0;
  };
  for (int j = 0; j < 16; ++j) {
    const uint8_t q0 = code((x[j] - lo) * id + 0.5f);
    const uint8_t q1 = code((x[j + 16] - lo) * id + 0.5f);
    out[4 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
  }
}

inline void decode_q4_1_block(const uint8_t* in, float* y) {
  const float d = static_cast<float>(get_half(in));
  const float m = static_cast<float>(get_half(in + 2));
  for (int j = 0; j < 16; ++j) {
    const float lo = static_cast<float>(in[4 + j] & 0xF) * d;
    const float hi = static_cast<float>(in[4 + j] >> 4) * d;
    y[j] = lo + m;
    y[j + 16] = hi + m;
  }
}

} // namespace detail

// Quantizes one row of head_dim values into encoded_row_bytes(storage,
// head_dim) bytes; false, writing nothing, when the row has no encoded layout.
ET_EXPERIMENTAL inline bool
encode_row(KVStorage storage, const float* values, uint8_t* out, int head_dim) {
  if (!encoded_row_bytes(storage, head_dim)) {
    return false;
  }
  if (storage == KVStorage::Q4_GS32_ZPF16) {
    detail::encode_q4_gs32_zpf16_row(values, out, head_dim);
    return true;
  }
  if (storage == KVStorage::NVFP4) {
    detail::encode_nvfp4_row(values, out, head_dim);
    return true;
  }
  const KVStorageTraits traits = *kv_storage_traits(storage);
  for (int b = 0; b < head_dim / traits.group_size; ++b) {
    detail::encode_q4_1_block(
        values + b * traits.group_size, out + b * traits.group_bytes);
  }
  return true;
}

// Dequantizes one encoded row into head_dim FP32 values; false, writing
// nothing, when the row has no encoded layout.
ET_EXPERIMENTAL inline bool
decode_row(KVStorage storage, const uint8_t* in, float* values, int head_dim) {
  if (!encoded_row_bytes(storage, head_dim)) {
    return false;
  }
  if (storage == KVStorage::Q4_GS32_ZPF16) {
    detail::decode_q4_gs32_zpf16_row(in, values, head_dim);
    return true;
  }
  if (storage == KVStorage::NVFP4) {
    detail::decode_nvfp4_row(in, values, head_dim);
    return true;
  }
  const KVStorageTraits traits = *kv_storage_traits(storage);
  for (int b = 0; b < head_dim / traits.group_size; ++b) {
    detail::decode_q4_1_block(
        in + b * traits.group_bytes, values + b * traits.group_size);
  }
  return true;
}

} // namespace executorch::extension::llm::cache

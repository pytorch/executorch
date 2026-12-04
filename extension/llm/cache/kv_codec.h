// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

// Reference codecs for quantized KV storage: what a cache stores per row of
// head_dim values, and the exact quantize-on-write / dequantize-on-read each
// storage type defines. Backends may use faster kernels, but they are checked
// against these. FP32 storage has no codec: the cache stores values as
// they are, in CacheConfig::kv_dtype.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <executorch/extension/llm/cache/cache.h>
#include <executorch/runtime/core/portable_type/bfloat16.h>
#include <executorch/runtime/core/portable_type/half.h>

namespace executorch::extension::llm::cache {

// Bytes one encoded row of head_dim values takes. Throws for FP32 or a
// head_dim that does not fill whole groups. Both encodings add 20 bytes per
// 32 values.
inline size_t encoded_row_bytes(KVStorage storage, int head_dim) {
  const int group = storage_group_size(storage);
  if (storage == KVStorage::FP32 ||
      (storage != KVStorage::Q4_GS32_ZPF16 && storage != KVStorage::Q4_1) ||
      head_dim <= 0 || head_dim % group != 0) {
    throw std::invalid_argument("kv codec: no encoded layout for this row");
  }
  return static_cast<size_t>(head_dim / group) * 20;
}

namespace detail {

inline uint16_t half_bits(float x) {
  const runtime::etensor::Half h(x);
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

inline float half_value(const uint8_t* bytes) {
  runtime::etensor::Half h;
  std::memcpy(&h, bytes, sizeof(h));
  return static_cast<float>(h);
}

inline void put_u16(uint8_t* out, uint16_t v) {
  out[0] = static_cast<uint8_t>(v & 0xFF);
  out[1] = static_cast<uint8_t>(v >> 8);
}

// Q4_GS32_ZPF16 row: head_dim / 2 bytes of 4-bit codes (value 2m in the low
// nibble of byte m), then per group of 32 values its FP16 scale and FP16 zero
// point zp, little-endian. Per group, in FP32: low = min + 0 (so a -0 minimum
// stores +0), span = max - low (|max| when 0), scale = fp16(max(span *
// fl32(1/15), 2^-24)), zp = fp16(low / scale), code = clamp(rint(x / scale -
// zp), 0, 15), with IEEE division and ties to even. Decoding rounds
// (code + zp) * scale to BF16.
inline void
encode_q4_gs32_zpf16_row(const float* x, uint8_t* out, int head_dim) {
  constexpr float kRcp15 = 0x1.111112p-4f; // fl32(1 / 15)
  constexpr float kMinScale = 0x1p-24f;
  uint8_t* pairs = out + head_dim / 2;
  for (int g = 0; g < head_dim / 32; ++g) {
    const float* v = x + g * 32;
    float lo = v[0];
    float hi = v[0];
    for (int j = 1; j < 32; ++j) {
      lo = std::min(lo, v[j]);
      hi = std::max(hi, v[j]);
    }
    lo += 0.0f;
    float span = hi - lo;
    if (!(span > 0.0f)) {
      span = std::fabs(hi);
    }
    const uint16_t scale_bits = half_bits(std::max(span * kRcp15, kMinScale));
    uint8_t scale_bytes[2];
    put_u16(scale_bytes, scale_bits);
    const float scale = half_value(scale_bytes);
    const uint16_t zp_bits = half_bits(lo / scale);
    uint8_t zp_bytes[2];
    put_u16(zp_bytes, zp_bits);
    const float zp = half_value(zp_bytes);
    for (int j = 0; j < 32; j += 2) {
      uint8_t codes[2];
      for (int k = 0; k < 2; ++k) {
        const float c = std::nearbyint(v[j + k] / scale - zp);
        codes[k] = static_cast<uint8_t>(
            c >= 15.0f ? 15 : (c > 0.0f ? static_cast<int>(c) : 0));
      }
      out[(g * 32 + j) / 2] = static_cast<uint8_t>(codes[0] | (codes[1] << 4));
    }
    put_u16(pairs + 4 * g, scale_bits);
    put_u16(pairs + 4 * g + 2, zp_bits);
  }
}

inline void
decode_q4_gs32_zpf16_row(const uint8_t* in, float* y, int head_dim) {
  const uint8_t* pairs = in + head_dim / 2;
  for (int d = 0; d < head_dim; ++d) {
    const int g = d / 32;
    const float scale = half_value(pairs + 4 * g);
    const float zp = half_value(pairs + 4 * g + 2);
    const uint8_t byte = in[d / 2];
    const float code = static_cast<float>(d % 2 == 0 ? byte & 0xF : byte >> 4);
    y[d] = static_cast<float>(runtime::etensor::BFloat16((code + zp) * scale));
  }
}

// ggml's block_q4_1, byte for byte: FP16 d, FP16 m, then 16 bytes whose low
// nibbles hold values 0-15 and high nibbles values 16-31. Quantization is
// ggml's quantize_row_q4_1_ref: FP32 min and range pick the codes, rounded
// half up; d and m are stored as FP16. Dequantization is q * d + m in FP32.
inline void encode_q4_1_block(const float* x, uint8_t* out) {
  float lo = FLT_MAX;
  float hi = -FLT_MAX;
  for (int j = 0; j < 32; ++j) {
    lo = std::min(lo, x[j]);
    hi = std::max(hi, x[j]);
  }
  const float d = (hi - lo) / 15.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  put_u16(out, half_bits(d));
  put_u16(out + 2, half_bits(lo));
  for (int j = 0; j < 16; ++j) {
    const float x0 = (x[j] - lo) * id;
    const float x1 = (x[j + 16] - lo) * id;
    const uint8_t q0 = std::min<int>(15, static_cast<int8_t>(x0 + 0.5f));
    const uint8_t q1 = std::min<int>(15, static_cast<int8_t>(x1 + 0.5f));
    out[4 + j] = q0 | (q1 << 4);
  }
}

inline void decode_q4_1_block(const uint8_t* in, float* y) {
  const float d = half_value(in);
  const float m = half_value(in + 2);
  for (int j = 0; j < 16; ++j) {
    y[j] = static_cast<float>(in[4 + j] & 0xF) * d + m;
    y[j + 16] = static_cast<float>(in[4 + j] >> 4) * d + m;
  }
}

} // namespace detail

// Quantize one row of head_dim values into encoded_row_bytes(storage,
// head_dim) bytes.
inline void
encode_row(KVStorage storage, const float* values, uint8_t* out, int head_dim) {
  (void)encoded_row_bytes(storage, head_dim);
  if (storage == KVStorage::Q4_GS32_ZPF16) {
    detail::encode_q4_gs32_zpf16_row(values, out, head_dim);
    return;
  }
  for (int b = 0; b < head_dim / 32; ++b) {
    detail::encode_q4_1_block(values + b * 32, out + b * 20);
  }
}

// Dequantize one encoded row into head_dim FP32 values.
inline void
decode_row(KVStorage storage, const uint8_t* in, float* values, int head_dim) {
  (void)encoded_row_bytes(storage, head_dim);
  if (storage == KVStorage::Q4_GS32_ZPF16) {
    detail::decode_q4_gs32_zpf16_row(in, values, head_dim);
    return;
  }
  for (int b = 0; b < head_dim / 32; ++b) {
    detail::decode_q4_1_block(in + b * 20, values + b * 32);
  }
}

} // namespace executorch::extension::llm::cache

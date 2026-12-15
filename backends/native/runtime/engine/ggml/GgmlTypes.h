// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <ggml.h>

#include <executorch/backends/native/runtime/deserialize/ByteSpan.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/backends/native/runtime/graph/TensorMeta.h>

namespace ptn::ggml_detail {

size_t checked_numel(const std::vector<int64_t>& sizes);

size_t checked_nbytes(const std::vector<int64_t>& sizes, ScalarType dtype);

const PackedQuant* packed_quant(const TensorMeta& meta);

size_t packed_nbytes(const TensorMeta& meta);

const AffineGroupQuant* affine_quant(const TensorMeta& meta);

const AffineGroupQuant& q4_affine(const TensorMeta& meta);

std::vector<float> to_float_vector(ByteSpan bytes, ScalarType dtype);

std::vector<uint8_t> affine_int4_to_q4_0(
    const TensorMeta& meta,
    ByteSpan packed,
    const std::vector<float>& scales);

// The F32 bytes of a symmetric int4 weight: q * scale of its group.
std::vector<uint8_t> affine_int4_to_f32(
    const TensorMeta& meta,
    ByteSpan packed,
    const std::vector<float>& scales);

ggml_type compute_type(const TensorMeta& meta);

std::vector<int64_t> fold_leading_ones(const std::vector<int64_t>& sizes);

bool needs_flat_storage(const std::vector<int64_t>& sizes);

constexpr size_t kMaxFlatStorageRank = 9;

// Canonical physical shape; high-rank logical shapes use contiguous flat
// storage.
std::vector<int64_t> storage_shape(const std::vector<int64_t>& sizes);

std::array<int64_t, GGML_MAX_DIMS> reversed_extents(
    const std::vector<int64_t>& sizes);

ggml_tensor* new_tensor(
    ggml_context* ctx,
    ggml_type type,
    const std::vector<int64_t>& sizes);

std::vector<uint8_t> narrow_to_int32(ByteSpan bytes);

// ggml_set_rows of `values` into `dst` at `index`. More than 2^32 - 1 values
// throw std::runtime_error naming `what`: the CUDA and HIP kernels index the
// values in 32 bits, and every device refuses alike.
ggml_tensor* set_rows_checked(
    ggml_context* ctx,
    ggml_tensor* dst,
    ggml_tensor* values,
    ggml_tensor* index,
    const std::string& what);

// Query rows from which ggml's CPU flash attention runs its tiled kernel
// (GGML_FA_TILE_Q), which takes only floating K/V. Below it the kernel reads
// packed blocks faster than converting them.
inline constexpr int64_t kCpuTiledAttentionRows = 64;

// Whether attention over packed K/V converts them to F32 for a call of
// `queries` rows rather than flash attention reading the blocks: a GPU, which
// converts them itself, and the CPU below its tiled kernel's rows read them,
// unless flash attention is off or F32 attention K/V are set for testing.
inline bool converts_packed_kv(
    bool gpu,
    bool flash_attention,
    bool f32_attention_kv,
    int64_t queries) {
  return !(
      flash_attention && !f32_attention_kv &&
      (gpu || queries < kCpuTiledAttentionRows));
}

// ggml's CPU conversion of quantized blocks to floats indexes the elements in
// 32 bits, so one conversion op takes at most this many.
inline constexpr int64_t kMaxQuantizedConversionElements = int64_t{1} << 32;

// Throws std::runtime_error when an op of `graph` converts more quantized
// elements to another type than kMaxQuantizedConversionElements.
void check_quantized_conversions(ggml_cgraph* graph);

} // namespace ptn::ggml_detail

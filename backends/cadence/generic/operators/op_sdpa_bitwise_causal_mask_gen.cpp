/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cadence/generic/operators/op_sdpa_bitwise_causal_mask_gen.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <executorch/runtime/kernel/kernel_includes.h>

namespace impl {
namespace generic {
namespace native {
namespace {

template <typename Position>
bool positions_are_valid(const Position* positions, int64_t num_positions) {
  for (int64_t row = 0; row < num_positions; ++row) {
    if (positions[row] < 0) {
      return false;
    }
  }
  return true;
}

template <typename Position>
int64_t max_position(const Position* positions, int64_t num_positions) {
  int64_t result = 0;
  for (int64_t row = 0; row < num_positions; ++row) {
    result =
        positions[row] > result ? static_cast<int64_t>(positions[row]) : result;
  }
  return result;
}

// Writes the first written_width bytes of each packed_width-byte row.
template <typename Position>
void generate_mask(
    const Position* positions,
    int64_t num_positions,
    int64_t packed_width,
    int64_t written_width,
    uint8_t* out) {
  for (int64_t row = 0; row < num_positions; ++row) {
    uint8_t* row_out = out + row * packed_width;
    const int64_t visible = positions[row] >= written_width * 8
        ? written_width * 8
        : static_cast<int64_t>(positions[row]) + 1;
    const int64_t full_visible_bytes = visible / 8;
    const int64_t partial_visible_bits = visible % 8;

    std::memset(row_out, 0, static_cast<std::size_t>(full_visible_bytes));
    int64_t next_byte = full_visible_bytes;
    if (partial_visible_bits != 0) {
      row_out[next_byte++] =
          static_cast<uint8_t>(0xFFu << partial_visible_bits);
    }
    std::memset(
        row_out + next_byte,
        0xFF,
        static_cast<std::size_t>(written_width - next_byte));
  }
}

template <typename Position>
void generate_bounded_mask(
    const Position* positions,
    int64_t num_positions,
    int64_t packed_width,
    int64_t block,
    uint8_t* out) {
  const int64_t max = max_position(positions, num_positions);
  const int64_t last_key = packed_width * 8 - 1;
  const int64_t bound = ((max < last_key ? max : last_key) / block + 1) * block;
  const int64_t written_width =
      bound / 8 < packed_width ? bound / 8 : packed_width;
  generate_mask(positions, num_positions, packed_width, written_width, out);
}

bool check_args(
    ::executorch::runtime::KernelRuntimeContext& ctx,
    const ::executorch::aten::Tensor& positions,
    int64_t key_length,
    ::executorch::aten::Tensor& out) {
  ET_KERNEL_CHECK(ctx, positions.sizes().size() == 1, InvalidArgument, false);
  ET_KERNEL_CHECK(
      ctx, key_length > 0 && key_length % 8 == 0, InvalidArgument, false);
  ET_KERNEL_CHECK(
      ctx,
      positions.dtype() == ::executorch::aten::ScalarType::Int ||
          positions.dtype() == ::executorch::aten::ScalarType::Long,
      InvalidArgument,
      false);
  ET_KERNEL_CHECK(
      ctx,
      out.dtype() == ::executorch::aten::ScalarType::Byte,
      InvalidArgument,
      false);
  ET_KERNEL_CHECK(
      ctx,
      out.dim() == 2 && out.size(0) == positions.numel() &&
          out.size(1) == key_length / 8,
      InvalidArgument,
      false);
  const bool valid_positions =
      positions.dtype() == ::executorch::aten::ScalarType::Long
      ? positions_are_valid(
            positions.const_data_ptr<int64_t>(), positions.numel())
      : positions_are_valid(
            positions.const_data_ptr<int32_t>(), positions.numel());
  ET_KERNEL_CHECK(ctx, valid_positions, InvalidArgument, false);
  return true;
}

} // namespace

::executorch::aten::Tensor& sdpa_bitwise_causal_mask_gen_out(
    ::executorch::runtime::KernelRuntimeContext& ctx,
    const ::executorch::aten::Tensor& positions,
    int64_t key_length,
    ::executorch::aten::Tensor& out) {
  if (!check_args(ctx, positions, key_length, out)) {
    return out;
  }
  const int64_t packed_width = key_length / 8;
  if (positions.dtype() == ::executorch::aten::ScalarType::Long) {
    generate_mask(
        positions.const_data_ptr<int64_t>(),
        positions.numel(),
        packed_width,
        packed_width,
        out.mutable_data_ptr<uint8_t>());
  } else {
    generate_mask(
        positions.const_data_ptr<int32_t>(),
        positions.numel(),
        packed_width,
        packed_width,
        out.mutable_data_ptr<uint8_t>());
  }
  return out;
}

::executorch::aten::Tensor& sdpa_bitwise_causal_mask_gen_bounded_out(
    ::executorch::runtime::KernelRuntimeContext& ctx,
    const ::executorch::aten::Tensor& positions,
    int64_t key_length,
    int64_t block,
    ::executorch::aten::Tensor& out) {
  if (!check_args(ctx, positions, key_length, out)) {
    return out;
  }
  ET_KERNEL_CHECK(ctx, block > 0 && block % 8 == 0, InvalidArgument, out);
  const int64_t packed_width = key_length / 8;
  if (positions.dtype() == ::executorch::aten::ScalarType::Long) {
    generate_bounded_mask(
        positions.const_data_ptr<int64_t>(),
        positions.numel(),
        packed_width,
        block,
        out.mutable_data_ptr<uint8_t>());
  } else {
    generate_bounded_mask(
        positions.const_data_ptr<int32_t>(),
        positions.numel(),
        packed_width,
        block,
        out.mutable_data_ptr<uint8_t>());
  }
  return out;
}

} // namespace native
} // namespace generic
} // namespace impl

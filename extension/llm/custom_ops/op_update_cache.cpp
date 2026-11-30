/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/custom_ops/op_update_cache.h>

#include <c10/util/safe_numerics.h>

#include <executorch/runtime/core/exec_aten/util/dim_order_util.h>
// @lint-ignore CLANGTIDY facebook-unused-include-check
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>

#include <executorch/extension/kernel_util/make_boxed_from_unboxed_functor.h>

namespace torch {
namespace executor {

namespace native {

namespace {

// Computes (a * b + c * d) * element_size in int64_t, reporting overflow
// instead of wrapping. Tensor offsets and strides are narrower types in
// portable builds, so computing in int64_t alone is not enough: an
// unchecked product can still wrap before the bounds check below.
bool checked_offset_bytes(
    int64_t a,
    int64_t b,
    int64_t c,
    int64_t d,
    int64_t element_size,
    int64_t* out_bytes) {
  int64_t elements = 0;
  int64_t term = 0;
  if (c10::mul_overflows(a, b, &term) ||
      c10::add_overflows(elements, term, &elements) ||
      c10::mul_overflows(c, d, &term) ||
      c10::add_overflows(elements, term, &elements) ||
      c10::mul_overflows(elements, element_size, out_bytes)) {
    return false;
  }
  return true;
}

// True when [offset, offset + count) lies entirely inside a buffer of
// total_bytes, without letting offset + count wrap.
bool copy_in_bounds(int64_t offset, int64_t count, uint64_t total_bytes) {
  return offset >= 0 && count >= 0 &&
      static_cast<uint64_t>(offset) <= total_bytes &&
      static_cast<uint64_t>(count) <=
      total_bytes - static_cast<uint64_t>(offset);
}

// Helper function to validate cache parameters
bool validate_cache_params(
    const Tensor& quantized_value,
    const Tensor& quantized_cache,
    int64_t start_pos,
    int64_t seq_length,
    const optional<Tensor>& indices = nullopt) {
  ET_CHECK_OR_RETURN_FALSE(
      quantized_cache.dim() == 4, "quantized cache must be a 4D tensor");

  ET_CHECK_OR_RETURN_FALSE(
      quantized_value.dim() == 4, "quantized_value must be a 4D tensor");

  if (indices.has_value()) {
    const auto& indices_tensor = indices.value();
    ET_CHECK_OR_RETURN_FALSE(
        indices_tensor.dim() == 2,
        "indices must be a 2D tensor [batch_size, seq_len]");

    ET_CHECK_OR_RETURN_FALSE(
        indices_tensor.size(0) == quantized_value.size(0),
        "indices batch dimension must match value batch dimension");

    ET_CHECK_OR_RETURN_FALSE(
        indices_tensor.size(1) == quantized_value.size(1),
        "indices sequence length dimension must match value sequence length dimension");

    ET_CHECK_OR_RETURN_FALSE(
        indices_tensor.scalar_type() == ScalarType::Long,
        "indices must be of Long (int64_t) type");

    ET_CHECK_OR_RETURN_FALSE(
        is_contiguous_dim_order(
            indices_tensor.dim_order().data(), indices_tensor.dim()),
        "indices must be in contiguous dim order");
  } else {
    // A negative start would place the copy before the cache, and adding
    // two unchecked values could wrap. Compare by subtraction instead:
    // seq_length must fit in the room left after start_pos.
    ET_CHECK_OR_RETURN_FALSE(
        start_pos >= 0,
        "start_pos: %" PRId64 " must be non-negative",
        start_pos);

    ET_CHECK_OR_RETURN_FALSE(
        seq_length >= 0,
        "seq_length: %" PRId64 " must be non-negative",
        seq_length);

    ET_CHECK_OR_RETURN_FALSE(
        start_pos < quantized_cache.size(1),
        "start_pos: %" PRId64 " must be less than cache size at dim 1: %zd",
        start_pos,
        quantized_cache.size(1));

    ET_CHECK_OR_RETURN_FALSE(
        seq_length <= quantized_cache.size(1) - start_pos,
        "start_pos + seq_length must be less than max seq length supported by cache."
        "start pos: %" PRId64 ", seq_length: %" PRId64
        "."
        "cache size: %zd",
        start_pos,
        seq_length,
        quantized_cache.size(1));
  }

  // Make sure they are in contiguous dim order
  ET_CHECK_OR_RETURN_FALSE(
      is_contiguous_dim_order(
          quantized_cache.dim_order().data(), quantized_cache.dim()),
      "quantized cache must be in contiguous dim order");

  ET_CHECK_OR_RETURN_FALSE(
      is_contiguous_dim_order(
          quantized_value.dim_order().data(), quantized_value.dim()),
      "quantized value must be in contiguous dim order");

  return true;
}

// Helper function for the actual update operation
Tensor& update_cache_impl(
    RuntimeContext& ctx,
    const Tensor& value,
    Tensor& cache,
    const int64_t start_pos,
    Tensor& output,
    const optional<Tensor>& indices = nullopt) {
  (void)ctx;

  ET_CHECK_MSG(
      value.size(0) == cache.size(0),
      "projected_value batch size (%zd) should be equal to the cache batch size (%zd).",
      value.size(0),
      cache.size(0));
  ET_CHECK_MSG(
      value.size(2) == cache.size(2),
      "projected_value number of heads (%zd) should be equal to the cache number of heads (%zd).",
      value.size(2),
      cache.size(2));
  ET_CHECK_MSG(
      value.size(3) == cache.size(3),
      "projected_value embedding dimension (%zd) should be equal to the cache embedding dimension (%zd).",
      value.size(3),
      cache.size(3));
  ET_CHECK_MSG(
      value.element_size() == cache.element_size(),
      "projected_value data type size (%zd) should be equal to the cache data type size (%zd).",
      value.element_size(),
      cache.element_size());

  ET_CHECK_MSG(
      is_contiguous_dim_order(value.dim_order().data(), value.dim()),
      "projected value must be in contiguous dim order");
  ET_CHECK_MSG(
      is_contiguous_dim_order(cache.dim_order().data(), cache.dim()),
      "projected value must be in contiguous dim order");

  const void* value_data = value.const_data_ptr();
  void* cache_data = cache.mutable_data_ptr();

  ET_CHECK_MSG(value_data, "projected_value data is null");
  ET_CHECK_MSG(cache_data, "cache data is null");

  auto cache_strides = cache.strides();
  const int64_t cache_batch_dim_stride = cache_strides[0];
  const int64_t cache_seq_dim_stride = cache_strides[1];

  auto value_strides = value.strides();
  const int64_t value_batch_dim_stride = value_strides[0];
  const int64_t value_seq_dim_stride = value_strides[1];

  // Bytes copied for one batch: every sequence position in the value.
  // An empty batch dimension copies nothing and must not divide by zero.
  int64_t num_bytes_to_copy = 0;
  if (value.size(0) > 0) {
    ET_CHECK_MSG(
        !c10::mul_overflows(
            static_cast<int64_t>(value.numel()) / value.size(0),
            static_cast<int64_t>(value.element_size()),
            &num_bytes_to_copy),
        "Copy size overflow");
  }
  const uint64_t cache_nbytes = static_cast<uint64_t>(cache.nbytes());
  const uint64_t value_nbytes = static_cast<uint64_t>(value.nbytes());

  if (indices.has_value()) {
    // Use the provided indices tensor for each batch and sequence position
    const Tensor& indices_tensor = indices.value();
    const int64_t* indices_data =
        static_cast<const int64_t*>(indices_tensor.const_data_ptr());
    auto indices_strides = indices_tensor.strides();
    const int64_t indices_batch_stride = indices_strides[0];
    const int64_t indices_seq_stride = indices_strides[1];

    // Bytes copied for a single token: one batch's copy, one sequence
    // position at a time.
    int64_t bytes_per_token = 0;
    if (value.size(1) > 0) {
      bytes_per_token = num_bytes_to_copy / value.size(1);
    }

    for (int64_t batch_line = 0; batch_line < value.size(0); ++batch_line) {
      for (int64_t seq_idx = 0; seq_idx < value.size(1); ++seq_idx) {
        // Get the target position from the indices tensor. The index
        // arithmetic stays in int64_t; the tensor's strides are narrower.
        const int64_t target_pos = indices_data
            [batch_line * indices_batch_stride + seq_idx * indices_seq_stride];

        // Ensure the target position is valid
        ET_CHECK_MSG(
            target_pos >= 0 && target_pos < cache.size(1),
            "Index out of bounds: %" PRId64 " not in [0, %zd)",
            target_pos,
            cache.size(1));

        // Calculate offsets for cache and value, in bytes, without
        // narrowing them before the bounds check.
        int64_t cache_pos_offset = 0;
        ET_CHECK_MSG(
            checked_offset_bytes(
                batch_line,
                cache_batch_dim_stride,
                target_pos,
                cache_seq_dim_stride,
                static_cast<int64_t>(cache.element_size()),
                &cache_pos_offset),
            "Cache offset overflow");
        ET_CHECK_MSG(
            copy_in_bounds(cache_pos_offset, bytes_per_token, cache_nbytes),
            "Cache copy out of bounds");

        int64_t value_pos_offset = 0;
        ET_CHECK_MSG(
            checked_offset_bytes(
                batch_line,
                value_batch_dim_stride,
                seq_idx,
                value_seq_dim_stride,
                static_cast<int64_t>(value.element_size()),
                &value_pos_offset),
            "Value offset overflow");
        ET_CHECK_MSG(
            copy_in_bounds(value_pos_offset, bytes_per_token, value_nbytes),
            "Value copy out of bounds");

        // Copy a single token
        std::memcpy(
            (uint8_t*)cache_data + static_cast<size_t>(cache_pos_offset),
            (uint8_t*)value_data + static_cast<size_t>(value_pos_offset),
            static_cast<size_t>(bytes_per_token));
      }
    }
  } else {
    // Use the original implementation with start_pos
    for (int64_t batch_line = 0; batch_line < value.size(0); ++batch_line) {
      int64_t cache_pos_offset = 0;
      ET_CHECK_MSG(
          checked_offset_bytes(
              batch_line,
              cache_batch_dim_stride,
              start_pos,
              cache_seq_dim_stride,
              static_cast<int64_t>(cache.element_size()),
              &cache_pos_offset),
          "Cache offset overflow");
      ET_CHECK_MSG(
          copy_in_bounds(cache_pos_offset, num_bytes_to_copy, cache_nbytes),
          "Cache copy out of bounds");

      int64_t value_pos_offset = 0;
      ET_CHECK_MSG(
          checked_offset_bytes(
              batch_line,
              value_batch_dim_stride,
              0,
              value_seq_dim_stride,
              static_cast<int64_t>(value.element_size()),
              &value_pos_offset),
          "Value offset overflow");
      ET_CHECK_MSG(
          copy_in_bounds(value_pos_offset, num_bytes_to_copy, value_nbytes),
          "Value copy out of bounds");

      std::memcpy(
          (uint8_t*)cache_data + static_cast<size_t>(cache_pos_offset),
          (uint8_t*)value_data + static_cast<size_t>(value_pos_offset),
          static_cast<size_t>(num_bytes_to_copy));
    }
  }

  // Noone uses output. Just a placeholder.
  return output;
}
} // anonymous namespace

// Original update_cache_out function without indices parameter
Tensor& update_cache_out(
    RuntimeContext& ctx,
    const Tensor& value,
    Tensor& cache,
    const int64_t start_pos,
    Tensor& output) {
  int64_t seq_len = value.size(1);
  ET_KERNEL_CHECK(
      ctx,
      validate_cache_params(value, cache, start_pos, seq_len),
      InvalidArgument,
      output);

  return update_cache_impl(ctx, value, cache, start_pos, output);
}

// New function that explicitly takes indices
Tensor& update_cache_with_indices_out(
    RuntimeContext& ctx,
    const Tensor& value,
    Tensor& cache,
    const int64_t start_pos,
    const Tensor& indices,
    Tensor& output) {
  int64_t seq_len = value.size(1);
  ET_KERNEL_CHECK(
      ctx,
      validate_cache_params(value, cache, start_pos, seq_len, indices),
      InvalidArgument,
      output);

  return update_cache_impl(ctx, value, cache, start_pos, output, indices);
}

} // namespace native
} // namespace executor
} // namespace torch

// Really this is just an inplace tensor update op
// which makes assumption on the rank of a tensor,
// and the dim order (memory layout) of the tensor.
// Furthermore assumes that the indexing is along
// sequence dimension (dim 1) of the tensor.
// In later diffs will rename this to update_cache.
EXECUTORCH_LIBRARY(
    llama,
    "update_cache.out",
    torch::executor::native::update_cache_out);

// Register the new update_cache_with_indices.out op
EXECUTORCH_LIBRARY(
    llama,
    "update_cache_with_indices.out",
    torch::executor::native::update_cache_with_indices_out);

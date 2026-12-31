/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>

#include <executorch/extension/llm/sampler/sampler.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>

namespace executorch {
namespace extension {
namespace llm {

/**
 * Sample the next token from the logits tensor using a pre-configured Sampler.
 *
 * Accepts 1D [V], 2D [S, V], or 3D [1, S, V] logits tensors with a contiguous
 * last dimension (stride 1), sampling from the final sequence position. For
 * batched 3D [B, S, V] tensors with B > 1, slice per batch element before
 * calling.
 *
 * @param logits_tensor The logits tensor.
 * @param sampler The sampler to use for token selection.
 * @return The next token.
 * @note The sampler's vocab_size must match logits_tensor's last dimension.
 */
inline int32_t sample_from_logits(
    const executorch::aten::Tensor& logits_tensor,
    Sampler& sampler) {
  const auto dim = logits_tensor.dim();
  ET_CHECK_MSG(
      dim >= 1 && dim <= 3,
      "Expected 1D [V], 2D [S, V], or 3D [1, S, V] logits tensor, got %" ET_PRI_TENSOR_DIM
      "D",
      dim);
  for (int i = 0; i < dim; ++i) {
    ET_CHECK_MSG(
        logits_tensor.size(i) > 0,
        "Expected non-empty logits tensor, got size %" ET_PRI_TENSOR_SIZE
        " at dim %d",
        logits_tensor.size(i),
        i);
  }
  if (dim == 3) {
    ET_CHECK_MSG(
        logits_tensor.size(0) == 1,
        "sample_from_logits only supports batch size 1 for 3D logits, got %" ET_PRI_TENSOR_SIZE
        "; slice per batch element before calling",
        logits_tensor.size(0));
  }

  // Portable tensors may carry no stride metadata; those are contiguous
  // by construction, so fall back to the vocab size as the row stride.
  const auto strides = logits_tensor.strides();
  const bool has_strides = strides.size() == static_cast<size_t>(dim);
  if (has_strides) {
    ET_CHECK_MSG(
        strides.back() == 1,
        "Expected contiguous last dimension (stride 1) in sample_from_logits, got %" ET_PRI_SIZES_AND_STRIDES,
        strides.back());
  }

  std::ptrdiff_t offset = 0;
  if (dim >= 2) {
    const auto seq_dim = dim - 2;
    const std::ptrdiff_t row_stride =
        has_strides
            ? static_cast<std::ptrdiff_t>(strides[static_cast<size_t>(seq_dim)])
            : static_cast<std::ptrdiff_t>(logits_tensor.size(dim - 1));
    offset =
        static_cast<std::ptrdiff_t>(logits_tensor.size(seq_dim) - 1) *
        row_stride;
  }

  int32_t result = 0;

  struct {
    [[noreturn]] void fail(torch::executor::Error /* error */) {
      ET_CHECK_MSG(false, "Unsupported dtype in sample_from_logits");
    }
  } ctx;

  ET_SWITCH_FOUR_TYPES(
      Float,
      Half,
      BFloat16,
      UInt16,
      logits_tensor.scalar_type(),
      ctx,
      "sample_from_logits",
      CTYPE,
      [&]() {
        auto* logits = logits_tensor.mutable_data_ptr<CTYPE>();
        logits += offset;
        result = sampler.sample(logits);
      });
  return result;
}

/**
 * Sample the next token from the logits tensor.
 *
 * Accepts 1D [V], 2D [S, V], or 3D [1, S, V] logits tensors with a contiguous
 * last dimension (stride 1), sampling from the final sequence position.
 *
 * @param logits_tensor The logits tensor.
 * @param temperature The temperature parameter used to control randomness in
 * sampling.
 * @return The next token.
 */
inline int32_t logits_to_token(
    const executorch::aten::Tensor& logits_tensor,
    const float temperature = 0.0f) {
  ET_CHECK_MSG(
      logits_tensor.dim() >= 1 && logits_tensor.dim() <= 3,
      "Expected 1D [V], 2D [S, V], or 3D [1, S, V] logits tensor, got %" ET_PRI_TENSOR_DIM
      "D",
      logits_tensor.dim());
  ssize_t vocab_size = logits_tensor.size(logits_tensor.dim() - 1);
  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  Sampler sampler(vocab_size, temperature);
  return sample_from_logits(logits_tensor, sampler);
}

} // namespace llm
} // namespace extension
} // namespace executorch

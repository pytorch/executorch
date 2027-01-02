/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <executorch/extension/llm/batching/token_constraint.h>
#include <executorch/extension/tensor/tensor_ptr.h>

namespace executorch::backends::cuda::batching {

// One target slice's selected (not padded) logits. Only restricted rows own
// packed masks. An entirely unrestricted slice needs no storage or device work.
class TokenMaskRows {
 public:
  TokenMaskRows(size_t rows, int32_t vocab)
      : rows_(rows), vocab_(vocab), stride_((size_t(vocab) + 31) / 32) {}

  bool fill(
      size_t row,
      const extension::llm::batching::TokenConstraint* cursor);
  bool empty() const {
    return active_rows_ == 0;
  }
  bool constrained(size_t row) const {
    return slot(row) >= 0 || slot(row) == kInvalid;
  }
  // A request-local failure: no usable mask, or no valid distribution for
  // this restricted row. The tentative sampler may see a dummy, never output
  // it.
  bool row_failed(size_t row) const {
    return row < rows_ &&
        (slot(row) == kInvalid || (!invalid_.empty() && invalid_[row]));
  }
  bool discarded(size_t row) const {
    return slot(row) == kDiscard;
  }
  // An unreachable speculative suffix gets finite dummy logits even if every
  // preceding row was unrestricted. Never return a token from such a row.
  void discard(size_t row) {
    set_slot(row, kDiscard);
  }
  void invalidate(size_t row) {
    set_slot(row, kInvalid);
  }
  bool allows(size_t row, extension::llm::batching::Token token) const;

  // Leave masked empty when logits can be used in place. With tentative=true,
  // replace invalid rows with finite dummies: valid_prefix must check just the
  // rows the verifier actually used through its decision.
  bool apply(
      const aten::Tensor& logits,
      extension::TensorPtr& masked,
      bool tentative = false);
  bool valid_prefix(size_t first, size_t count) const;

 private:
  // Nonnegative entries index the packed mask/status buffers. These sentinels
  // are host-side only; unrestricted and unreachable rows never run a kernel.
  static constexpr std::ptrdiff_t kFree = -1;
  static constexpr std::ptrdiff_t kDiscard = -2;
  static constexpr std::ptrdiff_t kInvalid = -3;
  std::ptrdiff_t slot(size_t row) const {
    return slots_.empty() ? kFree : slots_[row];
  }
  void set_slot(size_t row, std::ptrdiff_t value);

  size_t rows_;
  int32_t vocab_;
  size_t stride_;
  size_t active_rows_ = 0;
  std::vector<std::ptrdiff_t> slots_;
  std::vector<int32_t> words_;
  std::vector<bool> invalid_;
};

bool has_cuda_token_mask_kernel();

} // namespace executorch::backends::cuda::batching

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <executorch/extension/llm/batching/token_constraint.h>

namespace executorch::extension::llm::batching {

// Reusable storage for one host-side sampling row. Padding bits in the last
// word never name tokens. A failed fill cannot expose the previous mask.
class TokenMask {
 public:
  bool fill(const TokenConstraint& constraint, std::size_t vocab) {
    vocab_ = 0;
    if (vocab == 0 || constraint.terminated()) {
      return false;
    }
    words_.resize(1 + (vocab - 1) / 32);
    if (!constraint.fill_mask(words_.data(), words_.size())) {
      return false;
    }
    vocab_ = vocab;
    return true;
  }

  bool allows(Token token) const {
    return token < vocab_ &&
        (static_cast<std::uint32_t>(words_[token / 32]) >> (token % 32) & 1u);
  }

  enum class ApplyResult { Applied, NoCandidate, InvalidLogits };

  // A valid row whose mask removes all its finite logits is an owner-local
  // refusal. A malformed row (including no finite logits even before masking)
  // is not attributable to the constraint.
  ApplyResult apply_checked(float* logits, std::size_t vocab) const {
    if (vocab == 0 || vocab != vocab_) {
      return ApplyResult::InvalidLogits;
    }
    constexpr float neg_inf = -std::numeric_limits<float>::infinity();
    bool has_finite = false;
    bool has_candidate = false;
    for (std::size_t i = 0; i < vocab; ++i) {
      const bool finite = std::isfinite(logits[i]);
      if (!finite && logits[i] != neg_inf) {
        return ApplyResult::InvalidLogits;
      }
      has_finite |= finite;
      if (allows(i)) {
        has_candidate |= finite;
      } else {
        logits[i] = neg_inf;
      }
    }
    if (!has_finite) {
      return ApplyResult::InvalidLogits;
    }
    return has_candidate ? ApplyResult::Applied : ApplyResult::NoCandidate;
  }

  bool apply(float* logits, std::size_t vocab) const {
    return apply_checked(logits, vocab) == ApplyResult::Applied;
  }

 private:
  std::size_t vocab_ = 0;
  std::vector<std::int32_t> words_;
};

} // namespace executorch::extension::llm::batching

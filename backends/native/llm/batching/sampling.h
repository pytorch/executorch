// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <optional>

#include <executorch/extension/llm/batching/token_mask.h>

namespace ptn::detail {

namespace batching = executorch::extension::llm::batching;

// A missing result fails the shared step. A refused constraint instead
// produces an explicit tokenless output for its owner. draw() samples this
// row in place after any mask, using that session's policy and position.
template <typename Draw>
std::optional<batching::Output> sample_output(
    batching::SessionId sid,
    const batching::TokenConstraint* constraint,
    batching::TokenMask& mask,
    float* logits,
    size_t vocab,
    Draw&& draw) {
  if (constraint && (vocab == 0 || constraint->terminated())) {
    return batching::Output::constraint_error(sid);
  }
  const bool restricted = constraint && !constraint->unrestricted_next();
  if (restricted) {
    if (!mask.fill(*constraint, vocab)) {
      return batching::Output::constraint_error(sid);
    }
    switch (mask.apply_checked(logits, vocab)) {
      case batching::TokenMask::ApplyResult::InvalidLogits:
        return std::nullopt;
      case batching::TokenMask::ApplyResult::NoCandidate:
        return batching::Output::constraint_error(sid);
      case batching::TokenMask::ApplyResult::Applied:
        break;
    }
  }
  const auto token = draw();
  if (!token || *token >= vocab || (restricted && !mask.allows(*token))) {
    return std::nullopt;
  }
  return batching::Output{sid, {*token}};
}

} // namespace ptn::detail

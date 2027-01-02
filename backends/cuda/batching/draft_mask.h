/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/backends/cuda/batching/token_mask_rows.h>

namespace executorch::backends::cuda::batching {

struct DraftMaskPrefix {
  size_t legal; // Number of consecutive proposals the cursor accepted.
  bool terminal;
};

// Prepare one owner's target rows on a disposable fork at the anchor. Row j
// samples *before* proposal j is accepted; row proposals.size() is the bonus.
// Even without a mask, each legal proposal must advance the fork: the next
// prefix can be constrained or terminal.
inline DraftMaskPrefix prepare_draft_masks(
    TokenMaskRows& masks,
    size_t base,
    extension::llm::batching::TokenConstraint& cursor,
    const std::vector<extension::llm::batching::Token>& proposals) {
  for (size_t j = 0; j < proposals.size(); ++j) {
    const size_t row = base + j;
    bool legal = masks.fill(row, &cursor) && masks.allows(row, proposals[j]);
    if (legal && !cursor.accept(proposals[j])) {
      masks.invalidate(row);
      legal = false;
    }
    if (!legal || cursor.terminated()) {
      for (size_t k = j + 1; k <= proposals.size(); ++k) {
        masks.discard(base + k);
      }
      return {j + size_t(legal), legal};
    }
  }
  masks.fill(base + proposals.size(), &cursor);
  return {proposals.size(), false};
}

enum class DraftMaskResult { Invalid, Unavailable, Terminated, Sampled };

// accepted has already been checked against the proposed block size by the
// caller. A terminal proposal is the last output; the verifier's later rows
// are dummies and neither their accepted count nor their bonus is actionable.
inline DraftMaskResult check_draft_masks(
    const TokenMaskRows& masks,
    size_t base,
    DraftMaskPrefix prefix,
    size_t accepted,
    extension::llm::batching::Token correction_or_bonus) {
  const bool terminal = prefix.terminal && accepted >= prefix.legal;
  const size_t used = terminal ? prefix.legal : accepted + 1;
  if (!masks.valid_prefix(base, used)) {
    // A failure on a rejected branch is irrelevant. A failure on a reached
    // prefix belongs only to this owner; a contradictory verifier result does
    // not.
    for (size_t j = 0; j < used; ++j) {
      if (masks.row_failed(base + j)) {
        return DraftMaskResult::Unavailable;
      }
    }
    return DraftMaskResult::Invalid;
  }
  if (terminal) {
    return DraftMaskResult::Terminated;
  }
  if (accepted > prefix.legal ||
      !masks.allows(base + accepted, correction_or_bonus)) {
    return DraftMaskResult::Invalid;
  }
  return DraftMaskResult::Sampled;
}

} // namespace executorch::backends::cuda::batching

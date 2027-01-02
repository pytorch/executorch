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
#include <memory>
#include <vector>

#include <executorch/extension/llm/batching/types.h>

namespace executorch::extension::llm::batching {

// One cursor through a token language, not a logits processor. A generation
// owns its cursor. Executors may inspect it or fork for speculative prefixes;
// only Runner advances the original, once, for each retained output token.
class ET_EXPERIMENTAL TokenConstraint {
 public:
  virtual ~TokenConstraint() = default;
  // Independent mutable state at this prefix. Compiled tables may be shared.
  virtual std::unique_ptr<TokenConstraint> fork() const = 0;
  virtual bool accept(Token token) = 0;
  virtual bool terminated() const = 0;
  // Before termination, write ceil(vocab_size/32) words; token i is legal
  // iff bit i%32 of word i/32 is set. On success all words are initialized,
  // including on an unconstrained row. False means failure, not unrestricted.
  virtual bool fill_mask(std::int32_t* words, std::size_t num_words) const = 0;
  // An independent fork may be handed off to a dedicated CPU thread for
  // fill_mask / accept (never concurrently accessed by another thread).
  virtual bool supports_background_preparation() const {
    return false;
  }
  // Every in-vocabulary token is legal at this exact nonterminal prefix.
  // An executor may skip materializing a mask, but must still advance its fork.
  virtual bool unrestricted_next() const noexcept {
    return false;
  }
  // Runner calls this on the generation owner once it has accepted an entire
  // retained update, after stop/budget truncation and before any delivery.
  // Not called on speculative forks or solely to report cancellation/failure.
  // A false result abandons the update and prevents reuse of the session.
  virtual bool on_retained(
      const std::vector<Token>& /*ids*/,
      bool /*terminal*/) noexcept {
    return true;
  }
};

} // namespace executorch::extension::llm::batching

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <algorithm>
#include <set>
#include <utility>
#include <vector>

#include <executorch/extension/llm/batching/token_constraint.h>

namespace executorch::extension::llm::batching::testing {

// One scripted token per position, except at designated wildcard positions.
// Forks have independent positions.
class ScriptConstraint final : public TokenConstraint {
 public:
  explicit ScriptConstraint(std::vector<Token> script)
      : script_(std::move(script)) {}

  std::unique_ptr<TokenConstraint> fork() const override {
    return std::make_unique<ScriptConstraint>(*this);
  }
  bool accept(Token token) override {
    if (terminated() || (!unrestricted_next() && token != script_[position])) {
      return false;
    }
    ++position;
    return true;
  }
  bool terminated() const override {
    return position == script_.size();
  }
  bool unrestricted_next() const noexcept override {
    return free_positions.count(position) != 0;
  }
  bool fill_mask(std::int32_t* words, std::size_t n) const override {
    if (terminated() || fail_fill || unrestricted_next()) {
      return false;
    }
    std::fill_n(words, n, 0);
    const auto token = script_[position];
    if (token / 32 < n) {
      words[token / 32] = std::uint32_t{1} << (token % 32);
    }
    return true;
  }

  std::size_t position = 0;
  // A selected prefix has no materializable mask, so accidental fills fail.
  std::set<std::size_t> free_positions;
  bool fail_fill = false;

 private:
  std::vector<Token> script_;
};

} // namespace executorch::extension::llm::batching::testing

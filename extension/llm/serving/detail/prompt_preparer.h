/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/llm/serving/types.h>
#include <executorch/runtime/core/result.h>
#include <pytorch/tokenizers/tokenizer.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace executorch::extension::llm::serving::detail {

inline runtime::Result<std::vector<batching::Token>> prepare_text_prompt(
    const tokenizers::Tokenizer& tokenizer,
    const PromptInput& input,
    std::size_t max_tokens = std::numeric_limits<batching::Position>::max(),
    std::size_t* num_tokens = nullptr) {
  const auto limit = std::min(
      max_tokens,
      static_cast<std::size_t>(std::numeric_limits<batching::Position>::max()));
  std::vector<batching::Token> prepared;
  std::size_t total = 0;
  for (const auto& segment : input.segments) {
    std::vector<batching::Token> encoded;
    const std::vector<batching::Token>* ids;
    if (const auto* text = segment.try_get_text()) {
      auto result = tokenizer.encode(*text, /*bos=*/0, /*eos=*/0);
      if (!result.ok()) {
        return runtime::Error::InvalidArgument;
      }
      encoded = std::move(*result);
      ids = &encoded;
    } else if (const auto* tokens = segment.try_get_tokens()) {
      ids = tokens;
    } else {
      return runtime::Error::InvalidArgument;
    }
    if (ids->size() > std::numeric_limits<std::size_t>::max() - total) {
      return runtime::Error::InvalidArgument;
    }
    total += ids->size();
    // Count all segments on overflow without retaining the oversized prompt.
    if (total <= limit) {
      prepared.insert(prepared.end(), ids->begin(), ids->end());
    }
  }
  if (num_tokens) {
    *num_tokens = total;
  }
  if (total == 0 || total > limit) {
    return runtime::Error::InvalidArgument;
  }
  return prepared;
}

class TokenPreparedInput final : public batching::PreparedInput {
 public:
  explicit TokenPreparedInput(
      batching::TokenInputPtr tokens,
      std::size_t offset = 0)
      : tokens_(std::move(tokens)), offset_(offset) {}
  static const void* type() {
    static char kind;
    return &kind;
  }
  const void* kind() const override {
    return type();
  }
  std::size_t size() const override {
    return tokens_->size() - offset_;
  }
  std::optional<batching::Token> initial_detokenization_token() const override {
    return tokens_->back();
  }
  batching::PreparedInputPtr suffix(std::size_t start) const override {
    return start < size()
        ? std::make_shared<TokenPreparedInput>(tokens_, offset_ + start)
        : nullptr;
  }
  batching::PrefixIdentityPtr prefix_identity() const override {
    return std::make_shared<const batching::PrefixIdentity>(
        batching::PrefixIdentity{
            {batching::TokenSpan{tokens_, offset_, size()}}});
  }
  std::vector<batching::Token> tokens() const {
    return {tokens_->begin() + offset_, tokens_->end()};
  }

 private:
  batching::TokenInputPtr tokens_;
  std::size_t offset_;
};

// Leave the normalized source in input for the model preparation worker.
struct BackgroundPreparation {};
using PreparedPromptResult = std::variant<
    batching::PreparedInputPtr,
    ServingError,
    std::monostate,
    BackgroundPreparation>;

// Source callbacks run once on control and release captures before selection.
// A worker resumes with no source callback or selector.
inline PreparedPromptResult prepare_prompt(
    const PromptPreparationContext& context,
    PromptInput& input,
    std::optional<PromptPreparation>& prepare,
    const ModelPreparer& model_preparer = {},
    const std::function<bool(const PromptInput&)>& prepare_in_background = {}) {
  if (prepare) {
    if (context.cancelled && context.cancelled()) {
      return std::monostate{};
    }
    if (!*prepare) {
      return ServingError{
          ErrorCode::InvalidArgument, "empty prompt preparation callback"};
    }
    PromptPreparationResult result;
    {
      // Release captures before normalization, including on exception.
      PromptPreparation callback;
      callback.swap(*prepare);
      prepare.reset();
      result = callback(context);
    }
    if (context.cancelled && context.cancelled()) {
      return std::monostate{};
    }
    if (auto* error = std::get_if<ServingError>(&result)) {
      return std::move(*error);
    }
    input = std::get<PromptInput>(std::move(result));
  }
  const auto limit = std::min(
      context.max_prompt_positions,
      static_cast<std::size_t>(std::numeric_limits<batching::Position>::max()));
  ModelPreparationResult result;
  if (model_preparer) {
    if (prepare_in_background && prepare_in_background(input)) {
      return BackgroundPreparation{};
    }
    result = model_preparer(context, std::move(input));
  } else {
    std::size_t num_tokens = 0;
    auto tokens =
        prepare_text_prompt(context.tokenizer, input, limit, &num_tokens);
    if (!tokens.ok()) {
      if (num_tokens > limit) {
        return context_length_error(num_tokens, limit);
      }
      return ServingError{
          ErrorCode::InvalidArgument, "prompt preparation failed"};
    }
    result = make_token_prepared_input(std::move(*tokens));
  }
  if (auto* error = std::get_if<ServingError>(&result)) {
    return std::move(*error);
  }
  auto prepared = std::get<batching::PreparedInputPtr>(std::move(result));
  if (context.cancelled && context.cancelled()) {
    return std::monostate{};
  }
  const auto size = prepared ? prepared->size() : 0;
  const auto identity = prepared ? prepared->prefix_identity() : nullptr;
  if (!size || (identity && identity->size() != size)) {
    return ServingError{
        ErrorCode::InvalidArgument, "invalid prepared prompt size or identity"};
  }
  if (size > limit) {
    return context_length_error(size, limit);
  }
  return prepared;
}

} // namespace executorch::extension::llm::serving::detail

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/examples/models/muse-glimmer/runtime/row_sampling.h>
#include <executorch/extension/llm/batching/token_mask.h>

#include <variant>

namespace executorch::extension::llm {

enum class MLXSampleError { Constraint, InvalidLogits };
using MLXSample = std::variant<batching::Token, MLXSampleError>;

inline std::optional<batching::Output> mlx_target_output(
    batching::SessionId owner,
    const MLXSample& sampled) {
  if (const auto* token = std::get_if<batching::Token>(&sampled)) {
    return batching::Output{owner, {*token}};
  }
  if (std::get<MLXSampleError>(sampled) == MLXSampleError::Constraint) {
    return batching::Output::constraint_error(owner);
  }
  // Ordinary target sampling leaves just this prediction missing on bad logits.
  return std::nullopt;
}

inline bool mlx_uses_gumbel(
    const batching::SamplingParams& params,
    int64_t vocab) {
  return std::isfinite(params.temperature) && params.temperature > 0 &&
      !::muse_glimmer::uses_top_k(params.top_k, vocab) &&
      !::muse_glimmer::uses_top_p(params.top_p);
}

// Target verifier rows use the same positional draw as ordinary target rows.
// The module owns its logits; only a restricted row needs writable scratch.
class MLXRowSampler {
 public:
  MLXSample sample(
      const float* values,
      int64_t vocab,
      const batching::SamplingParams& params,
      uint64_t seed,
      batching::Position position,
      const batching::TokenConstraint* cursor,
      bool draft = false) {
    if (!values || vocab <= 0)
      return MLXSampleError::InvalidLogits;
    const bool gumbel = !draft && mlx_uses_gumbel(params, vocab);
    if (gumbel && !std::all_of(values, values + vocab, [](float v) {
          return std::isfinite(v);
        }))
      return MLXSampleError::InvalidLogits;

    const bool restricted = cursor && !cursor->unrestricted_next();
    if (cursor &&
        (cursor->terminated() || (restricted && !mask_.fill(*cursor, vocab)))) {
      // A broken model row is not evidence of an owner-local grammar refusal.
      return row_sampling::samplable_row(values, vocab)
          ? MLXSampleError::Constraint
          : MLXSampleError::InvalidLogits;
    }
    if (restricted) {
      masked_.assign(values, values + vocab);
      switch (mask_.apply_checked(masked_.data(), vocab)) {
        case batching::TokenMask::ApplyResult::InvalidLogits:
          return MLXSampleError::InvalidLogits;
        case batching::TokenMask::ApplyResult::NoCandidate:
          return MLXSampleError::Constraint;
        case batching::TokenMask::ApplyResult::Applied:
          break;
      }
      values = masked_.data();
    }
    const std::optional<batching::Token> token = gumbel
        ? std::optional<batching::Token>{::muse_glimmer::gumbel_argmax(
              values, vocab, params.temperature, seed, position)}
        : row_sampling::sample_logits_row(
              values, vocab, params, seed, position, draft, workspace_);
    if (!token || *token >= static_cast<uint64_t>(vocab) ||
        (restricted && !mask_.allows(*token)))
      return MLXSampleError::InvalidLogits;
    return *token;
  }

 private:
  batching::TokenMask mask_;
  std::vector<float> masked_;
  ::muse_glimmer::SamplingWorkspace workspace_;
};
} // namespace executorch::extension::llm

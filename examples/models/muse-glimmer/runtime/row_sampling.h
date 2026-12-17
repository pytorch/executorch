/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Uses the experimental batching API (facebook-hte-Deprecated).
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#pragma once

#include <executorch/examples/models/muse-glimmer/runtime/engine/sampling.h>
#include <executorch/extension/llm/batching/types.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>

namespace executorch::extension::llm::row_sampling {

inline uint64_t prediction_seed(uint64_t seed, batching::Position position) {
  // SplitMix64: absolute prediction positions, not forward or draw counts.
  uint64_t value =
      seed + 0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(position) + 1);
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  value ^= value >> 31;
  return value == 0 ? 0x9e3779b97f4a7c15ULL : value;
}

inline std::mt19937
draw_rng(uint64_t seed, batching::Position position, int purpose) {
  const auto value =
      prediction_seed(seed ^ prediction_seed(purpose, 0), position);
  std::seed_seq words{
      static_cast<uint32_t>(value), static_cast<uint32_t>(value >> 32)};
  return std::mt19937(words);
}

// A row can be sampled when it has no NaN or +inf logit and at least one finite
// logit. A -inf logit is a masked token with no mass.
inline bool samplable_row(const float* values, int64_t vocab_size) {
  bool has_finite = false;
  for (int64_t token = 0; token < vocab_size; ++token) {
    const float value = values[token];
    if (std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
      return false;
    }
    has_finite = has_finite || std::isfinite(value);
  }
  return has_finite;
}

// Samples one row of float32 logits, or yields nothing for a row that
// `samplable_row` rejects, whatever its temperature. Greedy and draft rows
// take the argmax. Other rows apply temperature, top-k, then top-p over the
// top-k distribution, and draw with a coin seeded by `seed` and
// `prediction_position`. `workspace` is scratch reused across rows.
inline std::optional<batching::Token> sample_logits_row(
    const float* values,
    int64_t vocab_size,
    const batching::SamplingParams& params,
    uint64_t seed,
    batching::Position prediction_position,
    bool draft,
    ::muse_glimmer::SamplingWorkspace& workspace) {
  if (!samplable_row(values, vocab_size)) {
    return std::nullopt;
  }
  if (draft || params.temperature <= 0.0f) {
    return ::muse_glimmer::argmax_index(values, vocab_size);
  }
  ::muse_glimmer::fill_sampling_probabilities(
      values,
      vocab_size,
      params.temperature,
      params.top_k,
      params.top_p,
      workspace);
  auto rng = draw_rng(seed, prediction_position, 0);
  return ::muse_glimmer::categorical_sample(
      rng, workspace.probabilities.data(), vocab_size);
}

} // namespace executorch::extension::llm::row_sampling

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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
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
  constexpr float kInf = std::numeric_limits<float>::infinity();
  // Bitwise ors, not branches, so the scan vectorizes.
  bool rejected = false;
  bool has_finite = false;
  for (int64_t token = 0; token < vocab_size; ++token) {
    const float value = values[token];
    rejected |= (value != value) | (value == kInf);
    has_finite |= (value > -kInf) & (value < kInf);
  }
  return !rejected && has_finite;
}

// Draws a top-k row (0 < top_k < vocab_size) as `fill_sampling_probabilities`
// and `categorical_sample` do, without a vocabulary-wide buffer: one pass keeps
// the k best tokens (higher logit, then lower id) in a bounded heap, and the
// cuts, the normalization and the token-order draw run over those k.
inline batching::Token sample_top_k_row(
    const float* values,
    int64_t vocab_size,
    const batching::SamplingParams& params,
    std::mt19937& rng,
    ::muse_glimmer::SamplingWorkspace& workspace) {
  const auto higher = [values](int32_t lhs, int32_t rhs) {
    return values[lhs] != values[rhs] ? values[lhs] > values[rhs] : lhs < rhs;
  };
  auto& kept = workspace.candidates;
  kept.clear();
  // Under `higher` the heap's front is its lowest-ranked token.
  int32_t token = 0;
  for (; token < params.top_k; ++token) {
    kept.push_back(token);
  }
  std::make_heap(kept.begin(), kept.end(), higher);
  for (; token < vocab_size; ++token) {
    if (higher(token, kept.front())) {
      std::pop_heap(kept.begin(), kept.end(), higher);
      kept.back() = token;
      std::push_heap(kept.begin(), kept.end(), higher);
    }
  }
  std::sort(kept.begin(), kept.end(), higher);

  const float maximum = values[kept.front()];
  const float temperature = static_cast<float>(params.temperature);
  auto& weights = workspace.probabilities;
  weights.resize(kept.size());
  double sum = 0.0;
  for (size_t i = 0; i < kept.size(); ++i) {
    weights[i] = std::exp((values[kept[i]] - maximum) / temperature);
    sum += weights[i];
  }
  size_t count = kept.size();
  if (params.top_p > 0.0f && params.top_p < 1.0f) {
    const double target = static_cast<double>(params.top_p) * sum;
    double nucleus = 0.0;
    count = 0;
    while (count < kept.size() && nucleus < target) {
      nucleus += weights[count];
      ++count;
    }
    sum = nucleus;
  }
  // The draw walks the kept tokens in token order.
  auto& order = workspace.row_order;
  order.resize(count);
  std::iota(order.begin(), order.end(), int32_t{0});
  std::sort(order.begin(), order.end(), [&kept](int32_t lhs, int32_t rhs) {
    return kept[lhs] < kept[rhs];
  });
  auto& probabilities = workspace.row_probabilities;
  probabilities.resize(count);
  for (size_t i = 0; i < count; ++i) {
    probabilities[i] = weights[order[i]] / static_cast<float>(sum);
  }
  const auto drawn =
      ::muse_glimmer::categorical_sample(rng, probabilities.data(), count);
  return static_cast<batching::Token>(kept[order[drawn]]);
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
  auto rng = draw_rng(seed, prediction_position, 0);
  if (params.top_k > 0 && params.top_k < vocab_size) {
    return sample_top_k_row(values, vocab_size, params, rng, workspace);
  }
  ::muse_glimmer::fill_sampling_probabilities(
      values,
      vocab_size,
      params.temperature,
      params.top_k,
      params.top_p,
      workspace);
  return ::muse_glimmer::categorical_sample(
      rng, workspace.probabilities.data(), vocab_size);
}

} // namespace executorch::extension::llm::row_sampling

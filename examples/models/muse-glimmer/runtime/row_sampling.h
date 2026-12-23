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

// Fused single-pass NEON samplability check + argmax for greedy/draft rows:
// rejects rows with any NaN/+inf or no finite logit, breaking ties by lowest
// token index exactly as samplable_row() + argmax_index() does.
inline std::optional<batching::Token> samplable_and_argmax(
    const float* values,
    int64_t vocab_size) {
  if (vocab_size <= 0) {
    return std::nullopt;
  }
  constexpr float kInf = std::numeric_limits<float>::infinity();
#if defined(__aarch64__) || defined(_M_ARM64)
  const float32x4_t vpos_inf = vdupq_n_f32(kInf);
  const float32x4_t vneg_inf = vdupq_n_f32(-kInf);
  const uint32x4_t vstride = vdupq_n_u32(16);

  float32x4_t bv0 = vneg_inf, bv1 = vneg_inf, bv2 = vneg_inf, bv3 = vneg_inf;
  uint32x4_t bi0 = vdupq_n_u32(0), bi1 = vdupq_n_u32(0), bi2 = vdupq_n_u32(0),
             bi3 = vdupq_n_u32(0);
  uint32x4_t i0 = {0, 1, 2, 3};
  uint32x4_t i1 = {4, 5, 6, 7};
  uint32x4_t i2 = {8, 9, 10, 11};
  uint32x4_t i3 = {12, 13, 14, 15};
  uint32x4_t rej0 = vdupq_n_u32(0), rej1 = vdupq_n_u32(0);
  uint32x4_t fin0 = vdupq_n_u32(0), fin1 = vdupq_n_u32(0);

  int64_t offset = 0;
  for (; offset + 16 <= vocab_size; offset += 16) {
    const float32x4_t x0 = vld1q_f32(values + offset);
    const float32x4_t x1 = vld1q_f32(values + offset + 4);
    const float32x4_t x2 = vld1q_f32(values + offset + 8);
    const float32x4_t x3 = vld1q_f32(values + offset + 12);

    // Rejected if NaN (x != x) or +inf (x == +inf).
    const uint32x4_t r0 =
        vorrq_u32(vmvnq_u32(vceqq_f32(x0, x0)), vceqq_f32(x0, vpos_inf));
    const uint32x4_t r1 =
        vorrq_u32(vmvnq_u32(vceqq_f32(x1, x1)), vceqq_f32(x1, vpos_inf));
    const uint32x4_t r2 =
        vorrq_u32(vmvnq_u32(vceqq_f32(x2, x2)), vceqq_f32(x2, vpos_inf));
    const uint32x4_t r3 =
        vorrq_u32(vmvnq_u32(vceqq_f32(x3, x3)), vceqq_f32(x3, vpos_inf));
    rej0 = vorrq_u32(rej0, vorrq_u32(r0, r1));
    rej1 = vorrq_u32(rej1, vorrq_u32(r2, r3));

    // Finite if -inf < x < +inf.
    const uint32x4_t f0 =
        vandq_u32(vcgtq_f32(x0, vneg_inf), vcltq_f32(x0, vpos_inf));
    const uint32x4_t f1 =
        vandq_u32(vcgtq_f32(x1, vneg_inf), vcltq_f32(x1, vpos_inf));
    const uint32x4_t f2 =
        vandq_u32(vcgtq_f32(x2, vneg_inf), vcltq_f32(x2, vpos_inf));
    const uint32x4_t f3 =
        vandq_u32(vcgtq_f32(x3, vneg_inf), vcltq_f32(x3, vpos_inf));
    fin0 = vorrq_u32(fin0, vorrq_u32(f0, f1));
    fin1 = vorrq_u32(fin1, vorrq_u32(f2, f3));

    const uint32x4_t m0 = vcgtq_f32(x0, bv0);
    const uint32x4_t m1 = vcgtq_f32(x1, bv1);
    const uint32x4_t m2 = vcgtq_f32(x2, bv2);
    const uint32x4_t m3 = vcgtq_f32(x3, bv3);
    bv0 = vbslq_f32(m0, x0, bv0);
    bi0 = vbslq_u32(m0, i0, bi0);
    bv1 = vbslq_f32(m1, x1, bv1);
    bi1 = vbslq_u32(m1, i1, bi1);
    bv2 = vbslq_f32(m2, x2, bv2);
    bi2 = vbslq_u32(m2, i2, bi2);
    bv3 = vbslq_f32(m3, x3, bv3);
    bi3 = vbslq_u32(m3, i3, bi3);

    i0 = vaddq_u32(i0, vstride);
    i1 = vaddq_u32(i1, vstride);
    i2 = vaddq_u32(i2, vstride);
    i3 = vaddq_u32(i3, vstride);
  }

  bool rejected = vmaxvq_u32(vorrq_u32(rej0, rej1)) != 0;
  bool has_finite = vmaxvq_u32(vorrq_u32(fin0, fin1)) != 0;

  float lane_v[16];
  uint32_t lane_i[16];
  vst1q_f32(lane_v, bv0);
  vst1q_f32(lane_v + 4, bv1);
  vst1q_f32(lane_v + 8, bv2);
  vst1q_f32(lane_v + 12, bv3);
  vst1q_u32(lane_i, bi0);
  vst1q_u32(lane_i + 4, bi1);
  vst1q_u32(lane_i + 8, bi2);
  vst1q_u32(lane_i + 12, bi3);

  float best_val = -kInf;
  uint64_t best_idx = 0;
  if (offset > 0) {
    best_val = lane_v[0];
    best_idx = lane_i[0];
    for (int lane = 1; lane < 16; ++lane) {
      if (lane_v[lane] > best_val ||
          (lane_v[lane] == best_val && lane_i[lane] < best_idx)) {
        best_val = lane_v[lane];
        best_idx = lane_i[lane];
      }
    }
  }
  for (; offset < vocab_size; ++offset) {
    const float v = values[offset];
    rejected |= (v != v) | (v == kInf);
    has_finite |= (v > -kInf) & (v < kInf);
    if (v > best_val) {
      best_val = v;
      best_idx = static_cast<uint64_t>(offset);
    }
  }
  if (rejected || !has_finite) {
    return std::nullopt;
  }
  return static_cast<batching::Token>(best_idx);
#else
  if (!samplable_row(values, vocab_size)) {
    return std::nullopt;
  }
  return ::muse_glimmer::argmax_index(values, vocab_size);
#endif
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
  if (draft || params.temperature <= 0.0f) {
    return samplable_and_argmax(values, vocab_size);
  }
  if (!samplable_row(values, vocab_size)) {
    return std::nullopt;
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

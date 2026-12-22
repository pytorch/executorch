/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/models/muse-glimmer/runtime/engine/dflash2_sampling.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {

constexpr float kTolerance = 1e-6f;

bool near(float actual, float expected) {
  return std::abs(actual - expected) <= kTolerance;
}

bool check_normalized(const std::vector<float>& probs) {
  double sum = 0.0;
  for (const float probability : probs) {
    if (probability < 0.0f) {
      return false;
    }
    sum += probability;
  }
  return std::abs(sum - 1.0) <= kTolerance;
}

std::vector<float> reference_probabilities(
    const std::vector<float>& logits,
    double temperature,
    int32_t top_k,
    double top_p) {
  std::vector<int64_t> indices(logits.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(indices.begin(), indices.end(), [&](int64_t lhs, int64_t rhs) {
    if (logits[lhs] != logits[rhs]) {
      return logits[lhs] > logits[rhs];
    }
    return lhs < rhs;
  });

  int64_t retained = logits.size();
  if (top_k > 0 && top_k < retained) {
    retained = top_k;
  }
  std::vector<float> probs(logits.size(), 0.0f);
  const float max_val = logits[indices.front()];
  double sum = 0.0;
  for (int64_t i = 0; i < retained; ++i) {
    probs[indices[i]] = std::exp(
        (logits[indices[i]] - max_val) / static_cast<float>(temperature));
    sum += probs[indices[i]];
  }
  if (top_p > 0.0 && top_p < 1.0) {
    double nucleus_sum = 0.0;
    int64_t cutoff = 0;
    while (cutoff < retained && nucleus_sum < top_p * sum) {
      nucleus_sum += probs[indices[cutoff++]];
    }
    for (int64_t i = cutoff; i < retained; ++i) {
      probs[indices[i]] = 0.0f;
    }
    retained = cutoff;
    sum = nucleus_sum;
  }
  for (int64_t i = 0; i < retained; ++i) {
    probs[indices[i]] /= static_cast<float>(sum);
  }
  return probs;
}

bool test_argmax_index_tie_and_tail() {
  const std::vector<float> values = {-4.0f, 3.0f, 1.0f, 3.0f, 2.0f, 3.0f, 0.0f};
  return muse_glimmer::argmax_index(values.data(), values.size()) == 1;
}

bool test_max_value_all_negative_with_tail() {
  const std::vector<float> values = {-9.0f, -4.0f, -7.0f, -8.0f, -5.0f};
  return muse_glimmer::max_value(values.data(), values.size()) == -4.0f;
}

bool test_normalize_probabilities_with_tail() {
  std::vector<float> probabilities = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  muse_glimmer::normalize_probabilities(
      probabilities.data(), probabilities.size(), 15.0f);
  const std::vector<float> expected = {
      1.0f / 15.0f, 2.0f / 15.0f, 3.0f / 15.0f, 4.0f / 15.0f, 5.0f / 15.0f};
  for (size_t i = 0; i < probabilities.size(); ++i) {
    if (!near(probabilities[i], expected[i])) {
      return false;
    }
  }
  return check_normalized(probabilities);
}

bool test_unfiltered_softmax() {
  const std::vector<float> logits = {0.0f, 1.0f, 2.0f};
  const auto probs = muse_glimmer::sampling_probabilities(
      logits.data(), logits.size(), 1.0, 0, 1.0);
  const double sum = 1.0 + std::exp(1.0) + std::exp(2.0);
  return check_normalized(probs) && near(probs[0], 1.0 / sum) &&
      near(probs[1], std::exp(1.0) / sum) &&
      near(probs[2], std::exp(2.0) / sum);
}

bool test_top_k() {
  const std::vector<float> logits = {0.0f, 3.0f, 1.0f, 2.0f};
  const auto probs = muse_glimmer::sampling_probabilities(
      logits.data(), logits.size(), 1.0, 2, 1.0);
  const double sum = std::exp(3.0) + std::exp(2.0);
  return check_normalized(probs) && probs[0] == 0.0f &&
      near(probs[1], std::exp(3.0) / sum) && probs[2] == 0.0f &&
      near(probs[3], std::exp(2.0) / sum);
}

bool test_top_p_includes_crossing_token() {
  const std::vector<float> logits = {
      std::log(0.5f), std::log(0.3f), std::log(0.15f), std::log(0.05f)};
  const auto probs = muse_glimmer::sampling_probabilities(
      logits.data(), logits.size(), 1.0, 0, 0.75);
  return check_normalized(probs) && near(probs[0], 0.625f) &&
      near(probs[1], 0.375f) && probs[2] == 0.0f && probs[3] == 0.0f;
}

bool test_top_p_tie_breaks_by_token_id() {
  const std::vector<float> logits = {-0.0f, 0.0f, 0.0f};
  const auto probs = muse_glimmer::sampling_probabilities(
      logits.data(), logits.size(), 1.0, 0, 0.5);
  return check_normalized(probs) && near(probs[0], 0.5f) &&
      near(probs[1], 0.5f) && probs[2] == 0.0f;
}

bool test_top_k_then_top_p() {
  const std::vector<float> logits = {
      std::log(0.4f), std::log(0.3f), std::log(0.2f), std::log(0.1f)};
  const auto probs = muse_glimmer::sampling_probabilities(
      logits.data(), logits.size(), 1.0, 3, 0.6);
  return check_normalized(probs) && near(probs[0], 4.0f / 7.0f) &&
      near(probs[1], 3.0f / 7.0f) && probs[2] == 0.0f && probs[3] == 0.0f;
}

bool test_top_k_tie_breaks_by_token_id() {
  const std::vector<float> logits = {1.0f, 1.0f, 1.0f, 0.0f};
  const auto probs = muse_glimmer::sampling_probabilities(
      logits.data(), logits.size(), 1.0, 2, 1.0);
  return check_normalized(probs) && near(probs[0], 0.5f) &&
      near(probs[1], 0.5f) && probs[2] == 0.0f && probs[3] == 0.0f;
}

bool test_full_vocab_overwrites_reused_probability_buffer() {
  const std::vector<float> logits = {
      std::log(0.5f), std::log(0.3f), std::log(0.15f), std::log(0.05f)};
  muse_glimmer::SamplingWorkspace workspace;
  workspace.probabilities.assign(logits.size(), 123.0f);
  const float* probabilities_data = workspace.probabilities.data();
  muse_glimmer::fill_sampling_probabilities(
      logits.data(),
      logits.size(),
      1.0,
      0,
      0.75,
      workspace.probabilities,
      workspace.candidates);
  return workspace.probabilities.data() == probabilities_data &&
      check_normalized(workspace.probabilities) &&
      near(workspace.probabilities[0], 0.625f) &&
      near(workspace.probabilities[1], 0.375f) &&
      workspace.probabilities[2] == 0.0f && workspace.probabilities[3] == 0.0f;
}

bool test_reuses_workspace_buffers() {
  const std::vector<float> logits = {0.0f, 3.0f, 1.0f, 2.0f};
  muse_glimmer::SamplingWorkspace workspace;
  muse_glimmer::fill_sampling_probabilities(
      logits.data(),
      logits.size(),
      1.0,
      0,
      0.95,
      workspace.probabilities,
      workspace);
  const float* probabilities_data = workspace.probabilities.data();
  const int32_t* candidates_data = workspace.candidates.data();
  const uint32_t* radix_keys_data = workspace.radix_keys.data();
  const int32_t* radix_scratch_data = workspace.radix_scratch.data();
  muse_glimmer::fill_sampling_probabilities(
      logits.data(),
      logits.size(),
      0.7,
      0,
      0.8,
      workspace.probabilities,
      workspace);
  return workspace.probabilities.data() == probabilities_data &&
      workspace.candidates.data() == candidates_data &&
      workspace.radix_keys.data() == radix_keys_data &&
      workspace.radix_scratch.data() == radix_scratch_data &&
      check_normalized(workspace.probabilities);
}

bool test_accept_with_probability() {
  std::mt19937 rejected_rng(42);
  const auto rejected_rng_before = rejected_rng;
  if (muse_glimmer::accept_with_probability(rejected_rng, 0.0f) ||
      rejected_rng == rejected_rng_before) {
    return false;
  }

  std::mt19937 accepted_rng(42);
  const std::vector<float> probabilities = {0.2f, 0.5f, 0.3f};
  const auto probabilities_before = probabilities;
  return muse_glimmer::accept_with_probability(accepted_rng, 1.0f) &&
      probabilities == probabilities_before;
}

bool test_excluded_token_correction() {
  std::mt19937 rng(42);
  std::vector<float> probabilities = {0.2f, 0.5f, 0.3f};
  const float* probabilities_data = probabilities.data();
  const uint64_t sampled =
      muse_glimmer::sample_excluding_token_in_place(rng, probabilities, 1);
  return probabilities.data() == probabilities_data && sampled != 1 &&
      check_normalized(probabilities) && near(probabilities[0], 0.4f) &&
      probabilities[1] == 0.0f && near(probabilities[2], 0.6f);
}

bool test_argmax_rejection_rng_draws() {
  std::mt19937 actual(42);
  std::mt19937 expected(42);
  std::vector<float> probabilities = {0.4f, 0.0f, 0.6f};
  if (muse_glimmer::accept_with_probability(actual, 0.0f)) {
    return false;
  }
  muse_glimmer::sample_excluding_token_in_place(actual, probabilities, 1);

  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  uniform(expected);
  uniform(expected);
  return actual == expected;
}

bool test_residual_in_place() {
  std::mt19937 rng(42);
  std::vector<float> target = {0.1f, 0.6f, 0.3f};
  const std::vector<float> draft = {0.2f, 0.2f, 0.6f};
  const float* target_data = target.data();
  const uint64_t sampled =
      muse_glimmer::sample_from_residual_in_place(rng, target, draft);
  return target.data() == target_data && target[0] == 0.0f &&
      near(target[1], 1.0f) && target[2] == 0.0f && sampled == 1;
}

bool probabilities_match(
    const std::vector<float>& actual,
    const std::vector<float>& expected) {
  if (!check_normalized(actual) || actual.size() != expected.size()) {
    return false;
  }
  for (size_t i = 0; i < actual.size(); ++i) {
    if ((actual[i] == 0.0f) != (expected[i] == 0.0f) ||
        !near(actual[i], expected[i])) {
      return false;
    }
  }
  return true;
}

bool test_model_card_settings_apply_top_k_then_top_p() {
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  std::vector<float> logits(256);
  for (float& logit : logits) {
    logit = normal(rng);
  }
  for (const double temperature : {0.7, 1.0, 1.3}) {
    const auto probs = muse_glimmer::sampling_probabilities(
        logits.data(), logits.size(), temperature, 64, 0.95);
    const auto kept = std::count_if(
        probs.begin(), probs.end(), [](float p) { return p > 0.0f; });
    if (kept <= 1 || kept >= 64 ||
        !probabilities_match(
            probs, reference_probabilities(logits, temperature, 64, 0.95))) {
      return false;
    }
  }
  return true;
}

bool test_top_p_after_top_k_drops_the_token_after_an_exact_boundary() {
  // Top-64 of 128 equal logits leaves 1/64 each: the first 32 tokens reach
  // top_p = 0.5 exactly, so the 33rd has no mass.
  const std::vector<float> logits(128, 0.0f);
  const auto probs = muse_glimmer::sampling_probabilities(
      logits.data(), logits.size(), 1.0, 64, 0.5);
  std::vector<float> expected(128, 0.0f);
  std::fill(expected.begin(), expected.begin() + 32, 1.0f / 32.0f);
  return probs == expected;
}

bool test_matches_full_sort_reference() {
  const std::vector<float> logits = {
      -2.0f, 1.2f, 0.3f, 4.0f, -0.7f, 2.1f, 1.2f, 0.0f};
  const struct {
    double temperature;
    int32_t top_k;
    double top_p;
  } configs[] = {
      {0.7, 0, 1.0},
      {1.0, 0, 0.95},
      {1.3, 5, 1.0},
      {0.9, 5, 0.8},
      {2.0, 1, 0.1},
  };

  for (const auto& config : configs) {
    const auto actual = muse_glimmer::sampling_probabilities(
        logits.data(),
        logits.size(),
        config.temperature,
        config.top_k,
        config.top_p);
    const auto expected = reference_probabilities(
        logits, config.temperature, config.top_k, config.top_p);
    if (!probabilities_match(actual, expected)) {
      return false;
    }
  }
  return true;
}

bool test_partition_top_p_matches_full_sort_reference() {
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> logit_distribution(-8.0f, 8.0f);
  const double temperatures[] = {0.5, 0.8, 1.0, 1.7};
  const double top_ps[] = {0.1, 0.5, 0.8, 0.95, 0.999};
  const int32_t top_ks[] = {0, 1, 7, 31, 127};

  for (int iteration = 0; iteration < 20; ++iteration) {
    std::vector<float> logits(257);
    for (float& logit : logits) {
      logit = logit_distribution(rng);
    }
    for (size_t i = 0; i < logits.size(); i += 17) {
      logits[i] = 2.0f;
    }

    for (const double temperature : temperatures) {
      for (const double top_p : top_ps) {
        for (const int32_t top_k : top_ks) {
          const auto actual = muse_glimmer::sampling_probabilities(
              logits.data(), logits.size(), temperature, top_k, top_p);
          const auto expected =
              reference_probabilities(logits, temperature, top_k, top_p);
          if (!probabilities_match(actual, expected)) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

bool test_dflash2_conditional_path() {
  std::mt19937 rng(71);
  muse_glimmer::SamplingWorkspace workspace;
  const int64_t ids[] = {1, 2, 3, 4};
  const float scores[] = {0, 1, 0, 1, 0, 2, 3, 0};
  std::vector<uint64_t> candidates = {0, 0, 0};
  std::vector<std::vector<float>> probabilities;
  if (!muse_glimmer::sample_dflash2_path(
          rng,
          ids,
          scores,
          2,
          2,
          5,
          0,
          true,
          candidates,
          probabilities,
          workspace) ||
      candidates != std::vector<uint64_t>({0, 2, 3})) {
    return false;
  }
  for (int draw = 0; draw < 100; ++draw) {
    probabilities.assign(3, std::vector<float>(5, 7.0f));
    if (!muse_glimmer::sample_dflash2_path(
            rng,
            ids,
            scores,
            2,
            2,
            5,
            0.7,
            false,
            candidates,
            probabilities,
            workspace)) {
      return false;
    }
    const int previous = candidates[1] == 1 ? 0 : 1;
    const auto expected = muse_glimmer::sampling_probabilities(
        scores + 4 + previous * 2, 2, 0.7, 0, 1.0);
    if (!check_normalized(probabilities[1]) ||
        !check_normalized(probabilities[2]) || probabilities[1][0] != 0 ||
        probabilities[2][2] != 0 || !near(probabilities[2][3], expected[0]) ||
        !near(probabilities[2][4], expected[1])) {
      return false;
    }
  }
  return muse_glimmer::sample_dflash2_path(
             rng,
             ids,
             scores,
             2,
             2,
             5,
             0,
             true,
             candidates,
             probabilities,
             workspace) &&
      candidates == std::vector<uint64_t>({0, 2, 3}) &&
      std::all_of(
             probabilities.begin(), probabilities.end(), [](const auto& row) {
               return row.empty();
             });
}

bool test_dflash2_rejection_distribution() {
  std::mt19937 rng(19);
  muse_glimmer::SamplingWorkspace workspace;
  const int64_t ids[] = {1, 3};
  const float scores[] = {2, -1, 2, -1};
  const std::vector<float> target = {0.1, 0.2, 0.4, 0.3};
  // The target has mass outside the draft's top-k support.
  for (bool greedy : {false, true}) {
    std::vector<int> counts(4, 0);
    std::vector<uint64_t> candidates(2, 0);
    std::vector<std::vector<float>> probabilities;
    constexpr int trials = 100000;
    for (int draw = 0; draw < trials; ++draw) {
      if (!muse_glimmer::sample_dflash2_path(
              rng,
              ids,
              scores,
              1,
              2,
              4,
              0.8,
              greedy,
              candidates,
              probabilities,
              workspace)) {
        return false;
      }
      uint64_t token = candidates[1];
      const float q = greedy ? 1.0f : probabilities[1][token];
      if (!muse_glimmer::accept_with_probability(
              rng, std::min(1.0f, target[token] / q))) {
        auto residual = target;
        token = greedy ? muse_glimmer::sample_excluding_token_in_place(
                             rng, residual, token)
                       : muse_glimmer::sample_from_residual_in_place(
                             rng, residual, probabilities[1]);
      }
      ++counts[token];
    }
    for (int token = 0; token < 4; ++token) {
      if (std::abs(static_cast<float>(counts[token]) / trials - target[token]) >
          0.01f) {
        return false;
      }
    }
  }
  return true;
}

bool test_dflash2_invalid_candidates() {
  std::mt19937 rng(19);
  muse_glimmer::SamplingWorkspace workspace;
  const int64_t duplicates[] = {1, 1};
  const int64_t out_of_range[] = {1, 4};
  const float scores[] = {2, -1, 2, -1};
  std::vector<uint64_t> candidates(2, 0);
  std::vector<std::vector<float>> probabilities;
  for (const int64_t* ids : {duplicates, out_of_range}) {
    if (muse_glimmer::sample_dflash2_path(
            rng,
            ids,
            scores,
            1,
            2,
            4,
            1,
            false,
            candidates,
            probabilities,
            workspace)) {
      return false;
    }
  }
  return true;
}

// The CUDA sampler test in test_dflash_token_sampler.py uses the same golden
// hash bits. CUDA maps them to Gumbel noise in float32; MLX uses double, so the
// resulting noise need not be bit-identical.
bool test_gumbel_hash_matches_golden_values() {
  struct Golden {
    uint64_t seed;
    int64_t position;
    uint32_t token, bits;
  };
  for (const auto& golden : std::vector<Golden>{
           {0ULL, 0, 0, 937260802U},
           {7ULL, 5, 1, 1564380974U},
           {0x9e3779b97f4a7c15ULL, 123, 202047, 3029313052U},
           {~6ULL, 99999, 77, 923034649U}}) {
    if (muse_glimmer::GumbelRow(golden.seed, golden.position)
            .bits(golden.token) != golden.bits) {
      return false;
    }
  }
  return true;
}

double gumbel_noise(uint64_t seed, int64_t position, uint64_t token) {
  return muse_glimmer::gumbel_from_bits(
      muse_glimmer::GumbelRow(seed, position).bits(token));
}

bool test_gumbel_noise_statistics_and_keys() {
  constexpr int kTokens = 1 << 18;
  double sum = 0.0, squares = 0.0;
  for (int token = 0; token < kTokens; ++token) {
    const double noise = gumbel_noise(~6ULL, 123, token);
    if (!std::isfinite(noise) || noise > muse_glimmer::kGumbelNoiseBound) {
      return false;
    }
    sum += noise;
    squares += noise * noise;
  }
  const double mean = sum / kTokens;
  const double variance = squares / kTokens - mean * mean;
  if (std::abs(mean - 0.5772) > 0.01 ||
      std::abs(variance - 1.6449340668482264) > 0.03) {
    return false;
  }
  // Rows of other positions, other seeds, seeds whose halves would fold to one
  // 32-bit key, and seeds differing only in the high half must differ.
  auto shared = [](uint64_t a, int64_t p, uint64_t b, int64_t q) {
    int equal = 0;
    for (int token = 0; token < kTokens; ++token) {
      equal += gumbel_noise(a, p, token) == gumbel_noise(b, q, token);
    }
    return equal;
  };
  // Seed 59001 at position 5 ^ 1892 shares seed 7's low lane at 5.
  if (muse_glimmer::GumbelRow(7, 5).low !=
      muse_glimmer::GumbelRow(59001, 5 ^ 1892).low) {
    return false;
  }
  if (shared(~6ULL, 123, ~6ULL, 124) > 4 ||
      shared(~6ULL, 123, ~5ULL, 123) > 4 ||
      shared(0, 5, 0x1514e28b7ULL, 5) > 4 ||
      shared(7, 5, 7 | (1ULL << 40), 5) > 4 ||
      shared(7, 5, 59001, 5 ^ 1892) > 4) {
    return false;
  }
  // Nor may seeds sharing their high half give rows that are XOR shifts of each
  // other by the difference of their low lanes.
  const muse_glimmer::GumbelRow first(7, 5), second(9, 5);
  const uint32_t delta = first.low ^ second.low;
  int permuted = 0;
  for (uint32_t token = 0; token < kTokens; ++token) {
    permuted += first.bits(token ^ delta) == second.bits(token);
  }
  if (permuted > 4) {
    return false;
  }
  // Each hash block's bound covers its largest hash, the block's largest
  // noise, and the overall bound covers every hash.
  const auto& bounds = muse_glimmer::detail::gumbel_block_bounds();
  for (uint32_t block = 0; block < 4096; ++block) {
    const uint32_t largest = ((block + 1) << 20) - 1;
    if (!(muse_glimmer::gumbel_from_bits(largest) <= bounds[block])) {
      return false;
    }
  }
  return muse_glimmer::gumbel_from_bits(UINT32_MAX) <
      muse_glimmer::kGumbelNoiseBound;
}

bool test_gumbel_argmax_matches_brute_force_and_samples() {
  std::mt19937 rng(9);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  for (const double temperature : {1e-7, 0.3, 1.0, 1.7, 4.0, 25.0}) {
    std::vector<float> logits(4096);
    for (auto& value : logits) {
      value = normal(rng);
    }
    for (int position = 0; position < 64; ++position) {
      const double maximum = *std::max_element(logits.begin(), logits.end());
      uint64_t expected = 0;
      double best = -std::numeric_limits<double>::infinity();
      for (size_t token = 0; token < logits.size(); ++token) {
        const double score = (logits[token] - maximum) / temperature +
            gumbel_noise(17, position, token);
        if (score > best) {
          best = score;
          expected = token;
        }
      }
      if (muse_glimmer::gumbel_argmax(
              logits.data(), logits.size(), temperature, 17, position) !=
          expected) {
        return false;
      }
    }
  }
  // Ties of large logits at a tiny temperature still sample uniformly; without
  // centering, the noise would round away.
  const std::vector<float> tied{100.0f, 100.0f};
  int ones = 0;
  for (uint64_t seed = 0; seed < 4000; ++seed) {
    ones += muse_glimmer::gumbel_argmax(tied.data(), 2, 1e-20, seed, 3);
  }
  if (std::abs(ones / 4000.0 - 0.5) > 0.03) {
    return false;
  }
  const std::vector<float> logits{1.0f, 0.2f, -0.7f, 2.1f};
  const double temperature = 0.8;
  std::vector<double> expected(logits.size());
  double total = 0.0;
  for (size_t token = 0; token < logits.size(); ++token) {
    expected[token] = std::exp(logits[token] / temperature);
    total += expected[token];
  }
  std::vector<int> counts(logits.size());
  constexpr int kDraws = 40000;
  for (int position = 0; position < kDraws; ++position) {
    ++counts[muse_glimmer::gumbel_argmax(
        logits.data(), logits.size(), temperature, 5, position)];
  }
  for (size_t token = 0; token < logits.size(); ++token) {
    const double p = expected[token] / total;
    if (std::abs(counts[token] / static_cast<double>(kDraws) - p) >
        5 * std::sqrt(p * (1 - p) / kDraws)) {
      return false;
    }
  }
  return true;
}

bool test_dflash2_gumbel_path_walks_perturbed_scores() {
  constexpr int64_t kSteps = 5, kTopK = 4, kVocab = 32;
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.0f, 2.0f);
  std::vector<int64_t> ids(kSteps * kTopK);
  for (int64_t step = 0; step < kSteps; ++step) {
    for (int64_t k = 0; k < kTopK; ++k) {
      ids[step * kTopK + k] = (step * 7 + k * 3) % kVocab;
    }
  }
  std::vector<float> scores(kSteps * kTopK * kTopK);
  for (auto& score : scores) {
    score = normal(rng);
  }
  std::vector<uint64_t> candidates(kSteps + 1, 0);
  if (!muse_glimmer::sample_dflash2_gumbel_path(
          ids.data(),
          scores.data(),
          kSteps,
          kTopK,
          kVocab,
          0.6,
          99,
          40,
          candidates)) {
    return false;
  }
  int64_t previous = 0;
  for (int64_t step = 0; step < kSteps; ++step) {
    int64_t selected = 0;
    double best = -std::numeric_limits<double>::infinity();
    for (int64_t k = 0; k < kTopK; ++k) {
      const float* row = scores.data() + (step * kTopK + previous) * kTopK;
      const double score =
          (row[k] - *std::max_element(row, row + kTopK)) / 0.6 +
          gumbel_noise(99, 40 + step, ids[step * kTopK + k]);
      if (score > best) {
        best = score;
        selected = k;
      }
    }
    if (candidates[step + 1] !=
        static_cast<uint64_t>(ids[step * kTopK + selected])) {
      return false;
    }
    previous = selected;
  }
  std::vector<uint64_t> unused(kSteps + 1, 0);
  if (muse_glimmer::sample_dflash2_gumbel_path(
          ids.data(),
          scores.data(),
          kSteps,
          kTopK,
          kVocab,
          0.0,
          99,
          40,
          unused)) {
    return false;
  }
  // Only the walked predecessor rows must be finite.
  auto with_nan = [&](int64_t step, int64_t predecessor) {
    auto bad = scores;
    bad[(step * kTopK + predecessor) * kTopK] = std::nanf("");
    std::vector<uint64_t> out(kSteps + 1, 0);
    const bool ok = muse_glimmer::sample_dflash2_gumbel_path(
        ids.data(), bad.data(), kSteps, kTopK, kVocab, 0.6, 99, 40, out);
    return std::make_pair(ok, out == candidates);
  };
  int64_t walked = 0;
  for (int64_t k = 0; k < kTopK; ++k) {
    if (ids[k] == static_cast<int64_t>(candidates[1])) {
      walked = k;
    }
  }
  if (with_nan(1, walked).first) {
    return false;
  }
  // An unwalked row cannot change the walk.
  const auto unwalked = with_nan(1, (walked + 1) % kTopK);
  if (!unwalked.first || !unwalked.second) {
    return false;
  }
  // Tied best candidates at a tiny temperature still sample uniformly; without
  // centering, the noise would round away.
  const std::vector<int64_t> tied_ids{3, 5};
  const std::vector<float> tied_scores{100.0f, 100.0f, 0.0f, 0.0f};
  std::vector<uint64_t> path(2, 0);
  int fives = 0;
  for (uint64_t seed = 0; seed < 4000; ++seed) {
    if (!muse_glimmer::sample_dflash2_gumbel_path(
            tied_ids.data(),
            tied_scores.data(),
            1,
            2,
            8,
            1e-20,
            seed,
            7,
            path)) {
      return false;
    }
    fives += path[1] == 5;
  }
  return std::abs(fives / 4000.0 - 0.5) < 0.03;
}

} // namespace

TEST(MuseGlimmerSamplingTest, AllCases) {
  const struct {
    const char* name;
    bool (*run)();
  } tests[] = {
      {"dflash2_conditional_path", test_dflash2_conditional_path},
      {"dflash2_rejection_distribution", test_dflash2_rejection_distribution},
      {"dflash2_invalid_candidates", test_dflash2_invalid_candidates},
      {"argmax_index_tie_and_tail", test_argmax_index_tie_and_tail},
      {"max_value_all_negative_with_tail",
       test_max_value_all_negative_with_tail},
      {"normalize_probabilities_with_tail",
       test_normalize_probabilities_with_tail},
      {"unfiltered_softmax", test_unfiltered_softmax},
      {"top_k", test_top_k},
      {"top_p_includes_crossing_token", test_top_p_includes_crossing_token},
      {"top_p_tie_breaks_by_token_id", test_top_p_tie_breaks_by_token_id},
      {"top_k_then_top_p", test_top_k_then_top_p},
      {"model_card_settings_apply_top_k_then_top_p",
       test_model_card_settings_apply_top_k_then_top_p},
      {"top_p_after_top_k_drops_the_token_after_an_exact_boundary",
       test_top_p_after_top_k_drops_the_token_after_an_exact_boundary},
      {"top_k_tie_breaks_by_token_id", test_top_k_tie_breaks_by_token_id},
      {"full_vocab_overwrites_reused_probability_buffer",
       test_full_vocab_overwrites_reused_probability_buffer},
      {"reuses_workspace_buffers", test_reuses_workspace_buffers},
      {"accept_with_probability", test_accept_with_probability},
      {"excluded_token_correction", test_excluded_token_correction},
      {"argmax_rejection_rng_draws", test_argmax_rejection_rng_draws},
      {"residual_in_place", test_residual_in_place},
      {"matches_full_sort_reference", test_matches_full_sort_reference},
      {"partition_top_p_matches_full_sort_reference",
       test_partition_top_p_matches_full_sort_reference},
      {"gumbel_hash_matches_golden_values",
       test_gumbel_hash_matches_golden_values},
      {"gumbel_noise_statistics_and_keys",
       test_gumbel_noise_statistics_and_keys},
      {"gumbel_argmax_matches_brute_force_and_samples",
       test_gumbel_argmax_matches_brute_force_and_samples},
      {"dflash2_gumbel_path_walks_perturbed_scores",
       test_dflash2_gumbel_path_walks_perturbed_scores},
  };

  for (const auto& test : tests) {
    EXPECT_TRUE(test.run()) << test.name;
  }
}

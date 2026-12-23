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

#include <executorch/examples/models/muse-glimmer/runtime/row_sampling.h>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <vector>

namespace {

using executorch::extension::llm::batching::Position;
using executorch::extension::llm::batching::SamplingParams;
using executorch::extension::llm::batching::Token;
using executorch::extension::llm::row_sampling::draw_rng;
using executorch::extension::llm::row_sampling::sample_logits_row;

constexpr uint64_t kSeed = 42;
constexpr float kInf = std::numeric_limits<float>::infinity();

// At temperature 0.8 the top two tokens hold 0.65 and 0.35 of their mass.
std::vector<float> logits_row() {
  return {2.0f, 1.5f, 1.0f, 0.5f, 0.0f, -0.5f, -1.0f, -1.5f};
}

std::optional<Token> sample(
    const std::vector<float>& row,
    const SamplingParams& params,
    Position position,
    bool draft = false) {
  muse_glimmer::SamplingWorkspace workspace;
  return sample_logits_row(
      row.data(), row.size(), params, kSeed, position, draft, workspace);
}

TEST(RowSamplingTest, StochasticRowsApplyTopPAfterTopK) {
  // Top-k 2 keeps tokens 0 and 1, and top-p 0.5 over them keeps only token 0.
  const SamplingParams params{0.8f, 0.5f, 2};
  for (Position position = 0; position < 200; ++position) {
    EXPECT_EQ(sample(logits_row(), params, position), Token{0}) << position;
  }
}

TEST(RowSamplingTest, StochasticRowsDrawFromTheTopK) {
  const SamplingParams params{0.8f, 1.0f, 2};
  std::vector<int> counts(logits_row().size(), 0);
  for (Position position = 0; position < 200; ++position) {
    const auto token = sample(logits_row(), params, position);
    ASSERT_TRUE(token.has_value());
    ASSERT_LT(*token, Token{2});
    ++counts[*token];
  }
  EXPECT_GT(counts[1], 0);
}

TEST(RowSamplingTest, GreedyAndDraftRowsTakeTheArgmax) {
  const auto row = logits_row();
  for (Position position = 0; position < 50; ++position) {
    EXPECT_EQ(sample(row, SamplingParams{0.0f, 0.5f, 2}, position), Token{0});
    EXPECT_EQ(
        sample(row, SamplingParams{1.0f, 1.0f, 0}, position, /*draft=*/true),
        Token{0});
  }
}

TEST(RowSamplingTest, MaskedTokensHaveNoMass) {
  auto row = logits_row();
  row[0] = -kInf;
  row[2] = -kInf;
  row[5] = -kInf;
  for (const SamplingParams& params :
       {SamplingParams{1.0f, 1.0f, 0},
        SamplingParams{1.0f, 0.95f, 0},
        SamplingParams{1.0f, 0.95f, 7}}) {
    for (Position position = 0; position < 200; ++position) {
      const auto token = sample(row, params, position);
      ASSERT_TRUE(token.has_value()) << position;
      EXPECT_TRUE(std::isfinite(row[*token])) << *token;
    }
  }
  EXPECT_EQ(sample(row, SamplingParams{}, 0), Token{1});
}

TEST(RowSamplingTest, UnsamplableRowsYieldNothingAtAnyTemperature) {
  auto nan = logits_row();
  nan[5] = std::nanf("");
  auto positive_infinity = logits_row();
  positive_infinity[5] = kInf;
  const std::vector<float> all_masked(8, -kInf);
  for (const auto& row : {nan, positive_infinity, all_masked}) {
    EXPECT_EQ(sample(row, SamplingParams{}, 0), std::nullopt);
    EXPECT_EQ(sample(row, SamplingParams{1.0f, 0.5f, 2}, 0), std::nullopt);
    EXPECT_EQ(
        sample(row, SamplingParams{1.0f, 1.0f, 0}, 0, /*draft=*/true),
        std::nullopt);
  }
}

TEST(RowSamplingTest, ReusedWorkspaceDrawsAsAFreshOne) {
  const auto row = logits_row();
  const std::vector<SamplingParams> policies = {
      {1.0f, 1.0f, 3}, {1.0f, 0.9f, 0}, {1.0f, 1.0f, 0}, {0.7f, 0.8f, 5}};
  muse_glimmer::SamplingWorkspace workspace;
  for (Position position = 0; position < 100; ++position) {
    const auto& params = policies[position % policies.size()];
    EXPECT_EQ(
        sample_logits_row(
            row.data(), row.size(), params, kSeed, position, false, workspace),
        sample(row, params, position))
        << position;
  }
}

TEST(RowSamplingTest, TopKRowsDrawAsTheDenseDistribution) {
  // Random rows, and rows of a few distinct values (ties across the cut).
  std::mt19937 generator(0);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  std::uniform_int_distribution<int> level(0, 5);
  constexpr int64_t kVocab = 5000;
  std::vector<std::vector<float>> rows(4, std::vector<float>(kVocab));
  for (size_t r = 0; r < rows.size(); ++r) {
    for (auto& value : rows[r]) {
      value = r < 2 ? normal(generator) : static_cast<float>(level(generator));
    }
  }
  muse_glimmer::SamplingWorkspace workspace;
  muse_glimmer::SamplingWorkspace dense_workspace;
  for (const float temperature : {0.7f, 1.0f, 1.3f}) {
    for (const float top_p : {1.0f, 0.95f, 0.5f}) {
      for (const int32_t top_k : {1, 5, 50, 1000}) {
        const SamplingParams params{temperature, top_p, top_k};
        for (const auto& row : rows) {
          for (Position position = 0; position < 20; ++position) {
            muse_glimmer::fill_sampling_probabilities(
                row.data(), kVocab, temperature, top_k, top_p, dense_workspace);
            auto rng = draw_rng(kSeed, position, 0);
            const auto want = muse_glimmer::categorical_sample(
                rng, dense_workspace.probabilities.data(), kVocab);
            EXPECT_EQ(
                sample_logits_row(
                    row.data(),
                    kVocab,
                    params,
                    kSeed,
                    position,
                    false,
                    workspace),
                Token(want))
                << temperature << " " << top_p << " " << top_k << " "
                << position;
          }
        }
      }
    }
  }
}

TEST(RowSamplingTest, GreedyNeonHandlesTailsTiesAndNonFiniteValues) {
  for (int64_t size : {1, 3, 15, 16, 17, 31, 32, 33, 65, 257}) {
    std::vector<float> row(static_cast<size_t>(size), -1.0f);
    // Exact tie across lanes/chunks: lowest index must win.
    const size_t first_tie = static_cast<size_t>(size / 3);
    const size_t second_tie = static_cast<size_t>(size - 1);
    row[first_tie] = 3.5f;
    row[second_tie] = 3.5f;
    EXPECT_EQ(
        sample(row, SamplingParams{0.0f, 1.0f, 0}, 0), Token{first_tie})
        << size;

    // Non-finite value in the last lane (covers both SIMD body and scalar tail).
    auto with_nan = row;
    with_nan.back() = std::nanf("");
    EXPECT_EQ(sample(with_nan, SamplingParams{0.0f, 1.0f, 0}, 0), std::nullopt)
        << size;

    auto with_pos_inf = row;
    with_pos_inf.back() = kInf;
    EXPECT_EQ(
        sample(with_pos_inf, SamplingParams{0.0f, 1.0f, 0}, 0), std::nullopt)
        << size;

    std::vector<float> all_neg_inf(static_cast<size_t>(size), -kInf);
    EXPECT_EQ(
        sample(all_neg_inf, SamplingParams{0.0f, 1.0f, 0}, 0), std::nullopt)
        << size;
  }
}

} // namespace

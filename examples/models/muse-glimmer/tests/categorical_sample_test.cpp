/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/models/muse-glimmer/runtime/engine/sampling.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using muse_glimmer::categorical_sample;
using muse_glimmer::categorical_sample_from_coin;

// The largest coin below 1. std::uniform_real_distribution<float>(0, 1) can
// also return 1 itself with some standard libraries.
const float kLargestCoin = std::nextafter(1.0f, 0.0f);

TEST(CategoricalSampleTest, CoinAboveKeptFloatSumDrawsTheLastKeptToken) {
  // Top-k 64 then top-p 0.95 over equal logits keeps tokens 0..60, whose
  // float32 sum rounds below the largest coin.
  const std::vector<float> logits(202048, 0.0f);
  const auto probabilities = muse_glimmer::sampling_probabilities(
      logits.data(), logits.size(), 1.0, 64, 0.95);
  float total = 0.0f;
  for (const float probability : probabilities) {
    total += probability;
  }
  ASSERT_LT(total, kLargestCoin);
  ASSERT_EQ(probabilities[61], 0.0f);
  ASSERT_GT(probabilities[60], 0.0f);

  EXPECT_EQ(
      categorical_sample_from_coin(
          kLargestCoin, probabilities.data(), probabilities.size()),
      60u);
}

TEST(CategoricalSampleTest, CoinAboveKeptMassSkipsZeroTail) {
  const std::vector<float> probabilities = {0.0f, 0.5f, 0.4999f, 0.0f};
  EXPECT_EQ(
      categorical_sample_from_coin(
          kLargestCoin, probabilities.data(), probabilities.size()),
      2u);
}

TEST(CategoricalSampleTest, CoinOfOneDrawsTheLastKeptToken) {
  const std::vector<float> probabilities = {0.0f, 0.5f, 0.5f, 0.0f};
  EXPECT_EQ(
      categorical_sample_from_coin(
          1.0f, probabilities.data(), probabilities.size()),
      2u);
}

TEST(CategoricalSampleTest, ZeroCoinDrawsTheFirstKeptToken) {
  const std::vector<float> probabilities = {0.0f, 0.0f, 0.7f, 0.3f};
  EXPECT_EQ(
      categorical_sample_from_coin(
          0.0f, probabilities.data(), probabilities.size()),
      2u);
}

TEST(CategoricalSampleTest, CoinIsScaledByTheTotalMass) {
  const std::vector<float> probabilities = {0.25f, 0.25f, 0.0f, 0.25f};
  EXPECT_EQ(
      categorical_sample_from_coin(
          0.5f, probabilities.data(), probabilities.size()),
      1u);
}

TEST(CategoricalSampleTest, CoinOnACdfStepDrawsTheNextToken) {
  const std::vector<float> probabilities = {0.25f, 0.0f, 0.75f};
  const std::vector<uint64_t> expected = {0, 2, 2};
  std::vector<uint64_t> drawn;
  for (const float coin : {0.2f, 0.25f, 0.9f}) {
    drawn.push_back(categorical_sample_from_coin(
        coin, probabilities.data(), probabilities.size()));
  }
  EXPECT_EQ(drawn, expected);
}

TEST(CategoricalSampleTest, DrawsOneUniformCoin) {
  const std::vector<float> probabilities = {0.2f, 0.0f, 0.3f, 0.5f};
  std::mt19937 rng(7);
  std::mt19937 coins(7);
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  for (int draw = 0; draw < 1000; ++draw) {
    ASSERT_EQ(
        categorical_sample(rng, probabilities.data(), probabilities.size()),
        categorical_sample_from_coin(
            uniform(coins), probabilities.data(), probabilities.size()));
  }
  EXPECT_EQ(rng, coins);
}

} // namespace

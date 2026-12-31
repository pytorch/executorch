/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/NoiseGenerator.h>

#include <cmath>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

namespace executorch::extension::audio {
namespace {

TEST(NoiseGeneratorTest, HasUnitStandardDeviation) {
  std::vector<float> noise(20000);
  NoiseGenerator(3).fill(noise.data(), noise.size(), 1.0);
  const double mean =
      std::accumulate(noise.begin(), noise.end(), 0.0) / noise.size();
  double variance = 0.0;
  for (const float value : noise) {
    variance += (value - mean) * (value - mean);
  }
  EXPECT_LT(std::abs(mean), 0.03);
  EXPECT_LT(std::abs(std::sqrt(variance / noise.size()) - 1.0), 0.03);
}

TEST(NoiseGeneratorTest, ScalesSamplesFromTheSameSeed) {
  std::vector<float> noise(32);
  NoiseGenerator(3).fill(noise.data(), noise.size(), 1.0);
  std::vector<float> half(32);
  NoiseGenerator(3).fill(half.data(), half.size(), 0.5);
  std::vector<float> other(32);
  NoiseGenerator(4).fill(other.data(), other.size(), 1.0);
  for (size_t i = 0; i < half.size(); ++i) {
    EXPECT_FLOAT_EQ(half[i], noise[i] * 0.5f);
  }
  EXPECT_NE(other, noise);
}

TEST(NoiseGeneratorTest, FillsOnlyTheRequestedOddNumberOfSamples) {
  std::vector<float> expected(32);
  NoiseGenerator(3).fill(expected.data(), expected.size(), 1.0);
  std::vector<float> actual(32, 42.0f);
  NoiseGenerator(3).fill(actual.data(), 31, 1.0);
  EXPECT_EQ(actual.back(), 42.0f);
  actual.pop_back();
  expected.pop_back();
  EXPECT_EQ(actual, expected);
}

} // namespace
} // namespace executorch::extension::audio

// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/common/NoiseGenerator.h>

#include <cmath>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

namespace executorch::extension::audio {
namespace {

TEST(NoiseGeneratorTest, IsSeededAndScaled) {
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

  std::vector<float> half(32);
  NoiseGenerator(3).fill(half.data(), half.size(), 0.5);
  std::vector<float> other(32);
  NoiseGenerator(4).fill(other.data(), other.size(), 1.0);
  for (size_t i = 0; i < half.size(); ++i) {
    EXPECT_FLOAT_EQ(half[i], noise[i] * 0.5f);
  }
  EXPECT_NE(other, std::vector<float>(noise.begin(), noise.begin() + 32));
}

} // namespace
} // namespace executorch::extension::audio

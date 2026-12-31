/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/tts/testing/PcmComparison.h>

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace executorch::extension::audio::testing {
namespace {

TEST(PcmComparisonTest, UsesReferenceEnergyAndPeakSampleError) {
  const float reference[] = {3, 4};
  const float actual[] = {3, 3};
  const auto result = compare_pcm(reference, actual);
  EXPECT_NEAR(result.snr_db, 13.9794, 0.0001);
  EXPECT_EQ(result.max_abs_error, 1);
  EXPECT_FALSE(result.bitwise_equal);
}

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST(PcmComparisonTest, DistinguishesByteEqualityFromZeroError) {
  const float silence[] = {0.0f};
  const float negative_zero[] = {-0.0f};
  EXPECT_TRUE(compare_pcm(silence, silence).bitwise_equal);
  const auto result = compare_pcm(silence, negative_zero);
  EXPECT_FALSE(result.bitwise_equal);
  EXPECT_EQ(result.max_abs_error, 0);
  EXPECT_EQ(result.snr_db, std::numeric_limits<double>::infinity());
}

TEST(PcmComparisonTest, ReportsNegativeInfiniteSnrForNoiseOverSilence) {
  const float silence[] = {0};
  const float noise[] = {1};
  EXPECT_EQ(
      compare_pcm(silence, noise).snr_db,
      -std::numeric_limits<double>::infinity());
}

TEST(PcmComparisonTest, RejectsEmptyOrDifferentLengths) {
  const float reference[] = {1, 2};
  const float prefix[] = {1};
  EXPECT_THROW(compare_pcm({}, {}), std::invalid_argument);
  EXPECT_THROW(compare_pcm(reference, prefix), std::invalid_argument);
  EXPECT_THROW(compare_pcm(prefix, reference), std::invalid_argument);
}

TEST(PcmComparisonTest, RejectsNonFiniteSamplesOnEitherSide) {
  const float valid[] = {1};
  const float nan[] = {std::numeric_limits<float>::quiet_NaN()};
  const float infinity[] = {std::numeric_limits<float>::infinity()};
  EXPECT_THROW(compare_pcm(nan, valid), std::invalid_argument);
  EXPECT_THROW(compare_pcm(valid, infinity), std::invalid_argument);
}

} // namespace
} // namespace executorch::extension::audio::testing

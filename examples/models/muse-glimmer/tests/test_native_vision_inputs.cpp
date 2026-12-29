// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_inputs.h>

#include <executorch/examples/models/muse-glimmer/vision/preprocess.h>

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace executorch::extension::llm {
namespace {
namespace vision = executorch::examples::muse_glimmer_vision;
constexpr auto kWidthHeight = PositionOrder::kWidthHeight;
constexpr auto kHeightWidth = PositionOrder::kHeightWidth;

TEST(NativeVisionInputs, NonSquarePositionTapsMatchThePteReference) {
  constexpr int h = 4;
  constexpr int w = 6;
  constexpr int patches = h * w;
  const MuseGlimmerRGBImage rgb{
      std::vector<uint8_t>(h * w * 14 * 14 * 3, 0), w * 14, h * 14};
  const auto data = make_native_vision_inputs(
      rgb, {h * 14, w * 14, patches / 4}, patches, 2, kWidthHeight);
  // A shared grid_sample fixture: the table reads (w, h) for raster patches.
  constexpr std::array<size_t, 3> rows{0, 1, 6};
  constexpr std::array<std::array<int64_t, 4>, 3> indices{
      {{{67, 68, 99, 100}}, {{75, 76, 107, 108}}, {{243, 244, 275, 276}}}};
  constexpr std::array<std::array<float, 4>, 3> weights{
      {{{0.416666627f, 0.416666627f, 0.083333373f, 0.083333373f}},
       {{0.416666627f, 0.416666627f, 0.083333373f, 0.083333373f}},
       {{0.250000000f, 0.250000000f, 0.250000000f, 0.250000000f}}}};
  for (size_t j = 0; j < rows.size(); ++j) {
    for (size_t t = 0; t < 4; ++t) {
      EXPECT_EQ(data.interp_indices.at(rows[j] * 4 + t), indices[j][t]);
      EXPECT_NEAR(
          data.interp_weights.at(rows[j] * 4 + t), weights[j][t], 1e-6f);
    }
  }
  // Make positional axes distinguishable independently of the tap code.
  std::vector<float> table(
      vision::kPosGrid * vision::kPosGrid * vision::kLatent);
  for (int y = 0; y < vision::kPosGrid; ++y) {
    for (int x = 0; x < vision::kPosGrid; ++x) {
      table.at((y * vision::kPosGrid + x) * vision::kLatent) =
          static_cast<float>((y * 13 + x * 7) % 41) / 32.f;
    }
  }
  std::vector<float> pte;
  vision::detail::interpolate_pos_emb(table, h, w, pte);
  for (size_t i = 0; i < patches; ++i) {
    float value = 0.f;
    for (size_t t = 0; t < 4; ++t) {
      value += data.interp_weights.at(i * 4 + t) *
          table.at(data.interp_indices.at(i * 4 + t) * vision::kLatent);
    }
    EXPECT_NEAR(value, pte.at(i * vision::kLatent), 1e-6f) << i;
  }
}

struct PinnedTaps {
  size_t row;
  std::array<int64_t, 4> indices;
  std::array<float, 4> weights;
};

void expect_taps(
    const NativeVisionInputs& data,
    const std::vector<PinnedTaps>& pins) {
  for (const auto& pin : pins) {
    for (size_t t = 0; t < 4; ++t) {
      EXPECT_EQ(data.interp_indices.at(pin.row * 4 + t), pin.indices[t])
          << pin.row;
      EXPECT_NEAR(
          data.interp_weights.at(pin.row * 4 + t), pin.weights[t], 1e-6f)
          << pin.row;
    }
  }
}

NativeVisionInputs blank_image_inputs(int h, int w, PositionOrder order) {
  const MuseGlimmerRGBImage rgb{
      std::vector<uint8_t>(h * w * 14 * 14 * 3, 0), w * 14, h * 14};
  return make_native_vision_inputs(
      rgb, {h * 14, w * 14, h * w / 4}, h * w, 2, order);
}

// A grid_sample reading the table at (h, w), zero padded: Transformers' taps
// for [[1, h, w]], checked against it.
TEST(NativeVisionInputs, HeightWidthTapsReadTheTableAtHeightThenWidth) {
  const std::vector<PinnedTaps> pins{
      {0,
       {98, 99, 130, 131},
       {0.416666627f, 0.0833333731f, 0.416666627f, 0.0833333731f}},
      {1, {103, 104, 135, 136}, {0.25f, 0.25f, 0.25f, 0.25f}},
      {8,
       {364, 365, 396, 397},
       {0.0833334923f, 0.416666508f, 0.0833334923f, 0.416666508f}}};
  expect_taps(blank_image_inputs(4, 6, kHeightWidth), pins);
  EXPECT_NE(
      blank_image_inputs(4, 6, kWidthHeight).interp_indices,
      blank_image_inputs(4, 6, kHeightWidth).interp_indices);
  // Only the taps change: rotary positions stay width first.
  EXPECT_EQ(
      blank_image_inputs(4, 6, kWidthHeight).rope_cos,
      blank_image_inputs(4, 6, kHeightWidth).rope_cos);
}

TEST(NativeVisionInputs, HeightWidthZeroWeightsTapsOutsideTheTable) {
  // The top-right patch of a 34x70 grid samples beyond the table's corner.
  const std::vector<PinnedTaps> pins{
      {0, {0, 0, 0, 0}, {0.f, 0.f, 0.f, 0.70714283f}},
      {69, {31, 31, 31, 31}, {0.f, 0.f, 0.707142353f, 0.f}}};
  expect_taps(blank_image_inputs(34, 70, kHeightWidth), pins);
  const auto wh = blank_image_inputs(34, 70, kWidthHeight);
  EXPECT_EQ(wh.interp_indices.at(69 * 4 + 3), 33);
}

TEST(NativeVisionInputs, ParsesThePositionOrderAndRefusesOthersByName) {
  EXPECT_EQ(parse_position_order("wh"), kWidthHeight);
  EXPECT_EQ(parse_position_order("hw"), kHeightWidth);
  try {
    parse_position_order("HW");
    FAIL() << "accepted vision.position_order \"HW\"";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("\"HW\""), std::string::npos);
  }
}

TEST(NativeVisionInputs, ResizesNonGridRgbBeforePacking) {
  constexpr int width = 57;
  constexpr int height = 31;
  constexpr int target_w = 56;
  constexpr int target_h = 28;
  MuseGlimmerRGBImage rgb{
      std::vector<uint8_t>(width * height * 3), width, height};
  for (size_t i = 0; i < rgb.rgb.size(); ++i) {
    rgb.rgb.at(i) = static_cast<uint8_t>(i % 251);
  }
  const auto resized = vision::resize_rgb_lanczos(
      rgb.rgb.data(), width, height, target_w, target_h);
  const auto data = make_native_vision_inputs(
      rgb, {target_h, target_w, 2}, 8, 2, kWidthHeight);
  ASSERT_EQ(data.count, 8);
  ASSERT_EQ(data.patches.size(), 8 * 1176);
  const auto normalized = [](uint8_t raw) {
    return (raw / 255.f - 0.5f) / 0.5f;
  };
  EXPECT_NE(normalized(resized.at(0)), normalized(rgb.rgb.at(0)));
  EXPECT_FLOAT_EQ(data.patches.at(0), normalized(resized.at(0)));
  EXPECT_FLOAT_EQ(
      data.patches.at(588 + 196 + 13 * 14 + 13),
      normalized(resized.at((13 * target_w + 13) * 3 + 1)));
  EXPECT_FLOAT_EQ(data.patches.at(1176), normalized(resized.at(14 * 3)));
}

TEST(NativeVisionInputs, UsesWindowOrderForRopeAndRasterOrderForTaps) {
  constexpr int kWidth = 34 * 14;
  constexpr int kHeight = 2 * 14;
  const MuseGlimmerRGBImage rgb{
      std::vector<uint8_t>(kWidth * kHeight * 3, 0), kWidth, kHeight};
  const auto data = make_native_vision_inputs(
      rgb, {kHeight, kWidth, 17}, 68, 2, kWidthHeight);
  ASSERT_EQ(data.count, 68);
  EXPECT_EQ(data.window_index.at(31), 31);
  EXPECT_EQ(data.window_index.at(32), 34);
  EXPECT_EQ(data.window_index.at(64), 32);
  EXPECT_EQ(data.reverse_index.at(32), 64);
  EXPECT_EQ(data.window_mask.at(63 * 68 + 63), 0.f);
  EXPECT_LT(data.window_mask.at(63 * 68 + 64), 0.f);
  EXPECT_TRUE(std::isinf(data.window_mask.at(63 * 68 + 64)));
  EXPECT_EQ(data.window_mask.at(64 * 68 + 67), 0.f);
  EXPECT_EQ(
      (std::vector<int64_t>{
          data.pixel_index.begin(), data.pixel_index.begin() + 4}),
      (std::vector<int64_t>{0, 1, 34, 35}));
  // Window index 32 is raster index 34, at (x + 1, y + 1) == (1, 2).
  EXPECT_NEAR(data.rope_sin.at(32 * 96), std::sin(1.f), 1e-6);
  EXPECT_NEAR(data.rope_sin.at(32 * 96 + 24), std::sin(2.f), 1e-6);
  EXPECT_EQ(data.rope_cos.at(32 * 96), data.rope_cos.at(32 * 96 + 48));
  // The 34-wide image samples the table's height. Its first sample center
  // straddles the top edge, so the first two taps have zero weight.
  EXPECT_EQ(
      (std::vector<int64_t>{
          data.interp_indices.begin(), data.interp_indices.begin() + 4}),
      (std::vector<int64_t>{7, 8, 7, 8}));
  EXPECT_EQ(data.interp_weights.at(0), 0.f);
  EXPECT_EQ(data.interp_weights.at(1), 0.f);
  EXPECT_GT(data.interp_weights.at(2), 0.f);
  EXPECT_GT(data.interp_weights.at(3), 0.f);
  // Patch 32 has different window and raster positions. The original raster
  // index, not window_index[32], determines the position-table weights.
  EXPECT_EQ(data.interp_indices.at(32 * 4), 15 * 32 + 7);
  EXPECT_NEAR(data.interp_weights.at(32 * 4), 33.f / 68.f, 1e-6f);
}

TEST(NativeVisionInputs, PacksRowMajorRgbWithTwoTemporalCopies) {
  constexpr int kWidth = 56;
  constexpr int kHeight = 28;
  MuseGlimmerRGBImage rgb{
      std::vector<uint8_t>(kWidth * kHeight * 3, 0), kWidth, kHeight};
  rgb.rgb[(kWidth + 2) * 3 + 1] = 255;
  const auto data =
      make_native_vision_inputs(rgb, {kHeight, kWidth, 2}, 8, 2, kWidthHeight);
  EXPECT_EQ(data.patches.at(196 + 14 + 2), 1.f);
  EXPECT_EQ(data.patches.at(588 + 196 + 14 + 2), 1.f);
  EXPECT_EQ(data.patches.at(14 + 2), -1.f);
  EXPECT_EQ(data.patches.at(1176 + 196 + 14 + 2), -1.f);
  EXPECT_THROW(
      make_native_vision_inputs(rgb, {28, 28, 1}, 8, 2, kWidthHeight),
      std::invalid_argument);
  EXPECT_THROW(
      make_native_vision_inputs(rgb, {kHeight, kWidth, 2}, 4, 2, kWidthHeight),
      std::invalid_argument);
}

// The pixel order merges 2 x 2 blocks, so any other merge is refused.
TEST(NativeVisionInputs, RefusesAMergeOtherThanTwo) {
  constexpr int kWidth = 56;
  constexpr int kHeight = 28;
  const MuseGlimmerRGBImage rgb{
      std::vector<uint8_t>(kWidth * kHeight * 3), kWidth, kHeight};
  for (const int64_t merge : {0, 1, 3, 4}) {
    SCOPED_TRACE(merge);
    EXPECT_THROW(
        make_native_vision_inputs(
            rgb, {kHeight, kWidth, 8}, 8, merge, kWidthHeight),
        std::invalid_argument);
  }
  EXPECT_EQ(
      make_native_vision_inputs(rgb, {kHeight, kWidth, 2}, 8, 2, kWidthHeight)
          .count,
      8);
}

TEST(NativeVisionInputs, RefusesAShortImageAndGridsOutsideTheBounds) {
  constexpr int kWidth = 56;
  constexpr int kHeight = 28;
  const MuseGlimmerRGBImage rgb{
      std::vector<uint8_t>(kWidth * kHeight * 3), kWidth, kHeight};
  const auto refused = [](const MuseGlimmerRGBImage& image,
                          const MuseGlimmerImageGrid& grid,
                          size_t max_patches,
                          const std::string& message) {
    try {
      make_native_vision_inputs(image, grid, max_patches, 2, kWidthHeight);
      ADD_FAILURE() << "accepted; wanted: " << message;
    } catch (const std::invalid_argument& error) {
      EXPECT_EQ(error.what(), message);
    }
  };
  // One byte short of the image, which make_patches would read past.
  MuseGlimmerRGBImage short_rgb = rgb;
  short_rgb.rgb.pop_back();
  refused(short_rgb, {kHeight, kWidth, 2}, 8, "invalid image or vision grid");
  // Not whole 28-pixel cells.
  refused(rgb, {kHeight, 42, 2}, 8, "invalid image or vision grid");
  refused(rgb, {kHeight, kWidth, 3}, 8, "image outside vision patch bounds");
  // 66 x 64 patches pass the caller's limit but not the dense mask's.
  refused(
      rgb,
      {28 * 33, 28 * 32, 33 * 32},
      8192,
      "image outside vision patch bounds");
}

} // namespace
} // namespace executorch::extension::llm

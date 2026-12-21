// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_encoder.h>
#include <executorch/examples/models/muse-glimmer/tests/native_vision_test_fixture.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

namespace executorch::extension::llm {
namespace {
using testing::VisionContract;
using testing::VisionFixture;
using testing::VisionSignature;

void expect_refused(
    const std::string& path,
    size_t operator_max_patches,
    const std::string& message) {
  try {
    NativeVisionEncoder(path, operator_max_patches);
    ADD_FAILURE() << "accepted; wanted: " << message;
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find(message), std::string::npos)
        << error.what();
  }
}

TEST(NativeVisionEncoder, RefusesABadSignatureOrPatchBound) {
  runtime::runtime_init();
  const std::string digest(64, 'a');
  const VisionFixture fixture;
  using Signature = VisionSignature;
  for (const int64_t patches : {4, 10, 16388}) {
    expect_refused(
        fixture.write(digest, Signature{.patches = patches}),
        4096,
        "vision_encoder has invalid patch bounds");
  }
  expect_refused(
      fixture.write(digest, Signature{.rope_width = 64}),
      4096,
      "invalid vision_encoder input: rope_cos");
  expect_refused(
      fixture.write(digest, Signature{.first_input = "pixels"}),
      4096,
      "invalid vision_encoder input: patches");
  expect_refused(
      fixture.write(digest, Signature{.rows = 3}),
      4096,
      "invalid vision_encoder output rows");
  // The rows of one image are [1, N, H].
  expect_refused(
      fixture.write(digest, Signature{.rank3_rows = false}),
      4096,
      "invalid vision_encoder output rows");
  expect_refused(
      fixture.write(digest, Signature{.rank3_patches = true}),
      4096,
      "vision_encoder patches must have rank two");
  expect_refused(
      fixture.write(digest, Signature{.extra_input = true}),
      4096,
      "vision_encoder must have nine inputs and one result");
  // The operator's limit clips the bound to whole merge groups.
  const auto path = fixture.write(digest);
  expect_refused(path, 7, "vision patch limit must fit two merge groups");
  EXPECT_EQ(NativeVisionEncoder(path, 11).max_patches(), 8u);
  EXPECT_EQ(NativeVisionEncoder(path, 4096).max_patches(), 8u);
  EXPECT_EQ(NativeVisionEncoder(path, 4096).merge(), 2);
}

// The vision namespace must declare vision_encoder, and the three vision.*
// facts must be present, typed and ones the host serves.
TEST(NativeVisionEncoder, RefusesAVisionPtnWithoutItsContract) {
  runtime::runtime_init();
  const std::string digest(64, 'a');
  const VisionFixture fixture;
  const std::vector<std::pair<VisionContract, std::string>> cases = {
      {{.annotations = false}, "vision PTN: "},
      {{.declares_method = false}, "declares no vision_encoder"},
      {{.merge = ""}, "needs vision.spatial_merge_size"},
      {{.projection = ""}, "vision.includes_projection and"},
      {{.order = ""}, "vision.position_order"},
      {{.merge = "0"}, "vision.spatial_merge_size must be >= 1"},
      {{.merge = "true"}, "is not an integer"},
      {{.merge = "3"}, "the host preprocessor merges 2 x 2 patches"},
      {{.projection = "false"}, "rows without the projector are unsupported"},
      {{.projection = "1"}, "is not a boolean"},
      {{.order = "\"yx\""},
       "vision.position_order must be \"wh\" or \"hw\", not \"yx\""},
      {{.order = "2"}, "is not a string"},
  };
  for (const auto& [contract, message] : cases) {
    SCOPED_TRACE(message);
    expect_refused(fixture.write(digest, {}, contract), 4096, message);
  }
}

// The encoder takes the position order its package records.
TEST(NativeVisionEncoder, ReadsTheRecordedPositionOrder) {
  runtime::runtime_init();
  const std::string digest(64, 'a');
  const VisionFixture fixture;
  const auto order = [&](const std::string& value) {
    return NativeVisionEncoder(
               fixture.write(digest, {}, {.order = value}), 4096)
        .position_order();
  };
  EXPECT_EQ(order("\"hw\""), PositionOrder::kHeightWidth);
  EXPECT_EQ(order("\"wh\""), PositionOrder::kWidthHeight);
}

// An initialized encoder runs vision_encoder on an image's inputs and returns
// its N rows.
TEST(NativeVisionEncoder, EncodesAnImageToItsRows) {
  runtime::runtime_init();
  const std::string digest(64, 'a');
  const VisionFixture fixture;
  NativeVisionEncoder encoder(fixture.write(digest), 4096);
  const MuseGlimmerRGBImage image{std::vector<uint8_t>(56 * 28 * 3), 56, 28};
  EXPECT_THROW(encoder.encode(image, {28, 56, 2}), std::logic_error);
  const auto host = ptn::GgmlEngineHost::create();
  encoder.initialize(*host, {});
  std::vector<float> want(2 * testing::kVisionWidth, -0.5f);
  std::fill_n(want.begin(), testing::kVisionWidth, 0.25f);
  EXPECT_EQ(encoder.encode(image, {28, 56, 2}), want);
  // Rows that do not merge from the grid's patches are refused.
  EXPECT_THROW(encoder.encode(image, {28, 56, 3}), std::invalid_argument);
}

} // namespace
} // namespace executorch::extension::llm

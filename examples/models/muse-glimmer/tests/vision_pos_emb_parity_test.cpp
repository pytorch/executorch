/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Pins the C++ positional-grid interpolation to vision_precompute's for both
// grid conventions: the legacy xy grid (the default, used by Muse Glimmer 1.0
// exports) and the Muse Glimmer 1.5 ij grid (pos_emb_ij). The Python side of
// the same closed forms lives in
// tests/test_vision_precompute.py::PosEmbInterpTest.

#include <executorch/examples/models/muse-glimmer/vision/preprocess.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

namespace gv = ::executorch::examples::muse_glimmer_vision;

std::vector<float> make_table() {
  std::vector<float> table(
      static_cast<size_t>(gv::kPosGrid) * gv::kPosGrid * gv::kLatent);
  for (size_t i = 0; i < table.size(); ++i) {
    table[i] = static_cast<float>((i * 2654435761u) % 1000) / 500.0f - 1.0f;
  }
  return table;
}

float texel(const std::vector<float>& table, int32_t row, int32_t col, int c) {
  const size_t idx = static_cast<size_t>(row) * gv::kPosGrid + col;
  return table[idx * gv::kLatent + c];
}

// A 32x16 grid samples one axis on texel centers and the other halfway
// between texel pairs; every coordinate is exact, so the expected values are
// closed-form averages of two texels.
TEST(VisionPosEmbTest, IjGridIsRowMajorOverTheImage) {
  const auto table = make_table();
  std::vector<float> out;
  gv::detail::interpolate_pos_emb(
      table, /*grid_h=*/32, /*grid_w=*/16, out, /*pos_emb_ij=*/true);
  ASSERT_EQ(out.size(), static_cast<size_t>(32) * 16 * gv::kLatent);
  for (int32_t r = 0; r < 32; ++r) {
    for (int32_t c = 0; c < 16; ++c) {
      for (int k = 0; k < gv::kLatent; k += 37) {
        const float expected =
            0.5f * (texel(table, r, 2 * c, k) + texel(table, r, 2 * c + 1, k));
        EXPECT_NEAR(
            out[(static_cast<size_t>(r) * 16 + c) * gv::kLatent + k],
            expected,
            1e-6f);
      }
    }
  }
}

TEST(VisionPosEmbTest, LegacyXyGridIsTransposed) {
  const auto table = make_table();
  std::vector<float> out;
  gv::detail::interpolate_pos_emb(table, /*grid_h=*/32, /*grid_w=*/16, out);
  ASSERT_EQ(out.size(), static_cast<size_t>(32) * 16 * gv::kLatent);
  for (int32_t j = 0; j < 16; ++j) {
    for (int32_t i = 0; i < 32; ++i) {
      for (int k = 0; k < gv::kLatent; k += 37) {
        const float expected =
            0.5f * (texel(table, 2 * j, i, k) + texel(table, 2 * j + 1, i, k));
        EXPECT_NEAR(
            out[(static_cast<size_t>(j) * 32 + i) * gv::kLatent + k],
            expected,
            1e-6f);
      }
    }
  }
}

// Square grids give the same result under both conventions, which is why
// square test images cannot tell them apart.
TEST(VisionPosEmbTest, SquareGridsAgree) {
  const auto table = make_table();
  std::vector<float> xy, ij;
  gv::detail::interpolate_pos_emb(table, 20, 20, xy, /*pos_emb_ij=*/false);
  gv::detail::interpolate_pos_emb(table, 20, 20, ij, /*pos_emb_ij=*/true);
  EXPECT_EQ(xy, ij);
}

} // namespace

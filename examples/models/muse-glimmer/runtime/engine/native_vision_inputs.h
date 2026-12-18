// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_vision_runtime.h>

namespace executorch::extension::llm {

// Cap a request's dense host mask at 64 MiB independently of the PTN bounds.
inline constexpr size_t kNativeDenseMaskMaxPatches = 4096;

// The order in which the encoder reads the position table: kWidthHeight at
// (width, height), kHeightWidth at (height, width).
enum class PositionOrder { kWidthHeight, kHeightWidth };

// A vision PTN's vision.position_order, "wh" or "hw". Throws
// std::invalid_argument naming any other value.
PositionOrder parse_position_order(const std::string& value);

struct NativeVisionInputs {
  size_t count = 0;
  std::vector<float> patches;
  std::vector<int64_t> window_index;
  std::vector<int64_t> reverse_index;
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  std::vector<int64_t> interp_indices;
  std::vector<float> interp_weights;
  std::vector<int64_t> pixel_index;
  std::vector<float> window_mask;
};

// The encoder inputs for `image` at `grid`, whose patches merge in
// `merge` x `merge` blocks into its grid.soft_tokens rows, with position-table
// taps in `order`; throws std::invalid_argument for a merge other than 2.
NativeVisionInputs make_native_vision_inputs(
    const MuseGlimmerRGBImage& image,
    const MuseGlimmerImageGrid& grid,
    size_t max_patches,
    int64_t merge,
    PositionOrder order);

} // namespace executorch::extension::llm

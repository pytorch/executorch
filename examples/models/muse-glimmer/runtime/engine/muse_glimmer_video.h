/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_vision_runtime.h>

#include <functional>

namespace executorch::extension::llm {

bool muse_glimmer_video_available();

struct MuseGlimmerVideoPair {
  MuseGlimmerRGBImage frames;
  MuseGlimmerImageGrid grid;
  double timestamp;
};

struct MuseGlimmerVideoPixelRequirement {
  int64_t resized_pixels = 0;
  int64_t pixels_per_pair = 0;
};

::executorch::runtime::Result<std::vector<MuseGlimmerVideoPair>>
decode_muse_glimmer_video(
    const std::vector<uint8_t>& bytes,
    MuseGlimmerImageLimits& limits,
    int64_t max_tokens_per_pair,
    int64_t max_source_frame_pixels,
    const std::function<bool()>& cancelled,
    MuseGlimmerVideoPixelRequirement* requirement = nullptr);

} // namespace executorch::extension::llm

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_video.h>
#include <executorch/examples/models/muse-glimmer/vision/preprocess.h>

#include <algorithm>
#include <cmath>

namespace executorch::extension::llm::video {
// The output sample cap bounds retained frames. Independently bound the
// compressed scan and full-resolution decode that run on serving control.
constexpr int64_t kMaxSourceFrames = 18'000;
constexpr int64_t kMaxSourceDecodePixels = int64_t{8} * 1024 * 1024 * 1024;

inline int64_t source_frame_limit(int width, int height) {
  return std::min(
      kMaxSourceFrames, kMaxSourceDecodePixels / (int64_t{width} * height));
}

struct Rotation {
  int a;
  int b;
  int c;
  int d;

  bool valid() const {
    return std::abs(a) + std::abs(c) == 1 && std::abs(b) + std::abs(d) == 1 &&
        a * d - b * c != 0;
  }
};

enum class PixelFormat { RGB24, BGRA };

inline std::vector<uint8_t> orient_rgb(
    PixelFormat format,
    const uint8_t* data,
    size_t stride,
    int source_w,
    int source_h,
    Rotation rotation,
    int width,
    int height) {
  std::vector<uint8_t> rgb;
  if (data && source_w > 0 && source_h > 0 &&
      (rotation.a ? source_w : source_h) == width &&
      (rotation.d ? source_h : source_w) == height) {
    rgb.resize(static_cast<size_t>(width) * height * 3);
    const bool bgra = format == PixelFormat::BGRA;
    if (!bgra && rotation.a == 1 && rotation.d == 1) {
      for (int y = 0; y < height; ++y) {
        std::copy_n(
            data + y * stride, width * 3, rgb.data() + size_t(y) * width * 3);
      }
      return rgb;
    }
    const int x0 = -std::min(0, rotation.a * (source_w - 1)) -
        std::min(0, rotation.c * (source_h - 1));
    const int y0 = -std::min(0, rotation.b * (source_w - 1)) -
        std::min(0, rotation.d * (source_h - 1));
    for (int y = 0; y < source_h; ++y) {
      for (int x = 0; x < source_w; ++x) {
        const auto* pixel =
            data + static_cast<size_t>(y) * stride + (bgra ? 4 : 3) * x;
        const int dx = x0 + rotation.a * x + rotation.c * y;
        const int dy = y0 + rotation.b * x + rotation.d * y;
        auto* dest = rgb.data() + (static_cast<size_t>(dy) * width + dx) * 3;
        dest[0] = pixel[bgra ? 2 : 0];
        dest[1] = pixel[1];
        dest[2] = pixel[bgra ? 0 : 2];
      }
    }
  }
  return rgb;
}

// Decode in presentation order. Only convert selected frames to RGB.
template <typename ReadFrame>
runtime::Result<std::vector<MuseGlimmerVideoPair>> sample_pairs(
    int width,
    int height,
    int64_t frame_count,
    double duration,
    int64_t max_tokens_per_pair,
    size_t encoded_bytes,
    MuseGlimmerImageLimits& limits,
    const std::function<bool()>& cancelled,
    ReadFrame read_frame,
    MuseGlimmerVideoPixelRequirement* requirement = nullptr) {
  using runtime::Error;
  namespace vision = ::executorch::examples::muse_glimmer_vision;
  if (frame_count <= 0 || !std::isfinite(duration) || duration <= 0) {
    return Error::InvalidExternalData;
  }
  ET_ASSIGN_OR_RETURN(
      grid, muse_glimmer_image_grid(width, height, max_tokens_per_pair, true));
  if (frame_count > kMaxSourceFrames) {
    return Error::OutOfResources;
  }
  const int samples = std::max<int>(
      2,
      static_cast<int>(
          std::min({600.0, static_cast<double>(frame_count), duration * 2})) /
          2 * 2);
  const int64_t pixel_count = int64_t(grid.width) * grid.height * samples;
  if (pixel_count > limits.max_image_pixels) {
    if (requirement) {
      *requirement = {pixel_count, int64_t{2} * grid.width * grid.height};
    }
    return Error::OutOfResources;
  }
  std::vector<MuseGlimmerVideoPair> result;
  result.reserve(samples / 2);
  int selected = 0;
  int64_t index = 0;
  const auto next_sample = [&](int n) {
    return int64_t(n) * (frame_count - 1) / (samples - 1);
  };
  for (; selected < samples; ++index) {
    const bool take = index == next_sample(selected);
    if (cancelled()) {
      return Error::InvalidExternalData;
    }
    MuseGlimmerRGBImage frame;
    ET_CHECK_OK_OR_RETURN_ERROR(read_frame(take, frame));
    if (take && frame.rgb.empty()) {
      return Error::InvalidExternalData;
    }
    if (!take) {
      continue;
    }
    auto resized = frame.width == grid.width && frame.height == grid.height
        ? std::move(frame.rgb)
        : vision::resize_rgb_lanczos(
              frame.rgb.data(),
              frame.width,
              frame.height,
              grid.width,
              grid.height);
    if (selected % 2 == 0) {
      result.push_back(
          {{std::move(resized), grid.width, grid.height, {}},
           grid,
           index * duration / frame_count});
      ++selected;
      if (selected < samples && index == next_sample(selected)) {
        result.back().frames.second_frame = result.back().frames.rgb;
        ++selected;
      }
    } else {
      result.back().frames.second_frame = std::move(resized);
      ++selected;
    }
  }
  limits.max_encoded_bytes -= encoded_bytes;
  limits.max_image_pixels -= pixel_count;
  return result;
}
} // namespace executorch::extension::llm::video

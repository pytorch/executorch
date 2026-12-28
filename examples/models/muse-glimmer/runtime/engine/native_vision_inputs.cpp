// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_inputs.h>
#include <executorch/examples/models/muse-glimmer/vision/preprocess.h>
#include <executorch/runtime/platform/assert.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace executorch::extension::llm {
namespace {
namespace vision = executorch::examples::muse_glimmer_vision;
constexpr int kRopeWidth = vision::kHeadDim;
constexpr int kWindow = vision::kPosGrid;
constexpr int kTapCount = 4;

struct Taps {
  std::array<int64_t, 2> index;
  std::array<float, 2> weight;
};

Taps axis_taps(int32_t index, int32_t size) {
  const float src =
      (static_cast<float>(index) + 0.5f) * vision::kPosGrid / size - 0.5f;
  const auto lower = static_cast<int32_t>(std::floor(src));
  const float fraction = src - static_cast<float>(lower);
  const auto bound = [](int32_t v) {
    return std::clamp(v, 0, vision::kPosGrid - 1);
  };
  return {
      {bound(lower), bound(lower + 1)},
      {lower >= 0 && lower < vision::kPosGrid ? 1.0f - fraction : 0.f,
       lower + 1 >= 0 && lower + 1 < vision::kPosGrid ? fraction : 0.f}};
}

void make_patches(
    const MuseGlimmerRGBImage& image,
    int32_t height,
    int32_t width,
    NativeVisionInputs& out) {
  const auto resized = height == image.height && width == image.width
      ? std::vector<uint8_t>{}
      : vision::resize_rgb_lanczos(
            image.rgb.data(), image.width, image.height, width, height);
  const auto& rgb = resized.empty() ? image.rgb : resized;
  constexpr size_t patch = vision::kPatchSize;
  constexpr size_t pixels = patch * patch;
  out.patches.resize(out.count * vision::kPatchDim);
  const size_t grid_w = static_cast<size_t>(width) / patch;
  for (size_t i = 0; i < out.count; ++i) {
    const size_t y = (i / grid_w) * patch;
    const size_t x = (i % grid_w) * patch;
    float* dst = out.patches.data() + i * vision::kPatchDim;
    for (size_t c = 0; c < 3; ++c) {
      for (size_t dy = 0; dy < patch; ++dy) {
        for (size_t dx = 0; dx < patch; ++dx) {
          dst[c * pixels + dy * patch + dx] =
              (rgb[((y + dy) * width + x + dx) * 3 + c] / 255.f - 0.5f) / 0.5f;
        }
      }
    }
    std::copy_n(dst, 3 * pixels, dst + 3 * pixels);
  }
}

void make_geometry(
    int32_t h,
    int32_t w,
    PositionOrder order,
    NativeVisionInputs& out) {
  const size_t p = out.count;
  std::vector<int32_t> windows;
  vision::detail::sparse_perm_and_slens(h, w, out.window_index, windows);
  vision::detail::pixel_shuffle_perm(h, w, out.pixel_index);
  out.reverse_index.resize(p);
  out.rope_cos.resize(p * kRopeWidth);
  out.rope_sin.resize(p * kRopeWidth);
  out.interp_indices.resize(p * kTapCount);
  out.interp_weights.resize(p * kTapCount);
  out.window_mask.assign(p * p, -std::numeric_limits<float>::infinity());
  for (size_t start = 0, i = 0; i < windows.size(); ++i) {
    const size_t end = start + static_cast<size_t>(windows[i]);
    for (size_t row = start; row < end; ++row) {
      std::fill(
          out.window_mask.begin() + row * p + start,
          out.window_mask.begin() + row * p + end,
          0.f);
    }
    start = end;
  }
  constexpr size_t quarter = kRopeWidth / 4;
  std::array<float, quarter> inv{};
  for (size_t f = 0; f < quarter; ++f) {
    inv[f] = 1.f / std::pow(10000.f, static_cast<float>(f) / quarter);
  }
  // Patch i taps the position table as the i-th cell of an outer-by-inner
  // raster: width by height for kWidthHeight, as the PTE grid_sample
  // reference does, or height by width for kHeightWidth. Patch, window and
  // RoPE coordinates stay in image order.
  const auto [outer, inner] =
      order == PositionOrder::kWidthHeight ? std::pair{w, h} : std::pair{h, w};
  ET_DCHECK_MSG(out.window_index.size() == p, "one index per vision patch");
  for (size_t i = 0; i < p; ++i) {
    // sparse_perm_and_slens emits one index per patch in the h-by-w grid.
    // @lint-ignore CLANGTIDY facebook-hte-ParameterUncheckedArrayBounds
    const int64_t raster = out.window_index[i];
    out.reverse_index[raster] = static_cast<int64_t>(i);
    const std::array<int64_t, 2> axes{raster % w + 1, raster / w + 1};
    for (size_t f = 0; f < kRopeWidth; ++f) {
      const float angle =
          static_cast<float>(axes[(f / quarter) % 2]) * inv[f % quarter];
      out.rope_cos[i * kRopeWidth + f] = std::cos(angle);
      out.rope_sin[i * kRopeWidth + f] = std::sin(angle);
    }
    const auto outer_taps = axis_taps(static_cast<int32_t>(i / inner), outer);
    const auto inner_taps = axis_taps(static_cast<int32_t>(i % inner), inner);
    for (size_t t = 0; t < kTapCount; ++t) {
      out.interp_indices[i * kTapCount + t] =
          outer_taps.index[t / 2] * kWindow + inner_taps.index[t % 2];
      out.interp_weights[i * kTapCount + t] =
          outer_taps.weight[t / 2] * inner_taps.weight[t % 2];
    }
  }
}
} // namespace

PositionOrder parse_position_order(const std::string& value) {
  if (value == "wh") {
    return PositionOrder::kWidthHeight;
  }
  if (value == "hw") {
    return PositionOrder::kHeightWidth;
  }
  throw std::invalid_argument(
      "vision.position_order must be \"wh\" or \"hw\", not \"" + value + "\"");
}

NativeVisionInputs make_native_vision_inputs(
    const MuseGlimmerRGBImage& image,
    const MuseGlimmerImageGrid& grid,
    size_t max_patches,
    int64_t merge,
    PositionOrder order) {
  constexpr int32_t max_dimension = 32768;
  // The pixel order below merges 2 x 2 blocks.
  if (merge != vision::kDownsample) {
    throw std::invalid_argument("unsupported vision merge size");
  }
  const int64_t cell = vision::kPatchSize * merge;
  const auto group = static_cast<size_t>(merge * merge);
  if (image.height <= 0 || image.width <= 0 || image.height > max_dimension ||
      image.width > max_dimension ||
      image.rgb.size() != static_cast<size_t>(image.height) * image.width * 3 ||
      grid.height <= 0 || grid.width <= 0 || grid.height > max_dimension ||
      grid.width > max_dimension || grid.height % cell || grid.width % cell) {
    throw std::invalid_argument("invalid image or vision grid");
  }
  const int32_t h = grid.height / vision::kPatchSize;
  const int32_t w = grid.width / vision::kPatchSize;
  const size_t p = static_cast<size_t>(h) * w;
  // At least two merged rows; the dense mask cap stays fixed.
  if (p < 2 * group || p > max_patches || p > kNativeDenseMaskMaxPatches ||
      grid.soft_tokens != static_cast<int64_t>(p / group)) {
    throw std::invalid_argument("image outside vision patch bounds");
  }
  NativeVisionInputs out;
  out.count = p;
  make_patches(image, grid.height, grid.width, out);
  make_geometry(h, w, order, out);
  return out;
}

} // namespace executorch::extension::llm

// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <executorch/extension/module/module.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/core/span.h>

namespace executorch::extension::llm {

// <|patch|>. One row of image soft tokens is spliced over each occurrence.
// <|image_start|> and <|image_end|> frame each image's patch run as ordinary
// text tokens, matching the Hugging Face processor.
inline constexpr uint64_t kMuseGlimmerVideoStartTokenId = 200082;
inline constexpr uint64_t kMuseGlimmerVideoEndTokenId = 200083;
inline constexpr uint64_t kMuseGlimmerVideoFrameSepTokenId = 200087;
inline constexpr uint64_t kMuseGlimmerVideoPatchTokenId = 200091;
inline constexpr uint64_t kMuseGlimmerImagePatchTokenId = 200092;
inline constexpr uint64_t kMuseGlimmerImageStartTokenId = 200080;
inline constexpr uint64_t kMuseGlimmerImageEndTokenId = 200081;

// CPU-only storage: no planned tensors, masks, module, or backend lifetime.
struct MuseGlimmerRGBImage {
  std::vector<uint8_t> rgb;
  int32_t width = 0;
  int32_t height = 0;
  std::vector<uint8_t> second_frame;
};

inline constexpr int64_t kMaxMuseGlimmerVideoPixels = 96 * 1024 * 1024;

struct MuseGlimmerImageLimits {
  size_t max_encoded_bytes = 20 * 1024 * 1024;
  int32_t max_image_dimension = 32768;
  int64_t max_image_pixels = 16 * 1024 * 1024;
  int64_t max_video_pixels = kMaxMuseGlimmerVideoPixels;
};

struct MuseGlimmerImageGrid {
  int32_t height = 0;
  int32_t width = 0;
  int64_t soft_tokens = 0;
};

::executorch::runtime::Result<MuseGlimmerRGBImage> decode_muse_glimmer_image(
    ::executorch::runtime::Span<const uint8_t> encoded_image,
    const MuseGlimmerImageLimits& limits);

::executorch::runtime::Result<MuseGlimmerImageGrid> muse_glimmer_image_grid(
    int32_t width,
    int32_t height,
    int64_t max_soft_tokens,
    bool video = false);

struct PreparedMuseGlimmerImage {
  std::vector<uint16_t> embeddings;
  int64_t num_soft_tokens = 0;
  int64_t hidden_dim = 0;
  double vision_encoder_ms = 0.0;
};

struct MuseGlimmerVisionRuntimeConfig {
  Module* module = nullptr;
  std::mutex* execution_mutex = nullptr;
  std::string pos_embed_path;
  executorch::aten::ScalarType activation_dtype =
      executorch::aten::ScalarType::BFloat16;
  int64_t expected_hidden_dim = 0;
  int64_t max_image_tokens = 4096;
  size_t max_encoded_bytes = 32 * 1024 * 1024;
  int32_t max_image_dimension = 32768;
  int64_t max_image_pixels = 64 * 1024 * 1024;
  // From read_vision_pos_emb_ij; false keeps the legacy xy position grid.
  bool pos_emb_ij = false;
  bool shared_pooling = false;
};

// The program's optional get_vision_pos_emb_ij constant. Exports without it
// use the legacy xy position grid.
::executorch::runtime::Result<bool> read_vision_pos_emb_ij(Module& module);

class MuseGlimmerVisionRuntime final {
 public:
  explicit MuseGlimmerVisionRuntime(MuseGlimmerVisionRuntimeConfig config);

  ::executorch::runtime::Result<PreparedMuseGlimmerImage>
  prepare_image_from_file(const std::string& image_path) const;

  ::executorch::runtime::Result<PreparedMuseGlimmerImage>
  prepare_image_from_bytes(
      ::executorch::runtime::Span<const uint8_t> encoded_image) const;

  ::executorch::runtime::Result<PreparedMuseGlimmerImage>
  prepare_image_from_bytes(const std::vector<uint8_t>& encoded_image) const {
    return prepare_image_from_bytes(::executorch::runtime::Span<const uint8_t>(
        encoded_image.data(), encoded_image.size()));
  }

  // The caller owns at least width * height * 3 RGB bytes and calls this on its
  // execution thread. Dimensions are checked against the configured limits.
  ::executorch::runtime::Result<PreparedMuseGlimmerImage> prepare_decoded_image(
      const uint8_t* rgb,
      int32_t width,
      int32_t height,
      const uint8_t* second_rgb = nullptr) const;

 private:
  MuseGlimmerVisionRuntimeConfig config_;
#ifdef EXECUTORCH_BUILD_CUDA
  std::array<std::optional<executorch::aten::Device>, 9> cuda_input_devices_;
#endif
  std::vector<float> pos_embed_table_;
};

::executorch::runtime::Result<std::vector<uint8_t>>
decode_muse_glimmer_base64_strict(
    std::string_view encoded,
    size_t max_decoded_bytes);

} // namespace executorch::extension::llm

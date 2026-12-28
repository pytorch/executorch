/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// This prompt preparer implements the ET_EXPERIMENTAL prepared-input API.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#pragma once

#include <executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_vision_runtime.h>
#include <executorch/extension/llm/serving/types.h>
#include <nlohmann/json_fwd.hpp>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace executorch::extension::llm {

struct MuseGlimmerImageSpan {
  size_t offset;
  size_t size;
};

struct MuseGlimmerPlacedImage {
  MuseGlimmerRGBImage image;
  MuseGlimmerImageGrid grid;
  MuseGlimmerImageSpan span;
};

// One instance per executor. Sharing this immutable value with the CPU preparer
// binds its payloads to that exact executor, not just compatible tensor shapes.
struct MuseGlimmerPreparationSpec final {
  const aten::ScalarType activation_dtype;
  const int32_t hidden_dim;
  const int32_t max_context_length;
  const int32_t max_forward_tokens;
  const int32_t vocab_size;
  const bool has_vision;
  const int64_t max_soft_tokens;
  const MuseGlimmerImageLimits image_limits;
  const batching::Token bos_id = 200000;
  const batching::Token patch_id = kMuseGlimmerImagePatchTokenId;
  const batching::Token image_start_id = kMuseGlimmerImageStartTokenId;
  const batching::Token image_end_id = kMuseGlimmerImageEndTokenId;
  const bool has_video = false;
  std::function<batching::PreparedInputPtr(
      std::vector<batching::Token>,
      MuseGlimmerPlacedImage)>
      prepare_native_image = {};
};

class MuseGlimmerMaterializer;

class MuseGlimmerPreparedInput final : public batching::PreparedInput {
 public:
  MuseGlimmerPreparedInput(
      std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
      std::vector<batching::Token> tokens,
      std::vector<MuseGlimmerPlacedImage> images);
  MuseGlimmerPreparedInput(
      std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
      std::vector<batching::Token> tokens,
      MuseGlimmerRGBImage image,
      MuseGlimmerImageGrid grid,
      MuseGlimmerImageSpan image_span);

  const void* kind() const override;
  size_t size() const override {
    return backing_->tokens_->size() - start_;
  }
  static const void* kind_tag();
  bool compatible(const MuseGlimmerPreparationSpec& spec) const;
  batching::PreparedInputPtr suffix(size_t start) const override;
  batching::PrefixIdentityPtr prefix_identity() const override;

 private:
  friend class MuseGlimmerMaterializer;
  struct ImageSlot {
    MuseGlimmerImageGrid grid;
    MuseGlimmerImageSpan span;
    batching::ContentKey key;
    // Only the bound executor's engine thread replaces RGB with encoded rows.
    mutable std::variant<MuseGlimmerRGBImage, std::vector<uint16_t>> data;
  };
  struct Backing {
    Backing(
        std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
        std::vector<batching::Token> tokens,
        std::vector<MuseGlimmerPlacedImage> images);
    bool validate_structure() const;

    const std::shared_ptr<const MuseGlimmerPreparationSpec> spec_;
    // Independently owned: retained identity must not retain image backing.
    const batching::TokenInputPtr tokens_;
    std::vector<ImageSlot> images_;
    bool valid_ = false;
  };
  MuseGlimmerPreparedInput(std::shared_ptr<const Backing> backing, size_t start)
      : backing_(std::move(backing)), start_(start) {}
  const std::shared_ptr<const Backing> backing_;
  const size_t start_ = 0;
};

// The prefix-reuse key of an image's rows: SHA-256 over a version tag, the
// optional `domain` (what else shapes the rows, e.g. the vision package), the
// image and grid sizes, and the decoded RGB bytes.
batching::ContentKey muse_glimmer_image_key(
    const MuseGlimmerRGBImage& image,
    const MuseGlimmerImageGrid& grid,
    std::string_view domain = {});

serving::PromptPreparationResult prepare_muse_glimmer_prompt(
    const nlohmann::json& request,
    const serving::PromptPreparationContext& context,
    std::shared_ptr<const MuseGlimmerPreparationSpec> spec);

serving::ModelPreparationResult prepare_muse_glimmer_input(
    const serving::PromptPreparationContext& context,
    serving::PromptInput input,
    std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
    std::mutex* encode_mutex = nullptr);

} // namespace executorch::extension::llm

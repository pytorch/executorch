/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <executorch/extension/audio/runtime/AudioModelDir.h>
#include <executorch/extension/audio/runtime/common/Program.h>

namespace executorch::extension::audio {

struct AsrInput {
  // Log-mel values from the model's own feature extractor, in row-major
  // [mel bins, frames] order.
  std::span<const float> mel;
  std::optional<std::string> language;
  std::span<const int64_t> decoder_prefix = {};
  std::optional<size_t> max_new_tokens;
};

enum class AsrStatus {
  kComplete,
  kTruncated,
};

struct AsrCapabilities {
  int64_t mel_bins;
  int64_t min_frames;
  int64_t max_frames;
  bool decoder_prefix = false;
  bool detects_language = false;
  std::vector<std::string> languages;
};

void check_input(const AsrInput& input, const AsrCapabilities& capabilities);

struct AsrResult {
  std::string text;
  // Includes the decoder prefix and any generated end-of-sequence token.
  std::vector<int64_t> token_ids;
  AsrStatus status;
};

// Not thread-safe.
class AsrSession {
 public:
  virtual ~AsrSession() = default;
  virtual AsrResult transcribe(const AsrInput& input) = 0;
};

class AsrModel {
 public:
  virtual ~AsrModel() = default;

  virtual AsrCapabilities capabilities() const = 0;

  // The session exclusively borrows a runner for the program used at load time.
  // Both the runner and the model must outlive the session.
  virtual std::unique_ptr<AsrSession> create_session(
      RunnerRef runner) const = 0;
};

std::unique_ptr<AsrModel> create_asr_model(
    const AudioModelFiles& files,
    ProgramRef program);

// The views have static lifetime.
std::vector<std::string_view> registered_asr_models();

} // namespace executorch::extension::audio

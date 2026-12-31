/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/asr/AsrModel.h>

#include <executorch/extension/audio/runtime/common/Choices.h>

#include <stdexcept>

namespace executorch::extension::audio {

// cppcheck-suppress unusedFunction
void check_input(const AsrInput& input, const AsrCapabilities& capabilities) {
  const auto size = static_cast<int64_t>(input.mel.size());
  const int64_t bins = capabilities.mel_bins;
  const int64_t min = capabilities.min_frames;
  const int64_t max = capabilities.max_frames;
  if (size % bins != 0 || size / bins < min || size / bins > max) {
    const std::string frames = min == max
        ? std::to_string(max)
        : std::to_string(min) + " to " + std::to_string(max);
    throw std::invalid_argument(
        "This model takes " + std::to_string(bins) + " mel bins by " + frames +
        " frames, got " + std::to_string(size) + " mel values");
  }
  if (input.max_new_tokens && *input.max_new_tokens == 0) {
    throw std::invalid_argument("The token limit must be positive");
  }
  if (!input.decoder_prefix.empty() && !capabilities.decoder_prefix) {
    throw std::invalid_argument("This model takes no decoder prefix");
  }
  if (input.language && !input.decoder_prefix.empty()) {
    throw std::invalid_argument(
        "Give either a language or a decoder prefix, not both");
  }
  check_choice("language", input.language, capabilities.languages);
}

} // namespace executorch::extension::audio

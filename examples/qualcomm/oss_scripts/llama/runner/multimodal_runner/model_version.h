/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <optional>
#include <string_view>

namespace example {

enum class Modality { kAudio, kVision };

enum class ModelVersion {
  kSmolvlm,
  kInternvl3,
  kGraniteSpeech,
  kLfm3Vl,
  kLfm3Omni,
  kLfm3Speech,
};

inline std::optional<ModelVersion> parse_model_version(std::string_view name) {
  if (name == "smolvlm") {
    return ModelVersion::kSmolvlm;
  }
  if (name == "internvl3") {
    return ModelVersion::kInternvl3;
  }
  if (name == "granite_speech") {
    return ModelVersion::kGraniteSpeech;
  }
  if (name == "lfm3") {
    return ModelVersion::kLfm3Vl;
  }
  if (name == "lfm3_omni") {
    return ModelVersion::kLfm3Omni;
  }
  if (name == "lfm3_speech") {
    return ModelVersion::kLfm3Speech;
  }
  return std::nullopt;
}

constexpr bool accepts_audio(ModelVersion version) {
  return version == ModelVersion::kGraniteSpeech ||
      version == ModelVersion::kLfm3Omni ||
      version == ModelVersion::kLfm3Speech;
}

constexpr bool accepts_vision(ModelVersion version) {
  return version != ModelVersion::kGraniteSpeech &&
      version != ModelVersion::kLfm3Speech;
}

constexpr bool is_lfm3(ModelVersion version) {
  return version == ModelVersion::kLfm3Vl ||
      version == ModelVersion::kLfm3Omni ||
      version == ModelVersion::kLfm3Speech;
}

} // namespace example

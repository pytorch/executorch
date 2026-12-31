/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/tts/TtsModel.h>

#include <executorch/extension/audio/runtime/models/phonon/PhononModel.h>
#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsModel.h>
#include <executorch/extension/audio/runtime/models/qwen3_tts/Qwen3TtsModel.h>
#include <executorch/extension/audio/runtime/models/supertonic/SupertonicModel.h>

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace executorch::extension::audio {
namespace {

struct ModelEntry {
  std::string_view name;
  std::unique_ptr<TtsModel> (*create)(const AudioModelFiles&, ProgramRef);
};

constexpr std::array kModels{
    ModelEntry{"phonon", &phonon::create_model},
    ModelEntry{"pocket_tts", &pocket_tts::create_model},
    ModelEntry{"qwen3_tts", &qwen3_tts::create_model},
    ModelEntry{"supertonic", &supertonic::create_model},
};

} // namespace

// cppcheck-suppress unusedFunction
std::unique_ptr<TtsModel> create_tts_model(
    const AudioModelFiles& files,
    ProgramRef program) {
  for (const ModelEntry& entry : kModels) {
    if (entry.name == files.contract.model) {
      try {
        return entry.create(files, program);
      } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string(entry.name) + ": " + error.what());
      }
    }
  }
  throw std::runtime_error("No TTS model named " + files.contract.model);
}

// cppcheck-suppress unusedFunction
std::vector<std::string_view> registered_tts_models() {
  std::vector<std::string_view> names;
  names.reserve(kModels.size());
  for (const ModelEntry& entry : kModels) {
    names.push_back(entry.name);
  }
  return names;
}

} // namespace executorch::extension::audio

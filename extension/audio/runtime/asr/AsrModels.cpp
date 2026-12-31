/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/asr/AsrModel.h>

#include <executorch/extension/audio/runtime/models/whisper/WhisperModel.h>

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace executorch::extension::audio {
namespace {

struct ModelEntry {
  std::string_view name;
  std::unique_ptr<AsrModel> (*create)(const AudioModelFiles&, ProgramRef);
};

constexpr std::array kModels{
    ModelEntry{"whisper", &whisper::create_model},
};

} // namespace

// cppcheck-suppress unusedFunction
std::unique_ptr<AsrModel> create_asr_model(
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
  throw std::runtime_error("No ASR model named " + files.contract.model);
}

// cppcheck-suppress unusedFunction
std::vector<std::string_view> registered_asr_models() {
  std::vector<std::string_view> names;
  names.reserve(kModels.size());
  for (const ModelEntry& entry : kModels) {
    names.push_back(entry.name);
  }
  return names;
}

} // namespace executorch::extension::audio

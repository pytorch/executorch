// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/tts/TtsModel.h>

#include <executorch/extension/audio/native/models/phonon/PhononModel.h>

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace executorch::extension::audio {
namespace {

struct ModelEntry {
  std::string_view name;
  std::unique_ptr<TtsModel> (*create)(const AudioModelDir&);
};

constexpr std::array kModels{
    ModelEntry{"phonon", &phonon::create_model},
};

} // namespace

std::unique_ptr<TtsModel> create_tts_model(const AudioModelDir& model_dir) {
  for (const ModelEntry& entry : kModels) {
    if (entry.name == model_dir.contract.model) {
      try {
        return entry.create(model_dir);
      } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string(entry.name) + ": " + error.what());
      }
    }
  }
  throw std::runtime_error("No TTS model named " + model_dir.contract.model);
}

} // namespace executorch::extension::audio

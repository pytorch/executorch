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
  // Null for a model without a .pte pathway.
  std::unique_ptr<TtsModel> (
      *create_for_program)(const AudioModelFiles&, const Program&) = nullptr;
};

constexpr std::array kModels{
    ModelEntry{"phonon", &phonon::create_model, &phonon::create_program_model},
};

const ModelEntry& find_model(const std::string& name) {
  for (const ModelEntry& entry : kModels) {
    if (entry.name == name) {
      return entry;
    }
  }
  throw std::runtime_error("No TTS model named " + name);
}

template <typename Create>
std::unique_ptr<TtsModel> create_named(const ModelEntry& entry, Create create) {
  try {
    return create();
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(std::string(entry.name) + ": " + error.what());
  }
}

} // namespace

std::unique_ptr<TtsModel> create_tts_model(const AudioModelDir& model_dir) {
  const ModelEntry& entry = find_model(model_dir.contract.model);
  return create_named(entry, [&] { return entry.create(model_dir); });
}

std::unique_ptr<TtsModel> create_tts_model(
    const AudioModelFiles& files,
    const Program& program) {
  const ModelEntry& entry = find_model(files.contract.model);
  if (!entry.create_for_program) {
    throw std::runtime_error(std::string(entry.name) + ": no .pte pathway");
  }
  return create_named(
      entry, [&] { return entry.create_for_program(files, program); });
}

} // namespace executorch::extension::audio

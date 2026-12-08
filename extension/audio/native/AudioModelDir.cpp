// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/AudioModelDir.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace executorch::extension::audio {
namespace {

namespace fs = std::filesystem;

template <typename Read>
auto require(const std::string& key, Read read) {
  try {
    if (auto value = read(key)) {
      return *value;
    }
  } catch (const std::runtime_error& error) {
    throw std::runtime_error("Package metadata " + key + ": " + error.what());
  }
  throw std::runtime_error("Package lacks metadata " + key);
}

// The one .ptn package in dir.
fs::path find_package(const fs::path& dir) {
  std::vector<std::string> names;
  for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".ptn") {
      names.push_back(entry.path().filename().string());
    }
  }
  std::sort(names.begin(), names.end());
  if (names.size() != 1) {
    std::string listed;
    for (const std::string& name : names) {
      listed += (listed.empty() ? " (" : ", ") + name;
    }
    throw std::runtime_error(
        dir.string() + " must hold exactly one .ptn package, not " +
        std::to_string(names.size()) + (listed.empty() ? "" : listed + ")"));
  }
  return dir / names.front();
}

} // namespace

std::optional<fs::path> AudioModelDir::asset(std::string_view name) const {
  fs::path path = dir / name;
  if (fs::is_regular_file(path)) {
    return path;
  }
  return std::nullopt;
}

AudioModelDir AudioModelDir::load(const std::string& dir) {
  ptn::Model model = ptn::Model::load_file(find_package(dir).string());
  AudioContract contract{
      require(
          "model",
          [&](const std::string& key) { return model.metadata_string(key); }),
      require(
          "sample_rate",
          [&](const std::string& key) { return model.metadata_int(key); }),
  };
  return {std::move(model), std::move(contract), dir};
}

} // namespace executorch::extension::audio

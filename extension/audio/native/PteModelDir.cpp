// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/PteModelDir.h>

#include <algorithm>
#include <filesystem>

#include <executorch/extension/audio/native/common/ModelIo.h>
#include <executorch/extension/audio/native/common/PteProgram.h>

namespace executorch::extension::audio {
namespace fs = std::filesystem;

bool PteModelDir::exists(const std::string& dir) {
  return std::ranges::any_of(
      fs::directory_iterator(dir), [](const auto& entry) {
        return entry.is_regular_file() && entry.path().extension() == ".pte";
      });
}

PteModelDir PteModelDir::load(const std::string& dir) {
  const fs::path package = find_package(dir, ".pte");
  auto program = std::make_shared<PteProgram>(package.string());
  AudioContract contract{
      package.stem().string(), require_int(*program, "sample_rate")};
  return {{std::move(contract), dir}, std::move(program)};
}

} // namespace executorch::extension::audio

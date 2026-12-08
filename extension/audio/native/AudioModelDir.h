// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include <executorch/backends/native/runtime/api/Model.h>

namespace executorch::extension::audio {

// What every audio model's package declares in its metadata.
struct AudioContract {
  std::string model;
  // Of the audio the model takes or produces.
  int64_t sample_rate = 0;
};

// A model directory, as an exporter writes it: one .ptn package, which holds
// the model and its contract, and the files the model uses beside it.
struct AudioModelDir {
  ptn::Model model;
  AudioContract contract;
  std::filesystem::path dir;
  // The file `name` in the directory; empty when it does not exist.
  std::optional<std::filesystem::path> asset(std::string_view name) const;

  // Throws std::runtime_error if `dir` does not hold exactly one .ptn, or the
  // package is invalid or lacks the contract.
  static AudioModelDir load(const std::string& dir);
};

} // namespace executorch::extension::audio

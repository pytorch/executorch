// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <memory>
#include <string>

#include <executorch/extension/audio/native/AudioModelDir.h>
#include <executorch/extension/audio/native/common/Program.h>

namespace executorch::extension::audio {

// A model directory containing one .pte and its assets. The program's file
// name without .pte names the model.
struct PteModelDir : AudioModelFiles {
  std::shared_ptr<Program> program;

  // Whether `dir` holds a .pte.
  static bool exists(const std::string& dir);

  // Throws std::runtime_error if `dir` does not hold exactly one .pte, or the
  // program does not load or lacks the contract.
  static PteModelDir load(const std::string& dir);
};

} // namespace executorch::extension::audio

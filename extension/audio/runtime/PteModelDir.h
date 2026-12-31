/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <system_error>

#include <executorch/extension/audio/runtime/AudioModelDir.h>
#include <executorch/extension/audio/runtime/common/Program.h>

namespace executorch::extension::audio {

struct PteModelDir : AudioModelFiles {
  std::shared_ptr<Program> program;

  // True if `dir` contains at least one regular .pte file.
  static bool exists(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code error;
    for (fs::directory_iterator it(dir, error), end; !error && it != end;
         it.increment(error)) {
      if (it->path().extension() == ".pte" && it->is_regular_file(error)) {
        return true;
      }
    }
    return false;
  }

  // Requires one .pte with a nonempty model string and positive sample_rate.
  static PteModelDir load(const std::string& dir);
};

} // namespace executorch::extension::audio

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include <executorch/backends/native/runtime/api/Model.h>

namespace executorch::extension::audio {

struct AudioContract {
  std::string model;
  int64_t sample_rate = 0;
};

std::filesystem::path find_package(
    const std::filesystem::path& dir,
    std::string_view extension);

struct AudioModelFiles {
  enum class Format { kPtn, kPte };

  AudioContract contract;
  std::filesystem::path dir;
  Format format;

  std::optional<std::filesystem::path> asset(std::string_view name) const;
};

struct AudioModelDir : AudioModelFiles {
  ptn::Model model;

  static AudioModelDir load(const std::string& dir);
};

} // namespace executorch::extension::audio

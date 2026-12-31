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
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <executorch/extension/audio/runtime/AudioModelDir.h>
#include <executorch/extension/audio/runtime/common/Program.h>

namespace executorch::extension::audio {

void run(
    RunnerRef runner,
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs);

void require(bool condition, const std::string& message);
void require_finite(std::span<const float> values, std::string_view name);
std::string shape_string(std::span<const int64_t> sizes);

std::filesystem::path require_asset(
    const AudioModelFiles& files,
    std::string_view name);

struct VoiceCatalog {
  std::filesystem::path dir;
  std::vector<std::string> languages;
  // Installed voices, the default first.
  std::vector<std::string> voices;
  std::map<std::string, std::string> missing_voices;
  std::map<std::string, std::string> files;

  const std::string& resolve(const std::optional<std::string>& voice) const;
  std::filesystem::path path(const std::string& voice) const;
};

VoiceCatalog load_voice_catalog(const AudioModelFiles& files);

int64_t require_int(ProgramRef model, const std::string& key);
int64_t
require_int(ProgramRef model, const std::string& key, int64_t min, int64_t max);
double require_double(ProgramRef model, const std::string& key);
double require_double(
    ProgramRef model,
    const std::string& key,
    double min,
    double max);
void require_method(ProgramRef model, std::string_view method);

void require_signature(
    ProgramRef model,
    std::string_view method,
    const std::vector<TensorSpec>& inputs,
    const std::vector<TensorSpec>& outputs);

bool has_signature(
    ProgramRef model,
    std::string_view method,
    const std::vector<TensorSpec>& inputs,
    const std::vector<TensorSpec>& outputs);

} // namespace executorch::extension::audio

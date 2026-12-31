/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <executorch/extension/audio/runtime/common/Program.h>

namespace executorch::extension::audio {

void run(
    RunnerRef runner,
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs);

void require(bool condition, const std::string& message);

// Metadata bounds are inclusive.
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

// Both signature checks compare lower bounds only when reported.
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

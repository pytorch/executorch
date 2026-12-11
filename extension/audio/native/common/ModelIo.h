// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <executorch/extension/audio/native/common/Program.h>

// Running methods and reading metadata of a model with plain buffers.
namespace executorch::extension::audio {

void run(
    RunnerRef runner,
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs);

// Throws std::runtime_error(message) unless condition holds.
void require(bool condition, const std::string& message);

// Throw std::runtime_error naming what the model lacks, or the key and value
// outside [min, max].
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

// Throws std::runtime_error naming the method, the tensor, and the expected
// and actual dtype and shape, if the model lacks the method or it differs.
void require_signature(
    ProgramRef model,
    std::string_view method,
    const std::vector<TensorSpec>& inputs,
    const std::vector<TensorSpec>& outputs);

// Whether the model has the method with exactly these tensors.
bool has_signature(
    ProgramRef model,
    std::string_view method,
    const std::vector<TensorSpec>& inputs,
    const std::vector<TensorSpec>& outputs);

} // namespace executorch::extension::audio

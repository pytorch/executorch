// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <executorch/backends/native/runtime/api/Model.h>
#include <executorch/backends/native/runtime/api/Session.h>

// Running methods and reading metadata of a ptn::Model with plain buffers.
namespace executorch::extension::audio {

// A contiguous tensor argument of a method; inputs are only read.
struct TensorArg {
  ptn::ScalarType dtype;
  std::vector<int64_t> sizes;
  void* data;
};

void run(
    ptn::Session& session,
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs);

// Throws std::runtime_error(message) unless condition holds.
void require(bool condition, const std::string& message);

// Throw std::runtime_error naming what the model lacks, or the key and value
// outside [min, max].
int64_t require_int(const ptn::Model& model, const std::string& key);
int64_t require_int(
    const ptn::Model& model,
    const std::string& key,
    int64_t min,
    int64_t max);
double require_double(const ptn::Model& model, const std::string& key);
double require_double(
    const ptn::Model& model,
    const std::string& key,
    double min,
    double max);
void require_method(const ptn::Model& model, std::string_view method);

// A tensor a method takes or returns: static, or dynamic between lower_bounds
// and sizes.
struct TensorSpec {
  ptn::ScalarType dtype;
  std::vector<int64_t> sizes;
  std::vector<int64_t> lower_bounds = {};
};

// Throws std::runtime_error naming the method, the tensor, and the expected
// and actual dtype and shape, if the model lacks the method or it differs.
void require_signature(
    const ptn::Model& model,
    std::string_view method,
    const std::vector<TensorSpec>& inputs,
    const std::vector<TensorSpec>& outputs);

} // namespace executorch::extension::audio

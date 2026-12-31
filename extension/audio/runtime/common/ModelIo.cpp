/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/ModelIo.h>

#include <algorithm>
#include <span>
#include <stdexcept>

namespace executorch::extension::audio {
namespace {

std::string describe(
    ptn::ScalarType dtype,
    std::span<const int64_t> sizes,
    std::span<const int64_t> lower_bounds) {
  const auto list = [](std::span<const int64_t> values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
      out += (i ? "," : "") + std::to_string(values[i]);
    }
    return out + "]";
  };
  std::string out = ptn::scalar_type_name(dtype) + list(sizes);
  return lower_bounds.empty() ? out : out + " from " + list(lower_bounds);
}

bool matches(const TensorShape& got, const TensorSpec& want) {
  return got.dtype == want.dtype && std::ranges::equal(got.sizes, want.sizes) &&
      (!got.lower_bounds ||
       std::ranges::equal(*got.lower_bounds, want.lower_bounds));
}

std::optional<std::string> tensors_mismatch(
    std::string_view method,
    const char* kind,
    const std::vector<TensorShape>& actual,
    const std::vector<TensorSpec>& expected) {
  if (actual.size() != expected.size()) {
    return std::string(method) + " has " + std::to_string(actual.size()) + " " +
        kind + "s, expected " + std::to_string(expected.size());
  }
  for (size_t i = 0; i < actual.size(); ++i) {
    const TensorShape& got = actual[i];
    const TensorSpec& want = expected[i];
    if (!got.dtype) {
      return std::string(method) + " " + kind + " " + std::to_string(i) +
          " is not a supported tensor";
    }
    if (!matches(got, want)) {
      return std::string(method) + " " + kind + " " + std::to_string(i) +
          ": expected " + describe(want.dtype, want.sizes, want.lower_bounds) +
          ", got " +
          describe(
                 *got.dtype,
                 got.sizes,
                 got.lower_bounds.value_or(std::vector<int64_t>{}));
    }
  }
  return std::nullopt;
}

std::optional<std::string> signature_mismatch(
    ProgramRef model,
    std::string_view method,
    const std::vector<TensorSpec>& inputs,
    const std::vector<TensorSpec>& outputs) {
  const std::optional<MethodSignature> actual = model.signature(method);
  if (!actual) {
    return "Package lacks the method " + std::string(method);
  }
  if (auto mismatch =
          tensors_mismatch(method, "input", actual->inputs, inputs)) {
    return mismatch;
  }
  return tensors_mismatch(method, "output", actual->outputs, outputs);
}

template <typename T>
T in_range(T value, const std::string& key, T min, T max) {
  require(
      value >= min && value <= max,
      "Package metadata " + key + " = " + std::to_string(value) +
          " is outside [" + std::to_string(min) + ", " + std::to_string(max) +
          "]");
  return value;
}

template <typename T>
T required(std::optional<T> value, const std::string& key) {
  if (!value) {
    throw std::runtime_error("Package lacks metadata " + key);
  }
  return std::move(*value);
}

} // namespace

void run(
    RunnerRef runner,
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs) {
  runner.run(method, inputs, outputs);
}

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

int64_t require_int(ProgramRef model, const std::string& key) {
  return required(model.metadata_int(key), key);
}

int64_t require_int(
    ProgramRef model,
    const std::string& key,
    int64_t min,
    int64_t max) {
  return in_range(require_int(model, key), key, min, max);
}

double require_double(ProgramRef model, const std::string& key) {
  return required(model.metadata_double(key), key);
}

double require_double(
    ProgramRef model,
    const std::string& key,
    double min,
    double max) {
  return in_range(require_double(model, key), key, min, max);
}

// cppcheck-suppress unusedFunction
void require_method(ProgramRef model, std::string_view method) {
  if (!model.signature(method)) {
    throw std::runtime_error("Package lacks the method " + std::string(method));
  }
}

// cppcheck-suppress unusedFunction
void require_signature(
    ProgramRef model,
    std::string_view method,
    const std::vector<TensorSpec>& inputs,
    const std::vector<TensorSpec>& outputs) {
  if (auto mismatch = signature_mismatch(model, method, inputs, outputs)) {
    throw std::runtime_error(*mismatch);
  }
}

// cppcheck-suppress unusedFunction
bool has_signature(
    ProgramRef model,
    std::string_view method,
    const std::vector<TensorSpec>& inputs,
    const std::vector<TensorSpec>& outputs) {
  return !signature_mismatch(model, method, inputs, outputs);
}

} // namespace executorch::extension::audio

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/ModelIo.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string_view>

#include <nlohmann/json.hpp>

namespace executorch::extension::audio {
namespace {

bool is_ascii_alnum(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
      (c >= '0' && c <= '9');
}

bool valid_catalog_token(std::string_view value, size_t max_len, bool dot) {
  if (value.empty() || value.size() > max_len || !is_ascii_alnum(value[0])) {
    return false;
  }
  return std::ranges::all_of(value.substr(1), [dot](char c) {
    return is_ascii_alnum(c) || c == '_' || c == '-' || (dot && c == '.');
  });
}

std::string describe(
    ptn::ScalarType dtype,
    std::span<const int64_t> sizes,
    std::span<const int64_t> lower_bounds) {
  std::string out = ptn::scalar_type_name(dtype) + shape_string(sizes);
  return lower_bounds.empty() ? out
                              : out + " from " + shape_string(lower_bounds);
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

void require_finite(std::span<const float> values, std::string_view name) {
  require(
      std::ranges::all_of(
          values, [](float value) { return std::isfinite(value); }),
      std::string(name) + " contains non-finite values");
}

std::string shape_string(std::span<const int64_t> sizes) {
  std::string out = "[";
  for (size_t i = 0; i < sizes.size(); ++i) {
    out += (i ? "," : "") + std::to_string(sizes[i]);
  }
  return out + "]";
}

std::filesystem::path require_asset(
    const AudioModelFiles& files,
    std::string_view name) {
  const auto path = files.asset(name);
  if (!path) {
    throw std::runtime_error("Missing model asset " + std::string(name));
  }
  return *path;
}

const std::string& VoiceCatalog::resolve(
    const std::optional<std::string>& voice) const {
  require(!voices.empty(), "Voice catalog has no installed voices");
  if (!voice) {
    return voices.front();
  }
  const auto it = std::ranges::find(voices, *voice);
  if (it == voices.end()) {
    throw std::invalid_argument("Unknown voice \"" + *voice + "\"");
  }
  return *it;
}

std::filesystem::path VoiceCatalog::path(const std::string& voice) const {
  const auto it = files.find(voice);
  require(it != files.end(), "Unknown voice \"" + voice + "\"");
  const auto result = dir / it->second;
  require(
      std::filesystem::is_regular_file(result),
      "Missing voice file " + result.string());
  return result;
}

VoiceCatalog load_voice_catalog(const AudioModelFiles& files) {
  const auto path = require_asset(files, "voices.json");
  require(
      std::filesystem::file_size(path) <= (1 << 20),
      path.string() + ": voice catalog exceeds 1 MiB");
  VoiceCatalog catalog{.dir = files.dir};
  try {
    std::ifstream input(path);
    const auto data = nlohmann::json::parse(input);
    catalog.languages = data.at("languages").get<std::vector<std::string>>();
    for (const auto& voice : data.at("voices")) {
      const auto name = voice.at("name").get<std::string>();
      const auto file = voice.at("file").get<std::string>();
      require(
          valid_catalog_token(name, 128, /*dot=*/false) &&
              catalog.files.emplace(name, file).second,
          path.string() + ": invalid or duplicate voice: " + name);
      require(
          valid_catalog_token(file, 255, /*dot=*/true),
          path.string() + ": invalid voice file: " + file);
      if (files.asset(file)) {
        catalog.voices.push_back(name);
      } else {
        catalog.missing_voices.emplace(name, file);
      }
    }
  } catch (const nlohmann::json::exception& error) {
    throw std::runtime_error(
        path.string() +
        ": expected languages and named voice files: " + error.what());
  }
  require(
      !catalog.voices.empty(),
      path.string() + ": none of the listed voice files are in the package");
  return catalog;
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

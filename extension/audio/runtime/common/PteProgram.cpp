/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/PteProgram.h>

#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>

#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/extension/tensor/tensor.h>

namespace executorch::extension::audio {
namespace {

using executorch::aten::SizesType;
using executorch::runtime::EValue;

constexpr std::optional<ptn::ScalarType> native_type(aten::ScalarType dtype) {
#define CONVERT_SCALAR_TYPE(cpp_type, name, id) \
  if (dtype == aten::ScalarType::name) {        \
    return ptn::ScalarType::name;               \
  }
  PTN_FORALL_SCALAR_TYPES(CONVERT_SCALAR_TYPE)
#undef CONVERT_SCALAR_TYPE
  return std::nullopt;
}

constexpr aten::ScalarType aten_type(ptn::ScalarType dtype) {
  switch (dtype) {
#define CONVERT_SCALAR_TYPE(cpp_type, name, id) \
  case ptn::ScalarType::name:                   \
    return aten::ScalarType::name;
    PTN_FORALL_SCALAR_TYPES(CONVERT_SCALAR_TYPE)
#undef CONVERT_SCALAR_TYPE
  }
  throw std::runtime_error("Unsupported scalar type");
}

static_assert(native_type(aten::ScalarType::UInt16) == ptn::ScalarType::UInt16);
static_assert(aten_type(ptn::ScalarType::UInt16) == aten::ScalarType::UInt16);

template <typename T>
T unwrap(runtime::Result<T> result, const std::string& what) {
  if (!result.ok()) {
    throw std::runtime_error(
        what + " failed: " + runtime::to_string(result.error()));
  }
  return std::move(result.get());
}

int64_t numel(const std::vector<int64_t>& sizes) {
  return std::accumulate(
      sizes.begin(), sizes.end(), int64_t{1}, std::multiplies<>());
}

TensorShape shape_of(runtime::Result<runtime::TensorInfo> result) {
  if (!result.ok()) {
    return {};
  }
  const auto& info = result.get();
  return {
      native_type(info.scalar_type()),
      {info.sizes().begin(), info.sizes().end()},
      std::nullopt};
}

} // namespace

PteProgram::PteProgram(
    const std::string& path,
    std::vector<std::string> data_files,
    bool share_memory_arenas)
    : module_(
          path,
          std::move(data_files),
          Module::LoadMode::Mmap,
          nullptr,
          nullptr,
          nullptr,
          share_memory_arenas) {
  if (const auto error = module_.load(); error != runtime::Error::Ok) {
    throw std::runtime_error(
        "Could not load " + path + ": " + runtime::to_string(error));
  }
  methods_ = unwrap(module_.method_names(), "Listing the methods of " + path);
}

std::optional<std::vector<EValue>> PteProgram::constant(
    std::string_view key) const {
  if (!methods_.contains(std::string(key))) {
    return std::nullopt;
  }
  return unwrap(module_.execute(std::string(key)), std::string(key));
}

std::string PteProgram::model_name() const {
  const auto values = constant("model");
  if (!values) {
    throw std::runtime_error("Package lacks metadata model");
  }
  if (values->size() != 1 || !values->front().isString() ||
      values->front().toString().empty()) {
    throw std::runtime_error(
        "Package metadata model must be a nonempty string");
  }
  return std::string(values->front().toString());
}

std::optional<int64_t> PteProgram::metadata_int(std::string_view key) const {
  const auto values = constant(key);
  if (!values) {
    return std::nullopt;
  }
  if (values->size() != 1 || !values->front().isInt()) {
    throw std::runtime_error(
        "Package metadata " + std::string(key) + " is not an integer");
  }
  return values->front().toInt();
}

std::optional<double> PteProgram::metadata_double(std::string_view key) const {
  const auto values = constant(key);
  if (!values) {
    return std::nullopt;
  }
  if (values->size() == 1 && values->front().isDouble()) {
    return values->front().toDouble();
  }
  if (values->size() == 1 && values->front().isInt()) {
    return static_cast<double>(values->front().toInt());
  }
  throw std::runtime_error(
      "Package metadata " + std::string(key) + " is not a number");
}

std::optional<MethodSignature> PteProgram::signature(
    std::string_view method) const {
  if (!methods_.contains(std::string(method))) {
    return std::nullopt;
  }
  const std::string name(method);
  const auto meta = unwrap(module_.method_meta(name), name + " metadata");
  MethodSignature signature;
  signature.inputs.reserve(meta.num_inputs());
  for (size_t i = 0; i < meta.num_inputs(); ++i) {
    signature.inputs.push_back(shape_of(meta.input_tensor_meta(i)));
  }
  signature.outputs.reserve(meta.num_outputs());
  for (size_t i = 0; i < meta.num_outputs(); ++i) {
    signature.outputs.push_back(shape_of(meta.output_tensor_meta(i)));
  }
  return signature;
}

void PteProgram::run(
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs) {
  const std::string name(method);
  std::vector<TensorPtr> tensors;
  tensors.reserve(inputs.size());
  for (const TensorArg& arg : inputs) {
    tensors.push_back(from_blob(
        arg.data,
        std::vector<SizesType>(arg.sizes.begin(), arg.sizes.end()),
        aten_type(arg.dtype)));
  }
  const std::vector<EValue> results = unwrap(
      module_.execute(
          name, std::vector<EValue>(tensors.begin(), tensors.end())),
      name);
  if (results.size() != outputs.size()) {
    throw std::runtime_error(
        name + " returned " + std::to_string(results.size()) +
        " outputs, expected " + std::to_string(outputs.size()));
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    const TensorArg& want = outputs[i];
    if (!results[i].isTensor() ||
        results[i].toTensor().scalar_type() != aten_type(want.dtype) ||
        results[i].toTensor().numel() != numel(want.sizes)) {
      throw std::runtime_error(
          name + " output " + std::to_string(i) +
          " is not the expected tensor");
    }
    std::memcpy(
        want.data,
        results[i].toTensor().const_data_ptr(),
        results[i].toTensor().nbytes());
  }
}

} // namespace executorch::extension::audio

// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/common/PteProgram.h>

#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>

#include <executorch/extension/tensor/tensor.h>

namespace executorch::extension::audio {
namespace {

using executorch::aten::SizesType;
using executorch::runtime::EValue;

// ExecuTorch and ptn number scalar types alike.
static_assert(
    static_cast<int8_t>(executorch::aten::ScalarType::Float) ==
    static_cast<int8_t>(ptn::ScalarType::Float));
static_assert(
    static_cast<int8_t>(executorch::aten::ScalarType::Long) ==
    static_cast<int8_t>(ptn::ScalarType::Long));

ptn::ScalarType to_ptn(executorch::aten::ScalarType dtype) {
  return static_cast<ptn::ScalarType>(static_cast<int8_t>(dtype));
}

executorch::aten::ScalarType to_executorch(ptn::ScalarType dtype) {
  return static_cast<executorch::aten::ScalarType>(static_cast<int8_t>(dtype));
}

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

TensorShape shape_of(const runtime::TensorInfo& info) {
  return {
      to_ptn(info.scalar_type()),
      {info.sizes().begin(), info.sizes().end()},
      std::nullopt};
}

} // namespace

PteProgram::PteProgram(const std::string& path)
    : module_(path, Module::LoadMode::Mmap) {
  if (module_.load() != runtime::Error::Ok) {
    throw std::runtime_error("Could not load " + path);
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
  for (size_t i = 0; i < meta.num_inputs(); ++i) {
    signature.inputs.push_back(shape_of(unwrap(
        meta.input_tensor_meta(i), name + " input " + std::to_string(i))));
  }
  for (size_t i = 0; i < meta.num_outputs(); ++i) {
    signature.outputs.push_back(shape_of(unwrap(
        meta.output_tensor_meta(i), name + " output " + std::to_string(i))));
  }
  return signature;
}

void PteProgram::run(
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs) {
  const std::string name(method);
  std::vector<TensorPtr> tensors;
  for (const TensorArg& arg : inputs) {
    tensors.push_back(from_blob(
        arg.data,
        std::vector<SizesType>(arg.sizes.begin(), arg.sizes.end()),
        to_executorch(arg.dtype)));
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
        results[i].toTensor().scalar_type() != to_executorch(want.dtype) ||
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

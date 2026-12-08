// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/common/ModelIo.h>

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace executorch::extension::audio {
namespace {

std::vector<int64_t> contiguous_strides(const std::vector<int64_t>& sizes) {
  std::vector<int64_t> strides(sizes.size());
  int64_t stride = 1;
  for (size_t i = sizes.size(); i-- > 0;) {
    strides[i] = stride;
    stride *= sizes[i];
  }
  return strides;
}

size_t nbytes(const TensorArg& arg) {
  return static_cast<size_t>(std::accumulate(
             arg.sizes.begin(),
             arg.sizes.end(),
             int64_t{1},
             std::multiplies<>())) *
      ptn::element_size(arg.dtype);
}

// e.g. "Float[1,16,4] from [1,1,4]".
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

void require_tensors(
    std::string_view method,
    const char* kind,
    const std::vector<ptn::TensorInfo>& actual,
    const std::vector<TensorSpec>& expected) {
  require(
      actual.size() == expected.size(),
      std::string(method) + " has " + std::to_string(actual.size()) + " " +
          kind + "s, expected " + std::to_string(expected.size()));
  for (size_t i = 0; i < actual.size(); ++i) {
    const ptn::TensorInfo& got = actual[i];
    const TensorSpec& want = expected[i];
    require(
        got.dtype() == want.dtype && std::ranges::equal(got.sizes(), want.sizes) &&
            std::ranges::equal(got.lower_bounds(), want.lower_bounds),
        std::string(method) + " " + kind + " " + std::to_string(i) +
            ": expected " +
            describe(want.dtype, want.sizes, want.lower_bounds) + ", got " +
            describe(got.dtype(), got.sizes(), got.lower_bounds()));
  }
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
    ptn::Session& session,
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs) {
  std::vector<std::vector<int64_t>> strides;
  strides.reserve(inputs.size() + outputs.size());
  std::vector<ptn::ConstTensorView> in;
  for (const TensorArg& arg : inputs) {
    in.emplace_back(
        arg.dtype,
        arg.sizes,
        strides.emplace_back(contiguous_strides(arg.sizes)),
        arg.data,
        nbytes(arg));
  }
  std::vector<ptn::MutableTensorView> out;
  for (const TensorArg& arg : outputs) {
    out.emplace_back(
        arg.dtype,
        arg.sizes,
        strides.emplace_back(contiguous_strides(arg.sizes)),
        arg.data,
        nbytes(arg));
  }
  session.run(method, in, out);
}

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

int64_t require_int(const ptn::Model& model, const std::string& key) {
  return required(model.metadata_int(key), key);
}

int64_t require_int(
    const ptn::Model& model,
    const std::string& key,
    int64_t min,
    int64_t max) {
  return in_range(require_int(model, key), key, min, max);
}

double require_double(const ptn::Model& model, const std::string& key) {
  return required(model.metadata_double(key), key);
}

double require_double(
    const ptn::Model& model,
    const std::string& key,
    double min,
    double max) {
  return in_range(require_double(model, key), key, min, max);
}

void require_method(const ptn::Model& model, std::string_view method) {
  const auto& names = model.method_names();
  if (std::find(names.begin(), names.end(), method) == names.end()) {
    throw std::runtime_error("Package lacks the method " + std::string(method));
  }
}

void require_signature(
    const ptn::Model& model,
    std::string_view method,
    const std::vector<TensorSpec>& inputs,
    const std::vector<TensorSpec>& outputs) {
  require_method(model, method);
  const ptn::MethodInfo info = model.method_info(method);
  require_tensors(method, "input", info.inputs(), inputs);
  require_tensors(method, "output", info.outputs(), outputs);
}

} // namespace executorch::extension::audio

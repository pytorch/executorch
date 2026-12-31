/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/Tensors.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include <executorch/extension/audio/runtime/common/ModelIo.h>

namespace executorch::extension::audio {
namespace {

uint16_t read_u16_le(const unsigned char* p) {
  return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

float half_to_float(uint16_t h) {
  const uint32_t sign = (h & 0x8000u) << 16;
  const int exponent = (h >> 10) & 0x1f;
  const uint32_t mantissa = h & 0x3ffu;
  float magnitude;
  if (exponent == 0) {
    magnitude = std::ldexp(static_cast<float>(mantissa), -24);
  } else if (exponent == 31) {
    magnitude = mantissa ? NAN : INFINITY;
  } else {
    magnitude =
        std::ldexp(static_cast<float>(mantissa | 0x400u), exponent - 25);
  }
  uint32_t bits;
  std::memcpy(&bits, &magnitude, 4);
  bits |= sign;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}

float bfloat16_to_float(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}

} // namespace

std::vector<float> to_floats(const ptn::OwnedTensor& tensor) {
  const unsigned char* data = tensor.data.data();
  if (tensor.dtype == ptn::kFloat) {
    std::vector<float> values(tensor.data.size() / sizeof(float));
    std::memcpy(values.data(), data, values.size() * sizeof(float));
    return values;
  }
  if (tensor.dtype != ptn::kHalf && tensor.dtype != ptn::kBFloat16) {
    throw std::runtime_error("Expected an F32, F16 or BF16 tensor");
  }
  std::vector<float> values(tensor.data.size() / 2);
  for (size_t k = 0; k < values.size(); ++k) {
    const uint16_t bits = read_u16_le(data + 2 * k);
    values[k] = tensor.dtype == ptn::kHalf ? half_to_float(bits)
                                           : bfloat16_to_float(bits);
  }
  return values;
}

std::vector<float> load_f32_tensor(
    const std::filesystem::path& path,
    std::string_view key,
    const std::vector<int64_t>& shape) {
  const auto file = path.string();
  const auto tensor = ptn::load_safetensor(file, std::string(key));
  require(
      tensor.dtype == ptn::kFloat && tensor.sizes == shape,
      file + ": " + std::string(key) + " must be F32 " + shape_string(shape) +
          ", got " + ptn::scalar_type_name(tensor.dtype) + " " +
          shape_string(tensor.sizes));
  auto values = to_floats(tensor);
  require_finite(values, file + ": " + std::string(key));
  return values;
}

} // namespace executorch::extension::audio

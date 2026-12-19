/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/runtime/kernel/kernel_includes.h>
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <limits>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using Scalar = executorch::aten::Scalar;
using ScalarType = executorch::aten::ScalarType;

namespace {

template <typename INPUT_T, typename OUTPUT_T>
OUTPUT_T quantize_val(
    double scale,
    int64_t zero_point,
    INPUT_T value,
    int64_t quant_min,
    int64_t quant_max) {
  const float scale_f = static_cast<float>(scale);
  const float inv_scale = scale_f == 0.0f
      ? std::copysign(std::numeric_limits<float>::infinity(), scale_f)
      : 1.0f / scale_f;
  const float scaled_value = static_cast<float>(inv_scale * value);
  // Map NaN to the zero point and clamp infinities before integer conversion.
  // Double precision keeps int32 bounds exactly representable while clamping.
  const double qvalue = std::isnan(scaled_value)
      ? static_cast<double>(zero_point)
      : static_cast<double>(zero_point) +
          static_cast<double>(std::nearbyint(scaled_value));
  const double clamped_value = std::min(
      static_cast<double>(quant_max),
      std::max(static_cast<double>(quant_min), qvalue));
  return static_cast<OUTPUT_T>(clamped_value);
}

template <typename INPUT_T, typename OUTPUT_T>
OUTPUT_T dequantize_val(double scale, int64_t zero_point, INPUT_T value) {
  return static_cast<OUTPUT_T>(
      (static_cast<double>(value) - static_cast<double>(zero_point)) * scale);
}

/**
 * Perform element wise addition of the input tensors into out.
 * Should be numerically equivalent to Dq -> fp add -> Q
 */
template <class CTYPE>
void add_tensors(
    const Tensor& a,
    float a_scale,
    int32_t a_zero_point,
    const Tensor& b,
    float b_scale,
    int32_t b_zero_point,
    Tensor& out,
    float out_scale,
    int64_t out_zero_point,
    int64_t out_quant_min,
    int64_t out_quant_max) {
  const size_t n = a.numel();

  const auto data_a = a.const_data_ptr<CTYPE>();
  const auto data_b = b.const_data_ptr<CTYPE>();
  auto data_out = out.mutable_data_ptr<CTYPE>();

  for (size_t i = 0; i < n; ++i) {
    // Dq -> fp add -> Q. Can be optimized further
    const auto dqa = dequantize_val<CTYPE, float>(
        static_cast<double>(a_scale), a_zero_point, data_a[i]);
    const auto dqb = dequantize_val<CTYPE, float>(
        static_cast<double>(b_scale), b_zero_point, data_b[i]);
    const auto accumulate = dqa + dqb;

    data_out[i] = quantize_val<float, CTYPE>(
        static_cast<double>(out_scale),
        out_zero_point,
        accumulate,
        out_quant_min,
        out_quant_max);
  }
}

} // namespace

/**
 * Perform element wise addition of the input tensors into out. Should be
 * numerically equivalent to Dq -> fp add -> Q
 *
 * PREREQ: a and b should be the same shape, quant_min and max should be in
 * range [-128,127] for Char and [0,255] for other dtypes. a and b and out
 * should be the same dtype.
 */
Tensor& quantized_add_out(
    const Tensor& a,
    double a_scale_d,
    int64_t a_zero_point_l,
    int64_t a_quant_min,
    int64_t a_quant_max,
    const Tensor& b,
    double b_scale_d,
    int64_t b_zero_point_l,
    int64_t b_quant_min,
    int64_t b_quant_max,
    double out_scale_d,
    int64_t out_zero_point_l,
    int64_t out_quant_min,
    int64_t out_quant_max,
    Tensor& out) {
  ET_CHECK_SAME_SHAPE_AND_DTYPE3(a, b, out);
  const int64_t quant_min_lower_bound = a.scalar_type() == ScalarType::Char
      ? static_cast<int64_t>(std::numeric_limits<int8_t>::min())
      : 0;
  const int64_t quant_max_upper_bound = a.scalar_type() == ScalarType::Char
      ? static_cast<int64_t>(std::numeric_limits<int8_t>::max())
      : 255;
  ET_CHECK_MSG(
      a_quant_min >= quant_min_lower_bound &&
          a_quant_max <= quant_max_upper_bound && a_quant_min <= a_quant_max,
      "invalid quant_min: %" PRId64 " or quant_max: %" PRId64
      " for input tensor a. Min should be <= max and both should be in bounds [%" PRId64
      ",%" PRId64 "]",
      a_quant_min,
      a_quant_max,
      quant_min_lower_bound,
      quant_max_upper_bound);
  ET_CHECK_MSG(
      b_quant_min >= quant_min_lower_bound &&
          b_quant_max <= quant_max_upper_bound && b_quant_min <= b_quant_max,
      "invalid quant_min: %" PRId64 " or quant_max: %" PRId64
      " for input tensor b. Min should be <= max and both should be in bounds [%" PRId64
      ",%" PRId64 "]",
      b_quant_min,
      b_quant_max,
      quant_min_lower_bound,
      quant_max_upper_bound);
  ET_CHECK_MSG(
      out_quant_min >= quant_min_lower_bound &&
          out_quant_max <= quant_max_upper_bound &&
          out_quant_min <= out_quant_max,
      "invalid quant_min: %" PRId64 " or quant_max: %" PRId64
      " for output tensor. Min should be <= max and both should be in bounds [%" PRId64
      ",%" PRId64 "]",
      out_quant_min,
      out_quant_max,
      quant_min_lower_bound,
      quant_max_upper_bound);

  // downsize to maintain numerical consistency with fbgemm and
  // dequantize_per_tensor_out
  float a_scale = static_cast<float>(a_scale_d);
  float b_scale = static_cast<float>(b_scale_d);
  float out_scale = static_cast<float>(out_scale_d);

  int32_t a_zero_point = static_cast<int32_t>(a_zero_point_l);
  int32_t b_zero_point = static_cast<int32_t>(b_zero_point_l);

#define ADD_TENSORS(ctype, dtype) \
  case ScalarType::dtype:         \
    add_tensors<ctype>(           \
        a,                        \
        a_scale,                  \
        a_zero_point,             \
        b,                        \
        b_scale,                  \
        b_zero_point,             \
        out,                      \
        out_scale,                \
        out_zero_point_l,         \
        out_quant_min,            \
        out_quant_max);           \
    break;

  switch (a.scalar_type()) {
    ET_FORALL_INT_TYPES(ADD_TENSORS)
    default:
      ET_CHECK_MSG(
          false,
          "Unhandled dtype %" PRId8,
          static_cast<int8_t>(a.scalar_type()));
  }

#undef ADD_TENSORS

  return out;
}

Tensor& quantized_add_out(
    KernelRuntimeContext& context,
    const Tensor& a,
    double a_scale,
    int64_t a_zero_point,
    int64_t a_quant_min,
    int64_t a_quant_max,
    const Tensor& b,
    double b_scale,
    int64_t b_zero_point,
    int64_t b_quant_min,
    int64_t b_quant_max,
    double out_scale,
    int64_t out_zero_point,
    int64_t out_quant_min,
    int64_t out_quant_max,
    Tensor& out) {
  // TODO(larryliu): Add a context arg to the real op function and remove this
  // wrapper
  (void)context;
  return quantized_add_out(
      a,
      a_scale,
      a_zero_point,
      a_quant_min,
      a_quant_max,
      b,
      b_scale,
      b_zero_point,
      b_quant_min,
      b_quant_max,
      out_scale,
      out_zero_point,
      out_quant_min,
      out_quant_max,
      out);
}

} // namespace native
} // namespace executor
} // namespace torch

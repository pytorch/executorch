/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/vec_ops.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/kernel/thread_parallel_interface.h>
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <tuple>
/**
 * For an input tensor, use the scale and zero_point arguments to quantize it.
 */
namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using Scalar = executorch::aten::Scalar;
using ScalarType = executorch::aten::ScalarType;

namespace {

constexpr float SMALL_SCALE_THRESHOLD = 6.1e-5f;

/**
 * Returns whether the parameters are valid.
 */
bool check_quantize_per_tensor_args(
    const Tensor& input,
    int64_t qmin,
    int64_t qmax,
    ScalarType dtype,
    Tensor& scale_out,
    Tensor& zero_point_out,
    bool is_per_token = false) {
  (void)dtype;
  ET_CHECK_OR_RETURN_FALSE(
      qmin < qmax,
      "qmin should be less than qmax, but received min: %" PRId64
      ", max %" PRId64,
      qmin,
      qmax);
  ET_CHECK_OR_RETURN_FALSE(
      input.scalar_type() == ScalarType::Float ||
          input.scalar_type() == ScalarType::Half ||
          input.scalar_type() == ScalarType::BFloat16,
      "Expected input to be Float, Half or BFloat16 tensor received: %" PRId8,
      static_cast<int8_t>(input.scalar_type()));
  ET_CHECK_OR_RETURN_FALSE(
      scale_out.scalar_type() == ScalarType::Double,
      "Expected scale to be Double tensor received: %" PRId8,
      static_cast<int8_t>(scale_out.scalar_type()));
  ET_CHECK_OR_RETURN_FALSE(
      zero_point_out.scalar_type() == ScalarType::Long,
      "Expected scale to be Long tensor received: %" PRId8,
      static_cast<int8_t>(zero_point_out.scalar_type()));

  if (is_per_token) {
    ET_CHECK_OR_RETURN_FALSE(
        input.size(input.dim() - 1) > 0, "Expected tokens to be non-empty");
    for (auto i = 0; i < input.dim() - 1; i++) {
      ET_CHECK_OR_RETURN_FALSE(
          scale_out.size(i) == input.size(i),
          "Exepcted scale to have the same number of elements at dimentions %d got %zd",
          i,
          scale_out.size(i));
      ET_CHECK_OR_RETURN_FALSE(
          zero_point_out.size(i) == input.size(i),
          "Exepcted zero pont to have the same number of elements at dimentions %d got %zd",
          i,
          zero_point_out.size(i));
    }
    ET_CHECK_OR_RETURN_FALSE(
        scale_out.size(input.dim() - 1) == 1,
        "Exepcted scale to have only one element at dimentions %zd but got %zd",
        input.dim() - 1,
        scale_out.size(input.dim() - 1));
    ET_CHECK_OR_RETURN_FALSE(
        zero_point_out.size(input.dim() - 1) == 1,
        "Exepcted zero point to have only one element at dimentions %zd but got %zd",
        input.dim() - 1,
        zero_point_out.size(input.dim() - 1));
  } else {
    ET_CHECK_OR_RETURN_FALSE(
        input.numel() > 0, "Expected input to be non-empty");
    ET_CHECK_OR_RETURN_FALSE(
        scale_out.numel() == 1,
        "Exepcted scale to only have one element received: %zd",
        ssize_t(scale_out.numel()));
    ET_CHECK_OR_RETURN_FALSE(
        zero_point_out.numel() == 1,
        "Exepcted zero_point to only have one element received: %zd",
        ssize_t(zero_point_out.numel()));
  }
  return true;
}

template <typename CTYPE>
void minmax(const CTYPE* x, size_t size, float* min, float* max) {
  *min = static_cast<float>(x[0]);
  *max = *min;
  for (size_t i = 1; i < size; ++i) {
    *min = std::min(*min, static_cast<float>(x[i]));
    *max = std::max(*max, static_cast<float>(x[i]));
  }
}

/**
 * Finds the minimum and the maximum of `size` input values from `offset` on.
 */
void input_minmax(
    const Tensor& input,
    size_t offset,
    size_t size,
    float* min,
    float* max) {
  if (input.scalar_type() == ScalarType::Half) {
    minmax(
        input.const_data_ptr<executorch::aten::Half>() + offset,
        size,
        min,
        max);
  } else if (input.scalar_type() == ScalarType::BFloat16) {
    minmax(
        input.const_data_ptr<executorch::aten::BFloat16>() + offset,
        size,
        min,
        max);
  } else {
    torch::executor::vec_minmaxf(
        input.const_data_ptr<float>() + offset, size, min, max);
  }
}

void calculate_scale_and_zero_point(
    float min,
    float max,
    int32_t qmin,
    int32_t qmax,
    double& scale,
    int32_t& zero_point) {
  // We extend the [min, max] interval to ensure that it contains 0.
  // Otherwise, we would not meet the requirement that 0 be an exactly
  // representable value.
  min = std::min(min, 0.f);
  max = std::max(max, 0.f);

  // Use double precision for intermediate computation but use single precision
  // in final number to reflect the actual number used during quantization.
  scale = (static_cast<double>(max) - static_cast<double>(min)) / (qmax - qmin);
  // If scale is 0 or too small so its reciprocal is infinity, we arbitrary
  // adjust the scale to 0.1 . We want to avoid scale's reciprocal being
  // infinity because some of fbgemm code pre-computes scale's reciprocal to do
  // multiplication instead of division in the time critical part of code.
  if (float(scale) == 0.0f || std::isinf(1.0f / float(scale))) {
    scale = 0.1;
  }
  // The scale is NaN when the first value is NaN. The callers report it.
  if (!(scale > 0)) {
    zero_point = 0;
    return;
  }

  // Cut off small scale
  if (scale < static_cast<double>(SMALL_SCALE_THRESHOLD)) {
    float org_scale = scale;
    scale = static_cast<double>(SMALL_SCALE_THRESHOLD);
    // Adjust the min and max based on the new scale
    if (min == 0.0f) {
      max = SMALL_SCALE_THRESHOLD * (qmax - qmin);
    } else if (max == 0.0f) {
      min = -SMALL_SCALE_THRESHOLD * (qmax - qmin);
    } else {
      float amplifier = SMALL_SCALE_THRESHOLD / org_scale;
      min *= amplifier;
      max *= amplifier;
    }
  }

  // Zero-point computation.
  // First the initial floating-point computation. The zero-point can be
  // determined from solving an affine equation for any known pair
  // (real value, corresponding quantized value).
  // We know two such pairs: (rmin, qmin) and (rmax, qmax).
  // The arithmetic error on the zero point computed from either pair
  // will be roughly machine_epsilon * (sum of absolute values of terms)
  // so we want to use the variant that adds the smaller terms.
  double zero_point_from_min = qmin - static_cast<double>(min) / scale;
  double zero_point_from_max = qmax - static_cast<double>(max) / scale;
  double zero_point_from_min_error =
      std::abs(qmin) - std::abs(static_cast<double>(min) / scale);
  double zero_point_from_max_error =
      std::abs(qmax) - std::abs(static_cast<double>(max) / scale);
  double initial_zero_point =
      zero_point_from_min_error < zero_point_from_max_error
      ? zero_point_from_min
      : zero_point_from_max;

  // Now we need to nudge the zero point to be an integer
  // (our zero points are integer, and this is motivated by the requirement
  // to be able to represent the real value "0" exactly as a quantized value,
  // which is required in multiple places, for example in Im2col with zero
  // padding).
  int32_t nudged_zero_point = 0;
  if (initial_zero_point < qmin) {
    nudged_zero_point = qmin;
  } else if (initial_zero_point > qmax) {
    nudged_zero_point = qmax;
  } else {
    nudged_zero_point = nearbyint(static_cast<float>(initial_zero_point));
  }
  zero_point = nudged_zero_point;
  return;
}

bool choose_qparams(
    const Tensor& input,
    int32_t qmin,
    int32_t qmax,
    Tensor& scale_out,
    Tensor& zero_point_out) {
  // Compute x_min, x_max and q_params (scale, zero_point)
  float min;
  float max;
  input_minmax(input, 0, input.numel(), &min, &max);

  double scale;
  int32_t zero_point;
  calculate_scale_and_zero_point(min, max, qmin, qmax, scale, zero_point);
  ET_CHECK_OR_RETURN_FALSE(scale > 0, "quantization scale should be > 0");

  scale_out.mutable_data_ptr<double>()[0] = scale;
  zero_point_out.mutable_data_ptr<int64_t>()[0] = zero_point;
  return true;
}

bool choose_qparams_per_token(
    const Tensor& input,
    int32_t qmin,
    int32_t qmax,
    Tensor& scale_out,
    Tensor& zero_point_out) {
  // Compute x_min, x_max and q_params (scale, zero_point)
  auto num_tokens = 1;
  for (auto i = 0; i < input.dim() - 1; i++) {
    num_tokens *= input.size(i);
  }
  auto token_dim_size = input.size(input.dim() - 1);

  const int64_t total_elements = num_tokens * token_dim_size;
  constexpr int64_t MIN_ELEMENTS_FOR_PARALLEL = 512;
  const bool use_parallel = total_elements >= MIN_ELEMENTS_FOR_PARALLEL;

  if (use_parallel) {
    auto* scale_data = scale_out.mutable_data_ptr<double>();
    auto* zero_point_data = zero_point_out.mutable_data_ptr<int64_t>();

    ::executorch::extension::parallel_for(
        0, num_tokens, 1, [&](const int64_t begin, const int64_t end) {
          for (int64_t i = begin; i < end; i++) {
            float min;
            float max;
            input_minmax(input, i * token_dim_size, token_dim_size, &min, &max);
            double scale;
            int32_t zero_point;
            calculate_scale_and_zero_point(
                min, max, qmin, qmax, scale, zero_point);
            scale_data[i] = scale;
            zero_point_data[i] = zero_point;
          }
        });
  } else {
    for (auto i = 0; i < num_tokens; i++) {
      float min;
      float max;
      input_minmax(input, i * token_dim_size, token_dim_size, &min, &max);
      double scale;
      int32_t zero_point;
      calculate_scale_and_zero_point(min, max, qmin, qmax, scale, zero_point);
      scale_out.mutable_data_ptr<double>()[i] = scale;
      zero_point_out.mutable_data_ptr<int64_t>()[i] = zero_point;
    }
  }

  for (auto i = 0; i < num_tokens; i++) {
    ET_CHECK_OR_RETURN_FALSE(
        scale_out.const_data_ptr<double>()[i] > 0,
        "quantization scale should be > 0");
  }
  return true;
}
} // namespace

std::tuple<Tensor&, Tensor&> choose_qparams_tensor_out(
    KernelRuntimeContext& context,
    const Tensor& input,
    int64_t quant_min,
    int64_t quant_max,
    ET_UNUSED double eps,
    ScalarType dtype,
    Tensor& scale_out,
    Tensor& zero_point_out) {
  std::tuple<Tensor&, Tensor&> ret(scale_out, zero_point_out);
  ET_KERNEL_CHECK(
      context,
      check_quantize_per_tensor_args(
          input, quant_min, quant_max, dtype, scale_out, zero_point_out),
      InvalidArgument,
      ret);
  ET_KERNEL_CHECK(
      context,
      choose_qparams(input, quant_min, quant_max, scale_out, zero_point_out),
      InvalidArgument,
      ret);
  return ret;
}

std::tuple<Tensor&, Tensor&> choose_qparams_tensor_out(
    const Tensor& input,
    int64_t quant_min,
    int64_t quant_max,
    double eps,
    ScalarType dtype,
    Tensor& scale_out,
    Tensor& zero_point_out) {
  KernelRuntimeContext context;
  auto res = choose_qparams_tensor_out(
      context,
      input,
      quant_min,
      quant_max,
      eps,
      dtype,
      scale_out,
      zero_point_out);
  ET_CHECK(context.failure_state() == Error::Ok);
  return res;
}

std::tuple<Tensor&, Tensor&> choose_qparams_per_token_asymmetric_out(
    KernelRuntimeContext& context,
    const Tensor& input,
    ScalarType dtype,
    Tensor& scale_out,
    Tensor& zero_point_out) {
  std::tuple<Tensor&, Tensor&> ret(scale_out, zero_point_out);
  ET_KERNEL_CHECK_MSG(
      context,
      input.dim() >= 1,
      InvalidArgument,
      ret,
      "choose_qparams_per_token: input must have rank >= 1, got %zd",
      input.dim());
  int64_t quant_min = -128;
  int64_t quant_max = 127;
  executorch::aten::SizesType output_sizes[kTensorDimensionLimit];
  for (ssize_t i = 0; i < input.dim() - 1; i++) {
    output_sizes[i] = input.size(i);
  }
  output_sizes[input.dim() - 1] = 1;
  size_t output_dim = input.dim();
  ET_KERNEL_CHECK_MSG(
      context,
      resize_tensor(scale_out, {output_sizes, output_dim}) == Error::Ok,
      InvalidArgument,
      ret,
      "Failed to resize scale_out Tensor in choose_qparams");
  ET_KERNEL_CHECK_MSG(
      context,
      resize_tensor(zero_point_out, {output_sizes, output_dim}) == Error::Ok,
      InvalidArgument,
      ret,
      "Failed to resize zero_point_out Tensor in choose_qparams");

  ET_KERNEL_CHECK(
      context,
      check_quantize_per_tensor_args(
          input,
          quant_min,
          quant_max,
          dtype,
          scale_out,
          zero_point_out,
          true /* is_per_token*/),
      InvalidArgument,
      ret);

  ET_KERNEL_CHECK(
      context,
      choose_qparams_per_token(
          input, quant_min, quant_max, scale_out, zero_point_out),
      InvalidArgument,
      ret);
  return ret;
}

std::tuple<Tensor&, Tensor&> choose_qparams_per_token_asymmetric_out(
    const Tensor& input,
    ScalarType dtype,
    Tensor& scale_out,
    Tensor& zero_point_out) {
  KernelRuntimeContext context;
  auto res = choose_qparams_per_token_asymmetric_out(
      context, input, dtype, scale_out, zero_point_out);
  ET_CHECK(context.failure_state() == Error::Ok);
  return res;
}

} // namespace native
} // namespace executor
} // namespace torch

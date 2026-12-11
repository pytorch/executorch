/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2025-2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "cortex_m_ops_common.h"

namespace cortex_m {
namespace native {
using KernelRuntimeContext = torch::executor::KernelRuntimeContext;

namespace {

Tensor& quantized_add_out_impl(
    KernelRuntimeContext& context,
    const Tensor& input1_int8,
    const int64_t input1_zero_point,
    const int64_t input1_multiplier,
    const int64_t input1_shift,
    const Tensor& input2_int8,
    const int64_t input2_zero_point,
    const int64_t input2_multiplier,
    const int64_t input2_shift,
    const int64_t output_zero_point,
    const int64_t output_multiplier,
    const int64_t output_shift,
    const int64_t activation_min,
    const int64_t activation_max,
    ActivationLayout layout,
    Tensor& out) {
  // Validate tensor types and dim order
  bool channel_broadcast =
      is_channel_broadcast(input1_int8, input2_int8, layout);
  validate_cmsis_nn_tensor_requirements(
      input1_int8,
      input2_int8,
      out,
      ScalarType::Char,
      /*require_channels_last=*/channel_broadcast,
      /*require_same_sizes=*/!channel_broadcast);
  if (channel_broadcast) {
    Tensor::SizesType expected_sizes[4];
    size_t expected_dim;
    ET_CHECK_MSG(
        torch::executor::get_broadcast_target_size(
            input1_int8, input2_int8, expected_sizes, 4, &expected_dim) ==
            Error::Ok,
        "Inputs must be broadcastable");
    ET_CHECK_MSG(
        out.sizes() ==
            executorch::aten::ArrayRef<Tensor::SizesType>(
                expected_sizes, expected_dim),
        "Output must have the same sizes as the broadcast result");
  }

  // Validate quantization parameters
  validate_quantization_params(
      input1_zero_point,
      input1_multiplier,
      input1_shift,
      input2_zero_point,
      input2_multiplier,
      input2_shift,
      output_zero_point,
      output_multiplier,
      output_shift);

  ET_LOG(
      Debug,
      "quantized_add_out: input1_int8.sizes() = %zu",
      input1_int8.sizes().size());

  int32_t zp1 = static_cast<int32_t>(input1_zero_point);
  int32_t input1_mult = static_cast<int32_t>(input1_multiplier);
  int input1_shift_val = static_cast<int>(input1_shift);
  int32_t zp2 = static_cast<int32_t>(input2_zero_point);
  int32_t input2_mult = static_cast<int32_t>(input2_multiplier);
  int input2_shift_val = static_cast<int>(input2_shift);
  int32_t out_zp = static_cast<int32_t>(output_zero_point);
  int32_t output_mult = static_cast<int32_t>(output_multiplier);
  int output_shift_val = static_cast<int>(output_shift);
  int8_t* input1_ptr = input1_int8.data_ptr<int8_t>();
  int8_t* input2_ptr = input2_int8.data_ptr<int8_t>();

  // Left shift to maximize precision
  const int32_t left_shift = 20;
  const int32_t act_min = static_cast<int32_t>(activation_min);
  const int32_t act_max = static_cast<int32_t>(activation_max);

  ET_LOG(
      Debug,
      "Using AoT-computed parameters: input1[mult=%d, shift=%d], input2[mult=%d, shift=%d], output[mult=%d, shift=%d]",
      input1_mult,
      input1_shift_val,
      input2_mult,
      input2_shift_val,
      output_mult,
      output_shift_val);

  // Note 1: The CMSIS-NN kernel implementation uses offsets which are always
  // added to the data, whereas zero_points are subtracted when dequantizing
  // (for the inputs) and added when quantizing (for the  output). Hence the
  // negative signs required here.

  // Note 2: It is not possible to perform the same rewrite as for mul for
  // addition. To preserve precision when rescaling the inputs, they are first
  // upscaled as much as possible, Hence the left_shift parameter required here.

  int32_t adds_per_loop = 0;
  if (channel_broadcast) {
    if (input1_int8.numel() < input2_int8.numel()) {
      std::swap<int32_t>(zp1, zp2);
      std::swap<int32_t>(input1_mult, input2_mult);
      std::swap<int>(input1_shift_val, input2_shift_val);
      std::swap<int8_t*>(input1_ptr, input2_ptr);
    }
    const int64_t channel_dim = layout == ActivationLayout::NHWCLogical ? 3 : 1;
    adds_per_loop = input1_int8.size(channel_dim);
  } else {
    adds_per_loop = out.numel();
  }

  for (int32_t broadcast_offset = 0; broadcast_offset < out.numel();
       broadcast_offset += adds_per_loop) {
    // Call CMSIS-NN kernel with precomputed parameters
    arm_cmsis_nn_status status = arm_elementwise_add_s8(
        input1_ptr + broadcast_offset,
        input2_ptr,
        -static_cast<int32_t>(zp1),
        input1_mult,
        input1_shift_val,
        -static_cast<int32_t>(zp2),
        input2_mult,
        input2_shift_val,
        left_shift,
        out.mutable_data_ptr<int8_t>() + broadcast_offset,
        static_cast<int32_t>(out_zp),
        output_mult,
        output_shift_val,
        act_min,
        act_max,
        adds_per_loop);

    if (status != ARM_CMSIS_NN_SUCCESS) {
      ET_LOG(
          Error,
          "quantized_add_out: arm_elementwise_add_s8 failed with status [%d]",
          status);

      context.fail(Error::Internal); // Fail the execution context
      return out;
    }
  }
  ET_LOG(
      Debug,
      "quantized_add_out: Successfully completed with AoT-computed parameters!");

  return out;
}

} // namespace

// cppcheck-suppress unusedFunction
Tensor& quantized_add_out(
    KernelRuntimeContext& context,
    const Tensor& input1_int8,
    const int64_t input1_zero_point,
    const int64_t input1_multiplier,
    const int64_t input1_shift,
    const Tensor& input2_int8,
    const int64_t input2_zero_point,
    const int64_t input2_multiplier,
    const int64_t input2_shift,
    const int64_t output_zero_point,
    const int64_t output_multiplier,
    const int64_t output_shift,
    const int64_t activation_min,
    const int64_t activation_max,
    Tensor& out) {
  return quantized_add_out_impl(
      context,
      input1_int8,
      input1_zero_point,
      input1_multiplier,
      input1_shift,
      input2_int8,
      input2_zero_point,
      input2_multiplier,
      input2_shift,
      output_zero_point,
      output_multiplier,
      output_shift,
      activation_min,
      activation_max,
      ActivationLayout::NCHWLogical,
      out);
}

// cppcheck-suppress unusedFunction
Tensor& quantized_add_nhwc_out(
    KernelRuntimeContext& context,
    const Tensor& input1_int8,
    const int64_t input1_zero_point,
    const int64_t input1_multiplier,
    const int64_t input1_shift,
    const Tensor& input2_int8,
    const int64_t input2_zero_point,
    const int64_t input2_multiplier,
    const int64_t input2_shift,
    const int64_t output_zero_point,
    const int64_t output_multiplier,
    const int64_t output_shift,
    const int64_t activation_min,
    const int64_t activation_max,
    Tensor& out) {
  return quantized_add_out_impl(
      context,
      input1_int8,
      input1_zero_point,
      input1_multiplier,
      input1_shift,
      input2_int8,
      input2_zero_point,
      input2_multiplier,
      input2_shift,
      output_zero_point,
      output_multiplier,
      output_shift,
      activation_min,
      activation_max,
      ActivationLayout::NHWCLogical,
      out);
}

} // namespace native
} // namespace cortex_m

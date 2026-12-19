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
// Require [*batch, in_features] input, [out_features, in_features] weights,
// and [*batch, out_features] output, with optional 1-D int32 bias and
// kernel_sum of length out_features, before CMSIS-NN uses their buffers.
bool validate_linear_tensors(
    KernelRuntimeContext& context,
    const char* op_name,
    const Tensor& input,
    const Tensor& weights,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& kernel_sum,
    const Tensor& out) {
  bool valid =
      input.dim() >= 1 && weights.dim() == 2 && out.dim() == input.dim();
  if (valid) {
    valid = input.size(input.dim() - 1) == weights.size(1) &&
        out.size(out.dim() - 1) == weights.size(0);
    for (size_t i = 0; valid && i + 1 < input.dim(); ++i) {
      valid = input.size(i) == out.size(i);
    }
    const auto out_features = weights.size(0);
    valid = valid &&
        (!bias ||
         (bias->scalar_type() == ScalarType::Int && bias->dim() == 1 &&
          bias->numel() == out_features)) &&
        (!kernel_sum ||
         (kernel_sum->scalar_type() == ScalarType::Int &&
          kernel_sum->dim() == 1 && kernel_sum->numel() == out_features));
  }
  if (!valid) {
    ET_LOG(Error, "%s: incompatible linear tensors", op_name);
    context.fail(Error::InvalidArgument);
  }
  return valid;
}

bool validate_packed_linear_tensors(
    KernelRuntimeContext& context,
    const Tensor& input,
    const Tensor& weights,
    const std::optional<Tensor>& bias,
    const Int64ArrayRef& weight_shape,
    const Tensor& out) {
  bool valid = input.dim() >= 1 && out.dim() == input.dim() &&
      weight_shape.size() == 2 && weights.scalar_type() == ScalarType::Char &&
      weights.dim() == 1 && input.scalar_type() == ScalarType::Char &&
      out.scalar_type() == ScalarType::Char;
  if (valid) {
    const int64_t out_features = weight_shape[0];
    const int64_t in_features = weight_shape[1];
    valid = in_features > 0 && out_features > 0 &&
        in_features <= std::numeric_limits<int32_t>::max() &&
        out_features <= std::numeric_limits<int32_t>::max() &&
        input.size(input.dim() - 1) == in_features &&
        out.size(out.dim() - 1) == out_features;
    for (size_t i = 0; valid && i + 1 < input.dim(); ++i) {
      valid = input.size(i) == out.size(i);
    }
    int64_t batches = 1;
    for (size_t i = 0; valid && i + 1 < input.dim(); ++i) {
      if (input.size(i) != 0 &&
          batches > std::numeric_limits<int32_t>::max() / input.size(i)) {
        valid = false;
      } else {
        batches *= input.size(i);
      }
    }
    valid = valid && batches <= std::numeric_limits<int32_t>::max() &&
        (!bias ||
         (bias->scalar_type() == ScalarType::Int && bias->dim() == 1 &&
          bias->numel() == out_features));
    if (valid) {
      const auto weight_count = in_features * out_features;
      const auto expected_bytes = weight_count / 2 + weight_count % 2;
      valid = weights.numel() == expected_bytes;
      if (valid && weight_count % 2 != 0) {
        const auto last_byte = static_cast<uint8_t>(
            weights.const_data_ptr<int8_t>()[expected_bytes - 1]);
        valid = (last_byte & 0xF0) == 0;
      }
    }
  }
  if (!valid) {
    ET_LOG(
        Error,
        "quantized_linear_s4_out: packed weights must be a 1-D int8 buffer with exactly two signed int4 values per byte for logical shape [out_features, in_features], and input/output/bias shapes must match");
    context.fail(Error::InvalidArgument);
  }
  return valid;
}

template <typename QuantParams, typename FullyConnectedFn>
Tensor& quantized_linear_impl(
    FullyConnectedFn fully_connected,
    const char* op_name,
    KernelRuntimeContext& context,
    const Tensor& input,
    const Tensor& weights,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& kernel_sum,
    const int64_t input_offset,
    const int64_t filter_offset,
    const int64_t output_offset,
    const int64_t activation_max,
    const int64_t activation_min,
    const QuantParams& quant_params,
    Tensor& out) {
  ET_LOG(Debug, "%s: called", op_name);

  const int8_t* input_data = input.const_data_ptr<int8_t>();
  const int8_t* weight_data = weights.const_data_ptr<int8_t>();
  const int32_t* bias_data =
      bias.has_value() ? bias.value().const_data_ptr<int32_t>() : nullptr;
  int32_t* kernel_sum_data =
      kernel_sum.has_value() ? kernel_sum.value().data_ptr<int32_t>() : nullptr;
  int8_t* output_data = out.mutable_data_ptr<int8_t>();

  cmsis_nn_context ctx;
  ctx.size = 0; // Not used in CMSIS-NN
  ctx.buf = kernel_sum_data;

  // Setup CMSIS-NN parameters
  cmsis_nn_fc_params fc_params;
  fc_params.input_offset = static_cast<int32_t>(input_offset);
  fc_params.filter_offset = static_cast<int32_t>(filter_offset);
  fc_params.output_offset = static_cast<int32_t>(output_offset);
  fc_params.activation.min = static_cast<int32_t>(activation_min);
  fc_params.activation.max = static_cast<int32_t>(activation_max);

  const auto in_feat = input.sizes().back();
  const auto out_feat = out.sizes().back();
  auto batches = 1;
  for (ssize_t i = 0; i < input.dim() - 1; i++) {
    batches *= input.size(i);
  }
  ET_LOG(
      Debug,
      "in features: %d, out_features: %d, batches: %d, kernel_sum_size: %zd",
      in_feat,
      out_feat,
      batches,
      kernel_sum.has_value() ? kernel_sum.value().numel() : 0);
  cmsis_nn_dims input_dims = {batches, 1, 1, in_feat};
  cmsis_nn_dims filter_dims = {in_feat, 1, 1, out_feat};
  cmsis_nn_dims bias_dims = {1, 1, 1, out_feat};
  cmsis_nn_dims output_dims = {batches, 1, 1, out_feat};

  const arm_cmsis_nn_status status = fully_connected(
      &ctx,
      &fc_params,
      &quant_params,
      &input_dims,
      input_data,
      &filter_dims,
      weight_data,
      &bias_dims,
      bias_data,
      &output_dims,
      output_data);

  if (status != ARM_CMSIS_NN_SUCCESS) {
    ET_LOG(Error, "%s: CMSIS-NN failed with status [%d]", op_name, status);
    context.fail(Error::Internal);
    return out;
  }

  return out;
}
} // namespace

// cppcheck-suppress unusedFunction
Tensor& quantized_linear_out(
    KernelRuntimeContext& context,
    const Tensor& input,
    const Tensor& weights,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& kernel_sum,
    const int64_t input_offset,
    const int64_t filter_offset,
    const int64_t output_offset,
    const Int64ArrayRef requantize_multipliers,
    const Int64ArrayRef requantize_shifts,
    const int64_t activation_max,
    const int64_t activation_min,
    Tensor& out) {
  if (!validate_linear_tensors(
          context,
          "quantized_linear_out",
          input,
          weights,
          bias,
          kernel_sum,
          out)) {
    return out;
  }
  const cmsis_nn_per_tensor_quant_params quant_params{
      static_cast<int32_t>(requantize_multipliers.at(0)),
      static_cast<int32_t>(requantize_shifts.at(0))};
  return quantized_linear_impl(
      arm_fully_connected_s8,
      "quantized_linear_out",
      context,
      input,
      weights,
      bias,
      kernel_sum,
      input_offset,
      filter_offset,
      output_offset,
      activation_max,
      activation_min,
      quant_params,
      out);
}

// cppcheck-suppress unusedFunction
Tensor& quantized_linear_s4_out(
    KernelRuntimeContext& context,
    const Tensor& input,
    const Tensor& weights,
    const std::optional<Tensor>& bias,
    const Int64ArrayRef weight_shape,
    const int64_t input_offset,
    const int64_t output_offset,
    const int64_t requantize_multiplier,
    const int64_t requantize_shift,
    const int64_t activation_max,
    const int64_t activation_min,
    Tensor& out) {
  if (!validate_packed_linear_tensors(
          context, input, weights, bias, weight_shape, out)) {
    return out;
  }
  if (input_offset < -127 || input_offset > 128 || output_offset < -128 ||
      output_offset > 127 || activation_min < -128 || activation_min > 127 ||
      activation_max < -128 || activation_max > 127 ||
      activation_min > activation_max ||
      requantize_multiplier < std::numeric_limits<int32_t>::min() ||
      requantize_multiplier > std::numeric_limits<int32_t>::max() ||
      requantize_shift < -31 || requantize_shift > 30) {
    ET_LOG(
        Error,
        "quantized_linear_s4_out: invalid CMSIS-NN quantization parameters");
    context.fail(Error::InvalidArgument);
    return out;
  }
#ifdef CMSIS_NN_NO_INT4
  ET_LOG(
      Error, "quantized_linear_s4_out: CMSIS-NN was built without s4 kernels");
  context.fail(Error::NotSupported);
  return out;
#else
  const cmsis_nn_per_tensor_quant_params quant_params{
      static_cast<int32_t>(requantize_multiplier),
      static_cast<int32_t>(requantize_shift)};
  return quantized_linear_impl(
      arm_fully_connected_s4,
      "quantized_linear_s4_out",
      context,
      input,
      weights,
      bias,
      std::nullopt,
      input_offset,
      0,
      output_offset,
      activation_max,
      activation_min,
      quant_params,
      out);
#endif
}

// cppcheck-suppress unusedFunction
Tensor& quantized_linear_per_channel_out(
    KernelRuntimeContext& context,
    const Tensor& input,
    const Tensor& weights,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& kernel_sum,
    const int64_t input_offset,
    const int64_t filter_offset,
    const int64_t output_offset,
    const Tensor& requantize_multipliers,
    const Tensor& requantize_shifts,
    const int64_t activation_max,
    const int64_t activation_min,
    Tensor& out) {
  if (!validate_linear_tensors(
          context,
          "quantized_linear_per_channel_out",
          input,
          weights,
          bias,
          kernel_sum,
          out)) {
    return out;
  }
  const int64_t out_features = out.size(out.dim() - 1);
  if (requantize_multipliers.scalar_type() != ScalarType::Int ||
      requantize_shifts.scalar_type() != ScalarType::Int ||
      requantize_multipliers.dim() != 1 || requantize_shifts.dim() != 1 ||
      requantize_multipliers.numel() != out_features ||
      requantize_shifts.numel() != out_features) {
    ET_LOG(
        Error,
        "quantized_linear_per_channel_out: requantization parameters must be 1-D int32 with one per output feature (%d)",
        static_cast<int>(out_features));
    context.fail(Error::InvalidArgument);
    return out;
  }
  // CMSIS-NN's MVE per-channel kernel applies one multiplier to four rows
  // when filter_offset is non-zero.
  if (filter_offset != 0) {
    ET_LOG(
        Error,
        "quantized_linear_per_channel_out: filter_offset must be 0 (symmetric weights)");
    context.fail(Error::InvalidArgument);
    return out;
  }
  const cmsis_nn_per_channel_quant_params quant_params{
      requantize_multipliers.mutable_data_ptr<int32_t>(),
      requantize_shifts.mutable_data_ptr<int32_t>()};
  return quantized_linear_impl(
      arm_fully_connected_per_channel_s8,
      "quantized_linear_per_channel_out",
      context,
      input,
      weights,
      bias,
      kernel_sum,
      input_offset,
      filter_offset,
      output_offset,
      activation_max,
      activation_min,
      quant_params,
      out);
}

} // namespace native
} // namespace cortex_m

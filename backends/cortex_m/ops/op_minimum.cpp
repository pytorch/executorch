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

// cppcheck-suppress unusedFunction
Tensor& minimum_out(
    KernelRuntimeContext& context,
    const Tensor& input1,
    const Tensor& input2,
    Tensor& out) {
  validate_cmsis_nn_tensor_requirements(
      input1,
      input2,
      out,
      ScalarType::Char,
      /*require_channels_last=*/false,
      /*require_same_sizes=*/false);

  auto resize_error = resize_to_broadcast_target_size(input1, input2, out);
  if (resize_error != Error::Ok) {
    ET_LOG(Error, "minimum_out: broadcast shape mismatch between inputs");
    context.fail(resize_error);
    return out;
  }

  if (out.numel() == 0) {
    return out;
  }

  const auto input1_dims = create_physical_cmsis_dims(input1, out);
  const auto input2_dims = create_physical_cmsis_dims(input2, out);
  const auto output_dims = create_physical_cmsis_dims(out, out);
  ET_KERNEL_CHECK(
      context, input1_dims && input2_dims && output_dims, InvalidArgument, out);

  const int8_t* input1_data = input1.const_data_ptr<int8_t>();
  const int8_t* input2_data = input2.const_data_ptr<int8_t>();
  int8_t* output_data = out.mutable_data_ptr<int8_t>();

  const arm_cmsis_nn_status status = arm_minimum_s8(
      /* ctx */ nullptr,
      input1_data,
      &*input1_dims,
      input2_data,
      &*input2_dims,
      output_data,
      &*output_dims);

  if (status != ARM_CMSIS_NN_SUCCESS) {
    ET_LOG(
        Error,
        "minimum_out: arm_minimum_s8 failed with status [%d]",
        static_cast<int>(status));
    context.fail(Error::Internal);
  }

  return out;
}

} // namespace native
} // namespace cortex_m

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/pattern/bitwise_op.h>
#include <executorch/runtime/kernel/dtype_selection.h>

namespace torch {
namespace executor {
namespace native {

Tensor& bitwise_right_shift_Tensor_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&bitwise_right_shift_Tensor_out>();
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "bitwise_right_shift.Tensor_out");
  return internal::bitwise_tensor_out<internal::bit_rshift>(
      kSelectedDtypes, ctx, a, b, out, op_name);
}

Tensor& bitwise_right_shift_Tensor_Scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<
          &bitwise_right_shift_Tensor_Scalar_out>();
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "bitwise_right_shift.Tensor_Scalar_out");
  return internal::bitwise_scalar_out<internal::bit_rshift>(
      kSelectedDtypes, ctx, a, b, out, op_name);
}

} // namespace native
} // namespace executor
} // namespace torch

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/pattern/comparison_op.h>
#include <executorch/runtime/kernel/dtype_selection.h>

#include <functional>

namespace torch {
namespace executor {
namespace native {

Tensor& le_tensor_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&le_tensor_out>();
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "le.Tensor_out");
  return internal::comparison_tensor_out<std::less_equal>(
      kSelectedDtypes, ctx, a, b, out, op_name);
}

Tensor& le_scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&le_scalar_out>();
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "le.Scalar_out");
  return internal::comparison_scalar_out<std::less_equal>(
      kSelectedDtypes, ctx, a, b, out, op_name);
}

} // namespace native
} // namespace executor
} // namespace torch

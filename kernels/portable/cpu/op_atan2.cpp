/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <cmath>

namespace torch {
namespace executor {
namespace native {

namespace {

using ::executorch::runtime::kFloatDtypeGroup;
using utils::SupportedTensorDtypes;

constexpr ScalarType get_common_type(ScalarType a_type, ScalarType b_type) {
  if (isFloatingType(a_type) && isFloatingType(b_type)) {
    return promoteTypes(a_type, b_type);
  } else if (isFloatingType(a_type)) {
    return a_type;
  } else if (isFloatingType(b_type)) {
    return b_type;
  }
  return ScalarType::Float;
}

constexpr ScalarType atan2_compute_dtype(ScalarType a, ScalarType b) {
  ScalarType common_type = get_common_type(a, b);
  return utils::get_compute_type(common_type);
}

} // namespace

Tensor& atan2_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&atan2_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&atan2_compute_dtype>(a_dtypes, b_dtypes);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, b, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx,
      resize_to_broadcast_target_size(a, b, out) == Error::Ok,
      InvalidArgument,
      out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "atan2.out");

  dispatch(
      kFloatDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        utils::apply_selected_elementwise_fn(
            [](const auto& val_a, const auto& val_b) {
              return executorch::math::atan2(val_a, val_b);
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::FLOATHBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                a_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                b_dtypes));
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

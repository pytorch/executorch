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

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kRealBDtypeGroup;
using utils::SupportedTensorDtypes;

constexpr ScalarType where_common_dtype(ScalarType a, ScalarType b) {
  return ::executorch::runtime::promoteTypes(a, b);
}

} // namespace

Tensor& where_out(
    KernelRuntimeContext& ctx,
    const Tensor& cond,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&where_out>();
  const auto cond_dtypes = kSelectedDtypes.arg_dtypes<1>(cond);
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<2>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<3>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&where_common_dtype>(a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(ctx, common_type == out.scalar_type(), InvalidArgument, out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(cond, a, b, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx,
      resize_to_broadcast_target_size(a, b, cond, out) == Error::Ok,
      InvalidArgument,
      out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "where.self_out");

  dispatch(
      kRealBDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        utils::apply_selected_elementwise_fn(
            [](const CTYPE_COMPUTE val_a,
               const CTYPE_COMPUTE val_b,
               const CTYPE_COMPUTE val_c) { return val_c ? val_a : val_b; },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::SAME_AS_COMMON>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                a_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                b_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::BOOL_OR_BYTE>(
                cond_dtypes));
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

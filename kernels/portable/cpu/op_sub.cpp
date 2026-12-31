/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kRealDtypeGroup;
using utils::SupportedTensorDtypes;

constexpr ScalarType sub_common_dtype(ScalarType a, ScalarType b) {
  return ::executorch::runtime::promoteTypes(a, b);
}

// sub_scalar_out requires out to have the common dtype, so out's dtype
// determines the compute dtype whatever the Scalar's dtype.
constexpr ScalarType sub_scalar_compute_dtype(ScalarType out) {
  return utils::get_compute_type(out);
}

} // namespace

Tensor& sub_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    const Scalar& alpha,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&sub_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&sub_common_dtype>(a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

  ScalarType alpha_type = utils::get_scalar_dtype(alpha);

  // Check alpha type
  ET_KERNEL_CHECK(ctx, alpha_type != ScalarType::Bool, InvalidArgument, out);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (canCast(common_type, out.scalar_type()) &&
       canCast(alpha_type, common_type)),
      InvalidArgument,
      out);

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
  ET_DEFINE_OPERATOR_NAME(op_name, "sub.out");

  dispatch(
      kRealDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        const CTYPE_COMPUTE val_alpha = utils::scalar_to<CTYPE_COMPUTE>(alpha);
        utils::apply_selected_elementwise_fn(
            [val_alpha](const auto& val_a, const auto& val_b) {
              return val_a - (decltype(val_b))(val_alpha)*val_b;
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                a_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                b_dtypes));
      });

  return out;
}

Tensor& sub_scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    const Scalar& alpha,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&sub_scalar_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&sub_scalar_compute_dtype>(out_dtypes);

  ScalarType alpha_type = utils::get_scalar_dtype(alpha);

  // Check alpha type
  ET_KERNEL_CHECK(ctx, alpha_type != ScalarType::Bool, InvalidArgument, out);

  // Common Dtype
  ScalarType common_type = utils::promote_type_with_scalar(a.scalar_type(), b);

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (common_type == out.scalar_type() && canCast(alpha_type, common_type)),
      InvalidArgument,
      out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, a.sizes()) == Error::Ok, InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "sub.Scalar_out");

  dispatch(
      kRealDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
        const CTYPE_COMPUTE val_alpha = utils::scalar_to<CTYPE_COMPUTE>(alpha);
        const auto val_alpha_times_b = val_alpha * val_b;
        utils::apply_selected_elementwise_fn(
            [val_alpha_times_b](const auto val_a) {
              return val_a - (decltype(val_a))(val_alpha_times_b);
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::SAME_AS_COMMON>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                a_dtypes));
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

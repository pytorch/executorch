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

using ::executorch::runtime::kComplexHDtypeGroup;
using ::executorch::runtime::kRealBDtypeGroup;
using utils::SupportedTensorDtypes;

constexpr ScalarType mul_common_dtype(ScalarType a, ScalarType b) {
  return ::executorch::runtime::promoteTypes(a, b);
}

// mul_scalar_out requires out to have the common dtype, so out's dtype
// determines the compute dtype whatever the Scalar's dtype.
constexpr ScalarType mul_scalar_compute_dtype(ScalarType out) {
  return utils::get_compute_type(out);
}

} // namespace

Tensor& mul_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&mul_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&mul_common_dtype>(a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx, canCast(common_type, out.scalar_type()), InvalidArgument, out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, b, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx,
      resize_to_broadcast_target_size(a, b, out) == Error::Ok,
      InvalidArgument,
      out);

  // Compute Dtype
  ScalarType compute_type = utils::get_compute_type(common_type);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "mul.out");

  ET_KERNEL_CHECK(
      ctx,
      (executorch::runtime::isRealType(compute_type) ||
       executorch::runtime::isComplexType(compute_type) ||
       compute_type == ScalarType::Bool),
      InvalidArgument,
      out);

  if (executorch::runtime::isComplexType(compute_type)) {
    ET_KERNEL_CHECK(
        ctx,
        a.scalar_type() == b.scalar_type() &&
            a.scalar_type() == out.scalar_type(),
        InvalidArgument,
        out);
    dispatch(
        kComplexHDtypeGroup, out_dtypes, ctx, "mul.out", [&](auto out_dtype) {
          using CTYPE = typename decltype(out_dtype)::type;
          apply_binary_elementwise_fn<CTYPE, CTYPE, CTYPE>(
              [](const CTYPE val_a, const CTYPE val_b) {
                return val_a * val_b;
              },
              a,
              b,
              out);
        });
  } else {
    dispatch(
        kRealBDtypeGroup,
        compute_dtypes,
        ctx,
        op_name,
        [&](auto compute_dtype) {
          utils::apply_selected_elementwise_fn(
              [](const auto& val_a, const auto& val_b) {
                return val_a * val_b;
              },
              ctx,
              op_name,
              compute_dtype,
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  out_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  a_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  b_dtypes));
        });
  }

  return out;
}

Tensor& mul_scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&mul_scalar_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&mul_scalar_compute_dtype>(out_dtypes);

  // Common Dtype
  ScalarType common_type = utils::promote_type_with_scalar(a.scalar_type(), b);

  // Check Common Dtype
  ET_KERNEL_CHECK(ctx, common_type == out.scalar_type(), InvalidArgument, out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, a.sizes()) == Error::Ok, InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "mul.Scalar_out");

  dispatch(
      kRealBDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
        utils::apply_selected_elementwise_fn(
            [val_b](const auto& val_a) { return val_a * val_b; },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::SAME_AS_COMMON>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                a_dtypes));
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

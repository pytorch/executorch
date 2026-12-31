/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cmath>

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kFloatDtypeGroup;
using utils::SupportedTensorDtypes;

// The dtype pow computes in for common_type: Float or Double.
constexpr ScalarType pow_compute_dtype(ScalarType common_type) {
  ScalarType compute_type = utils::get_compute_type(common_type);
  if (compute_type != ScalarType::Float) {
    compute_type = ScalarType::Double;
  }
  return compute_type;
}

constexpr ScalarType pow_tensor_tensor_common_dtype(
    ScalarType a,
    ScalarType b) {
  return ::executorch::runtime::promoteTypes(a, b);
}

constexpr ScalarType pow_tensor_scalar_common_dtype(
    ScalarType a,
    ScalarType b) {
  return utils::promote_type_with_scalar_dtype(a, b);
}

constexpr ScalarType pow_scalar_common_dtype(ScalarType a, ScalarType b) {
  return utils::promote_type_with_scalar_dtype(b, a);
}

} // namespace

Tensor& pow_Tensor_Tensor_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&pow_Tensor_Tensor_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&pow_tensor_tensor_common_dtype>(
          a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&pow_compute_dtype>(common_dtypes);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (canCast(common_type, out.scalar_type()) &&
       common_type != ScalarType::Bool),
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
  ET_DEFINE_OPERATOR_NAME(op_name, "pow.Tensor_Tensor_out");

  dispatch(
      kFloatDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        utils::apply_selected_elementwise_fn(
            [](const auto& val_a, const auto& val_b) {
              return executorch::math::pow(val_a, val_b);
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                a_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                b_dtypes));
      });

  return out;
}

Tensor& pow_Tensor_Scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&pow_Tensor_Scalar_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.scalar_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&pow_tensor_scalar_common_dtype>(
          a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&pow_compute_dtype>(common_dtypes);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (canCast(common_type, out.scalar_type()) &&
       common_type != ScalarType::Bool),
      InvalidArgument,
      out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, a.sizes()) == Error::Ok, InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "pow.Tensor_Scalar_out");

  dispatch(
      kFloatDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
        utils::apply_selected_elementwise_fn(
            // Casting val_b here supports vectorization; it does
            // nothing if we are not vectorizing (casts to
            // CTYPE_COMPUTE) and casts to a vectorized type
            // otherwise.
            [val_b](const auto val_a) {
              return executorch::math::pow(val_a, decltype(val_a)(val_b));
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                a_dtypes));
      });

  return out;
}

Tensor& pow_Scalar_out(
    KernelRuntimeContext& ctx,
    const Scalar& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&pow_Scalar_out>();
  const auto a_dtypes = kSelectedDtypes.scalar_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&pow_scalar_common_dtype>(
          a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&pow_compute_dtype>(common_dtypes);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (canCast(common_type, out.scalar_type()) &&
       common_type != ScalarType::Bool),
      InvalidArgument,
      out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(b, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, b.sizes()) == Error::Ok, InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "pow.Scalar_out");

  dispatch(
      kFloatDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        const CTYPE_COMPUTE val_a = utils::scalar_to<CTYPE_COMPUTE>(a);
        utils::apply_selected_elementwise_fn(
            // Casting val_a here supports vectorization; it does
            // nothing if we are not vectorizing (casts to
            // CTYPE_COMPUTE) and casts to a vectorized type
            // otherwise.
            [val_a](const auto val_b) {
              return executorch::math::pow(decltype(val_b)(val_a), val_b);
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                b_dtypes));
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

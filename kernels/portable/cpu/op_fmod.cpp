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
#include <executorch/kernels/portable/cpu/util/math_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kFloatDtypeGroup;
using ::executorch::runtime::kIntDtypeGroup;
using ::executorch::runtime::kRealDtypeGroup;
using utils::SupportedTensorDtypes;

constexpr ScalarType fmod_tensor_common_dtype(ScalarType a, ScalarType b) {
  return ::executorch::runtime::promoteTypes(a, b);
}

constexpr ScalarType fmod_scalar_common_dtype(ScalarType a, ScalarType b) {
  return utils::promote_type_with_scalar_dtype(a, b);
}

} // namespace

Tensor& fmod_Tensor_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&fmod_Tensor_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&fmod_tensor_common_dtype>(
          a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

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
  ET_DEFINE_OPERATOR_NAME(op_name, "fmod.Tensor_out");

  bool div_by_zero_error = false;

  dispatch(
      kRealDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        utils::apply_selected_elementwise_fn(
            [&div_by_zero_error](
                const CTYPE_COMPUTE val_a, const CTYPE_COMPUTE val_b) {
              if (is_integral_type<CTYPE_COMPUTE, /*includeBool=*/true>::
                      value) {
                if (val_b == 0) {
                  div_by_zero_error = true;
                  return static_cast<CTYPE_COMPUTE>(0);
                }
              }
              return utils::fmod_override(val_a, val_b);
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

  ET_KERNEL_CHECK_MSG(
      ctx,
      !div_by_zero_error,
      InvalidArgument,
      out,
      "Fmod operation encountered integer division by zero");

  return out;
}

Tensor& fmod_Scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&fmod_Scalar_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.scalar_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&fmod_scalar_common_dtype>(
          a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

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

  // Compute Dtype
  ScalarType compute_type = utils::get_compute_type(common_type);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "fmod.Scalar_out");

  if (executorch::runtime::isIntegralType(
          compute_type, /*includeBool=*/false)) {
    bool div_by_zero_error = false;
    dispatch(
        kIntDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
          using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
          // Like ATen, the scalar takes the compute dtype first, so a scalar
          // such as 256 for an int8 tensor becomes 0.
          const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
          if (val_b == 0 && a.numel() > 0) {
            div_by_zero_error = true;
            return;
          }
          utils::apply_selected_elementwise_fn(
              [val_b](const CTYPE_COMPUTE val_a) {
                return utils::fmod_override(val_a, val_b);
              },
              ctx,
              op_name,
              compute_dtype,
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                  out_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  a_dtypes));
        });
    ET_KERNEL_CHECK_MSG(
        ctx,
        !div_by_zero_error,
        InvalidArgument,
        out,
        "Fmod operation encountered integer division by zero");
    return out;
  }

  dispatch(
      kFloatDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
        utils::apply_selected_elementwise_fn(
            [val_b](const auto& val_a) {
              return executorch::math::fmod(val_a, (decltype(val_a))val_b);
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

} // namespace native
} // namespace executor
} // namespace torch

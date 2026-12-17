/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/kernels/portable/cpu/util/math_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>
#include <cmath>

namespace torch {
namespace executor {
namespace native {

namespace {

using ::executorch::runtime::kComplexDtypeGroup;
using ::executorch::runtime::kFloatDtypeGroup;
using ::executorch::runtime::kRealDtypeGroup;
using utils::SupportedTensorDtypes;

constexpr ScalarType get_common_type(ScalarType a_type, ScalarType b_type) {
  if (executorch::runtime::isComplexType(a_type) ||
      executorch::runtime::isComplexType(b_type)) {
    return promoteTypes(a_type, b_type);
  } else if (isFloatingType(a_type) && isFloatingType(b_type)) {
    return promoteTypes(a_type, b_type);
  } else if (isFloatingType(a_type)) {
    return a_type;
  } else if (isFloatingType(b_type)) {
    return b_type;
  }
  return ScalarType::Float;
}

constexpr ScalarType div_mode_common_dtype(ScalarType a, ScalarType b) {
  return ::executorch::runtime::promoteTypes(a, b);
}

constexpr ScalarType div_scalar_common_dtype(ScalarType a) {
  return isFloatingType(a) ? a : ScalarType::Float;
}

constexpr ScalarType div_scalar_mode_common_dtype(ScalarType a, ScalarType b) {
  return utils::promote_type_with_scalar_dtype(a, b);
}

// div_out for both div_out and div_out_mode with no mode, each with its own
// dtype selection.
template <typename Selection, typename A, typename B, typename Out>
Tensor& div_impl(
    const Selection& selected_dtypes,
    KernelRuntimeContext& ctx,
    const A& a_dtypes,
    const B& b_dtypes,
    const Out& out_dtypes) {
  const Tensor& a = a_dtypes.arg();
  const Tensor& b = b_dtypes.arg();
  Tensor& out = out_dtypes.arg();
  const auto common_dtypes =
      selected_dtypes.template compute_dtypes<&get_common_type>(
          a_dtypes, b_dtypes);
  const auto compute_dtypes =
      selected_dtypes.template compute_dtypes<&utils::compute_type_of>(
          common_dtypes);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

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
  ET_DEFINE_OPERATOR_NAME(op_name, "div.out");

  if (executorch::runtime::isComplexType(common_type)) {
    dispatch(
        kComplexDtypeGroup,
        common_dtypes,
        ctx,
        op_name,
        [&](auto common_dtype) {
          using CTYPE = typename decltype(common_dtype)::type;
          const CTYPE* a_data = a.const_data_ptr<CTYPE>();
          const CTYPE* b_data = b.const_data_ptr<CTYPE>();
          CTYPE* out_data = out.mutable_data_ptr<CTYPE>();
          for (ssize_t i = 0; i < out.numel(); ++i) {
            out_data[i] = a_data[i] / b_data[i];
          }
        });
  } else {
    // Compute Dtype for real types
    dispatch(
        kFloatDtypeGroup,
        compute_dtypes,
        ctx,
        op_name,
        [&](auto compute_dtype) {
          utils::apply_selected_elementwise_fn(
              [](const auto& val_a, const auto& val_b) {
                return val_a / val_b;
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
  }

  return out;
}

// div_scalar_out for both div_scalar_out and div_scalar_mode_out with no mode,
// each with its own dtype selection.
template <typename Selection, typename A, typename Out>
Tensor& div_scalar_impl(
    const Selection& selected_dtypes,
    KernelRuntimeContext& ctx,
    const A& a_dtypes,
    const Scalar& b,
    const Out& out_dtypes) {
  const Tensor& a = a_dtypes.arg();
  Tensor& out = out_dtypes.arg();
  const auto common_dtypes =
      selected_dtypes.template compute_dtypes<&div_scalar_common_dtype>(
          a_dtypes);
  const auto compute_dtypes =
      selected_dtypes.template compute_dtypes<&utils::compute_type_of>(
          common_dtypes);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(ctx, common_type == out.scalar_type(), InvalidArgument, out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, a.sizes()) == Error::Ok, InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "div.Scalar_out");

  dispatch(
      kFloatDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
        utils::apply_selected_elementwise_fn(
            [val_b](const auto& val_a) { return val_a / val_b; },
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

} // namespace

Tensor& div_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&div_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);

  return div_impl(kSelectedDtypes, ctx, a_dtypes, b_dtypes, out_dtypes);
}

Tensor& div_out_mode(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    std::optional<std::string_view> mode,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&div_out_mode>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  if (!mode.has_value()) {
    return div_impl(kSelectedDtypes, ctx, a_dtypes, b_dtypes, out_dtypes);
  }

  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&div_mode_common_dtype>(
          a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

  auto mode_val = mode.value();

  // Check mode
  ET_KERNEL_CHECK(
      ctx, mode_val == "trunc" || mode_val == "floor", InvalidArgument, out);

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
  ET_DEFINE_OPERATOR_NAME(op_name, "div.out_mode");

  const bool mode_is_trunc = mode_val == "trunc";
  bool div_by_zero_error = false;

  dispatch(
      kRealDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        utils::apply_selected_elementwise_fn(
            [mode_is_trunc, &div_by_zero_error](
                const CTYPE_COMPUTE val_a, const CTYPE_COMPUTE val_b) {
              // TODO: rewrite this to be vectorization-capable.
              if (is_integral_type<CTYPE_COMPUTE, /*includeBool=*/true>::
                      value) {
                if (val_b == 0) {
                  div_by_zero_error = true;
                  return static_cast<CTYPE_COMPUTE>(0);
                }
              }
              if (mode_is_trunc) {
                return utils::trunc_divide(val_a, val_b);
              }
              // We established above that the mode is either trunc or floor,
              // so it must be floor.
              return utils::floor_divide(val_a, val_b);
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
      "Div mode operation encountered integer division by zero");

  return out;
}

Tensor& div_scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&div_scalar_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);

  return div_scalar_impl(kSelectedDtypes, ctx, a_dtypes, b, out_dtypes);
}

Tensor& div_scalar_mode_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    std::optional<std::string_view> mode,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&div_scalar_mode_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.scalar_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  if (!mode.has_value()) {
    return div_scalar_impl(kSelectedDtypes, ctx, a_dtypes, b, out_dtypes);
  }

  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&div_scalar_mode_common_dtype>(
          a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

  auto mode_val = mode.value();

  // Check mode
  ET_KERNEL_CHECK(
      ctx, mode_val == "trunc" || mode_val == "floor", InvalidArgument, out);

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

  const bool mode_is_trunc = mode_val == "trunc";

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "div.Scalar_mode_out");

  bool div_by_zero_error = false;

  dispatch(
      kRealDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        // Like ATen, the scalar takes the compute dtype first, so a scalar
        // such as 256 for an int8 tensor becomes 0.
        const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
        if constexpr (std::is_integral_v<CTYPE_COMPUTE>) {
          if (val_b == 0 && a.numel() > 0) {
            div_by_zero_error = true;
            return;
          }
        }
        utils::apply_selected_elementwise_fn(
            [val_b, mode_is_trunc](const CTYPE_COMPUTE val_a) {
              return mode_is_trunc ? utils::trunc_divide(val_a, val_b)
                                   : utils::floor_divide(val_a, val_b);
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
      "Div mode operation encountered integer division by zero");

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

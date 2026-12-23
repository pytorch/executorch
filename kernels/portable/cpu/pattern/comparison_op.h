/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

#include <utility>

namespace torch {
namespace executor {
namespace native {
namespace internal {

template <template <typename> class Comparison, ET_OPERATOR_NAME_TYPE op_name>
Tensor& comparison_tensor_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  // Common Dtype
  ScalarType common_type = promoteTypes(a.scalar_type(), b.scalar_type());
  if (executorch::runtime::isFloatingType(common_type) &&
      a.scalar_type() != b.scalar_type()) {
    common_type = ScalarType::Float;
  }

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

  ET_SWITCH_REALB_TYPES(compute_type, ctx, op_name, CTYPE_COMPUTE, [&]() {
    utils::apply_bitensor_elementwise_fn<
        CTYPE_COMPUTE,
        op_name,
        utils::SupportedTensorDtypes::REALHBBF16>(
        // TODO: rewrite this to be vectorization-capable.
        Comparison<CTYPE_COMPUTE>(),
        ctx,
        a,
        utils::SupportedTensorDtypes::REALHBBF16,
        b,
        utils::SupportedTensorDtypes::REALHBBF16,
        out);
  });

  return out;
}

template <template <typename> class Comparison, ET_OPERATOR_NAME_TYPE op_name>
Tensor& comparison_scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out) {
  // Common Dtype
  ScalarType common_type = utils::promote_type_with_scalar(a.scalar_type(), b);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, a.sizes()) == Error::Ok, InvalidArgument, out);

  // Compute Dtype
  ScalarType compute_type = utils::get_compute_type(common_type);

  ET_SWITCH_REALB_TYPES(compute_type, ctx, op_name, CTYPE_COMPUTE, [&]() {
    const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
    utils::apply_unitensor_elementwise_fn<
        CTYPE_COMPUTE,
        op_name,
        utils::SupportedTensorDtypes::REALHBBF16>(
        [val_b](const CTYPE_COMPUTE val_a) {
          // TODO: rewrite this to be vectorization-capable.
          return Comparison<CTYPE_COMPUTE>()(val_a, val_b);
        },
        ctx,
        a,
        utils::SupportedTensorDtypes::REALHBBF16,
        out);
  });

  return out;
}

constexpr ScalarType comparison_tensor_compute_dtype(
    ScalarType a,
    ScalarType b) {
  ScalarType common_type = promoteTypes(a, b);
  if (executorch::runtime::isFloatingType(common_type) && a != b) {
    common_type = ScalarType::Float;
  }
  return utils::get_compute_type(common_type);
}

constexpr ScalarType comparison_scalar_compute_dtype(
    ScalarType a,
    ScalarType b) {
  ScalarType common_type = utils::promote_type_with_scalar_dtype(a, b);
  return utils::get_compute_type(common_type);
}

// apply_selected_elementwise_fn, kept out of the kernel: GCC lays the loop out
// slower once it is inlined there.
template <typename... Args>
static ET_NOINLINE void apply_comparison_fn(Args&&... args) {
  utils::apply_selected_elementwise_fn(std::forward<Args>(args)...);
}

/// comparison_tensor_out for a kernel with dtype selection selected_dtypes and
/// parameters (ctx, a, b, out).
template <template <typename> class Comparison, typename Selection>
Tensor& comparison_tensor_out(
    const Selection& selected_dtypes,
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out,
    const char* op_name) {
  const auto a_dtypes = selected_dtypes.template arg_dtypes<1>(a);
  const auto b_dtypes = selected_dtypes.template arg_dtypes<2>(b);
  const auto out_dtypes = selected_dtypes.template arg_dtypes<3>(out);
  const auto compute_dtypes =
      selected_dtypes.template compute_dtypes<&comparison_tensor_compute_dtype>(
          a_dtypes, b_dtypes);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, b, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx,
      resize_to_broadcast_target_size(a, b, out) == Error::Ok,
      InvalidArgument,
      out);

  dispatch(
      ::executorch::runtime::kRealBDtypeGroup,
      compute_dtypes,
      ctx,
      op_name,
      [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        apply_comparison_fn(
            // TODO: rewrite this to be vectorization-capable.
            Comparison<CTYPE_COMPUTE>(),
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<utils::SupportedTensorDtypes::REALHBBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<utils::SupportedTensorDtypes::REALHBBF16>(
                a_dtypes),
            utils::tensor_from_dtypes<utils::SupportedTensorDtypes::REALHBBF16>(
                b_dtypes));
      });

  return out;
}

/// comparison_scalar_out for a kernel with dtype selection selected_dtypes and
/// parameters (ctx, a, b, out).
template <template <typename> class Comparison, typename Selection>
Tensor& comparison_scalar_out(
    const Selection& selected_dtypes,
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out,
    const char* op_name) {
  const auto a_dtypes = selected_dtypes.template arg_dtypes<1>(a);
  const auto b_dtypes = selected_dtypes.template scalar_dtypes<2>(b);
  const auto out_dtypes = selected_dtypes.template arg_dtypes<3>(out);
  const auto compute_dtypes =
      selected_dtypes.template compute_dtypes<&comparison_scalar_compute_dtype>(
          a_dtypes, b_dtypes);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, a.sizes()) == Error::Ok, InvalidArgument, out);

  dispatch(
      ::executorch::runtime::kRealBDtypeGroup,
      compute_dtypes,
      ctx,
      op_name,
      [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
        apply_comparison_fn(
            [val_b](const CTYPE_COMPUTE val_a) {
              // TODO: rewrite this to be vectorization-capable.
              return Comparison<CTYPE_COMPUTE>()(val_a, val_b);
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<utils::SupportedTensorDtypes::REALHBBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<utils::SupportedTensorDtypes::REALHBBF16>(
                a_dtypes));
      });

  return out;
}

} // namespace internal
} // namespace native
} // namespace executor
} // namespace torch

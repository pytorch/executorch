/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace internal {

/**
 * Implements an op pattern for ops that take two broadcastable input tensors
 * and performs an element-wise binary logical operation `fn`.
 */
template <ET_OPERATOR_NAME_TYPE op_name>
Tensor& logical_tensor_out(
    bool (*fn)(bool, bool),
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, b, out), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx,
      resize_to_broadcast_target_size(a, b, out) == Error::Ok,
      InvalidArgument,
      out);

  utils::apply_bitensor_elementwise_fn<
      bool,
      op_name,
      utils::SupportedTensorDtypes::REALHBBF16>(
      // TODO: rewrite this to be vectorization-capable.
      fn,
      ctx,
      a,
      utils::SupportedTensorDtypes::REALHBBF16,
      b,
      utils::SupportedTensorDtypes::REALHBBF16,
      out);

  return out;
}

constexpr ScalarType logical_compute_dtype(ScalarType, ScalarType) {
  return ScalarType::Bool;
}

/// logical_tensor_out for a kernel with dtype selection selected_dtypes and
/// parameters (ctx, a, b, out). Static, like the op_name-keyed overload's
/// internal linkage, so that compilers inline the kernel's single call and
/// call fn directly.
template <typename Selection>
static Tensor& logical_tensor_out(
    const Selection& selected_dtypes,
    bool (*fn)(bool, bool),
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out,
    const char* op_name) {
  const auto a_dtypes = selected_dtypes.template arg_dtypes<1>(a);
  const auto b_dtypes = selected_dtypes.template arg_dtypes<2>(b);
  const auto out_dtypes = selected_dtypes.template arg_dtypes<3>(out);
  const auto compute_dtypes =
      selected_dtypes.template compute_dtypes<&logical_compute_dtype>(
          a_dtypes, b_dtypes);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, b, out), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx,
      resize_to_broadcast_target_size(a, b, out) == Error::Ok,
      InvalidArgument,
      out);

  dispatch(
      ::executorch::runtime::DtypeGroup<::executorch::runtime::dtype_bit(
          ScalarType::Bool)>{},
      compute_dtypes,
      ctx,
      op_name,
      [&](auto compute_dtype) {
        utils::apply_selected_elementwise_fn(
            // TODO: rewrite this to be vectorization-capable.
            fn,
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

} // namespace internal
} // namespace native
} // namespace executor
} // namespace torch

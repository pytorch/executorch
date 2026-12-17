/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cmath>

#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/kernels/portable/cpu/util/functional_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kFloatDtypeGroup;
using utils::SupportedTensorDtypes;

constexpr ScalarType sigmoid_compute_dtype(ScalarType in) {
  ScalarType compute_type =
      executorch::runtime::isFloatingType(in) ? in : ScalarType::Float;
  return utils::get_compute_type(compute_type);
}

} // namespace

using Tensor = executorch::aten::Tensor;

Tensor& sigmoid_out(KernelRuntimeContext& ctx, const Tensor& in, Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&sigmoid_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<2>(out);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&sigmoid_compute_dtype>(in_dtypes);

  (void)ctx;

  ET_KERNEL_CHECK(ctx, tensor_is_floating_type(out), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  // Resize for dynamic shape
  ET_KERNEL_CHECK_MSG(
      ctx,
      resize_tensor(out, in.sizes()) == Error::Ok,
      InvalidArgument,
      out,
      "Failed to resize output tensor.");

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "sigmoid.out");

  dispatch(
      kFloatDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        utils::apply_selected_elementwise_fn(
            [](const auto& val_in) {
              const auto one = static_cast<decltype(val_in)>(1.0);
              auto out_val = one / (one + executorch::math::exp(-val_in));
              return out_val;
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::FLOATHBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                in_dtypes));
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

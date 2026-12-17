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
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kRealHBF16DtypeGroup;
using utils::SupportedTensorDtypes;

// neg_out computes in in's dtype.
constexpr ScalarType neg_compute_dtype(ScalarType in) {
  return in;
}

} // namespace

using executorch::aten::Tensor;

Tensor& neg_out(KernelRuntimeContext& ctx, const Tensor& in, Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&neg_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<2>(out);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&neg_compute_dtype>(in_dtypes);

  (void)ctx;

  // Resize for dynamic shape
  ET_KERNEL_CHECK_MSG(
      ctx,
      resize_tensor(out, in.sizes()) == Error::Ok,
      InvalidArgument,
      out,
      "Failed to resize output tensor.");

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_shape_and_dtype(in, out), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  ET_DEFINE_OPERATOR_NAME(op_name, "neg.out");
  dispatch(
      kRealHBF16DtypeGroup,
      compute_dtypes,
      ctx,
      op_name,
      [&](auto compute_dtype) {
        utils::apply_selected_elementwise_fn(
            [](const auto& val_in) { return -val_in; },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::SAME_AS_COMMON>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                in_dtypes));
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

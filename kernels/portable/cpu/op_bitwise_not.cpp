/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cmath>

#include <executorch/kernels/portable/cpu/util/functional_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kIntDtypeGroup;

} // namespace

using executorch::aten::Tensor;

/**
 * Computes the bitwise NOT of the given input tensor. The input tensor must be
 * of Integral or Boolean types. For bool tensors, it computes the logical NOT.
 **/
Tensor&
bitwise_not_out(KernelRuntimeContext& ctx, const Tensor& in, Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&bitwise_not_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);

  (void)ctx;

  // Resize for dynamic shape
  ET_KERNEL_CHECK_MSG(
      ctx,
      resize_tensor(out, in.sizes()) == Error::Ok,
      InvalidArgument,
      out,
      "Failed to resize output tensor.");

  ET_KERNEL_CHECK(ctx, tensors_have_same_dtype(in, out), InvalidArgument, out);
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  static constexpr const char op_name[] = "bitwise_not.out";
  if (in.scalar_type() == executorch::aten::ScalarType::Bool) {
    apply_unary_map_fn(
        [](const bool val_in) { return !val_in; },
        in.const_data_ptr<bool>(),
        out.mutable_data_ptr<bool>(),
        in.numel());
  } else if (isIntegralType(in.scalar_type(), /*includeBool=*/false)) {
    dispatch(kIntDtypeGroup, in_dtypes, ctx, op_name, [&](auto in_dtype) {
      using CTYPE = typename decltype(in_dtype)::type;
      apply_unary_map_fn(
          [](const CTYPE val_in) { return ~val_in; },
          in.const_data_ptr<CTYPE>(),
          out.mutable_data_ptr<CTYPE>(),
          in.numel());
    });
  } else {
    ET_KERNEL_CHECK_MSG(
        ctx,
        false,
        InvalidArgument,
        out,
        "Unsupported input dtype %" PRId8,
        static_cast<int8_t>(in.scalar_type()));
  }

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/functional_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kComplexHDtypeGroup;
using ::executorch::runtime::kFloatHDtypeGroup;
using ::executorch::runtime::kRealHBF16DtypeGroup;

} // namespace

using executorch::aten::Tensor;

Tensor& abs_out(KernelRuntimeContext& ctx, const Tensor& in, Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&abs_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<2>(out);

  (void)ctx;

  // Resize for dynamic shape
  ET_KERNEL_CHECK_MSG(
      ctx,
      resize_tensor(out, in.sizes()) == Error::Ok,
      InvalidArgument,
      out,
      "Failed to resize output tensor.");

  const bool in_is_complex =
      executorch::runtime::isComplexType(in.scalar_type());
  ET_KERNEL_CHECK(
      ctx,
      in_is_complex || tensors_have_same_dtype(in, out),
      InvalidArgument,
      out);
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "abs.out");

  if (in_is_complex) {
    // NOTE: Elected not to add COMPLEXH to dtype_util.h for now
    // because I am not planning wide rollout of complex support; if
    // we do add SupportedTensorDtypes::COMPLEXH support, then we
    // should use it here.
    dispatch(kComplexHDtypeGroup, in_dtypes, ctx, op_name, [&](auto in_dtype) {
      using CTYPE_IN = typename decltype(in_dtype)::type;
      dispatch(
          kFloatHDtypeGroup, out_dtypes, ctx, op_name, [&](auto out_dtype) {
            using CTYPE_OUT = typename decltype(out_dtype)::type;
            apply_unary_map_fn<CTYPE_IN, CTYPE_OUT>(
                [](const CTYPE_IN val_in) -> CTYPE_OUT {
                  return static_cast<CTYPE_OUT>(sqrt(
                      val_in.real_ * val_in.real_ +
                      val_in.imag_ * val_in.imag_));
                },
                in.const_data_ptr<CTYPE_IN>(),
                out.mutable_data_ptr<CTYPE_OUT>(),
                in.numel());
          });
    });
  } else {
    dispatch(kRealHBF16DtypeGroup, in_dtypes, ctx, op_name, [&](auto in_dtype) {
      using CTYPE = typename decltype(in_dtype)::type;
      apply_unary_map_fn(
          [](const CTYPE val_in) {
            if (val_in < 0) {
              return static_cast<CTYPE>(-val_in);
            } else {
              return static_cast<CTYPE>(val_in);
            }
          },
          in.const_data_ptr<CTYPE>(),
          out.mutable_data_ptr<CTYPE>(),
          in.numel());
    });
  }

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

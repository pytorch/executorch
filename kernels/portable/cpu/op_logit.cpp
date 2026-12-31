/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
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

using ::executorch::runtime::kFloatDtypeGroup;
using ::executorch::runtime::kRealHBBF16DtypeGroup;

} // namespace

using executorch::aten::Tensor;

Tensor& logit_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    std::optional<double> eps,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&logit_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);

  (void)ctx;

  // Resize for dynamic shape
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  ET_KERNEL_CHECK(ctx, tensor_is_floating_type(out), InvalidArgument, out);

  dispatch(
      kRealHBBF16DtypeGroup, in_dtypes, ctx, "logit.out", [&](auto in_dtype) {
        using CTYPE_IN = typename decltype(in_dtype)::type;
        dispatch(
            kFloatDtypeGroup,
            out_dtypes,
            ctx,
            "logit.out",
            [&](auto out_dtype) {
              using CTYPE_OUT = typename decltype(out_dtype)::type;
              apply_unary_map_fn(
                  [eps](const CTYPE_IN val_in) {
                    CTYPE_OUT xi = static_cast<CTYPE_OUT>(val_in);
                    if (eps.has_value()) {
                      if (static_cast<double>(xi) < eps.value()) {
                        xi = static_cast<CTYPE_OUT>(eps.value());
                      } else if (static_cast<double>(xi) > 1 - eps.value()) {
                        xi = static_cast<CTYPE_OUT>(1 - eps.value());
                      }
                    }
                    return static_cast<CTYPE_OUT>(
                        log(xi / (static_cast<CTYPE_OUT>(1.0) - xi)));
                  },
                  in.const_data_ptr<CTYPE_IN>(),
                  out.mutable_data_ptr<CTYPE_OUT>(),
                  in.numel());
            });
      });
  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

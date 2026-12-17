/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cmath>
#include <type_traits>

#include <executorch/kernels/portable/cpu/util/functional_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {
namespace native {

using executorch::aten::Tensor;

namespace {

using ::executorch::runtime::kRealHBF16DtypeGroup;

// Rounds a floating point value to the closest integer. Values with a
// fractional part of exactly 0.5 are rounded to the closest even integer. Uses
// the implementation from torch/src/jit/runtime/register_ops_utils.h.
template <typename CTYPE>
inline CTYPE round_to_even(CTYPE a) {
  const double rounded = static_cast<double>(a - std::floor(a)) == 0.5
      ? (std::round(static_cast<double>(a) * 0.5) * 2.0)
      : static_cast<double>(std::round(a));
  if constexpr (
      std::is_same_v<CTYPE, executorch::aten::Half> ||
      std::is_same_v<CTYPE, executorch::aten::BFloat16>) {
    return static_cast<CTYPE>(static_cast<float>(rounded));
  } else {
    return static_cast<CTYPE>(rounded);
  }
}

} // namespace

Tensor& round_out(KernelRuntimeContext& ctx, const Tensor& in, Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&round_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);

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
      ctx,
      executorch::runtime::tensor_is_realhbf16_type(out),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  auto in_scalar_type = in.scalar_type();

  dispatch(
      kRealHBF16DtypeGroup, in_dtypes, ctx, "round.out", [&](auto in_dtype) {
        using CTYPE = typename decltype(in_dtype)::type;
        apply_unary_map_fn(
            [in_scalar_type](const CTYPE val_in) {
              if (isIntegralType(in_scalar_type, /*includeBool=*/false)) {
                return val_in;
              } else {
                return static_cast<CTYPE>(round_to_even<CTYPE>(val_in));
              }
            },
            in.const_data_ptr<CTYPE>(),
            out.mutable_data_ptr<CTYPE>(),
            in.numel());
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

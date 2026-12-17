/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cmath>

#include <executorch/kernels/portable/cpu/math_constants.h>
#include <executorch/kernels/portable/cpu/util/activation_ops_util.h>
#include <executorch/kernels/portable/cpu/util/functional_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kFloatHBF16DtypeGroup;

} // namespace

using Tensor = executorch::aten::Tensor;
using ScalarType = executorch::aten::ScalarType;
using string_view = std::string_view;

Tensor& gelu_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    string_view approximate,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&gelu_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);

  (void)ctx;

  ET_KERNEL_CHECK(
      ctx, check_gelu_args(in, approximate, out), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  // Compared once here: inside the dispatch lambda, GCC emits the comparisons
  // for every dtype.
  const bool is_tanh = approximate == "tanh";
  const bool is_none = approximate == "none";
  dispatch(
      kFloatHBF16DtypeGroup, in_dtypes, ctx, "gelu.out", [&](auto in_dtype) {
        using CTYPE = typename decltype(in_dtype)::type;
        if (is_tanh) {
          apply_unary_map_fn(
              [](const CTYPE x) {
                if (x == -std::numeric_limits<CTYPE>::infinity()) {
                  return static_cast<CTYPE>(0.0);
                } else if (x == std::numeric_limits<CTYPE>::infinity()) {
                  return std::numeric_limits<CTYPE>::infinity();
                }
                const CTYPE kBeta = M_SQRT2 * M_2_SQRTPI * 0.5;
                const CTYPE kKappa =
                    static_cast<CTYPE>(static_cast<float>(0.044715));

                const CTYPE x_cubed = x * x * x;
                const CTYPE inner = kBeta * (x + kKappa * x_cubed);
                const CTYPE ret = static_cast<CTYPE>(
                    0.5 * static_cast<double>(x) *
                    (1.0 + static_cast<double>(std::tanh(inner))));

                return ret;
              },
              in.const_data_ptr<CTYPE>(),
              out.mutable_data_ptr<CTYPE>(),
              in.numel());
        } else if (is_none) {
          apply_unary_map_fn(
              [](const CTYPE x) {
                if (x == -std::numeric_limits<CTYPE>::infinity()) {
                  return static_cast<CTYPE>(0.0);
                } else if (x == std::numeric_limits<CTYPE>::infinity()) {
                  return std::numeric_limits<CTYPE>::infinity();
                }
                return static_cast<CTYPE>(
                    0.5 * static_cast<double>(x) *
                    (1 + std::erf(static_cast<double>(x) * M_SQRT1_2)));
              },
              in.const_data_ptr<CTYPE>(),
              out.mutable_data_ptr<CTYPE>(),
              in.numel());
        } else {
          ET_CHECK_MSG(
              false,
              "Invalid approximation format: %.*s for gelu",
              static_cast<int>(approximate.length()),
              approximate.data());
        }
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

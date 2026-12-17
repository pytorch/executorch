/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <c10/util/irange.h>

#include <executorch/kernels/portable/cpu/util/reduce_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

#include <type_traits>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using ScalarType = executorch::aten::ScalarType;

namespace {

using ::executorch::runtime::kRealHBBF16DtypeGroup;

// `*` on bool trips -Wint-in-bool-context; for bool the product is `&&`.
template <typename T>
T multiply(T a, T b) {
  if constexpr (std::is_same_v<T, bool>) {
    return a && b;
  } else {
    return a * b;
  }
}

} // namespace

Tensor& prod_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    optional<ScalarType> dtype,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&prod_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);

  (void)ctx;

  ET_KERNEL_CHECK(
      ctx, check_prod_out_args(in, dtype, out), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, {}) == Error::Ok, InvalidArgument, out);

  static constexpr auto name = "prod.int_out";

  dispatch(kRealHBBF16DtypeGroup, in_dtypes, ctx, name, [&](auto in_dtype) {
    using CTYPE_IN = typename decltype(in_dtype)::type;
    dispatch(kRealHBBF16DtypeGroup, out_dtypes, ctx, name, [&](auto out_dtype) {
      using CTYPE_OUT = typename decltype(out_dtype)::type;
      const auto data_in = in.const_data_ptr<CTYPE_IN>();
      auto data_out = out.mutable_data_ptr<CTYPE_OUT>();
      data_out[0] = static_cast<CTYPE_OUT>(1);
      for (const auto i : c10::irange(in.numel())) {
        data_out[0] = multiply(data_out[0], static_cast<CTYPE_OUT>(data_in[i]));
      }
    });
  });

  return out;
}

Tensor& prod_int_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    int64_t dim,
    bool keepdim,
    optional<ScalarType> dtype,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&prod_int_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<5>(out);

  (void)ctx;

  ET_KERNEL_CHECK(
      ctx,
      check_reduction_args_single_dim(
          in, dim, keepdim, dtype, out, /*allow_empty_dim=*/true),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(
      ctx,
      resize_reduction_out(in, dim, keepdim, out) == Error::Ok,
      InvalidArgument,
      out);

  static constexpr auto name = "prod.int_out";

  dispatch(kRealHBBF16DtypeGroup, in_dtypes, ctx, name, [&](auto in_dtype) {
    using CTYPE_IN = typename decltype(in_dtype)::type;
    dispatch(kRealHBBF16DtypeGroup, out_dtypes, ctx, name, [&](auto out_dtype) {
      using CTYPE_OUT = typename decltype(out_dtype)::type;
      CTYPE_OUT* out_data = out.mutable_data_ptr<CTYPE_OUT>();
      const bool success = parallel_for_each_reduce_over_dim_output_index(
          in, dim, out, [&](const auto begin, const auto end) {
            for (const auto out_ix : c10::irange(begin, end)) {
              CTYPE_OUT prod = 1;
              if (in.numel() > 0) {
                std::tuple<CTYPE_OUT, long> acc =
                    map_reduce_over_dim<CTYPE_IN, CTYPE_OUT>(
                        [](CTYPE_IN v) { return static_cast<CTYPE_OUT>(v); },
                        [](CTYPE_OUT outv, long, CTYPE_OUT acc, long) {
                          return std::tuple<CTYPE_OUT, long>{
                              multiply(acc, outv), 0};
                        },
                        in,
                        dim,
                        out_ix);
                prod = std::get<0>(acc);
              }
              out_data[out_ix] = prod;
            }
          });
      ET_KERNEL_CHECK_MSG(ctx, success, Internal, , "parallel_for failed");
    });
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

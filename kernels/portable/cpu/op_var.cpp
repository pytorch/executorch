/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <cmath>

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/reduce_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kFloatHBF16DtypeGroup;

template <typename CTYPE_IN, typename CTYPE_OUT>
void compute_variance(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out,
    optional<ArrayRef<int64_t>> dim_list,
    const size_t num,
    const double denominator) {
  using ACC = typename executorch::runtime::
      promote_types<CTYPE_OUT, CTYPE_OUT, /*half_to_float=*/true>::type;
  // Inputs are converted to the output dtype first, as in ATen.
  const auto to_acc = [](CTYPE_IN v) {
    return static_cast<ACC>(static_cast<CTYPE_OUT>(v));
  };
  CTYPE_OUT* out_data = out.mutable_data_ptr<CTYPE_OUT>();
  if (num == 0 || denominator <= 0) {
    for (const auto out_ix : c10::irange(out.numel())) {
      out_data[out_ix] = static_cast<CTYPE_OUT>(NAN);
    }
  } else if (in.numel() > 0) {
    MapReduceOverDimListPlan plan(in, dim_list);
    const bool success = parallel_for_each_reduce_over_dim_list_output_index(
        in, dim_list, out, [&](const auto begin, const auto end) {
          for (const auto out_ix : c10::irange(begin, end)) {
            ACC sum = plan.execute<CTYPE_IN, ACC>(
                to_acc, [](ACC outv, ACC acc) { return acc + outv; }, out_ix);
            ACC mean = sum / static_cast<ACC>(num);
            ACC sum2 = plan.execute<CTYPE_IN, ACC>(
                [mean, to_acc](CTYPE_IN v) {
                  const ACC diff = to_acc(v) - mean;
                  return diff * diff;
                },
                [](ACC outv, ACC acc) { return acc + outv; },
                out_ix);
            out_data[out_ix] =
                static_cast<CTYPE_OUT>(static_cast<double>(sum2) / denominator);
          }
        });
    ET_KERNEL_CHECK_MSG(ctx, success, Internal, , "parallel_for failed");
  }
}

} // namespace

Tensor& var_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    optional<ArrayRef<int64_t>> dim_list,
    bool unbiased,
    bool keepdim,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&var_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<5>(out);

  (void)ctx;

  ET_KERNEL_CHECK(
      ctx,
      check_reduction_args(in, dim_list, keepdim, {}, out),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(ctx, tensor_is_floating_type(in), InvalidArgument, out);
  ET_KERNEL_CHECK(ctx, tensor_is_floating_type(out), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  ET_KERNEL_CHECK(ctx, tensor_is_default_dim_order(in), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx,
      resize_reduction_out(in, dim_list, keepdim, out) == Error::Ok,
      InvalidArgument,
      out);

  const size_t num = get_reduced_dim_product(in, dim_list);
  const size_t denom = unbiased ? num - 1 : num;

  static constexpr auto name = "var.out";

  dispatch(kFloatHBF16DtypeGroup, in_dtypes, ctx, name, [&](auto in_dtype) {
    using CTYPE_IN = typename decltype(in_dtype)::type;
    dispatch(kFloatHBF16DtypeGroup, out_dtypes, ctx, name, [&](auto out_dtype) {
      using CTYPE_OUT = typename decltype(out_dtype)::type;
      compute_variance<CTYPE_IN, CTYPE_OUT>(ctx, in, out, dim_list, num, denom);
    });
  });

  return out;
}

Tensor& var_correction_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    optional<ArrayRef<int64_t>> dim_list,
    const optional<Scalar>& correction,
    bool keepdim,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&var_correction_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<5>(out);

  (void)ctx;

  ET_KERNEL_CHECK(
      ctx,
      check_reduction_args(in, dim_list, keepdim, {}, out),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(
      ctx,
      resize_reduction_out(in, dim_list, keepdim, out) == Error::Ok,
      InvalidArgument,
      out);

  static constexpr auto name = "var.correction_out";

  double correction_val = 1;
  if (correction.has_value()) {
    correction_val = utils::scalar_to<double>(correction.value());
  }

  const size_t num = get_reduced_dim_product(in, dim_list);
  const double denom = num - correction_val;

  dispatch(kFloatHBF16DtypeGroup, in_dtypes, ctx, name, [&](auto in_dtype) {
    using CTYPE_IN = typename decltype(in_dtype)::type;
    dispatch(kFloatHBF16DtypeGroup, out_dtypes, ctx, name, [&](auto out_dtype) {
      using CTYPE_OUT = typename decltype(out_dtype)::type;
      compute_variance<CTYPE_IN, CTYPE_OUT>(ctx, in, out, dim_list, num, denom);
    });
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

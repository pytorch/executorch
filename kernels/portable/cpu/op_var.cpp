/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <algorithm>
#include <cmath>
#include <type_traits>

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/reduce_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {
namespace native {
namespace {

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
  const bool out_is_contiguous =
      is_contiguous_dim_order(out.dim_order().data(), out.dim());
  const auto out_offset = [&](const size_t out_ix) {
    return out_is_contiguous ? out_ix : reduction_out_offset(out, out_ix);
  };
  constexpr bool kFloatOrDouble =
      (std::is_same_v<CTYPE_IN, float> || std::is_same_v<CTYPE_IN, double>) &&
      (std::is_same_v<CTYPE_OUT, float> || std::is_same_v<CTYPE_OUT, double>);
  if (num == 0) {
    for (const auto out_ix : c10::irange(out.numel())) {
      out_data[out_ix] = static_cast<CTYPE_OUT>(NAN);
    }
  } else if (kFloatOrDouble && out.numel() == 1) {
    // As in ATen's std_var_all_cpu, a single float or double result takes the
    // mean in the input dtype, then sums squared deviations in double.
    const CTYPE_IN* in_data = in.const_data_ptr<CTYPE_IN>();
    CTYPE_IN sum = 0;
    for (const auto i : c10::irange(in.numel())) {
      sum += in_data[i];
    }
    const double mean =
        static_cast<double>(sum / static_cast<CTYPE_IN>(in.numel()));
    double sum_dx2 = 0;
    for (const auto i : c10::irange(in.numel())) {
      const double dx = static_cast<double>(in_data[i]) - mean;
      sum_dx2 += dx * dx;
    }
    out_data[0] = static_cast<CTYPE_OUT>(sum_dx2 / denominator);
  } else if (in.numel() > 0 && denominator == 0) {
    const ApplyOverDimListPlan plan(in, dim_list);
    const auto to_double = [](CTYPE_IN v) {
      return static_cast<double>(static_cast<CTYPE_OUT>(v));
    };
    const bool success = parallel_for_each_reduce_over_dim_list_output_index(
        in, dim_list, out, [&](const auto begin, const auto end) {
          for (const auto out_ix : c10::irange(begin, end)) {
            const double m2 =
                welford_mean_and_m2<CTYPE_IN>(plan, to_double, out_ix).second;
            out_data[out_offset(out_ix)] =
                static_cast<CTYPE_OUT>(m2 / denominator);
          }
        });
    ET_KERNEL_CHECK_MSG(ctx, success, Internal, , "parallel_for failed");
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
            out_data[out_offset(out_ix)] =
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

  ET_SWITCH_FLOATHBF16_TYPES(in.scalar_type(), ctx, name, CTYPE_IN, [&] {
    ET_SWITCH_FLOATHBF16_TYPES(out.scalar_type(), ctx, name, CTYPE_OUT, [&] {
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
  const double denom = std::max(num - correction_val, 0.0);

  ET_SWITCH_FLOATHBF16_TYPES(in.scalar_type(), ctx, name, CTYPE_IN, [&] {
    ET_SWITCH_FLOATHBF16_TYPES(out.scalar_type(), ctx, name, CTYPE_OUT, [&] {
      compute_variance<CTYPE_IN, CTYPE_OUT>(ctx, in, out, dim_list, num, denom);
    });
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

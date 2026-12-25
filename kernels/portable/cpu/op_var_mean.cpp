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

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/reduce_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace {

template <typename CTYPE_IN, typename CTYPE_OUT>
void compute_var_mean(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& var_out,
    Tensor& mean_out,
    optional<ArrayRef<int64_t>> dim_list,
    const size_t num,
    const double denominator) {
  using ACC = typename executorch::runtime::
      promote_types<CTYPE_OUT, CTYPE_OUT, /*half_to_float=*/true>::type;
  // Inputs are converted to the output dtype first, as in ATen.
  const auto to_acc = [](CTYPE_IN v) {
    return static_cast<ACC>(static_cast<CTYPE_OUT>(v));
  };
  CTYPE_OUT* var_data = var_out.mutable_data_ptr<CTYPE_OUT>();
  CTYPE_OUT* mean_data = mean_out.mutable_data_ptr<CTYPE_OUT>();
  const bool var_is_contiguous =
      is_contiguous_dim_order(var_out.dim_order().data(), var_out.dim());
  const bool mean_is_contiguous =
      is_contiguous_dim_order(mean_out.dim_order().data(), mean_out.dim());
  const auto var_offset = [&](const size_t out_ix) {
    return var_is_contiguous ? out_ix : reduction_out_offset(var_out, out_ix);
  };
  const auto mean_offset = [&](const size_t out_ix) {
    return mean_is_contiguous ? out_ix : reduction_out_offset(mean_out, out_ix);
  };
  if (num == 0) {
    for (const auto out_ix : c10::irange(var_out.numel())) {
      var_data[out_ix] = static_cast<CTYPE_OUT>(NAN);
      mean_data[out_ix] = static_cast<CTYPE_OUT>(NAN);
    }
  } else if (in.numel() > 0 && denominator == 0) {
    const ApplyOverDimListPlan plan(in, dim_list);
    const auto to_double = [](CTYPE_IN v) {
      return static_cast<double>(static_cast<CTYPE_OUT>(v));
    };
    const bool success = parallel_for_each_reduce_over_dim_list_output_index(
        in, dim_list, var_out, [&](const auto begin, const auto end) {
          for (const auto out_ix : c10::irange(begin, end)) {
            const auto [mean, m2] =
                welford_mean_and_m2<CTYPE_IN>(plan, to_double, out_ix);
            mean_data[mean_offset(out_ix)] = static_cast<CTYPE_OUT>(mean);
            var_data[var_offset(out_ix)] =
                static_cast<CTYPE_OUT>(m2 / denominator);
          }
        });
    ET_KERNEL_CHECK_MSG(ctx, success, Internal, , "parallel_for failed");
  } else if (in.numel() > 0) {
    // Fast path: contiguous tensor, single innermost dim reduction, same dtype.
    bool used_fast_path = false;
    if (dim_list.has_value() && dim_list.value().size() == 1 &&
        in.scalar_type() == var_out.scalar_type()) {
      const int64_t d = dim_list.value()[0] < 0 ? dim_list.value()[0] + in.dim()
                                                : dim_list.value()[0];
      if (d >= 0 && d < in.dim() && d == in.dim() - 1 &&
          tensor_is_contiguous(in) && var_is_contiguous && mean_is_contiguous) {
        used_fast_path = true;
        const int64_t reduce_size = in.size(d);
        const int64_t outer_size = in.numel() / reduce_size;
        const ACC cnum = static_cast<ACC>(num);
        const ACC cdenom = static_cast<ACC>(denominator);
        const CTYPE_IN* in_data = in.const_data_ptr<CTYPE_IN>();
        for (int64_t i = 0; i < outer_size; i++) {
          const CTYPE_IN* row = in_data + i * reduce_size;
          // Pass 1: compute mean
          ACC sum = 0;
          for (int64_t j = 0; j < reduce_size; j++) {
            sum += static_cast<ACC>(row[j]);
          }
          ACC mean = sum / cnum;
          mean_data[i] = static_cast<CTYPE_OUT>(mean);
          // Pass 2: compute variance
          ACC sum2 = 0;
          for (int64_t j = 0; j < reduce_size; j++) {
            ACC diff = static_cast<ACC>(row[j]) - mean;
            sum2 += diff * diff;
          }
          var_data[i] = static_cast<CTYPE_OUT>(sum2 / cdenom);
        }
      }
    }
    if (!used_fast_path) {
      MapReduceOverDimListPlan plan(in, dim_list);
      const bool success = parallel_for_each_reduce_over_dim_list_output_index(
          in, dim_list, var_out, [&](const auto begin, const auto end) {
            for (const auto out_ix : c10::irange(begin, end)) {
              // Pass 1: compute sum -> mean
              ACC sum = plan.execute<CTYPE_IN, ACC>(
                  to_acc, [](ACC outv, ACC acc) { return acc + outv; }, out_ix);
              ACC mean = sum / static_cast<ACC>(num);
              mean_data[mean_offset(out_ix)] = static_cast<CTYPE_OUT>(mean);
              // Pass 2: compute sum of squared deviations
              ACC sum2 = plan.execute<CTYPE_IN, ACC>(
                  [mean, to_acc](CTYPE_IN v) {
                    const ACC diff = to_acc(v) - mean;
                    return diff * diff;
                  },
                  [](ACC outv, ACC acc) { return acc + outv; },
                  out_ix);
              var_data[var_offset(out_ix)] = static_cast<CTYPE_OUT>(
                  static_cast<double>(sum2) / denominator);
            }
          });
      ET_KERNEL_CHECK_MSG(ctx, success, Internal, , "parallel_for failed");
    } // !used_fast_path
  }
}

} // namespace

std::tuple<Tensor&, Tensor&> var_mean_correction_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    optional<ArrayRef<int64_t>> dim_list,
    const optional<Scalar>& correction,
    bool keepdim,
    Tensor& out0,
    Tensor& out1) {
  (void)ctx;

  std::tuple<Tensor&, Tensor&> ret_val(out0, out1);

  ET_KERNEL_CHECK(
      ctx,
      check_reduction_args(in, dim_list, keepdim, {}, out0),
      InvalidArgument,
      ret_val);

  ET_KERNEL_CHECK(
      ctx,
      check_reduction_args(in, dim_list, keepdim, {}, out1),
      InvalidArgument,
      ret_val);

  ET_KERNEL_CHECK(
      ctx,
      resize_reduction_out(in, dim_list, keepdim, out0) == Error::Ok,
      InvalidArgument,
      ret_val);

  ET_KERNEL_CHECK(
      ctx,
      resize_reduction_out(in, dim_list, keepdim, out1) == Error::Ok,
      InvalidArgument,
      ret_val);

  static constexpr auto name = "var_mean.correction_out";

  double correction_val = 1;
  if (correction.has_value()) {
    correction_val = utils::scalar_to<double>(correction.value());
  }

  const size_t num = get_reduced_dim_product(in, dim_list);
  const double denom = std::max(num - correction_val, 0.0);

  ET_SWITCH_FLOATHBF16_TYPES(in.scalar_type(), ctx, name, CTYPE_IN, [&] {
    ET_SWITCH_FLOATHBF16_TYPES(out0.scalar_type(), ctx, name, CTYPE_OUT, [&] {
      compute_var_mean<CTYPE_IN, CTYPE_OUT>(
          ctx, in, out0, out1, dim_list, num, denom);
    });
  });

  return ret_val;
}

} // namespace native
} // namespace executor
} // namespace torch

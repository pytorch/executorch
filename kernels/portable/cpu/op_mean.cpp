/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <c10/util/irange.h>

#include <executorch/kernels/portable/cpu/util/kernel_ops_util.h>
#include <executorch/kernels/portable/cpu/util/reduce_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using ScalarType = executorch::aten::ScalarType;

Tensor& mean_dim_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    optional<ArrayRef<int64_t>> dim_list,
    bool keepdim,
    optional<ScalarType> dtype,
    Tensor& out) {
  (void)ctx;

  ET_KERNEL_CHECK(
      ctx,
      check_mean_dim_args(in, dim_list, keepdim, dtype, out),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(
      ctx,
      resize_reduction_out(in, dim_list, keepdim, out) == Error::Ok,
      InvalidArgument,
      out);

  const bool out_is_contiguous =
      is_contiguous_dim_order(out.dim_order().data(), out.dim());

  // Fast path: contiguous tensor, single innermost dim reduction, same dtype.
  // Bypasses generic MapReduceOverDimListPlan to use a tight vectorizable loop.
  if (in.numel() > 0 && dim_list.has_value() && dim_list.value().size() == 1 &&
      in.scalar_type() == out.scalar_type() && out_is_contiguous &&
      is_contiguous_dim_order(in.dim_order().data(), in.dim())) {
    const int64_t d = dim_list.value()[0] < 0 ? dim_list.value()[0] + in.dim()
                                              : dim_list.value()[0];
    if (d >= 0 && d < in.dim() && d == in.dim() - 1 &&
        tensor_is_contiguous(in)) {
      const int64_t reduce_size = in.size(d);
      const int64_t outer_size = in.numel() / reduce_size;

      // @lint-ignore CLANGTIDY facebook-hte-CArray
      static constexpr const char op_name[] = "mean.out";
      // Accumulate in double: the rounding error of a sequential float sum
      // grows with reduce_size.
      ET_SWITCH_FLOATHBF16_TYPES(in.scalar_type(), ctx, op_name, CTYPE, [&] {
        const CTYPE* in_data = in.const_data_ptr<CTYPE>();
        CTYPE* out_data = out.mutable_data_ptr<CTYPE>();
        const double denom = static_cast<double>(reduce_size);
        for (int64_t i = 0; i < outer_size; i++) {
          const CTYPE* row = in_data + i * reduce_size;
          double acc = 0;
          for (int64_t j = 0; j < reduce_size; j++) {
            acc += static_cast<double>(row[j]);
          }
          out_data[i] = static_cast<CTYPE>(acc / denom);
        }
      });
      return out;
    }
  }

  std::optional<MapReduceOverDimListPlan> plan;
  if (in.numel() > 0) {
    plan.emplace(in, dim_list);
  }
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  static constexpr const char op_name[] = "mean.out";
  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, op_name, CTYPE_IN, [&] {
    ET_SWITCH_FLOATHBF16_TYPES(out.scalar_type(), ctx, op_name, CTYPE_OUT, [&] {
      CTYPE_OUT* out_data = out.mutable_data_ptr<CTYPE_OUT>();
      const size_t num = get_reduced_dim_product(in, dim_list);
      const bool success = parallel_for_each_reduce_over_dim_list_output_index(
          in, dim_list, out, [&](const auto begin, const auto end) {
            for (const auto out_ix : c10::irange(begin, end)) {
              double sum = 0;
              if (plan.has_value()) {
                sum = plan->execute<CTYPE_IN, double>(
                    [](CTYPE_IN v) { return static_cast<double>(v); },
                    [](double outv, double acc) { return acc + outv; },
                    out_ix);
              }
              // The reduction plan indexes outputs in logical dimension order.
              size_t out_offset = out_ix;
              if (!out_is_contiguous) {
                out_offset = 0;
                size_t ix = out_ix;
                for (int64_t d = out.dim() - 1; d >= 0; --d) {
                  out_offset += (ix % out.size(d)) * out.strides()[d];
                  ix /= out.size(d);
                }
              }
              out_data[out_offset] =
                  static_cast<CTYPE_OUT>(sum / static_cast<double>(num));
            }
          });
      ET_KERNEL_CHECK_MSG(ctx, success, Internal, , "parallel_for failed");
    });
  });

  return out;
}

Tensor& mean_dtype_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    optional<ScalarType> dtype,
    Tensor& out) {
  return mean_dim_out(ctx, in, ArrayRef<int64_t>(), false, dtype, out);
}

} // namespace native
} // namespace executor
} // namespace torch

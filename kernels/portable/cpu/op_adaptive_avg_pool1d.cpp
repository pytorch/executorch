/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/kernel_ops_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using ScalarType = executorch::aten::ScalarType;
using IntArrayRef = executorch::aten::ArrayRef<int64_t>;

Tensor& adaptive_avg_pool1d_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    IntArrayRef output_size,
    Tensor& out) {
  ET_KERNEL_CHECK(
      ctx,
      check_adaptive_avg_pool1d_args(in, output_size, out),
      InvalidArgument,
      out);

  size_t output_ndim = 0;
  executorch::aten::SizesType output_sizes[kTensorDimensionLimit];
  get_adaptive_avg_pool1d_out_target_size(
      in, output_size, output_sizes, &output_ndim);

  ET_KERNEL_CHECK(
      ctx,
      output_size_is_valid({output_sizes, output_ndim}, 1),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(out, {output_sizes, output_ndim}) == Error::Ok,
      InvalidArgument,
      out);

  ScalarType in_type = in.scalar_type();

  static constexpr const char op_name[] = "adaptive_avg_pool1d.out";

  ET_SWITCH_FLOATHBF16_TYPES_AND(Long, in_type, ctx, op_name, CTYPE, [&]() {
    using AccumulateType = decltype(float{} + CTYPE{});
    const CTYPE* const in_ptr = in.const_data_ptr<CTYPE>();
    CTYPE* const out_ptr = out.mutable_data_ptr<CTYPE>();

    const size_t ndim = in.dim();
    const int64_t L_in = in.size(ndim - 1);
    const int64_t L_out = output_size[0];

    const size_t channels = in.size(ndim - 2);
    const size_t batch_size = ndim == 3 ? in.size(0) : 1;

    for (size_t b = 0; b < batch_size; ++b) {
      for (size_t c = 0; c < channels; ++c) {
        const size_t in_row = (b * channels + c) * L_in;
        const size_t out_row = (b * channels + c) * L_out;

        for (int64_t out_idx = 0; out_idx < L_out; out_idx++) {
          int64_t start = (out_idx * L_in) / L_out;
          int64_t end = ((out_idx + 1) * L_in + L_out - 1) / L_out;
          AccumulateType sum = 0;
          for (int64_t in_idx = start; in_idx < end; in_idx++) {
            sum += static_cast<AccumulateType>(in_ptr[in_row + in_idx]);
          }
          out_ptr[out_row + out_idx] = static_cast<CTYPE>(
              sum / static_cast<AccumulateType>(end - start));
        }
      }
    }
  });
  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

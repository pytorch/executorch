/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <executorch/kernels/portable/cpu/util/copy_ops_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using SizesType = executorch::aten::SizesType;
using Tensor = executorch::aten::Tensor;
using IntArrayRef = executorch::aten::ArrayRef<int64_t>;

namespace {

void increment_coordinate_permuted(
    const Tensor& tensor,
    size_t* const coordinate,
    IntArrayRef dims) {
  for (int i = dims.size() - 1; i >= 0; i--) {
    size_t d = dims[i] >= 0 ? dims[i] : dims[i] + tensor.dim();
    coordinate[d]++;
    if (static_cast<ssize_t>(coordinate[d]) == tensor.size(d)) {
      coordinate[d] = 0;
    } else {
      return;
    }
  }
}

} // namespace

Tensor& permute_copy_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    IntArrayRef dims,
    Tensor& out) {
  (void)ctx;

  ET_KERNEL_CHECK(
      ctx, check_permute_copy_args(in, dims, out), InvalidArgument, out);

  Tensor::SizesType expected_out_size[kTensorDimensionLimit];
  size_t expected_out_dim = 0;
  get_permute_copy_out_target_size(
      in, dims, expected_out_size, &expected_out_dim);
  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(out, {expected_out_size, expected_out_dim}) == Error::Ok,
      InvalidArgument,
      out);

  const auto in_type = out.scalar_type();

  size_t in_coord[kTensorDimensionLimit] = {0};
  size_t trailing_dims_memo[kTensorDimensionLimit];
  executorch::runtime::memoizeTrailingDims(in, trailing_dims_memo);

  // in and out must be the same dtype
  ET_SWITCH_ALL_TYPES(in_type, ctx, "permute_copy.out", CTYPE, [&] {
    const CTYPE* const in_data = in.const_data_ptr<CTYPE>();
    CTYPE* const out_data = out.mutable_data_ptr<CTYPE>();

    const bool out_is_default =
        executorch::runtime::tensor_data_is_in_default_dim_order(out);
    size_t out_strides[kTensorDimensionLimit];
    executorch::runtime::memoizeTrailingDims(out, out_strides);

    for (const auto i : c10::irange(out.numel())) {
      size_t out_ix = i;
      if (!out_is_default) {
        // in_coord[dims[j]] is the coordinate of element i of out in dim j.
        out_ix = 0;
        for (const auto j : c10::irange(out.dim())) {
          const size_t d = dims[j] >= 0 ? dims[j] : dims[j] + in.dim();
          out_ix += in_coord[d] * out_strides[j];
        }
      }
      out_data[out_ix] =
          in_data[executorch::runtime::coordinateToIndexWithTrailingDimsMemo(
              in, in_coord, trailing_dims_memo)];
      increment_coordinate_permuted(in, in_coord, dims);
    }
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

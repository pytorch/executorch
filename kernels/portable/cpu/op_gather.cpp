/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <cinttypes>
#include <cstdint>
#include <cstring>

#include <executorch/kernels/portable/cpu/util/index_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using ScalarType = executorch::aten::ScalarType;

Tensor& gather_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    int64_t dim,
    const Tensor& index,
    bool sparse_grad,
    Tensor& out) {
  (void)ctx;

  ET_KERNEL_CHECK(
      ctx,
      check_gather_args(in, dim, index, sparse_grad, out),
      InvalidArgument,
      out);

  if (dim < 0) {
    dim += nonzero_dim(in);
  }

  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(out, index.sizes()) == Error::Ok,
      InvalidArgument,
      out);

  static constexpr auto name = "gather.out";

  // Visit the elements of index in the default dim order. Each offset follows
  // the element at the same coordinate: in index, in out, which has the sizes
  // of index, and in `in` with dim left at zero, which is where the value read
  // from index goes. A 0-dim index has the one element.
  ssize_t in_steps[kTensorDimensionLimit];
  ssize_t index_steps[kTensorDimensionLimit];
  ssize_t out_steps[kTensorDimensionLimit];
  const ssize_t in_dim_stride =
      memoize_index_walk_steps(in, index, dim, in_steps);
  memoize_index_walk_steps(index, index, -1, index_steps);
  memoize_index_walk_steps(out, index, -1, out_steps);
  const int64_t* index_data = index.const_data_ptr<int64_t>();
  size_t coordinate[kTensorDimensionLimit] = {};

  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, name, CTYPE, [&]() {
    const CTYPE* in_data = in.const_data_ptr<CTYPE>();
    CTYPE* out_data = out.mutable_data_ptr<CTYPE>();

    ssize_t in_offset = 0;
    ssize_t index_offset = 0;
    ssize_t out_offset = 0;
    for ([[maybe_unused]] const auto ix : c10::irange(index.numel())) {
      out_data[out_offset] =
          in_data[in_offset + index_data[index_offset] * in_dim_stride];

      const ssize_t d = incrementCoordinate(index.sizes(), coordinate);
      if (d >= 0) {
        in_offset += in_steps[d];
        index_offset += index_steps[d];
        out_offset += out_steps[d];
      }
    }
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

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

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/copy_ops_util.h>
#include <executorch/kernels/portable/cpu/util/index_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using ScalarType = executorch::aten::ScalarType;

Tensor& scatter_src_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    int64_t dim,
    const Tensor& index,
    const Tensor& src,
    Tensor& out) {
  ET_KERNEL_CHECK(
      ctx,
      check_scatter_src_args(in, dim, index, src, out),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  if (dim < 0) {
    dim += nonzero_dim(in);
  }

  static constexpr auto name = "scatter.src_out";

  // Visit the elements of index in the default dim order. Each offset follows
  // the element at the same coordinate: in index, in src, and in out with dim
  // left at zero, which is where the value read from index goes. A 0-dim
  // index has the one element, which uses src[0].
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ssize_t index_steps[kTensorDimensionLimit];
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ssize_t src_steps[kTensorDimensionLimit];
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ssize_t out_steps[kTensorDimensionLimit];
  memoize_index_walk_steps(index, index, -1, index_steps);
  memoize_index_walk_steps(src, index, -1, src_steps);
  const ssize_t out_dim_stride =
      memoize_index_walk_steps(out, index, dim, out_steps);
  const int64_t* index_data = index.const_data_ptr<int64_t>();
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  size_t coordinate[kTensorDimensionLimit] = {};

  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, name, CTYPE, [&]() {
    const CTYPE* src_data = src.const_data_ptr<CTYPE>();
    CTYPE* out_data = out.mutable_data_ptr<CTYPE>();

    copy_across_dim_orders(in, out);

    ssize_t index_offset = 0;
    ssize_t src_offset = 0;
    ssize_t out_offset = 0;
    for ([[maybe_unused]] const auto ix : c10::irange(index.numel())) {
      out_data[out_offset + index_data[index_offset] * out_dim_stride] =
          src_data[src_offset];

      const ssize_t d = incrementCoordinate(index.sizes(), coordinate);
      if (d >= 0) {
        index_offset += index_steps[d];
        src_offset += src_steps[d];
        out_offset += out_steps[d];
      }
    }
  });

  return out;
}

Tensor& scatter_value_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    int64_t dim,
    const Tensor& index,
    const Scalar& value,
    Tensor& out) {
  (void)ctx;

  ET_KERNEL_CHECK(
      ctx,
      check_scatter_value_args(in, dim, index, value, out),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  if (dim < 0) {
    dim += nonzero_dim(in);
  }

  static constexpr auto name = "scatter.value_out";
  // Visit the elements of index in the default dim order. Each offset follows
  // the element at the same coordinate: in index, and in out with dim left at
  // zero, which is where the value read from index goes.
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ssize_t index_steps[kTensorDimensionLimit];
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ssize_t out_steps[kTensorDimensionLimit];
  memoize_index_walk_steps(index, index, -1, index_steps);
  const ssize_t out_dim_stride =
      memoize_index_walk_steps(out, index, dim, out_steps);
  const int64_t* index_data = index.const_data_ptr<int64_t>();
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  size_t coordinate[kTensorDimensionLimit] = {};

  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, name, CTYPE, [&]() {
    auto opt_val = utils::internal::check_overflow_scalar_cast<CTYPE>(value);
    ET_KERNEL_CHECK(ctx, opt_val.has_value(), InvalidArgument, );
    const CTYPE val = opt_val.value();
    CTYPE* out_data = out.mutable_data_ptr<CTYPE>();

    copy_across_dim_orders(in, out);

    ssize_t index_offset = 0;
    ssize_t out_offset = 0;
    for ([[maybe_unused]] const auto ix : c10::irange(index.numel())) {
      out_data[out_offset + index_data[index_offset] * out_dim_stride] = val;

      const ssize_t d = incrementCoordinate(index.sizes(), coordinate);
      if (d >= 0) {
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

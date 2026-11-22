/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <executorch/kernels/portable/cpu/util/index_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using ScalarType = executorch::aten::ScalarType;
using namespace executorch::ET_RUNTIME_NAMESPACE;

namespace {

template <typename CTYPE>
void scatter_add_helper(
    KernelRuntimeContext& ctx,
    const CTYPE* src_data,
    const int64_t* index_data,
    CTYPE* out_data,
    const Tensor& src,
    const Tensor& index,
    Tensor& out,
    int64_t dim) {
  // The index and src can be in any dim order, so both are read through their
  // strides.
  size_t index_strides[kTensorDimensionLimit];
  ET_KERNEL_CHECK(
      ctx,
      get_data_strides(index, index_strides) == Error::Ok,
      InvalidArgument, );
  size_t src_strides[kTensorDimensionLimit];
  ET_KERNEL_CHECK(
      ctx, get_data_strides(src, src_strides) == Error::Ok, InvalidArgument, );
  for (const auto ix : c10::irange(index.numel())) {
    size_t ix_coord[kTensorDimensionLimit];
    indexToCoordinate(index, ix, ix_coord);

    size_t index_ix = 0;
    for (const auto i : c10::irange(index.dim())) {
      index_ix += ix_coord[i] * index_strides[i];
    }
    size_t src_ix = 0;
    for (const auto i : c10::irange(src.dim())) {
      src_ix += ix_coord[i] * src_strides[i];
    }

    size_t out_coord[kTensorDimensionLimit];
    for (const auto i : c10::irange(out.dim())) {
      if (i == dim) {
        out_coord[i] = index_data[index_ix];
      } else {
        out_coord[i] = ix_coord[i];
      }
    }
    size_t out_ix = coordinateToIndex(out, out_coord);

    out_data[out_ix] += src_data[src_ix];
  }
}

} // namespace

Tensor& scatter_add_out(
    KernelRuntimeContext& ctx,
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src,
    Tensor& out) {
  ET_KERNEL_CHECK(
      ctx,
      check_scatter_add_args(self, dim, index, src, out),
      InvalidArgument,
      out);

  if (dim < 0) {
    dim += nonzero_dim(self);
  }

  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, self.sizes()) == Error::Ok, InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensor_data_is_in_default_dim_order(out), InvalidArgument, out);

  ScalarType self_type = self.scalar_type();

  ET_SWITCH_REALHBBF16_TYPES(self_type, ctx, "scatter_add.out", CTYPE, [&]() {
    const int64_t* index_data = index.const_data_ptr<int64_t>();
    const CTYPE* src_data = src.const_data_ptr<CTYPE>();
    CTYPE* out_data = out.mutable_data_ptr<CTYPE>();

    // out is written in the default dim order, the layout that ATen gives it.
    ET_KERNEL_CHECK(
        ctx,
        copy_to_default_dim_order(self, out_data) == Error::Ok,
        InvalidArgument, );

    if (index.numel() != 0) {
      if (self.dim() == 0) {
        out_data[0] +=
            static_cast<CTYPE>(nonempty_size(index, 0)) * src_data[0];
      } else {
        scatter_add_helper<CTYPE>(
            ctx, src_data, index_data, out_data, src, index, out, dim);
      }
    }
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

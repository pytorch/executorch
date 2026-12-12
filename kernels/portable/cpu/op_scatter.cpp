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
void scatter_src_helper(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    int64_t dim,
    const Tensor& index,
    const Tensor& src,
    Tensor& out) {
  const int64_t* index_data = index.const_data_ptr<int64_t>();
  const CTYPE* src_data = src.const_data_ptr<CTYPE>();
  CTYPE* out_data = out.mutable_data_ptr<CTYPE>();

  if (dim < 0) {
    dim += nonzero_dim(in);
  }

  if (index.dim() == 0) {
    out_data[index_data[0]] = src_data[0];
    return;
  }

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
    // @lint-ignore CLANGTIDY facebook-hte-CArray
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

    // @lint-ignore CLANGTIDY facebook-hte-CArray
    size_t out_coord[kTensorDimensionLimit];
    for (const auto i : c10::irange(out.dim())) {
      if (i == dim) {
        out_coord[i] = index_data[index_ix];
      } else {
        out_coord[i] = ix_coord[i];
      }
    }
    size_t out_ix = coordinateToIndex(out, out_coord);

    out_data[out_ix] = src_data[src_ix];
  }
}

template <typename CTYPE, typename CTYPE_VAL>
void scatter_value_helper(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    int64_t dim,
    const Tensor& index,
    CTYPE_VAL val,
    Tensor& out) {
  const int64_t* index_data = index.const_data_ptr<int64_t>();
  CTYPE* out_data = out.mutable_data_ptr<CTYPE>();

  if (dim < 0) {
    dim += nonzero_dim(in);
  }

  size_t index_strides[kTensorDimensionLimit];
  ET_KERNEL_CHECK(
      ctx,
      get_data_strides(index, index_strides) == Error::Ok,
      InvalidArgument, );
  for (const auto ix : c10::irange(index.numel())) {
    // @lint-ignore CLANGTIDY facebook-hte-CArray
    size_t ix_coord[kTensorDimensionLimit];
    indexToCoordinate(index, ix, ix_coord);

    size_t index_ix = 0;
    for (const auto i : c10::irange(index.dim())) {
      index_ix += ix_coord[i] * index_strides[i];
    }

    // @lint-ignore CLANGTIDY facebook-hte-CArray
    size_t out_coord[kTensorDimensionLimit];
    for (const auto i : c10::irange(out.dim())) {
      if (i == dim) {
        out_coord[i] = index_data[index_ix];
      } else {
        out_coord[i] = ix_coord[i];
      }
    }
    size_t out_ix = coordinateToIndex(out, out_coord);

    out_data[out_ix] = static_cast<CTYPE>(val);
  }
}

} // namespace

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

  ET_KERNEL_CHECK(
      ctx, tensor_data_is_in_default_dim_order(out), InvalidArgument, out);

  static constexpr auto name = "scatter.src_out";

  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, name, CTYPE, [&]() {
    // out is written in the default dim order, the layout that ATen gives it.
    ET_KERNEL_CHECK(
        ctx,
        copy_to_default_dim_order(in, out.mutable_data_ptr()) == Error::Ok,
        InvalidArgument, );
    scatter_src_helper<CTYPE>(ctx, in, dim, index, src, out);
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

  ET_KERNEL_CHECK(
      ctx, tensor_data_is_in_default_dim_order(out), InvalidArgument, out);

  static constexpr auto name = "scatter.value_out";

  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, name, CTYPE, [&]() {
    auto opt_val = utils::internal::check_overflow_scalar_cast<CTYPE>(value);
    ET_KERNEL_CHECK(ctx, opt_val.has_value(), InvalidArgument, );
    auto val = opt_val.value();
    ET_KERNEL_CHECK(
        ctx,
        copy_to_default_dim_order(in, out.mutable_data_ptr()) == Error::Ok,
        InvalidArgument, );
    scatter_value_helper<CTYPE>(ctx, in, dim, index, val, out);
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

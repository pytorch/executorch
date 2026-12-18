/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <c10/util/irange.h>
#include <cstring>

#include <executorch/kernels/portable/cpu/util/reduce_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {
namespace native {
namespace {

bool check_flip_args(const Tensor& in, IntArrayRef dims, const Tensor& out) {
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));
  return check_dim_list_is_valid(in, dims);
}

size_t unflip_flat_ix(size_t ix, const Tensor& in, ArrayRef<bool> flip_dim) {
  size_t ix_coord[kTensorDimensionLimit];
  indexToCoordinate(in, ix, ix_coord);

  size_t unflip_coord[kTensorDimensionLimit];
  for (const auto d : c10::irange(in.dim())) {
    if (flip_dim[d]) {
      unflip_coord[d] = in.size(d) - ix_coord[d] - 1;
    } else {
      unflip_coord[d] = ix_coord[d];
    }
  }

  return coordinateToIndex(in, unflip_coord);
}

// The loop of flip_out for an out that is not in the default dim order, where
// element ix of out is not at offset ix. It moves each element as bytes, so it
// does not depend on the dtype.
void flip_into_strided_out(
    const Tensor& in,
    ArrayRef<bool> flip_dim,
    Tensor& out) {
  size_t out_strides[kTensorDimensionLimit];
  executorch::runtime::memoizeTrailingDims(out, out_strides);
  const char* in_data = static_cast<const char*>(in.const_data_ptr());
  char* out_data = static_cast<char*>(out.mutable_data_ptr());
  const size_t element_size = in.element_size();

  for (const auto ix : c10::irange(in.numel())) {
    size_t coord[kTensorDimensionLimit];
    indexToCoordinate(in, ix, coord);
    const size_t out_ix =
        executorch::runtime::coordinateToIndexWithTrailingDimsMemo(
            out, coord, out_strides);
    for (const auto d : c10::irange(in.dim())) {
      if (flip_dim[d]) {
        coord[d] = in.size(d) - coord[d] - 1;
      }
    }
    std::memcpy(
        out_data + out_ix * element_size,
        in_data + coordinateToIndex(in, coord) * element_size,
        element_size);
  }
}

} // namespace

Tensor& flip_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    IntArrayRef dims,
    Tensor& out) {
  (void)ctx;

  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  ET_KERNEL_CHECK(ctx, check_flip_args(in, dims, out), InvalidArgument, out);

  bool flip_dim_data[kTensorDimensionLimit];
  for (const auto i : c10::irange(in.dim())) {
    flip_dim_data[i] = false;
  }
  for (const auto i : c10::irange(dims.size())) {
    const auto d = dims[i] < 0 ? dims[i] + nonzero_dim(in) : dims[i];
    flip_dim_data[d] = true;
  }
  size_t flip_dim_length = static_cast<size_t>(in.dim()); // NOLINT
  ArrayRef<bool> flip_dim(flip_dim_data, flip_dim_length);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  static constexpr const char op_name[] = "flip_out";

  const bool out_is_default =
      executorch::runtime::tensor_data_is_in_default_dim_order(out);

  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, op_name, CTYPE, [&] {
    if (!out_is_default) {
      flip_into_strided_out(in, flip_dim, out);
      return;
    }
    const CTYPE* in_data = in.const_data_ptr<CTYPE>();
    CTYPE* out_data = out.mutable_data_ptr<CTYPE>();

    for (const auto ix : c10::irange(in.numel())) {
      out_data[ix] = in_data[unflip_flat_ix(ix, in, flip_dim)];
    }
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

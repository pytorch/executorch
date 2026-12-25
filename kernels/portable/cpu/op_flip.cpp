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

// flip_out visits the elements of out in the default dim order, following in
// `in` the offset of the element that each one takes. Writes the steps of that
// offset, see memoizeOffsetSteps, and returns where it starts. A flipped dim
// is walked backwards from its last element.
ssize_t memoize_flipped_steps(
    const Tensor& in,
    ArrayRef<bool> flip_dim,
    ssize_t in_steps[kTensorDimensionLimit]) {
  size_t strides[kTensorDimensionLimit];
  executorch::runtime::memoizeTrailingDims(in, strides);
  ssize_t walk_strides[kTensorDimensionLimit];
  ssize_t start = 0;
  for (const auto d : c10::irange(in.dim())) {
    const auto stride = static_cast<ssize_t>(strides[d]);
    if (flip_dim[d]) {
      walk_strides[d] = -stride;
      start += stride * (in.size(d) - 1);
    } else {
      walk_strides[d] = stride;
    }
  }
  memoizeOffsetSteps(in.sizes(), walk_strides, in_steps);
  return start;
}

// The loop of flip_out for an out that is not in the default dim order, where
// element ix of out is not at offset ix. It moves each element as bytes, so it
// does not depend on the dtype.
void flip_into_strided_out(
    const Tensor& in,
    const ssize_t* in_steps,
    ssize_t in_offset,
    Tensor& out) {
  ssize_t out_steps[kTensorDimensionLimit];
  memoizeOffsetSteps(out, out_steps);
  const char* in_data = static_cast<const char*>(in.const_data_ptr());
  char* out_data = static_cast<char*>(out.mutable_data_ptr());
  const size_t element_size = in.element_size();

  size_t coordinate[kTensorDimensionLimit] = {};
  ssize_t out_offset = 0;
  for ([[maybe_unused]] const auto ix : c10::irange(in.numel())) {
    std::memcpy(
        out_data + out_offset * element_size,
        in_data + in_offset * element_size,
        element_size);
    const ssize_t d = incrementCoordinate(in.sizes(), coordinate);
    if (d >= 0) {
      in_offset += in_steps[d];
      out_offset += out_steps[d];
    }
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
  ssize_t in_steps[kTensorDimensionLimit];
  const ssize_t in_start = memoize_flipped_steps(in, flip_dim, in_steps);
  size_t coordinate[kTensorDimensionLimit] = {};

  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, op_name, CTYPE, [&] {
    if (!out_is_default) {
      flip_into_strided_out(in, in_steps, in_start, out);
      return;
    }
    const CTYPE* in_data = in.const_data_ptr<CTYPE>();
    CTYPE* out_data = out.mutable_data_ptr<CTYPE>();

    ssize_t in_offset = in_start;
    for (const auto ix : c10::irange(in.numel())) {
      out_data[ix] = in_data[in_offset];
      const ssize_t d = incrementCoordinate(in.sizes(), coordinate);
      if (d >= 0) {
        in_offset += in_steps[d];
      }
    }
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

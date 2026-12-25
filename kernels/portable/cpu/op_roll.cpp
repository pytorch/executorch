/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <cstddef>
#include <cstring>

namespace torch {
namespace executor {
namespace native {
namespace {

bool check_roll_args(
    const Tensor& in,
    IntArrayRef shifts,
    IntArrayRef dims,
    const Tensor& out) {
  ET_LOG_AND_RETURN_IF_FALSE(tensor_has_rank_greater_or_equal_to(in, 1));
  if (in.numel() > 0) {
    for (const auto& d : dims) {
      ET_LOG_AND_RETURN_IF_FALSE(dim_is_valid(d, in.dim()));
    }
  }
  ET_LOG_AND_RETURN_IF_FALSE(!shifts.empty());
  ET_LOG_AND_RETURN_IF_FALSE(shifts.size() == dims.size());
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));
  return true;
}

// roll_out visits the elements of out in the default dim order, following in
// `in` the offset of the element that each one takes: the one whose coordinate
// is back by the shift of every dim, wrapping around. Writes the steps of that
// offset, see memoizeOffsetSteps, and returns where it starts. On top of its
// step, a dim d that reaches wrap_coord[d] in out has gone past the end of
// `in`, which takes the offset back by wrap_distance[d]. `in` must have at
// least one element.
ssize_t memoize_rolled_steps(
    const Tensor& in,
    IntArrayRef dim_shifts,
    ssize_t in_steps[kTensorDimensionLimit],
    size_t wrap_coord[kTensorDimensionLimit],
    ssize_t wrap_distance[kTensorDimensionLimit]) {
  size_t strides[kTensorDimensionLimit];
  executorch::runtime::memoizeTrailingDims(in, strides);
  ssize_t start = 0;
  // How far the dims after d move the offset when they go back to zero in out.
  ssize_t later_dims = 0;
  for (auto d = in.dim() - 1; d >= 0; --d) {
    const ssize_t size = in.size(d);
    const auto stride = static_cast<ssize_t>(strides[d]);
    // The first element of out along d takes this one of in.
    const ssize_t first = (size - dim_shifts[d] % size) % size;
    start += first * stride;
    in_steps[d] = stride + later_dims;
    wrap_coord[d] = static_cast<size_t>(size - first);
    wrap_distance[d] = size * stride;
    // Going back to zero in out is one more step in `in`, which wraps around
    // there when its first element is the one that out starts with.
    later_dims += first == 0 ? -(size - 1) * stride : stride;
  }
  return start;
}

// The loop of roll_out for an out that is not in the default dim order, where
// element ix of out is not at offset ix. It moves each element as bytes, so it
// does not depend on the dtype.
void roll_into_strided_out(
    const Tensor& in,
    const ssize_t* in_steps,
    const size_t* wrap_coord,
    const ssize_t* wrap_distance,
    ssize_t in_offset,
    Tensor& out) {
  ssize_t out_steps[kTensorDimensionLimit];
  memoizeOffsetSteps(out, out_steps);
  const char* in_data = static_cast<const char*>(in.const_data_ptr());
  char* out_data = static_cast<char*>(out.mutable_data_ptr());
  const size_t element_size = in.element_size();

  size_t coordinate[kTensorDimensionLimit] = {};
  ssize_t out_offset = 0;
  for ([[maybe_unused]] const auto ix : c10::irange(out.numel())) {
    std::memcpy(
        out_data + out_offset * element_size,
        in_data + in_offset * element_size,
        element_size);
    const ssize_t d = incrementCoordinate(out.sizes(), coordinate);
    if (d >= 0) {
      in_offset += in_steps[d];
      if (coordinate[d] == wrap_coord[d]) {
        in_offset -= wrap_distance[d];
      }
      out_offset += out_steps[d];
    }
  }
}

} // namespace

Tensor& roll_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    IntArrayRef shifts,
    IntArrayRef dims,
    Tensor& out) {
  (void)ctx;

  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, check_roll_args(in, shifts, dims, out), InvalidArgument, out);

  if (in.numel() == 0) {
    return out;
  }

  int64_t dim_shift_array[kTensorDimensionLimit];
  for (const auto i : c10::irange(in.dim())) {
    dim_shift_array[i] = 0;
  }
  for (const auto i : c10::irange(dims.size())) {
    const auto d = dims[i] < 0 ? dims[i] + in.dim() : dims[i];
    dim_shift_array[d] += shifts[i];
  }

  size_t dim_shift_array_length = static_cast<size_t>(in.dim()); // NOLINT
  IntArrayRef dim_shifts(dim_shift_array, dim_shift_array_length);

  static constexpr auto name = "roll.out";

  const bool out_is_default =
      executorch::runtime::tensor_data_is_in_default_dim_order(out);
  ssize_t in_steps[kTensorDimensionLimit];
  size_t wrap_coord[kTensorDimensionLimit];
  ssize_t wrap_distance[kTensorDimensionLimit];
  const ssize_t in_start =
      memoize_rolled_steps(in, dim_shifts, in_steps, wrap_coord, wrap_distance);
  size_t coordinate[kTensorDimensionLimit] = {};

  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, name, CTYPE, [&] {
    if (!out_is_default) {
      roll_into_strided_out(
          in, in_steps, wrap_coord, wrap_distance, in_start, out);
      return;
    }
    const CTYPE* in_data = in.const_data_ptr<CTYPE>();
    CTYPE* out_data = out.mutable_data_ptr<CTYPE>();

    ssize_t in_offset = in_start;
    for (const auto ix : c10::irange(out.numel())) {
      out_data[ix] = in_data[in_offset];
      const ssize_t d = incrementCoordinate(out.sizes(), coordinate);
      if (d >= 0) {
        in_offset += in_steps[d];
        if (coordinate[d] == wrap_coord[d]) {
          in_offset -= wrap_distance[d];
        }
      }
    }
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

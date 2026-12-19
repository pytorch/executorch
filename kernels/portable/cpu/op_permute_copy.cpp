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
#include <cstring>

namespace torch {
namespace executor {
namespace native {

using SizesType = executorch::aten::SizesType;
using Tensor = executorch::aten::Tensor;
using IntArrayRef = executorch::aten::ArrayRef<int64_t>;

namespace {

// Fills in_steps with what to add to the offset of the current element of in
// when incrementCoordinate() over the sizes of out returns each dim. Dim j of
// out is dim dims[j] of in, so walking out in logical order moves through in
// by the strides of in, permuted.
void memoize_permuted_steps(
    const Tensor& in,
    IntArrayRef dims,
    const Tensor& out,
    ssize_t in_steps[kTensorDimensionLimit]) {
  size_t in_strides[kTensorDimensionLimit];
  executorch::runtime::memoizeTrailingDims(in, in_strides);
  ssize_t permuted_strides[kTensorDimensionLimit];
  for (const auto j : c10::irange(out.dim())) {
    const size_t d = dims[j] >= 0 ? dims[j] : dims[j] + in.dim();
    permuted_strides[j] = static_cast<ssize_t>(in_strides[d]);
  }
  memoizeOffsetSteps(out.sizes(), permuted_strides, in_steps);
}

// The loop of permute_copy_out for an out that is not in the default dim order,
// where element i of out is not at offset i. It moves each element as bytes, so
// it depends only on the element size. kElementSize is that size, or 0 when it
// is known only at run time.
template <size_t kElementSize>
void permute_copy_into_strided_out_impl(
    const Tensor& in,
    const ssize_t* in_steps,
    Tensor& out) {
  const ssize_t element_size = static_cast<ssize_t>(
      kElementSize != 0 ? kElementSize : in.element_size());
  ssize_t out_steps[kTensorDimensionLimit];
  memoizeOffsetSteps(out, out_steps);
  size_t out_coord[kTensorDimensionLimit] = {0};
  const char* in_data = static_cast<const char*>(in.const_data_ptr());
  char* out_data = static_cast<char*>(out.mutable_data_ptr());

  for ([[maybe_unused]] const auto i : c10::irange(out.numel())) {
    std::memcpy(out_data, in_data, static_cast<size_t>(element_size));
    const ssize_t d = incrementCoordinate(out.sizes(), out_coord);
    if (d >= 0) {
      in_data += in_steps[d] * element_size;
      out_data += out_steps[d] * element_size;
    }
  }
}

// A fixed element size lets the compiler turn each copy into a single move.
void permute_copy_into_strided_out(
    const Tensor& in,
    const ssize_t* in_steps,
    Tensor& out) {
  switch (in.element_size()) {
    case 1:
      permute_copy_into_strided_out_impl<1>(in, in_steps, out);
      break;
    case 2:
      permute_copy_into_strided_out_impl<2>(in, in_steps, out);
      break;
    case 4:
      permute_copy_into_strided_out_impl<4>(in, in_steps, out);
      break;
    case 8:
      permute_copy_into_strided_out_impl<8>(in, in_steps, out);
      break;
    default:
      permute_copy_into_strided_out_impl<0>(in, in_steps, out);
      break;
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

  // in_offset follows the element of in that goes to the current element of
  // out, with no division or multiplication per element.
  size_t out_coord[kTensorDimensionLimit] = {0};
  ssize_t in_steps[kTensorDimensionLimit];
  memoize_permuted_steps(in, dims, out, in_steps);

  const bool out_is_default =
      executorch::runtime::tensor_data_is_in_default_dim_order(out);

  // in and out must be the same dtype
  ET_SWITCH_ALL_TYPES(in_type, ctx, "permute_copy.out", CTYPE, [&] {
    if (!out_is_default) {
      permute_copy_into_strided_out(in, in_steps, out);
      return;
    }
    const CTYPE* const in_data = in.const_data_ptr<CTYPE>();
    CTYPE* const out_data = out.mutable_data_ptr<CTYPE>();

    ssize_t in_offset = 0;
    for (const auto i : c10::irange(out.numel())) {
      out_data[i] = in_data[in_offset];
      const ssize_t d = incrementCoordinate(out.sizes(), out_coord);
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

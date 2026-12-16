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

// The loop of permute_copy_out for an out that is not in the default dim order,
// where element i of out is not at offset i. It moves each element as bytes, so
// it depends only on the element size. kElementSize is that size, or 0 when it
// is known only at run time.
template <size_t kElementSize>
void permute_copy_into_strided_out_impl(
    const Tensor& in,
    IntArrayRef dims,
    Tensor& out) {
  const size_t element_size =
      kElementSize != 0 ? kElementSize : in.element_size();
  size_t in_coord[kTensorDimensionLimit] = {0};
  size_t in_strides[kTensorDimensionLimit];
  size_t out_strides[kTensorDimensionLimit];
  executorch::runtime::memoizeTrailingDims(in, in_strides);
  executorch::runtime::memoizeTrailingDims(out, out_strides);
  const char* in_data = static_cast<const char*>(in.const_data_ptr());
  char* out_data = static_cast<char*>(out.mutable_data_ptr());

  for ([[maybe_unused]] const auto i : c10::irange(out.numel())) {
    // in_coord[dims[j]] is the coordinate of element i of out in dim j.
    size_t out_ix = 0;
    for (const auto j : c10::irange(out.dim())) {
      const size_t d = dims[j] >= 0 ? dims[j] : dims[j] + in.dim();
      out_ix += in_coord[d] * out_strides[j];
    }
    std::memcpy(
        out_data + out_ix * element_size,
        in_data +
            executorch::runtime::coordinateToIndexWithTrailingDimsMemo(
                in, in_coord, in_strides) *
                element_size,
        element_size);
    increment_coordinate_permuted(in, in_coord, dims);
  }
}

// A fixed element size lets the compiler turn each copy into a single move.
void permute_copy_into_strided_out(
    const Tensor& in,
    IntArrayRef dims,
    Tensor& out) {
  switch (in.element_size()) {
    case 1:
      permute_copy_into_strided_out_impl<1>(in, dims, out);
      break;
    case 2:
      permute_copy_into_strided_out_impl<2>(in, dims, out);
      break;
    case 4:
      permute_copy_into_strided_out_impl<4>(in, dims, out);
      break;
    case 8:
      permute_copy_into_strided_out_impl<8>(in, dims, out);
      break;
    default:
      permute_copy_into_strided_out_impl<0>(in, dims, out);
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

  size_t in_coord[kTensorDimensionLimit] = {0};
  size_t trailing_dims_memo[kTensorDimensionLimit];
  executorch::runtime::memoizeTrailingDims(in, trailing_dims_memo);

  const bool out_is_default =
      executorch::runtime::tensor_data_is_in_default_dim_order(out);

  // in and out must be the same dtype
  ET_SWITCH_ALL_TYPES(in_type, ctx, "permute_copy.out", CTYPE, [&] {
    if (!out_is_default) {
      permute_copy_into_strided_out(in, dims, out);
      return;
    }
    const CTYPE* const in_data = in.const_data_ptr<CTYPE>();
    CTYPE* const out_data = out.mutable_data_ptr<CTYPE>();

    for (const auto i : c10::irange(out.numel())) {
      out_data[i] =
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

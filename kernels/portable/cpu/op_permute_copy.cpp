/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>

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

// One loop over the input: `size` elements, `stride` elements apart.
struct Loop {
  size_t size;
  size_t stride;
};

// The loops that read the input in output order, outermost first. Dimensions of
// size 1 are dropped, and dimensions that are also adjacent in the input are
// merged. The last loop has stride 1, so it is a bulk copy, when the last
// dimension stays last. Returns the number of loops, at least 1.
size_t permuted_loops(
    const Tensor& in,
    IntArrayRef dims,
    Loop (&loops)[kTensorDimensionLimit]) {
  size_t strides[kTensorDimensionLimit];
  executorch::runtime::memoizeTrailingDims(in, strides);

  size_t count = 0;
  for (const auto i : c10::irange(dims.size())) {
    const size_t d = ET_NORMALIZE_IX(dims[i], in.dim());
    const Loop loop{static_cast<size_t>(in.size(d)), strides[d]};
    if (loop.size == 1) {
      continue;
    }
    if (count > 0 && loops[count - 1].stride == loop.size * loop.stride) {
      loops[count - 1] = {loops[count - 1].size * loop.size, loop.stride};
    } else {
      loops[count++] = loop;
    }
  }
  if (count == 0) {
    loops[count++] = {1, 1};
  }
  return count;
}

template <typename CTYPE>
CTYPE* copy_row(const CTYPE* in, CTYPE* out, const Loop& loop) {
  if (loop.stride == 1) {
    return std::copy_n(in, loop.size, out);
  }
  for (size_t i = 0; i < loop.size; ++i) {
    out[i] = in[i * loop.stride];
  }
  return out + loop.size;
}

// Writes the output in order and returns its end.
template <typename CTYPE>
CTYPE*
copy_loops(const CTYPE* in, CTYPE* out, const Loop* loops, size_t count) {
  if (count == 1) {
    return copy_row(in, out, loops[0]);
  }
  for (size_t i = 0; i < loops[0].size; ++i) {
    const CTYPE* const block = in + i * loops[0].stride;
    // Without a recursive call per row.
    out = count == 2 ? copy_row(block, out, loops[1])
                     : copy_loops(block, out, loops + 1, count - 1);
  }
  return out;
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

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  Tensor::SizesType expected_out_size[kTensorDimensionLimit];
  size_t expected_out_dim = 0;
  get_permute_copy_out_target_size(
      in, dims, expected_out_size, &expected_out_dim);
  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(out, {expected_out_size, expected_out_dim}) == Error::Ok,
      InvalidArgument,
      out);

  // The loops are bounded by the sizes, not by numel(), which can wrap.
  ET_KERNEL_CHECK(
      ctx,
      executorch::aten::safe_numel(in.sizes().data(), in.dim()).ok(),
      InvalidArgument,
      out);

  const auto in_type = out.scalar_type();

  Loop loops[kTensorDimensionLimit];
  const size_t count = permuted_loops(in, dims, loops);

  // in and out must be the same dtype
  ET_SWITCH_ALL_TYPES(in_type, ctx, "permute_copy.out", CTYPE, [&] {
    if (out.numel() == 0) {
      return;
    }
    copy_loops(
        in.const_data_ptr<CTYPE>(),
        out.mutable_data_ptr<CTYPE>(),
        loops,
        count);
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

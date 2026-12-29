/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <algorithm>
#include <limits>
#include <tuple>

#include <executorch/kernels/portable/cpu/util/kernel_ops_util.h>
#include <executorch/kernels/portable/cpu/util/math_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using IntArrayRef = executorch::aten::ArrayRef<int64_t>;

namespace {

struct PoolWindow {
  int64_t start;
  int64_t end;
  int64_t step;
};

PoolWindow compute_pool_window(
    int64_t out_pos,
    int64_t in_size,
    int64_t kernel,
    int64_t stride,
    int64_t pad,
    int64_t dilation) {
  int64_t start = out_pos * stride - pad;
  const int64_t end = std::min(in_size, start + (kernel - 1) * dilation + 1);
  // Clipping to zero would change the sampling lattice for dilated windows.
  if (start < 0) {
    start += (-start + dilation - 1) / dilation * dilation;
  }
  return {start, end, dilation};
}

bool strides_representable(
    const executorch::aten::SizesType* output_sizes,
    size_t output_ndim,
    const Tensor& target) {
  const auto dim_order = target.dim_order();
  if (dim_order.size() != output_ndim) {
    return false;
  }
  constexpr int64_t max_stride =
      std::numeric_limits<executorch::aten::StridesType>::max();
  int64_t stride = 1;
  for (size_t i = output_ndim; i-- > 1;) {
    const auto dim = dim_order[i];
    if (dim >= output_ndim) {
      return false;
    }
    const int64_t dim_size = output_sizes[dim];
    if (dim_size < 0) {
      return false;
    }
    // dim_order_to_stride_nocheck() preserves the running stride across
    // zero-sized dims, so multiplying by 0 would mask later overflow.
    if (dim_size == 0) {
      continue;
    }
    if (stride > max_stride / dim_size) {
      return false;
    }
    stride *= dim_size;
  }
  return true;
}

template <typename T>
void max_pool3d_with_indices_impl(
    const Tensor& in,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    Tensor& out,
    Tensor& indices) {
  const auto rank = in.dim();
  const auto spatial = rank - 3;
  const auto in_height = in.size(rank - 2);
  const auto in_width = in.size(rank - 1);
  const auto make_window_fn = [&](size_t axis) {
    const auto size = in.size(spatial + axis);
    const auto k = val_at(kernel_size, axis);
    const auto s = val_at(stride, axis, k);
    const auto p = val_at(padding, axis);
    const auto d = val_at(dilation, axis);
    return
        [=](int64_t pos) { return compute_pool_window(pos, size, k, s, p, d); };
  };
  const auto depth_window = make_window_fn(0);
  const auto height_window = make_window_fn(1);
  const auto width_window = make_window_fn(2);

  const auto* in_data = in.const_data_ptr<T>();
  auto* out_data = out.mutable_data_ptr<T>();
  auto* indices_data = indices.mutable_data_ptr<int64_t>();
  const auto in_strides = in.strides();
  const auto out_strides = out.strides();
  const auto indices_strides = indices.strides();
  const int64_t batches = rank == 5 ? in.size(0) : 1;
  const T init_best = std::numeric_limits<T>::has_infinity
      ? static_cast<T>(-std::numeric_limits<T>::infinity())
      : std::numeric_limits<T>::lowest();

  for (const int64_t n : c10::irange(batches)) {
    for (const int64_t c : c10::irange(in.size(rank - 4))) {
      const auto compute_offset =
          [&](const auto& strides, int64_t od, int64_t oh, int64_t ow) {
            return n * strides[0] + c * strides[rank - 4] +
                od * strides[spatial] + oh * strides[spatial + 1] +
                ow * strides[spatial + 2];
          };
      const auto in_base = compute_offset(in_strides, 0, 0, 0);
      for (const int64_t od : c10::irange(out.size(spatial))) {
        const auto d_win = depth_window(od);
        for (const int64_t oh : c10::irange(out.size(spatial + 1))) {
          const auto h_win = height_window(oh);
          for (const int64_t ow : c10::irange(out.size(spatial + 2))) {
            const auto w_win = width_window(ow);
            T best = init_best;
            // Indices are logical D/H/W offsets even for channels-last
            // storage; seeding from window start matches eager for empty
            // dilated windows.
            int64_t best_index =
                (d_win.start * in_height + h_win.start) * in_width +
                w_win.start;
            for (auto id = d_win.start; id < d_win.end; id += d_win.step) {
              for (auto ih = h_win.start; ih < h_win.end; ih += h_win.step) {
                const auto row = in_base + id * in_strides[spatial] +
                    ih * in_strides[spatial + 1];
                for (auto iw = w_win.start; iw < w_win.end; iw += w_win.step) {
                  const T val = in_data[row + iw * in_strides[spatial + 2]];
                  // First equal maximum wins, but the last NaN wins.
                  if (val > best || utils::isnan_override(val)) {
                    best = val;
                    best_index = (id * in_height + ih) * in_width + iw;
                  }
                }
              }
            }
            out_data[compute_offset(out_strides, od, oh, ow)] = best;
            indices_data[compute_offset(indices_strides, od, oh, ow)] =
                best_index;
          }
        }
      }
    }
  }
}

} // namespace

std::tuple<Tensor&, Tensor&> max_pool3d_with_indices_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool ceil_mode,
    Tensor& out,
    Tensor& indices) {
  std::tuple<Tensor&, Tensor&> ret_val(out, indices);
  ET_KERNEL_CHECK(
      ctx,
      check_max_pool3d_with_indices_args(
          in, kernel_size, stride, padding, dilation, ceil_mode, out, indices),
      InvalidArgument,
      ret_val);

  executorch::aten::SizesType output_sizes[kTensorDimensionLimit];
  size_t output_ndim = 0;
  get_max_pool3d_with_indices_out_target_size(
      in,
      kernel_size,
      stride,
      padding,
      dilation,
      ceil_mode,
      output_sizes,
      &output_ndim);
  ET_KERNEL_CHECK_MSG(
      ctx,
      output_size_is_valid({output_sizes, output_ndim}, 3),
      InvalidArgument,
      ret_val,
      "Computed output size is invalid");
  ET_KERNEL_CHECK_MSG(
      ctx,
      strides_representable(output_sizes, output_ndim, out) &&
          strides_representable(output_sizes, output_ndim, indices),
      InvalidArgument,
      ret_val,
      "Computed output strides exceed StridesType range");
  ET_KERNEL_CHECK_MSG(
      ctx,
      resize_tensor(out, {output_sizes, output_ndim}) == Error::Ok,
      InvalidArgument,
      ret_val,
      "Failed to resize out tensor");
  ET_KERNEL_CHECK_MSG(
      ctx,
      resize_tensor(indices, {output_sizes, output_ndim}) == Error::Ok,
      InvalidArgument,
      ret_val,
      "Failed to resize indices tensor");

  ET_SWITCH_REALHBF16_TYPES(
      in.scalar_type(), ctx, "max_pool3d_with_indices.out", CTYPE, [&]() {
        max_pool3d_with_indices_impl<CTYPE>(
            in, kernel_size, stride, padding, dilation, out, indices);
      });
  return ret_val;
}

} // namespace native
} // namespace executor
} // namespace torch

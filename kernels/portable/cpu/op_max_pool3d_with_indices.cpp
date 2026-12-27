/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include <executorch/kernels/portable/cpu/util/kernel_ops_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using ScalarType = executorch::aten::ScalarType;
using IntArrayRef = executorch::aten::ArrayRef<int64_t>;

namespace {

template <typename T>
bool is_nan(T value) {
  if constexpr (std::numeric_limits<T>::is_integer) {
    return false;
  } else {
    return std::isnan(static_cast<double>(value));
  }
}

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
  const auto get_window = [&](size_t axis, int64_t out_pos) {
    const auto k_val = val_at(kernel_size, axis);
    return compute_pool_window(
        out_pos,
        in.size(spatial + axis),
        k_val,
        val_at(stride, axis, k_val),
        val_at(padding, axis),
        val_at(dilation, axis));
  };

  const auto* in_data = in.const_data_ptr<T>();
  auto* out_data = out.mutable_data_ptr<T>();
  auto* indices_data = indices.mutable_data_ptr<int64_t>();
  const auto in_strides = in.strides();
  const int64_t batches = rank == 5 ? in.size(0) : 1;
  const T init_best = std::numeric_limits<T>::has_infinity
      ? static_cast<T>(-std::numeric_limits<T>::infinity())
      : std::numeric_limits<T>::lowest();

  for (int64_t n = 0; n < batches; ++n) {
    for (int64_t c = 0; c < in.size(rank - 4); ++c) {
      const auto compute_offset =
          [&](const Tensor& tensor, int64_t od, int64_t oh, int64_t ow) {
            const auto strides = tensor.strides();
            return n * strides[0] + c * strides[rank - 4] +
                od * strides[spatial] + oh * strides[spatial + 1] +
                ow * strides[spatial + 2];
          };
      const auto in_base = compute_offset(in, 0, 0, 0);
      for (int64_t od = 0; od < out.size(spatial); ++od) {
        const auto d_win = get_window(0, od);
        for (int64_t oh = 0; oh < out.size(spatial + 1); ++oh) {
          const auto h_win = get_window(1, oh);
          for (int64_t ow = 0; ow < out.size(spatial + 2); ++ow) {
            const auto w_win = get_window(2, ow);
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
                  if (val > best || is_nan(val)) {
                    best = val;
                    best_index = (id * in_height + ih) * in_width + iw;
                  }
                }
              }
            }
            out_data[compute_offset(out, od, oh, ow)] = best;
            indices_data[compute_offset(indices, od, oh, ow)] = best_index;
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
  const auto rank = in.dim();
  ET_KERNEL_CHECK_MSG(
      ctx,
      rank == 4 || rank == 5,
      InvalidArgument,
      ret_val,
      "Expected 4D or 5D input tensor, got %zdD",
      rank);
  ET_KERNEL_CHECK_MSG(
      ctx,
      out.dim() == rank && indices.dim() == rank,
      InvalidArgument,
      ret_val,
      "Expected out and indices to match input rank %zd",
      rank);
  ET_KERNEL_CHECK_MSG(
      ctx,
      in.size(rank - 4) > 0,
      InvalidArgument,
      ret_val,
      "Expected non-zero channel dimension");
  ET_KERNEL_CHECK_MSG(
      ctx,
      tensors_have_same_dtype(in, out),
      InvalidArgument,
      ret_val,
      "Expected out dtype to match input dtype");
  ET_KERNEL_CHECK_MSG(
      ctx,
      indices.scalar_type() == ScalarType::Long,
      InvalidArgument,
      ret_val,
      "Expected indices tensor to have dtype Long");
  ET_KERNEL_CHECK(
      ctx,
      (kernel_size.size() == 1 || kernel_size.size() == 3) &&
          int_array_all_ge(kernel_size, 1) &&
          stride_is_valid(stride, 3, true) &&
          padding_is_valid(padding, kernel_size, 3, true) &&
          dilation_is_valid(dilation, 3),
      InvalidArgument,
      ret_val);

  executorch::aten::SizesType output_sizes[kTensorDimensionLimit];
  for (const auto i : c10::irange(rank - 3)) {
    output_sizes[i] = in.sizes()[i];
  }
  for (const auto i : c10::irange(3)) {
    const int64_t in_size = in.size(rank - 3 + i);
    const auto k_val = val_at(kernel_size, i);
    const auto s_val = val_at(stride, i, k_val);
    const auto d_val = val_at(dilation, i);
    constexpr auto limit = std::numeric_limits<int32_t>::max();
    ET_KERNEL_CHECK_MSG(
        ctx,
        in_size > 0,
        InvalidArgument,
        ret_val,
        "Expected positive spatial size on axis %zu, got %" PRId64,
        static_cast<size_t>(i),
        in_size);
    ET_KERNEL_CHECK_MSG(
        ctx,
        k_val <= limit && s_val <= limit && d_val <= limit,
        InvalidArgument,
        ret_val,
        "Pooling parameters exceed INT32_MAX on axis %zu",
        static_cast<size_t>(i));
    // Reject negative numerators before division truncates toward zero.
    ET_KERNEL_CHECK_MSG(
        ctx,
        in_size + 2 * val_at(padding, i) + (ceil_mode ? s_val - 1 : 0) >
            d_val * (k_val - 1),
        InvalidArgument,
        ret_val,
        "Kernel window exceeds padded input size on axis %zu",
        static_cast<size_t>(i));
  }
  calculate_kernel_output_sizes(
      in, 3, kernel_size, stride, padding, dilation, output_sizes, ceil_mode);
  const size_t output_ndim = static_cast<size_t>(rank);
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

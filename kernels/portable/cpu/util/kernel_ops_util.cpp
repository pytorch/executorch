/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <algorithm>
#include <cstring>
#include <limits>

#include <executorch/kernels/portable/cpu/util/kernel_ops_util.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>

namespace torch {
namespace executor {

using Tensor = executorch::aten::Tensor;

namespace {

bool param_array_is_valid(
    const char* name,
    IntArrayRef array,
    int64_t min_val,
    size_t length,
    bool allow_empty) {
  auto size = array.size();
  if (allow_empty) {
    ET_CHECK_OR_RETURN_FALSE(
        size == 0 || size == 1 || size == length,
        "Expected %s to have size 0, 1 or %zu but got %zd",
        name,
        length,
        size);
  } else {
    ET_CHECK_OR_RETURN_FALSE(
        size == 1 || size == length,
        "Expected %s to have size 1 or %zu but got %zd",
        name,
        length,
        size);
  }
  ET_LOG_AND_RETURN_IF_FALSE(int_array_all_ge(array, min_val));
  return true;
}

} // namespace

bool int_array_all_ge(IntArrayRef array, int64_t val) {
  for (const auto i : c10::irange(array.size())) {
    if (array[i] < val) {
      ET_LOG(
          Error,
          "Expected array[%zu] > %" PRId64 ", found %" PRId64,
          i,
          val,
          array[i]);
      return false;
    }
  }
  return true;
}

bool kernel_size_is_valid(IntArrayRef kernel_size, size_t kernel_ndim) {
  return param_array_is_valid(
      "kernel_size",
      kernel_size,
      /*min_val=*/1,
      kernel_ndim,
      /*allow_empty=*/false);
}

bool stride_is_valid(IntArrayRef stride, size_t kernel_ndim, bool allow_empty) {
  return param_array_is_valid(
      "stride", stride, /*min_val=*/1, kernel_ndim, allow_empty);
}

bool padding_is_valid(
    IntArrayRef padding,
    IntArrayRef kernel_size,
    size_t kernel_ndim,
    bool enforce_half_kernel) {
  bool valid = param_array_is_valid(
      "padding", padding, /*min_val=*/0, kernel_ndim, /*allow_empty=*/false);
  if (!valid) {
    return false;
  }

  if (enforce_half_kernel) {
    // Padding must be at most half of kernel size.
    for (const auto i : c10::irange(kernel_ndim)) {
      if (val_at(padding, i) > val_at(kernel_size, i) / 2) {
        ET_LOG(
            Error,
            "Padding should be at most half of kernel size, "
            "but got padding[%zu] = %" PRId64 " > kernel_size[%zu] = %" PRId64,
            i,
            val_at(padding, i),
            i,
            val_at(kernel_size, i));
        return false;
      }
    }
  }
  return true;
}

bool dilation_is_valid(IntArrayRef dilation, size_t kernel_ndim) {
  return param_array_is_valid(
      "dilation", dilation, /*min_val=*/1, kernel_ndim, /*allow_empty=*/false);
}

bool output_padding_is_valid(
    IntArrayRef output_padding,
    IntArrayRef stride,
    IntArrayRef dilation,
    size_t kernel_ndim) {
  ET_LOG_AND_RETURN_IF_FALSE(param_array_is_valid(
      "output_padding",
      output_padding,
      /*min_val=*/0,
      kernel_ndim,
      /*allow_empty=*/false));

  for (const auto i : c10::irange(kernel_ndim)) {
    const int64_t op_i = val_at(output_padding, i);
    const int64_t s_i = val_at(stride, i);
    const int64_t d_i = val_at(dilation, i);
    ET_CHECK_OR_RETURN_FALSE(
        op_i < s_i || op_i < d_i,
        "output padding must be smaller than either stride or dilation");
  }
  return true;
}

bool output_size_is_valid(
    executorch::aten::ArrayRef<executorch::aten::SizesType> output_size,
    size_t kernel_ndim) {
  bool valid = true;
  size_t out_dim = output_size.size();
  for (const auto i : c10::irange(out_dim - kernel_ndim)) {
    if (output_size[i] < 0) {
      valid = false;
    }
  }
  for (const auto i : c10::irange(out_dim - kernel_ndim, out_dim)) {
    if (output_size[i] <= 0) {
      valid = false;
    }
  }
  if (!valid) {
    ET_LOG(
        Error,
        "The provided combination of input and kernel parameters "
        "produces an invalid output size:");
    for ([[maybe_unused]] const auto d : c10::irange(output_size.size())) {
      ET_LOG(
          Error, "    size(%zu): %zu", d, static_cast<size_t>(output_size[d]));
    }
  }
  return valid;
}

void get_unsqueezed_sizes(
    const Tensor& t,
    int64_t unsqueeze_dim,
    executorch::aten::SizesType* sizes_arr,
    size_t& ndim) {
  ndim = t.dim() + 1;
  for (const auto d : c10::irange(unsqueeze_dim)) {
    sizes_arr[d] = t.size(d);
  }
  sizes_arr[unsqueeze_dim] = 1;
  for (const auto d : c10::irange(unsqueeze_dim + 1, ndim)) {
    sizes_arr[d] = t.size(d - 1);
  }
}

void get_unsqueezed_dim_order(
    const Tensor& t,
    executorch::aten::DimOrderType unsqueeze_dim,
    executorch::aten::DimOrderType* dim_order_arr) {
  int offset = 0;
  for (const auto i : c10::irange(t.dim())) {
    executorch::aten::DimOrderType dim = t.dim_order()[i];
    if (dim == unsqueeze_dim) {
      dim_order_arr[i] = dim;
      dim_order_arr[i + 1] = dim + 1;
      offset = 1;
    } else {
      dim_order_arr[i + offset] = dim > unsqueeze_dim ? dim + 1 : dim;
    }
  }
  return;
}

int64_t _kernel_output_size_helper(
    size_t inputSize,
    int64_t kernelSize,
    int64_t pad,
    int64_t stride,
    int64_t dilation,
    bool ceil_mode,
    bool transposed,
    int64_t output_padding) {
  if (transposed) {
    return (static_cast<int64_t>(inputSize) - 1) * stride - 2 * pad +
        dilation * (kernelSize - 1) + output_padding + 1;
  }
  int64_t numerator = inputSize + 2 * pad - dilation * (kernelSize - 1) - 1 +
      (ceil_mode ? stride - 1 : 0);
  int64_t outputSize = numerator / stride + 1;
  if (ceil_mode) {
    // ensure that the last pooling starts inside the image
    // needed to avoid problems in ceil mode
    if ((outputSize - 1) * stride >= static_cast<int64_t>(inputSize) + pad) {
      --outputSize;
    }
  }
  return outputSize;
}

void calculate_kernel_output_sizes(
    const Tensor& in,
    size_t kernel_ndim,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    executorch::aten::SizesType* out_sizes,
    bool ceil_mode,
    bool transposed,
    IntArrayRef output_padding) {
  for (const auto i : c10::irange(kernel_ndim)) {
    auto dim = in.dim() - (kernel_ndim - i);
    int64_t k = val_at(kernel_size, i);
    int64_t s = val_at(stride, i, /*default_value=*/k);
    int64_t d = val_at(dilation, i, /*default_value=*/1);
    int64_t p = val_at(padding, i, /*default_value=*/0);
    int64_t op =
        transposed ? val_at(output_padding, i, /*default_value=*/0) : 0;

    out_sizes[dim] = _kernel_output_size_helper(
        in.size(dim), k, p, s, d, ceil_mode, transposed, op);
  }
}

bool check_arange_args(double start, double end, double step, Tensor& out) {
  ET_CHECK_OR_RETURN_FALSE(
      out.dim() == 1,
      "out should be a 1-d tensor, but got a %zu-d tensor",
      out.dim());

  ET_CHECK_OR_RETURN_FALSE(
      (step > 0 && (end >= start)) || (step < 0 && (end <= start)),
      "upper bound and larger bound inconsistent with step sign; step = %.6f, start = %.6f, end = %.6f",
      step,
      start,
      end);

  return true;
}
bool check_adaptive_avg_pool1d_args(
    const Tensor& in,
    const IntArrayRef output_size,
    const Tensor& out) {
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));

  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dim_order(in, out));
  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_dim_order(in));

  ET_CHECK_OR_RETURN_FALSE(
      (in.dim() == 2 && in.size(0) > 0 && in.size(1) > 0) ||
          (in.dim() == 3 && in.size(1) > 0 && in.size(2) > 0),
      "Expected 2D or 3D (batch mode) tensor with optional 0 dim batch size for input; in.dim() = %" ET_PRI_TENSOR_DIM,
      in.dim());

  ET_CHECK_OR_RETURN_FALSE(
      output_size.size() == 1,
      "output_size must have exactly 1 element, but got %zu",
      output_size.size());

  ET_CHECK_OR_RETURN_FALSE(
      output_size[0] > 0,
      "output_size must be positive, but got (%" PRId64 ")",
      output_size[0]);

  return true;
}

void get_adaptive_avg_pool1d_out_target_size(
    const Tensor& in,
    const IntArrayRef output_size,
    executorch::aten::SizesType* const out_sizes,
    size_t* const out_ndim) {
  *out_ndim = in.dim();

  if (in.dim() == 3) {
    out_sizes[0] = in.size(0);
    out_sizes[1] = in.size(1);
  } else {
    out_sizes[0] = in.size(0);
  }

  out_sizes[*out_ndim - 1] = output_size[0];
}

bool check_adaptive_avg_pool2d_args(
    const Tensor& in,
    const IntArrayRef output_size,
    const Tensor& out) {
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));

  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_or_channels_last_dim_order(in));
  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_or_channels_last_dim_order(out));

  ET_CHECK_OR_RETURN_FALSE(
      (in.dim() == 3 && in.size(0) > 0 && in.size(1) > 0 && in.size(2) > 0) ||
          (in.dim() == 4 && in.size(1) > 0 && in.size(2) > 0 && in.size(3) > 0),
      "Expected 3D or 4D (batch mode) tensor with optional 0 dim batch size for input; in.dim() = %" ET_PRI_TENSOR_DIM,
      in.dim());

  ET_CHECK_OR_RETURN_FALSE(
      output_size.size() == 2,
      "output_size must have exactly 2 elements, but got %zu",
      output_size.size());

  ET_CHECK_OR_RETURN_FALSE(
      output_size[0] > 0 && output_size[1] > 0,
      "output_size must be positive, but got (%" PRId64 ", %" PRId64 ")",
      output_size[0],
      output_size[1]);

  return true;
}

void get_adaptive_avg_pool2d_out_target_size(
    const Tensor& in,
    const IntArrayRef output_size,
    executorch::aten::SizesType* const out_sizes,
    size_t* const out_ndim) {
  *out_ndim = in.dim();

  if (in.dim() == 4) {
    out_sizes[0] = in.size(0);
    out_sizes[1] = in.size(1);
  } else {
    out_sizes[0] = in.size(0);
  }

  out_sizes[*out_ndim - 2] = output_size[0];
  out_sizes[*out_ndim - 1] = output_size[1];
}

bool check_avg_pool1d_args(
    const Tensor& in,
    const IntArrayRef kernel_size,
    const IntArrayRef stride,
    const IntArrayRef padding,
    const bool ceil_mode,
    const Tensor& out) {
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dim_order(in, out));
  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_dim_order(in));

  ET_CHECK_OR_RETURN_FALSE(
      (in.dim() == 2 && in.size(0) > 0 && in.size(1) > 0) ||
          (in.dim() == 3 && in.size(1) > 0 && in.size(2) > 0),
      "Expected 2D or 3D (batch mode) tensor with optional 0 dim batch size for input; in.dim() = %" ET_PRI_TENSOR_DIM,
      in.dim());

  ET_LOG_AND_RETURN_IF_FALSE(
      kernel_size_is_valid(kernel_size, /*kernel_ndim=*/1));
  ET_LOG_AND_RETURN_IF_FALSE(
      stride_is_valid(stride, /*kernel_ndim=*/1, /*allow_empty=*/true));
  ET_LOG_AND_RETURN_IF_FALSE(padding_is_valid(
      padding, kernel_size, /*kernel_ndim=*/1, /*enforce_half_kernel=*/true));

  // Guarantees a non-negative numerator in _kernel_output_size_helper, whose
  // truncating division would otherwise round up instead of down.
  const int64_t padded_len = in.size(in.dim() - 1) + 2 * padding[0];
  const int64_t effective_stride =
      val_at(stride, 0, /*default_value=*/kernel_size[0]);
  ET_CHECK_OR_RETURN_FALSE(
      padded_len - kernel_size[0] + (ceil_mode ? effective_stride - 1 : 0) >= 0,
      "Pooling parameters produce a non-positive output length");

  return true;
}

void get_avg_pool1d_out_target_size(
    const Tensor& in,
    const IntArrayRef kernel_size,
    const IntArrayRef stride,
    const IntArrayRef padding,
    const bool ceil_mode,
    executorch::aten::SizesType* const out_sizes,
    size_t* const out_ndim) {
  *out_ndim = in.dim();

  // Batch dim is optional, so in can be either 2 or 3 dim.
  if (in.dim() == 3) {
    out_sizes[0] = in.size(0);
    out_sizes[1] = in.size(1);
  } else {
    out_sizes[0] = in.size(0);
  }

  calculate_kernel_output_sizes(
      in, 1, kernel_size, stride, padding, {}, out_sizes, ceil_mode);
}

bool check_avg_pool2d_args(
    const Tensor& in,
    const IntArrayRef kernel_size,
    const IntArrayRef stride,
    const IntArrayRef padding,
    const bool ceil_mode,
    const bool count_include_pad,
    const std::optional<int64_t>& divisor_override,
    const Tensor& out) {
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));

  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_or_channels_last_dim_order(in));
  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_or_channels_last_dim_order(out));

  ET_CHECK_OR_RETURN_FALSE(
      (in.dim() == 3 && in.size(0) > 0 && in.size(1) > 0 && in.size(2) > 0) ||
          (in.dim() == 4 && in.size(1) > 0 && in.size(2) > 0 && in.size(3) > 0),
      "Expected 3D or 4D (batch mode) tensor with optional 0 dim batch size for input; in.dim() = %" ET_PRI_TENSOR_DIM,
      in.dim());

  ET_LOG_AND_RETURN_IF_FALSE(
      kernel_size_is_valid(kernel_size, /*kernel_ndim=*/2));
  ET_LOG_AND_RETURN_IF_FALSE(
      stride_is_valid(kernel_size, /*kernel_ndim=*/2, /*allow_empty=*/true));
  ET_LOG_AND_RETURN_IF_FALSE(padding_is_valid(
      padding, kernel_size, /*kernel_ndim=*/2, /*enforce_half_kernel=*/true));

  if (divisor_override.has_value()) {
    ET_CHECK_OR_RETURN_FALSE(
        divisor_override.value() != 0,
        "divisor_override must be non-zero, but found %" PRId64,
        divisor_override.value());
  }

  return true;
}

void get_avg_pool2d_out_target_size(
    const Tensor& in,
    const IntArrayRef kernel_size,
    const IntArrayRef stride,
    const IntArrayRef padding,
    const bool ceil_mode,
    executorch::aten::SizesType* const out_sizes,
    size_t* const out_ndim) {
  *out_ndim = in.dim();

  // Batch dim is optional, so in can be either 3 or 4 dim.
  if (in.dim() == 4) {
    out_sizes[0] = in.size(0);
    out_sizes[1] = in.size(1);
  } else {
    out_sizes[0] = in.size(0);
  }

  calculate_kernel_output_sizes(
      in, 2, kernel_size, stride, padding, {}, out_sizes, ceil_mode);
}

bool check_avg_pool3d_args(
    const Tensor& in,
    const IntArrayRef kernel_size,
    const IntArrayRef stride,
    const IntArrayRef padding,
    const bool ceil_mode,
    const bool count_include_pad,
    const std::optional<int64_t>& divisor_override,
    const Tensor& out) {
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));
  ET_CHECK_OR_RETURN_FALSE(
      (in.dim() == 4 || in.dim() == 5) && out.dim() == in.dim(),
      "Expected matching 4D or 5D input and output tensors");
  ET_LOG_AND_RETURN_IF_FALSE(kernel_size_is_valid(kernel_size, 3));
  ET_LOG_AND_RETURN_IF_FALSE(stride_is_valid(stride, 3, true));
  ET_LOG_AND_RETURN_IF_FALSE(padding_is_valid(padding, kernel_size, 3, true));
  ET_CHECK_OR_RETURN_FALSE(
      in.size(in.dim() - 4) > 0, "Expected non-empty channels");
  for (const auto i : c10::irange(3)) {
    const int64_t kernel = val_at(kernel_size, i);
    ET_CHECK_OR_RETURN_FALSE(
        val_at(stride, i, kernel) <= std::numeric_limits<int32_t>::max(),
        "Stride must fit in int32_t");
    ET_CHECK_OR_RETURN_FALSE(
        in.size(in.dim() - 3 + i) >= kernel,
        "Input spatial size must be at least the kernel size");
  }
  if (divisor_override.has_value()) {
    ET_CHECK_OR_RETURN_FALSE(
        divisor_override.value() != 0, "divisor_override must be non-zero");
  }
  return true;
}

void get_avg_pool3d_out_target_size(
    const Tensor& in,
    const IntArrayRef kernel_size,
    const IntArrayRef stride,
    const IntArrayRef padding,
    const bool ceil_mode,
    executorch::aten::SizesType* const out_sizes,
    size_t* const out_ndim) {
  *out_ndim = in.dim();
  for (const auto i : c10::irange(in.dim() - 3)) {
    out_sizes[i] = in.size(i);
  }
  calculate_kernel_output_sizes(
      in, 3, kernel_size, stride, padding, {}, out_sizes, ceil_mode);
}

bool check_convolution_args(
    const Tensor& in,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool transposed,
    IntArrayRef output_padding,
    int64_t groups,
    const Tensor& out) {
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, weight, out));

  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_or_channels_last_dim_order(in));
  // Transposed weights can have a non-default dim order (e.g. out_channels == 1
  // gives [1, 0, 2, 3]); the kernel indexes them by their strides, so any order
  // is valid here.
  if (!transposed) {
    ET_LOG_AND_RETURN_IF_FALSE(
        tensor_is_default_or_channels_last_dim_order(weight));
  }
  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_or_channels_last_dim_order(out));

  ET_CHECK_OR_RETURN_FALSE(
      in.dim() >= 3 && in.dim() <= 5,
      "Expect input tensor to be 3-D, 4-D or 5-D, but got, %zu.",
      static_cast<size_t>(in.dim()));
  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_rank(weight, in.dim()));
  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_rank(out, in.dim()));

  int64_t kernel_size[kTensorDimensionLimit];
  const size_t kernel_ndim = weight.dim() - 2;
  for (const auto i : c10::irange(kernel_ndim)) {
    kernel_size[i] = weight.size(i + 2);
  }
  ET_LOG_AND_RETURN_IF_FALSE(
      kernel_size_is_valid({kernel_size, kernel_ndim}, kernel_ndim));
  ET_LOG_AND_RETURN_IF_FALSE(
      stride_is_valid(stride, kernel_ndim, /*allow_empty=*/false));
  ET_LOG_AND_RETURN_IF_FALSE(
      padding_is_valid(padding, {kernel_size, kernel_ndim}, kernel_ndim));
  ET_LOG_AND_RETURN_IF_FALSE(dilation_is_valid(dilation, kernel_ndim));
  // Larger values would overflow int64_t in the size math below.
  for (const IntArrayRef param : {stride, padding, dilation}) {
    for (const int64_t value : param) {
      ET_CHECK_OR_RETURN_FALSE(
          value <= std::numeric_limits<int32_t>::max(),
          "Expected stride, padding and dilation to fit in 32 bits, but got %" PRId64,
          value);
    }
  }
  if (transposed) {
    ET_LOG_AND_RETURN_IF_FALSE(
        output_padding_is_valid(output_padding, stride, dilation, kernel_ndim));
  }
  for (const auto i : c10::irange(kernel_ndim)) {
    const int64_t input_size = in.size(i + 2);
    const int64_t pad = val_at(padding, i, /*default_value=*/0);
    const int64_t dil = val_at(dilation, i, /*default_value=*/1);
    // Like PyTorch, a spatial dim may only be empty when the batch or channel
    // dim is empty too.
    ET_CHECK_OR_RETURN_FALSE(
        input_size > 0 || in.size(0) == 0 || in.size(1) == 0,
        "Input spatial dim %zu is empty, but the batch and channel dims are not",
        i);
    if (!transposed) {
      // Like PyTorch, reject a dilated kernel larger than the padded input. The
      // output size math can otherwise round such a size up to 1 for strides
      // above 1.
      const int64_t padded_input_size = input_size + 2 * pad;
      const int64_t dilated_kernel_size = dil * (kernel_size[i] - 1) + 1;
      ET_CHECK_OR_RETURN_FALSE(
          padded_input_size >= dilated_kernel_size,
          "Padded input size %" PRId64
          " is smaller than the dilated kernel size %" PRId64
          " in spatial dim %zu",
          padded_input_size,
          dilated_kernel_size,
          i);
    }
    // calculate_kernel_output_sizes narrows the output sizes to SizesType.
    const int64_t output_size = _kernel_output_size_helper(
        input_size,
        kernel_size[i],
        pad,
        val_at(stride, i),
        dil,
        /*ceil_mode=*/false,
        transposed,
        transposed ? val_at(output_padding, i, /*default_value=*/0) : 0);
    ET_CHECK_OR_RETURN_FALSE(
        output_size > 0 &&
            output_size <=
                std::numeric_limits<executorch::aten::SizesType>::max(),
        "Output size %" PRId64 " in spatial dim %zu is out of range",
        output_size,
        i);
  }

  ET_CHECK_OR_RETURN_FALSE(
      groups > 0, "groups must be positive, but got %" PRId64, groups);
  ET_CHECK_OR_RETURN_FALSE(
      weight.size(0) >= groups,
      "Given groups=%" PRId64 ", expected weight to be at least %" PRId64
      " at dimension 0, but got weight.size(0) = %zd instead",
      groups,
      groups,
      weight.size(0));
  ET_CHECK_OR_RETURN_FALSE(
      weight.size(0) % groups == 0,
      "Given groups=%" PRId64 ", expected weight to be divisible by %" PRId64
      " at dimension 0, but got weight.size(0) = %zd instead",
      groups,
      groups,
      weight.size(0));

  // The groups checks above keep groups * weight.size(1) from overflowing.
  if (bias.has_value()) {
    ET_LOG_AND_RETURN_IF_FALSE(tensor_is_rank(bias.value(), 1));
    ET_LOG_AND_RETURN_IF_FALSE(
        executorch::runtime::tensor_is_realhbf16_type(bias.value()));
    ET_CHECK_OR_RETURN_FALSE(
        bias.value().size(0) ==
            (transposed ? groups * weight.size(1) : weight.size(0)),
        "bias length must equal number of output channels, but got %" ET_PRI_TENSOR_SIZE
        "; expected %" PRId64,
        bias.value().size(0),
        transposed ? groups * weight.size(1) : weight.size(0));
  }

  if (!transposed) {
    ET_CHECK_OR_RETURN_FALSE(
        in.size(1) == groups * weight.size(1),
        "Given groups=%" PRId64
        " and weight.size(1) = %zd, expected input to have %" PRId64
        " channels, but got %zd",
        groups,
        weight.size(1),
        groups * weight.size(1),
        in.size(1));
  } else {
    ET_CHECK_OR_RETURN_FALSE(
        in.size(1) == weight.size(0),
        "input channels must match weight.size(0) in transposed convolution; in.size(1) = %zd, weight.size(0) = %zd",
        in.size(1),
        weight.size(0));
  }

  return true;
}

void get_convolution_out_target_size(
    const Tensor& in,
    const Tensor& weight,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool transposed,
    IntArrayRef output_padding,
    int64_t groups,
    executorch::aten::SizesType* out_sizes,
    size_t* out_ndim) {
  *out_ndim = in.dim();

  // batch dim
  out_sizes[0] = in.size(0);

  // channel dim
  if (!transposed) {
    out_sizes[1] = in.size(1) == 0 ? 0 : weight.size(0);
  } else {
    out_sizes[1] = in.size(1) == 0 ? 0 : groups * weight.size(1);
  }

  int64_t kernel_size[kTensorDimensionLimit];
  const size_t kernel_ndim = weight.dim() - 2;
  for (const auto i : c10::irange(kernel_ndim)) {
    kernel_size[i] = weight.size(i + 2);
  }
  calculate_kernel_output_sizes(
      in,
      kernel_ndim,
      {kernel_size, kernel_ndim},
      stride,
      padding,
      dilation,
      out_sizes,
      false,
      transposed,
      output_padding);
}

bool check_cumsum_args(
    const Tensor& in,
    int64_t dim,
    optional<ScalarType> dtype,
    Tensor& out) {
  ET_LOG_AND_RETURN_IF_FALSE(dim_is_valid(dim, in.dim()));

  if (dtype.has_value()) {
    ET_LOG_AND_RETURN_IF_FALSE(dtype.value() == out.scalar_type());
  }

  return true;
}

bool check_max_pool2d_with_indices_args(
    const Tensor& in,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool ceil_mode,
    const Tensor& out,
    const Tensor& indices) {
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));
  ET_CHECK_OR_RETURN_FALSE(
      indices.scalar_type() == ScalarType::Long,
      "Expected indices to have type of Long, but found %s",
      toString(indices.scalar_type()));

  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_or_channels_last_dim_order(in));
  ET_LOG_AND_RETURN_IF_FALSE(tensor_is_default_or_channels_last_dim_order(out));

  ET_CHECK_OR_RETURN_FALSE(
      (in.dim() == 3 && in.size(0) > 0 && in.size(1) > 0 && in.size(2) > 0) ||
          (in.dim() == 4 && in.size(1) > 0 && in.size(2) > 0 && in.size(3) > 0),
      "Expected 3D or 4D (batch mode) tensor with optional 0 dim batch size for input; in.dim() = %" ET_PRI_TENSOR_DIM,
      in.dim());

  ET_LOG_AND_RETURN_IF_FALSE(
      kernel_size_is_valid(kernel_size, /*kernel_ndim=*/2));
  ET_LOG_AND_RETURN_IF_FALSE(
      stride_is_valid(kernel_size, /*kernel_ndim=*/2, /*allow_empty=*/true));
  ET_LOG_AND_RETURN_IF_FALSE(padding_is_valid(
      padding, kernel_size, /*kernel_ndim=*/2, /*enforce_half_kernel=*/true));
  ET_LOG_AND_RETURN_IF_FALSE(dilation_is_valid(kernel_size, /*kernel_ndim=*/2));

  return true;
}

void get_max_pool2d_with_indices_out_target_size(
    const Tensor& in,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool ceil_mode,
    executorch::aten::SizesType* out_sizes,
    size_t* out_ndim) {
  *out_ndim = in.dim();

  // Batch dim is optional, so in can be either 3 or 4 dim.
  if (in.dim() == 4) {
    out_sizes[0] = in.size(0);
    out_sizes[1] = in.size(1);
  } else {
    out_sizes[0] = in.size(0);
  }

  calculate_kernel_output_sizes(
      in, 2, kernel_size, stride, padding, dilation, out_sizes, ceil_mode);
}

bool check_max_pool3d_with_indices_args(
    const Tensor& in,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool ceil_mode,
    const Tensor& out,
    const Tensor& indices) {
  const auto rank = in.dim();
  ET_CHECK_OR_RETURN_FALSE(
      rank == 4 || rank == 5,
      "Expected 4D or 5D input tensor, got %" ET_PRI_TENSOR_DIM "D",
      rank);
  ET_CHECK_OR_RETURN_FALSE(
      out.dim() == rank && indices.dim() == rank,
      "Expected out and indices to match input rank %" ET_PRI_TENSOR_DIM,
      rank);
  ET_CHECK_OR_RETURN_FALSE(
      in.size(rank - 4) > 0, "Expected non-zero channel dimension");
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));
  ET_CHECK_OR_RETURN_FALSE(
      indices.scalar_type() == ScalarType::Long,
      "Expected indices tensor to have dtype Long");
  ET_LOG_AND_RETURN_IF_FALSE(kernel_size_is_valid(kernel_size, 3));
  ET_LOG_AND_RETURN_IF_FALSE(stride_is_valid(stride, 3, true));
  ET_LOG_AND_RETURN_IF_FALSE(padding_is_valid(padding, kernel_size, 3, true));
  ET_LOG_AND_RETURN_IF_FALSE(dilation_is_valid(dilation, 3));

  constexpr auto limit = std::numeric_limits<int32_t>::max();
  for (const auto i : c10::irange(3)) {
    const int64_t in_size = in.size(rank - 3 + i);
    const auto k = val_at(kernel_size, i);
    const auto s = val_at(stride, i, k);
    const auto d = val_at(dilation, i);
    ET_CHECK_OR_RETURN_FALSE(
        in_size > 0,
        "Expected positive spatial size on axis %d, got %" PRId64,
        i,
        in_size);
    ET_CHECK_OR_RETURN_FALSE(
        k <= limit && s <= limit && d <= limit,
        "Pooling parameters exceed INT32_MAX on axis %d",
        i);
    // Reject negative numerators before division truncates toward zero.
    ET_CHECK_OR_RETURN_FALSE(
        in_size + 2 * val_at(padding, i) + (ceil_mode ? s - 1 : 0) >
            d * (k - 1),
        "Kernel window exceeds padded input size on axis %d",
        i);
  }
  return true;
}

void get_max_pool3d_with_indices_out_target_size(
    const Tensor& in,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool ceil_mode,
    executorch::aten::SizesType* out_sizes,
    size_t* out_ndim) {
  *out_ndim = in.dim();
  for (const auto i : c10::irange(in.dim() - 3)) {
    out_sizes[i] = in.size(i);
  }
  calculate_kernel_output_sizes(
      in, 3, kernel_size, stride, padding, dilation, out_sizes, ceil_mode);
}

bool check_masked_fill_args(
    const Tensor& in,
    const Tensor& mask,
    const Scalar& value,
    Tensor& out) {
  (void)value;

  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));
  ET_LOG_AND_RETURN_IF_FALSE(mask.scalar_type() == ScalarType::Bool);

  return true;
}

bool check_constant_pad_args(
    const Tensor& in,
    IntArrayRef pad,
    const Scalar& value,
    Tensor& out) {
  (void)value;

  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(in, out));

  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_rank(in, out));

  ET_CHECK_OR_RETURN_FALSE(
      pad.size() % 2 == 0,
      "Padding array must be a multiple of 2; pad.size() = %zu",
      pad.size());

  ET_CHECK_OR_RETURN_FALSE(
      static_cast<ssize_t>(pad.size() / 2) <= in.dim(),
      "Padding array contains too many elements; pad.size()/2 = %zu, in.dim() = %" ET_PRI_TENSOR_DIM,
      pad.size() / 2,
      in.dim());

  for (const auto i : c10::irange(pad.size() / 2)) {
    int64_t size = in.size(in.dim() - 1 - i);
    for (const auto j : c10::irange(2)) {
      const int64_t crop = std::min<int64_t>(pad[2 * i + j], 0);
      ET_CHECK_OR_RETURN_FALSE(
          crop >= -size, "Negative padding exceeds the input dimension.");
      size += crop;
    }
    for (const auto j : c10::irange(2)) {
      const int64_t padding = std::max<int64_t>(pad[2 * i + j], 0);
      ET_CHECK_OR_RETURN_FALSE(
          padding <= std::numeric_limits<Tensor::SizesType>::max() - size,
          "Padded dimension exceeds the tensor size limit.");
      size += padding;
    }
  }

  return true;
}

Error resize_constant_pad_output(
    const Tensor& in,
    IntArrayRef pad,
    Tensor& out) {
  Tensor::SizesType expected_output_size[kTensorDimensionLimit];

  int pad_i = in.dim() - 1;
  for (const auto i : c10::irange(in.dim())) {
    expected_output_size[i] = in.size(i);
    if (pad_i >= 0 && static_cast<size_t>(pad_i) < pad.size() / 2) {
      expected_output_size[i] += pad[2 * pad_i] + pad[2 * pad_i + 1];
    }
    --pad_i;
  }

  ArrayRef<Tensor::SizesType> output_size{
      expected_output_size, static_cast<size_t>(in.dim())};
  auto error = resize_tensor(out, output_size);

  return error;
}

bool check_embedding_args(
    const Tensor& weight,
    const Tensor& indices,
    const Tensor& out) {
  // Ensure weight is 2-D. It could be empty.
  ET_CHECK_OR_RETURN_FALSE(
      weight.dim() == 2, "weight.dim() %zd != 2", weight.dim());

  // Ensure out is k+1 dimension tensor where k is the indices.dim()
  // out's first k dimension shall be same as indices, and the last dim shall
  // equal weight's last dim
  ET_CHECK_OR_RETURN_FALSE(
      out.dim() == indices.dim() + 1,
      "out.dim() %zd != indices.dim() %zd + 1",
      out.dim(),
      indices.dim());

  // Ensure dtype is the same for out and weight
  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(weight, out));

  return true;
}

Error resize_embedding_output(
    const Tensor& weight,
    const Tensor& indices,
    const Tensor& out) {
  Tensor::SizesType expected_output_size[kTensorDimensionLimit];
  for (const auto i : c10::irange(indices.dim())) {
    expected_output_size[i] = indices.size(i);
  }
  const size_t embedding_dim = weight.size(1);
  expected_output_size[out.dim() - 1] = embedding_dim;

  ArrayRef<Tensor::SizesType> output_size{
      expected_output_size, static_cast<size_t>(out.dim())};

  return resize_tensor(out, output_size);
}

bool check_alpha_type(
    const ScalarType alpha_type,
    const ScalarType common_type) {
  // Verify that alpha type is compatible with common type,
  // as used by ops such as add and sub.
  ET_LOG_AND_RETURN_IF_FALSE(
      canCast(alpha_type, common_type) ||
      (common_type == ScalarType::Bool && isIntegralType(alpha_type, true)));

  return true;
}

} // namespace executor
} // namespace torch

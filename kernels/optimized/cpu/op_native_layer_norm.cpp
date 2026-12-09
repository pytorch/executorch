/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/kernel/thread_parallel_interface.h>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <type_traits>

#include <ATen/cpu/vec/functional.h>
#include <ATen/cpu/vec/vec.h>
#include <executorch/kernels/optimized/cpu/moments_utils.h>
#include <executorch/kernels/portable/cpu/util/normalization_ops_util.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;

namespace {

template <typename CTYPE>
void layer_norm(
    const Tensor& input,
    IntArrayRef normalized_shape,
    const optional<Tensor>& weight,
    const optional<Tensor>& bias,
    double eps,
    Tensor& out,
    Tensor& mean,
    Tensor& rstd) {
  const size_t dim = input.dim() - normalized_shape.size();
  const size_t dim_size = input.size(dim);

  const size_t M = getLeadingDims(input, dim);
  const size_t N = getTrailingDims(input, dim) * dim_size;

  if (M == 0) {
    return;
  }

  CTYPE* out_data = out.mutable_data_ptr<CTYPE>();
  CTYPE* mean_data = mean.mutable_data_ptr<CTYPE>();
  CTYPE* rstd_data = rstd.mutable_data_ptr<CTYPE>();

  if (N == 0) {
    for (int i = 0; i < M; ++i) {
      mean_data[i] = static_cast<CTYPE>(0);
      rstd_data[i] = static_cast<CTYPE>(NAN);
    }
    return;
  }

  const CTYPE* input_data = input.const_data_ptr<CTYPE>();
  const CTYPE* gamma_data;
  if (weight.has_value()) {
    gamma_data = weight.value().const_data_ptr<CTYPE>();
  } else {
    gamma_data = nullptr;
  }
  const CTYPE* beta_data;
  if (bias.has_value()) {
    beta_data = bias.value().const_data_ptr<CTYPE>();
  } else {
    beta_data = nullptr;
  }

  const bool gamma_null = gamma_data == nullptr;
  const bool beta_null = beta_data == nullptr;

  // RowwiseMoments lacks reduced-precision vector loads. The scalar path also
  // avoids SIMD setup/tail-handling overhead for small normalized dimensions.
  constexpr size_t kSmallNThreshold = 256;
  auto normalize_rows = [&](int64_t begin, int64_t end) {
    if (N < kSmallNThreshold || !std::is_same_v<CTYPE, acc_t<CTYPE>>) {
      layer_norm_scalar<CTYPE>(
          input_data + begin * N,
          gamma_data,
          beta_data,
          out_data + begin * N,
          mean_data + begin,
          rstd_data + begin,
          end - begin,
          N,
          eps);
      return;
    }

    for (int64_t i = begin; i < end; ++i) {
      const CTYPE* src_ptr = input_data + i * N;
      CTYPE* dst_ptr = out_data + i * N;

      acc_t<CTYPE> mean_val;
      acc_t<CTYPE> rstd_val;
      std::tie(mean_val, rstd_val) = RowwiseMoments(src_ptr, N);
      rstd_val = acc_t<CTYPE>(1) /
          std::sqrt(rstd_val + static_cast<acc_t<CTYPE>>(eps));

      const acc_t<CTYPE> scale = rstd_val;
      const acc_t<CTYPE> offset = -rstd_val * mean_val;

      if (gamma_null || beta_null) {
        for (size_t j = 0; j < N; ++j) {
          const acc_t<CTYPE> gamma_v = gamma_null ? CTYPE(1) : gamma_data[j];
          const acc_t<CTYPE> beta_v = beta_null ? CTYPE(0) : beta_data[j];
          dst_ptr[j] = (src_ptr[j] * scale + offset) * gamma_v + beta_v;
        }
      } else {
        at::vec::map3<CTYPE>(
            [scale, offset](auto x, auto gamma, auto beta) {
              using Vec = decltype(x);
              return (x * Vec(scale) + Vec(offset)) * gamma + beta;
            },
            dst_ptr,
            src_ptr,
            gamma_data,
            beta_data,
            N);
      }

      mean_data[i] = mean_val;
      rstd_data[i] = rstd_val;
    }
  };

  const size_t rows_per_grain =
      std::max<size_t>(1, ::executorch::extension::internal::GRAIN_SIZE / N);
  if (M <= rows_per_grain) {
    normalize_rows(0, M);
  } else {
    // Split each grain across four tasks so medium inputs can use more workers.
    const size_t rows_per_task = std::max<size_t>(1, rows_per_grain / 4);
    ::executorch::extension::parallel_for(0, M, rows_per_task, normalize_rows);
  }
}

} // namespace

std::tuple<Tensor&, Tensor&, Tensor&> opt_native_layer_norm_out(
    KernelRuntimeContext& ctx,
    const Tensor& input,
    IntArrayRef normalized_shape,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps,
    Tensor& out,
    Tensor& mean_out,
    Tensor& rstd_out) {
  (void)ctx;

  std::tuple<Tensor&, Tensor&, Tensor&> ret_val(out, mean_out, rstd_out);

  ET_KERNEL_CHECK(
      ctx,
      check_layer_norm_args(
          input, normalized_shape, weight, bias, out, mean_out, rstd_out),
      InvalidArgument,
      ret_val);

  // Only support default dim order for now.
  ET_KERNEL_CHECK(
      ctx, tensor_is_default_dim_order(input), InvalidArgument, ret_val);

  ET_KERNEL_CHECK(
      ctx,
      tensors_have_same_dim_order(input, out, mean_out, rstd_out),
      InvalidArgument,
      ret_val);

  if (weight.has_value()) {
    ET_KERNEL_CHECK(
        ctx,
        tensors_have_same_dim_order(input, weight.value()),
        InvalidArgument,
        ret_val);
  }

  if (bias.has_value()) {
    ET_KERNEL_CHECK(
        ctx,
        tensors_have_same_dim_order(input, bias.value()),
        InvalidArgument,
        ret_val);
  }

  Tensor::SizesType mean_rstd_sizes[kTensorDimensionLimit];
  size_t mean_rstd_ndim = 0;
  get_layer_norm_out_target_size(
      input, normalized_shape, mean_rstd_sizes, &mean_rstd_ndim);

  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(out, input.sizes()) == Error::Ok,
      InvalidArgument,
      ret_val);

  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(mean_out, {mean_rstd_sizes, mean_rstd_ndim}) == Error::Ok,
      InvalidArgument,
      ret_val);

  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(rstd_out, {mean_rstd_sizes, mean_rstd_ndim}) == Error::Ok,
      InvalidArgument,
      ret_val);

  ET_SWITCH_FLOATHBF16_TYPES(
      input.scalar_type(), ctx, "native_layer_norm.out", CTYPE, [&]() {
        layer_norm<CTYPE>(
            input,
            normalized_shape,
            weight,
            bias,
            eps,
            out,
            mean_out,
            rstd_out);
      });

  return ret_val;
}

} // namespace native
} // namespace executor
} // namespace torch

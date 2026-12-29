/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace torch {
namespace executor {

/**
 * Mean and variance of the N > 0 elements of x, using corrected two-pass
 * moments accumulated in COMPUTE_T.
 */
template <typename CTYPE, typename COMPUTE_T>
inline void compute_moments(
    const CTYPE* x,
    size_t N,
    COMPUTE_T& mean,
    COMPUTE_T& variance) {
  const auto count = static_cast<COMPUTE_T>(N);
  // Independent accumulators allow vectorization without reassociating sums.
  constexpr size_t kLanes = 8;
  // A fixed tail start avoids an Xtensa vectorizer crash on live-out indices.
  const size_t vectorized_end = N - N % kLanes;

  std::array<COMPUTE_T, kLanes> sums{};
  for (size_t j = 0; j < vectorized_end; j += kLanes) {
    for (size_t lane = 0; lane < kLanes; ++lane) {
      sums[lane] += static_cast<COMPUTE_T>(x[j + lane]);
    }
  }
  COMPUTE_T sum = std::accumulate(sums.begin(), sums.end(), COMPUTE_T{0});
  for (size_t j = vectorized_end; j < N; ++j) {
    sum += static_cast<COMPUTE_T>(x[j]);
  }
  mean = sum / count;

  std::array<COMPUTE_T, kLanes> deviations{};
  std::array<COMPUTE_T, kLanes> squares{};
  for (size_t j = 0; j < vectorized_end; j += kLanes) {
    for (size_t lane = 0; lane < kLanes; ++lane) {
      const COMPUTE_T d = static_cast<COMPUTE_T>(x[j + lane]) - mean;
      deviations[lane] += d;
      squares[lane] += d * d;
    }
  }
  COMPUTE_T d_sum =
      std::accumulate(deviations.begin(), deviations.end(), COMPUTE_T{0});
  COMPUTE_T sq_sum =
      std::accumulate(squares.begin(), squares.end(), COMPUTE_T{0});
  for (size_t j = vectorized_end; j < N; ++j) {
    const COMPUTE_T d = static_cast<COMPUTE_T>(x[j]) - mean;
    d_sum += d;
    sq_sum += d * d;
  }
  const COMPUTE_T correction = d_sum / count;
  variance = std::max((sq_sum - d_sum * correction) / count, COMPUTE_T{0});
  mean += correction;
}

/**
 * Scalar layer_norm computation over M rows of N elements each.
 * Uses corrected two-pass moments in float (double for Double inputs).
 * Callers can process disjoint row ranges concurrently. Offset input, output,
 * mean, and rstd to the first row of each range. Weight and bias are shared
 * across rows and start at column zero for every range.
 * Caller must handle M==0 and N==0 edge cases before calling.
 */
template <typename CTYPE>
inline void layer_norm_scalar(
    const CTYPE* input_data,
    const CTYPE* weight_data, // nullable
    const CTYPE* bias_data, // nullable
    CTYPE* out_data,
    CTYPE* mean_data,
    CTYPE* rstd_data,
    size_t M,
    size_t N,
    double eps) {
  using COMPUTE_T =
      typename executorch::runtime::promote_types<CTYPE, CTYPE, true>::type;
  const auto epsilon = static_cast<COMPUTE_T>(eps);
  for (size_t i = 0; i < M; ++i) {
    const CTYPE* x = input_data + i * N;
    CTYPE* y = out_data + i * N;

    COMPUTE_T mean_value;
    COMPUTE_T variance;
    compute_moments(x, N, mean_value, variance);
    const COMPUTE_T std = std::sqrt(variance + epsilon);

    // Calculate the elements of output
    for (size_t j = 0; j < N; ++j) {
      const COMPUTE_T w =
          weight_data ? static_cast<COMPUTE_T>(weight_data[j]) : COMPUTE_T{1};
      const COMPUTE_T b =
          bias_data ? static_cast<COMPUTE_T>(bias_data[j]) : COMPUTE_T{0};
      y[j] = (static_cast<COMPUTE_T>(x[j]) - mean_value) / std * w + b;
    }

    mean_data[i] = mean_value;
    rstd_data[i] = COMPUTE_T{1} / std;
  }
}

bool check_batch_norm_args(
    const Tensor& in,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var,
    double momentum,
    double eps,
    Tensor& out,
    Tensor& mean_out,
    Tensor& var_out);

bool check_layer_norm_args(
    const Tensor& input,
    IntArrayRef normalized_shape,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    Tensor& out,
    Tensor& mean_out,
    Tensor& rstd_out);

void get_layer_norm_out_target_size(
    const Tensor& in,
    IntArrayRef normalized_shape,
    Tensor::SizesType* mean_rstd_sizes,
    size_t* mean_rstd_ndim);

bool check_group_norm_args(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t group,
    Tensor& out,
    Tensor& mean_out,
    Tensor& rstd_out);

} // namespace executor
} // namespace torch

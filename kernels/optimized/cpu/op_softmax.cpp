/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <ATen/cpu/vec/vec.h>
#include <executorch/kernels/portable/cpu/util/activation_ops_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/kernel/thread_parallel_interface.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
namespace {

// Number of columns handled together when softmax is not over the innermost
// dimension. Keeps the running maxima and sums on the stack and in L1.
constexpr int64_t kTileSize = 256;

// at::vec only maps to SIMD registers for these targets. Elsewhere, including
// x86 builds without CPU_CAPABILITY_AVX2, it loops over an array and is slower
// than plain scalar code.
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512) || \
    defined(__aarch64__)
constexpr bool kHasSimd = true;
#else
constexpr bool kHasSimd = false;
#endif

// Half and BFloat16 are computed in float, like the portable kernel.
template <typename CTYPE>
using acc_t = std::conditional_t<std::is_same_v<CTYPE, double>, double, float>;

// exp(x) for x = value - max, so x <= 0 or NaN.
template <typename ACC>
at::vec::Vectorized<ACC> exp_non_positive(at::vec::Vectorized<ACC> x) {
  using Vec = at::vec::Vectorized<ACC>;
  if constexpr (std::is_same_v<ACC, float>) {
    // Without SLEEF, exp() calls std::exp on every lane on Arm. exp_u20() is
    // vectorized, but falls back to exp() for the whole vector as soon as one
    // lane is out of range. Clamp to stay in range and return 0 below the
    // bound, where exp(x) < 1.3e-38. NaN compares false and is kept.
    const Vec lower_bound(-87.3f);
    const Vec result = at::vec::clamp_min(x, lower_bound).exp_u20();
    return Vec::blendv(result, Vec(0.0f), x < lower_bound);
  } else {
    return x.exp();
  }
}

// Returns n values as ACC: the input itself, or a converted copy in buffer.
template <typename CTYPE, typename ACC>
const ACC* load_tile(const CTYPE* data, ACC* buffer, int64_t n) {
  if constexpr (std::is_same_v<CTYPE, ACC>) {
    return data;
  } else {
    at::vec::convert(data, buffer, n);
    return buffer;
  }
}

// Softmax over `size` values that are `stride` apart, without
// at::vec. Used when there is too little to fill vectors.
template <typename CTYPE>
void softmax_one_scalar(
    const CTYPE* in,
    CTYPE* out,
    int64_t size,
    int64_t stride) {
  using ACC = acc_t<CTYPE>;
  CTYPE max_value = in[0];
  for (int64_t i = 1; i < size; ++i) {
    max_value = std::max(in[i * stride], max_value);
  }
  const ACC max_acc = static_cast<ACC>(max_value);
  ACC sum = 0;
  for (int64_t i = 0; i < size; ++i) {
    const ACC e = std::exp(static_cast<ACC>(in[i * stride]) - max_acc);
    if constexpr (std::is_same_v<CTYPE, ACC>) {
      out[i * stride] = e;
    }
    sum += e;
  }
  for (int64_t i = 0; i < size; ++i) {
    if constexpr (std::is_same_v<CTYPE, ACC>) {
      out[i * stride] /= sum;
    } else {
      out[i * stride] = static_cast<CTYPE>(
          std::exp(static_cast<ACC>(in[i * stride]) - max_acc) / sum);
    }
  }
}

// Softmax over `size` rows that are `stride` apart, for `width` <= kTileSize
// neighbouring columns, without at::vec. Used without SIMD.
template <typename CTYPE>
void softmax_columns_scalar(
    const CTYPE* in,
    CTYPE* out,
    int64_t size,
    int64_t stride,
    int64_t width) {
  using ACC = acc_t<CTYPE>;
  ACC max_values[kTileSize];
  ACC sums[kTileSize];
  for (int64_t j = 0; j < width; ++j) {
    max_values[j] = static_cast<ACC>(in[j]);
    sums[j] = 0;
  }
  for (int64_t i = 1; i < size; ++i) {
    const CTYPE* x = in + i * stride;
    for (int64_t j = 0; j < width; ++j) {
      max_values[j] = std::max(static_cast<ACC>(x[j]), max_values[j]);
    }
  }
  for (int64_t i = 0; i < size; ++i) {
    const CTYPE* x = in + i * stride;
    CTYPE* row = out + i * stride;
    for (int64_t j = 0; j < width; ++j) {
      const ACC e = std::exp(static_cast<ACC>(x[j]) - max_values[j]);
      if constexpr (std::is_same_v<CTYPE, ACC>) {
        row[j] = e;
      }
      sums[j] += e;
    }
  }
  for (int64_t i = 0; i < size; ++i) {
    const CTYPE* x = in + i * stride;
    CTYPE* row = out + i * stride;
    for (int64_t j = 0; j < width; ++j) {
      if constexpr (std::is_same_v<CTYPE, ACC>) {
        row[j] /= sums[j];
      } else {
        row[j] = static_cast<CTYPE>(
            std::exp(static_cast<ACC>(x[j]) - max_values[j]) / sums[j]);
      }
    }
  }
}

// Calls vec_fn on every full vector of n values, then scalar_fn on each of the
// remaining ones. Loading or storing part of a vector goes through memory and
// costs more than a few scalar operations.
template <typename ACC, typename VecFn, typename ScalarFn>
void for_each_vec(int64_t n, const VecFn& vec_fn, const ScalarFn& scalar_fn) {
  constexpr int64_t kLanes = at::vec::Vectorized<ACC>::size();
  int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    vec_fn(i);
  }
  for (; i < n; ++i) {
    scalar_fn(i);
  }
}

// Softmax over `size` contiguous values.
template <typename CTYPE>
void softmax_contiguous(const CTYPE* in, CTYPE* out, int64_t size) {
  using ACC = acc_t<CTYPE>;
  using Vec = at::vec::Vectorized<ACC>;
  constexpr bool kConvert = !std::is_same_v<CTYPE, ACC>;
  ACC buffer[kConvert ? kTileSize : 1];
  // Without conversion the whole row is a single tile.
  const int64_t tile = kConvert ? kTileSize : size;
  ACC lanes[Vec::size()];

  // A NaN dropped here still reaches the sum, and then every output.
  ACC max_value = static_cast<ACC>(in[0]);
  Vec max_vec(max_value);
  for (int64_t start = 0; start < size; start += tile) {
    const int64_t n = std::min(tile, size - start);
    const ACC* x = load_tile(in + start, buffer, n);
    for_each_vec<ACC>(
        n,
        [&](int64_t i) {
          max_vec = at::vec::maximum(max_vec, Vec::loadu(x + i));
        },
        [&](int64_t i) { max_value = std::max(x[i], max_value); });
  }
  max_vec.store(lanes);
  for (const ACC lane : lanes) {
    max_value = std::max(lane, max_value);
  }
  max_vec = Vec(max_value);

  ACC sum = 0;
  Vec sum_vec(sum);
  for (int64_t start = 0; start < size; start += tile) {
    const int64_t n = std::min(tile, size - start);
    const ACC* x = load_tile(in + start, buffer, n);
    for_each_vec<ACC>(
        n,
        [&](int64_t i) {
          const Vec e = exp_non_positive<ACC>(Vec::loadu(x + i) - max_vec);
          if constexpr (!kConvert) {
            e.store(out + i);
          }
          sum_vec = sum_vec + e;
        },
        [&](int64_t i) {
          const ACC e = std::exp(x[i] - max_value);
          if constexpr (!kConvert) {
            out[i] = e;
          }
          sum += e;
        });
  }
  sum_vec.store(lanes);
  for (const ACC lane : lanes) {
    sum += lane;
  }
  sum_vec = Vec(sum);

  for (int64_t start = 0; start < size; start += tile) {
    const int64_t n = std::min(tile, size - start);
    if constexpr (kConvert) {
      load_tile(in + start, buffer, n);
      for_each_vec<ACC>(
          n,
          [&](int64_t i) {
            const Vec x = Vec::loadu(buffer + i);
            (exp_non_positive<ACC>(x - max_vec) / sum_vec).store(buffer + i);
          },
          [&](int64_t i) {
            buffer[i] = std::exp(buffer[i] - max_value) / sum;
          });
      at::vec::convert(buffer, out + start, n);
    } else {
      for_each_vec<ACC>(
          n,
          [&](int64_t i) { (Vec::loadu(out + i) / sum_vec).store(out + i); },
          [&](int64_t i) { out[i] /= sum; });
    }
  }
}

// Softmax over `size` rows that are `stride` apart, for `width` <= kTileSize
// neighbouring columns. Walks memory row by row.
template <typename CTYPE>
void softmax_columns(
    const CTYPE* in,
    CTYPE* out,
    int64_t size,
    int64_t stride,
    int64_t width) {
  using ACC = acc_t<CTYPE>;
  using Vec = at::vec::Vectorized<ACC>;
  constexpr bool kConvert = !std::is_same_v<CTYPE, ACC>;
  ACC buffer[kConvert ? kTileSize : 1];
  ACC max_values[kTileSize];
  ACC sums[kTileSize];

  std::copy_n(load_tile(in, buffer, width), width, max_values);
  std::fill_n(sums, width, ACC(0));
  for (int64_t i = 1; i < size; ++i) {
    const ACC* x = load_tile(in + i * stride, buffer, width);
    for_each_vec<ACC>(
        width,
        [&](int64_t j) {
          at::vec::maximum(Vec::loadu(max_values + j), Vec::loadu(x + j))
              .store(max_values + j);
        },
        [&](int64_t j) { max_values[j] = std::max(x[j], max_values[j]); });
  }

  for (int64_t i = 0; i < size; ++i) {
    const ACC* x = load_tile(in + i * stride, buffer, width);
    CTYPE* row = out + i * stride;
    for_each_vec<ACC>(
        width,
        [&](int64_t j) {
          const Vec e = exp_non_positive<ACC>(
              Vec::loadu(x + j) - Vec::loadu(max_values + j));
          if constexpr (!kConvert) {
            e.store(row + j);
          }
          (Vec::loadu(sums + j) + e).store(sums + j);
        },
        [&](int64_t j) {
          const ACC e = std::exp(x[j] - max_values[j]);
          if constexpr (!kConvert) {
            row[j] = e;
          }
          sums[j] += e;
        });
  }

  for (int64_t i = 0; i < size; ++i) {
    CTYPE* row = out + i * stride;
    if constexpr (kConvert) {
      load_tile(in + i * stride, buffer, width);
      for_each_vec<ACC>(
          width,
          [&](int64_t j) {
            const Vec e = exp_non_positive<ACC>(
                Vec::loadu(buffer + j) - Vec::loadu(max_values + j));
            (e / Vec::loadu(sums + j)).store(buffer + j);
          },
          [&](int64_t j) {
            buffer[j] = std::exp(buffer[j] - max_values[j]) / sums[j];
          });
      at::vec::convert(buffer, row, width);
    } else {
      for_each_vec<ACC>(
          width,
          [&](int64_t j) {
            (Vec::loadu(row + j) / Vec::loadu(sums + j)).store(row + j);
          },
          [&](int64_t j) { row[j] /= sums[j]; });
    }
  }
}

template <typename CTYPE>
void softmax_kernel(const Tensor& in, int64_t dim, Tensor& out) {
  const CTYPE* const in_data = in.const_data_ptr<CTYPE>();
  CTYPE* const out_data = out.mutable_data_ptr<CTYPE>();

  if (in.numel() == 0) {
    return;
  }

  const int64_t dim_size = in.dim() == 0 ? 1 : in.size(dim);
  int64_t outer_size = 1;
  int64_t inner_size = 1;
  for (int64_t i = 0; i < dim; ++i) {
    outer_size *= in.size(i);
  }
  for (int64_t i = dim + 1; i < in.dim(); ++i) {
    inner_size *= in.size(i);
  }

  using ::executorch::extension::parallel_for;
  using ::executorch::extension::internal::GRAIN_SIZE;

  constexpr int64_t kLanes = at::vec::Vectorized<acc_t<CTYPE>>::size();
  if ((inner_size == 1 && (!kHasSimd || dim_size < kLanes)) ||
      (inner_size > 1 && inner_size < kLanes)) {
    parallel_for(
        0,
        outer_size * inner_size,
        std::max<int64_t>(1, GRAIN_SIZE / dim_size),
        [&](const auto begin, const auto end) {
          for (int64_t i = begin; i < end; ++i) {
            const int64_t offset =
                (i / inner_size) * dim_size * inner_size + i % inner_size;
            softmax_one_scalar(
                in_data + offset, out_data + offset, dim_size, inner_size);
          }
        });
    return;
  }

  if (inner_size == 1) {
    parallel_for(
        0,
        outer_size,
        std::max<int64_t>(1, GRAIN_SIZE / dim_size),
        [&](const auto begin, const auto end) {
          for (int64_t i = begin; i < end; ++i) {
            softmax_contiguous(
                in_data + i * dim_size, out_data + i * dim_size, dim_size);
          }
        });
    return;
  }

  const int64_t num_tiles = (inner_size + kTileSize - 1) / kTileSize;
  parallel_for(
      0,
      outer_size * num_tiles,
      std::max<int64_t>(
          1, GRAIN_SIZE / (dim_size * std::min(inner_size, kTileSize))),
      [&](const auto begin, const auto end) {
        for (int64_t i = begin; i < end; ++i) {
          const int64_t column = (i % num_tiles) * kTileSize;
          const int64_t offset =
              (i / num_tiles) * dim_size * inner_size + column;
          const auto kernel =
              kHasSimd ? softmax_columns<CTYPE> : softmax_columns_scalar<CTYPE>;
          kernel(
              in_data + offset,
              out_data + offset,
              dim_size,
              inner_size,
              std::min(kTileSize, inner_size - column));
        }
      });
}

} // namespace

// _softmax.out(Tensor self, int dim, bool half_to_float, *, Tensor(a!) out)
// -> Tensor(a!)
Tensor& opt_softmax_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    int64_t dim,
    bool half_to_float,
    Tensor& out) {
  ET_KERNEL_CHECK(
      ctx,
      check_softmax_args(in, dim, half_to_float, out),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  dim = dim < 0 ? dim + nonzero_dim(in) : dim;

  ET_SWITCH_FLOATHBF16_TYPES(
      in.scalar_type(), ctx, "_softmax.out", CTYPE, [&]() {
        softmax_kernel<CTYPE>(in, dim, out);
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

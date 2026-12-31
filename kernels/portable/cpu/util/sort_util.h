/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/kernels/portable/cpu/util/math_util.h>
#include <executorch/runtime/kernel/dtype_dispatch.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/kernel/thread_parallel_interface.h>

#include <algorithm>
#include <tuple>

namespace torch::executor::native::utils {

struct SortOrder {
  bool descending;
  bool stable;

  template <typename T>
  bool operator()(T a, int64_t i, T b, int64_t j) const {
    const bool a_nan = isnan_override(a);
    const bool b_nan = isnan_override(b);
    if (a_nan != b_nan) {
      return descending ? a_nan : b_nan;
    }
    // Equivalent elements have unspecified tie order when stable is false.
    if (stable && (a_nan || a == b)) {
      return i < j;
    }
    return descending ? a > b : a < b;
  }
};

// Heap-sort the paired, possibly strided outputs in place. This also works
// when the caller provides the input itself as the values output.
template <typename T>
void sort_slice(
    const T* input,
    T* values,
    int64_t* indices,
    int64_t size,
    int64_t stride,
    SortOrder before) {
  for (int64_t i = 0; i < size; ++i) {
    values[i * stride] = input[i * stride];
    indices[i * stride] = i;
  }
  auto less = [&](int64_t i, int64_t j) {
    i *= stride;
    j *= stride;
    return before(values[i], indices[i], values[j], indices[j]);
  };
  auto swap = [&](int64_t i, int64_t j) {
    std::swap(values[i * stride], values[j * stride]);
    std::swap(indices[i * stride], indices[j * stride]);
  };
  auto sift_down = [&](int64_t root, int64_t count) {
    while (root < count / 2) {
      int64_t child = root * 2 + 1;
      if (child + 1 < count && less(child, child + 1)) {
        ++child;
      }
      if (!less(root, child)) {
        break;
      }
      swap(root, child);
      root = child;
    }
  };

  for (int64_t i = size / 2; i > 0; --i) {
    sift_down(i - 1, size);
  }
  for (int64_t i = size - 1; i > 0; --i) {
    swap(0, i);
    sift_down(0, i);
  }
}

// sort may run concurrently on disjoint slices. Its pointers address the first
// element of each slice and share a stride measured in elements. The input
// buffer may also be the values buffer or, for int64 input, the indices buffer.
// input_arg is the kernel's arg_dtypes handle on its input tensor, or, for a
// kernel without a dtype selection, the tensor itself, which keeps the legacy
// dtype selection.
template <ET_OPERATOR_NAME_TYPE op_name, typename Input, typename SortSlice>
std::tuple<Tensor&, Tensor&> sort_out(
    KernelRuntimeContext& ctx,
    const Input& input_arg,
    int64_t dim,
    SortOrder order,
    Tensor& values,
    Tensor& indices,
    SortSlice sort) {
  constexpr bool kLegacy = std::is_same_v<Input, Tensor>;
  const Tensor& input = [&]() -> const Tensor& {
    if constexpr (kLegacy) {
      return input_arg;
    } else {
      return input_arg.arg();
    }
  }();
  auto out = std::tie(values, indices);
  ET_KERNEL_CHECK(ctx, tensor_has_dim(input, dim), InvalidArgument, out);
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dtype(input, values), InvalidArgument, out);
  ET_KERNEL_CHECK(
      ctx, indices.scalar_type() == ScalarType::Long, InvalidArgument, out);
  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(values, input.sizes()) == Error::Ok,
      InvalidArgument,
      out);
  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(indices, input.sizes()) == Error::Ok,
      InvalidArgument,
      out);
  ET_KERNEL_CHECK(
      ctx,
      tensors_have_same_dim_order(input, values, indices),
      InvalidArgument,
      out);

  if (dim < 0) {
    dim += nonzero_dim(input);
  }
  if constexpr (kLegacy) {
    ET_SWITCH_REALHBBF16_AND_UINT_TYPES(
        input.scalar_type(), ctx, op_name, T, [&] {
          if (input.numel() == 0) {
            return;
          }
          const int64_t size = nonempty_size(input, dim);
          const int64_t stride = input.dim() == 0 ? 1 : input.strides()[dim];
          const T* src = input.const_data_ptr<T>();
          T* dst = values.mutable_data_ptr<T>();
          int64_t* idx = indices.mutable_data_ptr<int64_t>();
          const int64_t grain = std::max<int64_t>(
              1, ::executorch::extension::internal::GRAIN_SIZE / size);
          const bool success = ::executorch::extension::parallel_for(
              0, input.numel() / size, grain, [&](int64_t begin, int64_t end) {
                for (int64_t slice = begin; slice < end; ++slice) {
                  const int64_t outer = slice / stride;
                  const int64_t inner = slice % stride;
                  const int64_t base = outer * size * stride + inner;
                  sort(src + base, dst + base, idx + base, size, stride, order);
                }
              });
          ET_KERNEL_CHECK(ctx, success, Internal, );
        });
  } else {
    dispatch(
        ::executorch::runtime::kRealHBBF16AndUIntDtypeGroup,
        input_arg,
        ctx,
        op_name,
        [&](auto input_dtype) {
          using T = typename decltype(input_dtype)::type;
          if (input.numel() == 0) {
            return;
          }
          const int64_t size = nonempty_size(input, dim);
          const int64_t stride = input.dim() == 0 ? 1 : input.strides()[dim];
          const T* src = input.const_data_ptr<T>();
          T* dst = values.mutable_data_ptr<T>();
          int64_t* idx = indices.mutable_data_ptr<int64_t>();
          const int64_t grain = std::max<int64_t>(
              1, ::executorch::extension::internal::GRAIN_SIZE / size);
          const bool success = ::executorch::extension::parallel_for(
              0, input.numel() / size, grain, [&](int64_t begin, int64_t end) {
                for (int64_t slice = begin; slice < end; ++slice) {
                  const int64_t outer = slice / stride;
                  const int64_t inner = slice % stride;
                  const int64_t base = outer * size * stride + inner;
                  sort(src + base, dst + base, idx + base, size, stride, order);
                }
              });
          ET_KERNEL_CHECK(ctx, success, Internal, );
        });
  }
  return out;
}

} // namespace torch::executor::native::utils

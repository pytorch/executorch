/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/sort_util.h>

#include <numeric>

namespace torch::executor::native {

namespace {

// On x86-64, sorting 256 int64 expert IDs took 3.4 us with this path and
// 8.3 us with heapsort. Including it in the portable kernel grew that object's
// text from 17 to 44 KiB with Clang -Os and all dtypes enabled.
template <typename T>
void optimized_sort_slice(
    const T* input,
    T* values,
    int64_t* indices,
    int64_t size,
    int64_t stride,
    utils::SortOrder before) {
  if (stride != 1 || input == values ||
      static_cast<const void*>(input) == indices) {
    utils::sort_slice(input, values, indices, size, stride, before);
    return;
  }

  // Use the contiguous index output as the permutation and gather values once.
  std::iota(indices, indices + size, int64_t{0});
  std::sort(indices, indices + size, [&](int64_t i, int64_t j) {
    return before(input[i], i, input[j], j);
  });
  for (int64_t i = 0; i < size; ++i) {
    values[i] = input[indices[i]];
  }
}

} // namespace

std::tuple<Tensor&, Tensor&> opt_sort_values(
    KernelRuntimeContext& ctx,
    const Tensor& input,
    int64_t dim,
    bool descending,
    Tensor& values,
    Tensor& indices) {
  ET_DEFINE_OPERATOR_NAME(op_name, "sort.values");
  return utils::sort_out<op_name>(
      ctx, input, dim, {descending, false}, values, indices, [](auto... args) {
        optimized_sort_slice(args...);
      });
}

std::tuple<Tensor&, Tensor&> opt_sort_values_stable(
    KernelRuntimeContext& ctx,
    const Tensor& input,
    std::optional<bool> stable,
    int64_t dim,
    bool descending,
    Tensor& values,
    Tensor& indices) {
  ET_DEFINE_OPERATOR_NAME(op_name, "sort.values_stable");
  return utils::sort_out<op_name>(
      ctx,
      input,
      dim,
      {descending, stable.value_or(false)},
      values,
      indices,
      [](auto... args) { optimized_sort_slice(args...); });
}

} // namespace torch::executor::native

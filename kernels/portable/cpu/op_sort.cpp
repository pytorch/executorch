/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/sort_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>

namespace torch::executor::native {

std::tuple<Tensor&, Tensor&> sort_values(
    KernelRuntimeContext& ctx,
    const Tensor& input,
    int64_t dim,
    bool descending,
    Tensor& values,
    Tensor& indices) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&sort_values>();
  ET_DEFINE_OPERATOR_NAME(op_name, "sort.values");
  return utils::sort_out<op_name>(
      ctx,
      kSelectedDtypes.arg_dtypes<1>(input),
      dim,
      {descending, false},
      values,
      indices,
      [](auto... args) { utils::sort_slice(args...); });
}

std::tuple<Tensor&, Tensor&> sort_values_stable(
    KernelRuntimeContext& ctx,
    const Tensor& input,
    std::optional<bool> stable,
    int64_t dim,
    bool descending,
    Tensor& values,
    Tensor& indices) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&sort_values_stable>();
  ET_DEFINE_OPERATOR_NAME(op_name, "sort.values_stable");
  return utils::sort_out<op_name>(
      ctx,
      kSelectedDtypes.arg_dtypes<1>(input),
      dim,
      {descending, stable.value_or(false)},
      values,
      indices,
      [](auto... args) { utils::sort_slice(args...); });
}

} // namespace torch::executor::native

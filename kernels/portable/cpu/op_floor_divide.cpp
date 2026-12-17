/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/kernels/portable/cpu/util/math_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>
#include <cmath>
#include <type_traits>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kRealDtypeGroup;
using utils::SupportedTensorDtypes;

constexpr ScalarType floor_divide_common_dtype(ScalarType a, ScalarType b) {
  return ::executorch::runtime::promoteTypes(a, b);
}

} // namespace

Tensor& floor_divide_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&floor_divide_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&floor_divide_common_dtype>(
          a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (canCast(common_type, out.scalar_type()) &&
       common_type != ScalarType::Bool),
      InvalidArgument,
      out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, b, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx,
      resize_to_broadcast_target_size(a, b, out) == Error::Ok,
      InvalidArgument,
      out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "floor_divide.out");

  bool div_by_zero_error = false;

  dispatch(
      kRealDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        utils::apply_selected_elementwise_fn(
            [&div_by_zero_error](
                const CTYPE_COMPUTE val_a, const CTYPE_COMPUTE val_b) {
              // TODO: rewrite this to be vectorization-capable.
              if (is_integral_type<CTYPE_COMPUTE, /*includeBool=*/true>::
                      value) {
                if (val_b == 0) {
                  div_by_zero_error = true;
                  return static_cast<CTYPE_COMPUTE>(0);
                }
              }
              return utils::floor_divide(val_a, val_b);
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                a_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                b_dtypes));
      });

  ET_KERNEL_CHECK_MSG(
      ctx,
      !div_by_zero_error,
      InvalidArgument,
      out,
      "Floor divide operation encountered integer division by zero");

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

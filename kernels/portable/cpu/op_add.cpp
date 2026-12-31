/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/kernels/portable/cpu/util/kernel_ops_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kComplexHDtypeGroup;
using ::executorch::runtime::kRealBDtypeGroup;
using utils::SupportedTensorDtypes;

// The dtype each kernel computes in. It both chooses the runtime compute dtype
// and prunes it.
constexpr ScalarType add_common_dtype(ScalarType a, ScalarType b) {
  return ::executorch::runtime::promoteTypes(a, b);
}

// add_scalar_out requires out to have the common dtype, so out's dtype
// determines the compute dtype whatever the Scalar's dtype.
constexpr ScalarType add_scalar_compute_dtype(ScalarType out) {
  return utils::get_compute_type(out);
}

} // namespace

Tensor& add_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    const Scalar& alpha,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&add_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto b_dtypes = kSelectedDtypes.arg_dtypes<2>(b);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&add_common_dtype>(a_dtypes, b_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (canCast(common_type, out.scalar_type()) &&
       check_alpha_type(utils::get_scalar_dtype(alpha), common_type)),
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
  ET_DEFINE_OPERATOR_NAME(op_name, "add.out");

  if (executorch::runtime::isComplexType(a.scalar_type()) ||
      executorch::runtime::isComplexType(b.scalar_type()) ||
      executorch::runtime::isComplexType(out.scalar_type())) {
    // TODO: The current support for complex dtype enforces that input and
    // output tensors have the same dtype. Support mixed dtypes in the future.
    ET_KERNEL_CHECK(
        ctx,
        a.scalar_type() == b.scalar_type() &&
            a.scalar_type() == out.scalar_type(),
        InvalidArgument,
        out);
    dispatch(
        kComplexHDtypeGroup, out_dtypes, ctx, op_name, [&](auto out_dtype) {
          using CTYPE = typename decltype(out_dtype)::type;
          CTYPE val_alpha = utils::scalar_to<CTYPE>(alpha);
          apply_binary_elementwise_fn<CTYPE, CTYPE, CTYPE>(
              [val_alpha](const CTYPE val_a, const CTYPE val_b) {
                return val_a + val_alpha * val_b;
              },
              a,
              b,
              out);
        });
  } else {
    dispatch(
        kRealBDtypeGroup,
        compute_dtypes,
        ctx,
        op_name,
        [&](auto compute_dtype) {
          using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
          CTYPE_COMPUTE val_alpha;
          ET_KERNEL_CHECK(
              ctx, utils::extract_scalar(alpha, &val_alpha), InvalidArgument, );
          utils::apply_selected_elementwise_fn(
              [val_alpha](const auto& val_a, const auto& val_b) {
                return val_a + val_alpha * val_b;
              },
              ctx,
              op_name,
              compute_dtype,
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  out_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  a_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  b_dtypes));
        });
  }

  return out;
}

Tensor& add_scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    const Scalar& alpha,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&add_scalar_out>();
  const auto a_dtypes = kSelectedDtypes.arg_dtypes<1>(a);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&add_scalar_compute_dtype>(out_dtypes);

  // Common Dtype
  ScalarType common_type = utils::promote_type_with_scalar(a.scalar_type(), b);

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (common_type == out.scalar_type() &&
       check_alpha_type(utils::get_scalar_dtype(alpha), common_type)),
      InvalidArgument,
      out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, a.sizes()) == Error::Ok, InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "add.Scalar_out");

  dispatch(
      kRealBDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
        CTYPE_COMPUTE val_alpha;
        ET_KERNEL_CHECK(
            ctx, utils::extract_scalar(alpha, &val_alpha), InvalidArgument, );
        auto val_alpha_times_b = val_alpha * val_b;
        utils::apply_selected_elementwise_fn(
            [val_alpha_times_b](const auto& val_a) {
              // Cast here supports vectorization; either it does nothing
              // or it casts from CTYPE_COMPUTE to
              // Vectorized<CTYPE_COMPUTE>.
              return val_a + decltype(val_a)(val_alpha_times_b);
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::SAME_AS_COMMON>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                a_dtypes));
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cmath>
#include <type_traits>

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch::executor::native {
namespace {

using ::executorch::runtime::kFloatHBF16DtypeGroup;
using utils::SupportedTensorDtypes;

// elu_out computes in in's dtype.
constexpr ScalarType elu_compute_dtype(ScalarType in) {
  return in;
}

} // namespace

Tensor& elu_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    const Scalar& alpha,
    const Scalar& scale,
    const Scalar& input_scale,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&elu_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<5>(out);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&elu_compute_dtype>(in_dtypes);

  ET_KERNEL_CHECK(ctx, tensors_have_same_dtype(in, out), InvalidArgument, out);
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  ET_KERNEL_CHECK(ctx, tensor_is_floating_type(in), InvalidArgument, out);

  ET_KERNEL_CHECK(ctx, tensors_have_same_dtype(in, out), InvalidArgument, out);

  ET_DEFINE_OPERATOR_NAME(op_name, "elu.out");
  dispatch(
      kFloatHBF16DtypeGroup,
      compute_dtypes,
      ctx,
      op_name,
      [&](auto compute_dtype) {
        using CTYPE = typename decltype(compute_dtype)::type;
        using MathT = std::conditional_t<
            c10::is_reduced_floating_point_v<CTYPE>,
            float,
            CTYPE>;
        const auto math_alpha = utils::scalar_to<MathT>(alpha);
        const auto math_scale = utils::scalar_to<MathT>(scale);
        const auto math_input_scale = utils::scalar_to<MathT>(input_scale);
        const auto negcoef = math_alpha * math_scale;
        utils::apply_selected_elementwise_fn(
            [negcoef, math_scale, math_input_scale](const CTYPE x) {
              return MathT(x) <= MathT(0)
                  ? std::expm1(MathT(x) * math_input_scale) * negcoef
                  : MathT(x) * math_scale;
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<SupportedTensorDtypes::SAME_AS_COMMON>(
                out_dtypes),
            utils::tensor_from_dtypes<SupportedTensorDtypes::FLOATHBF16>(
                in_dtypes));
      });
  return out;
}

} // namespace torch::executor::native

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

#include <random>
#include <tuple>

namespace torch::executor::native {
namespace {

using ::executorch::runtime::kFloatHBF16DtypeGroup;
using utils::SupportedTensorDtypes;

// native_dropout_out computes in input's dtype.
constexpr ScalarType native_dropout_compute_dtype(ScalarType input) {
  return input;
}

} // namespace

std::tuple<Tensor&, Tensor&> native_dropout_out(
    KernelRuntimeContext& ctx,
    const Tensor& input,
    double prob,
    std::optional<bool> train,
    Tensor& out,
    Tensor& mask) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&native_dropout_out>();
  const auto input_dtypes = kSelectedDtypes.arg_dtypes<1>(input);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  const auto mask_dtypes = kSelectedDtypes.arg_dtypes<5>(mask);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&native_dropout_compute_dtype>(
          input_dtypes);

  std::tuple<Tensor&, Tensor&> ret(out, mask);
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dtype(input, out), InvalidArgument, ret);
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(input, out, mask), InvalidArgument, ret);
  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(out, input.sizes()) == Error::Ok,
      InvalidArgument,
      ret);
  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(mask, input.sizes()) == Error::Ok,
      InvalidArgument,
      ret);
  ET_KERNEL_CHECK(ctx, tensor_is_bool_type(mask), InvalidArgument, ret);
  ET_KERNEL_CHECK_MSG(
      ctx,
      prob >= 0 && prob <= 1,
      InvalidArgument,
      ret,
      "dropout probability has to be between 0 and 1 but got %f",
      prob);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "native_dropout.out");
  if ((!train.has_value() || train.value()) && prob != 0) {
    {
      std::mt19937 gen((std::random_device())());
      std::uniform_real_distribution<double> dist;
      bool* const mask_data_ptr = mask.mutable_data_ptr<bool>();
      for (const auto ii : c10::irange(mask.numel())) {
        mask_data_ptr[ii] = dist(gen) >= prob;
      }
    }
    // As in ATen, use a zero scale when prob == 1 to avoid dividing by zero.
    const double scale = prob < 1 ? 1.0 / (1.0 - prob) : 0.0;
    dispatch(
        kFloatHBF16DtypeGroup,
        compute_dtypes,
        ctx,
        op_name,
        [&](auto compute_dtype) {
          using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
          const auto scale_val = static_cast<CTYPE_COMPUTE>(scale);
          utils::apply_selected_elementwise_fn(
              [scale_val](
                  const CTYPE_COMPUTE val, const CTYPE_COMPUTE mask_val) {
                if (!mask_val) {
                  return static_cast<CTYPE_COMPUTE>(0);
                }
                return val * scale_val;
              },
              ctx,
              op_name,
              compute_dtype,
              utils::tensor_from_dtypes<SupportedTensorDtypes::SAME_AS_COMMON>(
                  out_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::FLOATHBF16>(
                  input_dtypes),
              // TODO: should really be just BOOL
              utils::tensor_from_dtypes<SupportedTensorDtypes::BOOL_OR_BYTE>(
                  mask_dtypes));
        });
  } else if (input.numel() > 0) {
    std::memcpy(out.mutable_data_ptr(), input.const_data_ptr(), input.nbytes());
    std::memset(mask.mutable_data_ptr(), true, mask.nbytes());
  }
  return ret;
}

} // namespace torch::executor::native

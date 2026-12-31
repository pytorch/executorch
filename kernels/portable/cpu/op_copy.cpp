/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstring>

#include <executorch/kernels/portable/cpu/util/broadcast_util.h>
#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace {

using ::executorch::runtime::kRealHBBF16DtypeGroup;
using utils::SupportedTensorDtypes;

// copy_out and copy_ compute in in's dtype.
constexpr ScalarType copy_compute_dtype(ScalarType in) {
  return in;
}

} // namespace

using Tensor = executorch::aten::Tensor;

// copy.out(const Tensor& in, const Tensor& src, bool non_blocking, Tensor(a!)
// out) -> Tensor(a!), see caffe2/aten/src/ATen/native/Copy.cpp
// TODO: We actually shouldn't see this op with the proper functionalization,
// and this op needs to be deleted
Tensor& copy_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    const Tensor& src,
    bool non_blocking,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&copy_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto src_dtypes = kSelectedDtypes.arg_dtypes<2>(src);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&copy_compute_dtype>(in_dtypes);

  (void)ctx;
  // Right now we only support blocking data transfer
  ET_KERNEL_CHECK(ctx, non_blocking == false, InvalidArgument, out);

  ET_KERNEL_CHECK(ctx, tensors_have_same_dtype(in, out), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensor_is_broadcastable_to(src, in), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "copy.out");

  // Use direct copy fast path if broadcast is not needed and tensors are
  // non-empty
  if (internal::sizes_match_ignoring_leading_1s(out.sizes(), src.sizes()) &&
      src.numel() > 0 && out.nbytes() >= src.nbytes() &&
      tensors_have_same_dtype(src, out)) {
    std::memcpy(out.mutable_data_ptr(), src.const_data_ptr(), src.nbytes());
  } else {
    dispatch(
        kRealHBBF16DtypeGroup,
        compute_dtypes,
        ctx,
        op_name,
        [&](auto compute_dtype) {
          using CTYPE = typename decltype(compute_dtype)::type;
          utils::apply_selected_elementwise_fn(
              [](ET_UNUSED const CTYPE _, const CTYPE val_src) {
                return val_src;
              },
              ctx,
              op_name,
              compute_dtype,
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  out_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  in_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  src_dtypes));
        });
  }

  return out;
}

Tensor& copy_(
    KernelRuntimeContext& ctx,
    Tensor& in,
    const Tensor& src,
    bool non_blocking) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&copy_>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto src_dtypes = kSelectedDtypes.arg_dtypes<2>(src);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&copy_compute_dtype>(in_dtypes);

  (void)ctx;
  // Right now we only support blocking data transfer
  ET_KERNEL_CHECK(ctx, non_blocking == false, InvalidArgument, in);

  ET_KERNEL_CHECK(
      ctx, tensor_is_broadcastable_to(src, in), InvalidArgument, in);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, src), InvalidArgument, in);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "copy_");

  // Use direct copy fast path if broadcast is not needed and tensors are
  // non-empty
  if (internal::sizes_match_ignoring_leading_1s(in.sizes(), src.sizes()) &&
      src.numel() > 0 && in.nbytes() >= src.nbytes() &&
      tensors_have_same_dtype(src, in)) {
    std::memcpy(in.mutable_data_ptr(), src.const_data_ptr(), src.nbytes());
  } else {
    dispatch(
        kRealHBBF16DtypeGroup,
        compute_dtypes,
        ctx,
        op_name,
        [&](auto compute_dtype) {
          using CTYPE = typename decltype(compute_dtype)::type;
          utils::apply_selected_elementwise_fn(
              [](ET_UNUSED const CTYPE _, const CTYPE val_src) {
                return val_src;
              },
              ctx,
              op_name,
              compute_dtype,
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  in_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  in_dtypes),
              utils::tensor_from_dtypes<SupportedTensorDtypes::REALHBBF16>(
                  src_dtypes));
        });
  }

  return in;
}

} // namespace native
} // namespace executor
} // namespace torch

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
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using namespace executorch::ET_RUNTIME_NAMESPACE;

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
  // non-empty. src can be in another dim order, like the result of nonzero,
  // and either tensor may have no strides, so read them through the dim order
  // copies or get_data_strides(), never through strides().
  if (internal::sizes_match_ignoring_leading_1s(out.sizes(), src.sizes()) &&
      src.numel() > 0 && out.nbytes() >= src.nbytes() &&
      tensors_have_same_dtype(src, out)) {
    if (tensor_data_is_in_default_dim_order(out)) {
      ET_KERNEL_CHECK(
          ctx,
          copy_to_default_dim_order(src, out.mutable_data_ptr()) == Error::Ok,
          InvalidArgument,
          out);
      return out;
    }
    if (tensor_data_is_in_default_dim_order(src)) {
      ET_KERNEL_CHECK(
          ctx,
          copy_from_default_dim_order(src.const_data_ptr(), out) == Error::Ok,
          InvalidArgument,
          out);
      return out;
    }
    size_t src_strides[kTensorDimensionLimit];
    size_t out_strides[kTensorDimensionLimit];
    ET_KERNEL_CHECK(
        ctx,
        get_data_strides(src, src_strides) == Error::Ok &&
            get_data_strides(out, out_strides) == Error::Ok,
        InvalidArgument,
        out);
    if (src.dim() == out.dim() &&
        std::equal(src_strides, src_strides + src.dim(), out_strides)) {
      std::memcpy(out.mutable_data_ptr(), src.const_data_ptr(), src.nbytes());
      return out;
    }
  }

  // The elementwise path reads the strides of out and of every input dim whose
  // size is not 1, so only an input with one element may lack strides. An
  // empty out reads no strides.
  const auto has_strides = [](const Tensor& t) {
    return t.strides().size() == static_cast<size_t>(t.dim());
  };
  ET_KERNEL_CHECK(
      ctx,
      out.numel() == 0 ||
          ((has_strides(in) || in.numel() == 1) &&
           (has_strides(src) || src.numel() == 1) && has_strides(out)),
      InvalidArgument,
      out);
  ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, op_name, CTYPE, [&]() {
    utils::apply_bitensor_elementwise_fn<
        CTYPE,
        op_name,
        utils::SupportedTensorDtypes::REALHBBF16>(
        [](ET_UNUSED const CTYPE _, const CTYPE val_src) { return val_src; },
        ctx,
        in,
        utils::SupportedTensorDtypes::REALHBBF16,
        src,
        utils::SupportedTensorDtypes::REALHBBF16,
        out);
  });

  return out;
}

Tensor& copy_(
    KernelRuntimeContext& ctx,
    Tensor& in,
    const Tensor& src,
    bool non_blocking) {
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
    ET_SWITCH_REALHBBF16_TYPES(in.scalar_type(), ctx, op_name, CTYPE, [&]() {
      utils::apply_bitensor_elementwise_fn<
          CTYPE,
          op_name,
          utils::SupportedTensorDtypes::REALHBBF16>(
          [](ET_UNUSED const CTYPE _, const CTYPE val_src) { return val_src; },
          ctx,
          in,
          utils::SupportedTensorDtypes::REALHBBF16,
          src,
          utils::SupportedTensorDtypes::REALHBBF16,
          in);
    });
  }

  return in;
}

} // namespace native
} // namespace executor
} // namespace torch

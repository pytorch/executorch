/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/prim_ops/et_view.h>

#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/platform/assert.h>

using executorch::aten::SizesType;
using executorch::ET_RUNTIME_NAMESPACE::infer_view_shape;
using executorch::runtime::kTensorDimensionLimit;
using torch::executor::Error;
using torch::executor::resize_tensor;

namespace torch {
namespace executor {
namespace function {

void et_view(KernelRuntimeContext& context, Span<EValue*> stack) {
  ET_KERNEL_CHECK_MSG(
      context,
      stack.size() == 3,
      InvalidProgram,
      /* void */,
      "Expected %zu args, got %zu",
      (size_t)3,
      stack.size());

  auto self = (*stack[0]).toTensor();
  auto size = (*stack[1]).toIntList();
  auto out = (*stack[2]).toTensor();

  ET_KERNEL_CHECK(
      context, tensors_have_same_dtype(self, out), InvalidArgument, );

  // Compute output size
  SizesType expected_output_size[kTensorDimensionLimit];
  ET_KERNEL_CHECK(
      context,
      infer_view_shape(self.numel(), size, out.dim(), expected_output_size),
      InvalidArgument, );

  // Resize for dynamic shape
  ET_KERNEL_CHECK_MSG(
      context,
      resize_tensor(
          out, {expected_output_size, static_cast<size_t>(out.dim())}) ==
          Error::Ok,
      Internal,
      ,
      "Failed to resize output tensor.");

  // Update data ptr
  ET_KERNEL_CHECK_MSG(
      context,
      internal::set_tensor_data(
          out,
          /*buffer=*/self.mutable_data_ptr(),
          /*buffer_size=*/out.nbytes()) == Error::Ok,
      Internal,
      ,
      "Failed to set data_ptr for out to self.");
}

} // namespace function
} // namespace executor
} // namespace torch

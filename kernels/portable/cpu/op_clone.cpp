/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstring>

#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using namespace executorch::ET_RUNTIME_NAMESPACE;

// clone.out(Tensor self, *, MemoryFormat? memory_format=None, Tensor(a!) out)
// -> Tensor(a!)
Tensor& clone_out(
    KernelRuntimeContext& context,
    const Tensor& self,
    std::optional<executorch::aten::MemoryFormat> memory_format,
    Tensor& out) {
  (void)context;

  ET_KERNEL_CHECK(
      context,
      resize_tensor(out, self.sizes()) == torch::executor::Error::Ok,
      InvalidArgument,
      out);

  // The input and out shall share same dtype and size
  ET_KERNEL_CHECK(
      context,
      tensors_have_same_shape_and_dtype(self, out),
      InvalidArgument,
      out);

  // When out holds its data in the default dim order, a clone into the
  // contiguous format writes it in that order, whatever the dim order of self,
  // as in ATen.
  const bool to_default_dim_order = memory_format == MemoryFormat::Contiguous &&
      tensor_data_is_in_default_dim_order(out);
  ET_KERNEL_CHECK(
      context,
      to_default_dim_order || tensors_have_same_dim_order(self, out),
      InvalidArgument,
      out);

  // Right now we only focus on contiguous memory, memory_format shall always
  // either a nullopt or exec::aten::MemoryFormat::Contiguous
  ET_KERNEL_CHECK(
      context,
      !memory_format.has_value() ||
          memory_format.value() == MemoryFormat::Contiguous,
      InvalidArgument,
      out);

  if (to_default_dim_order) {
    ET_KERNEL_CHECK(
        context,
        copy_to_default_dim_order(self, out.mutable_data_ptr()) == Error::Ok,
        InvalidArgument,
        out);
  } else if (self.nbytes() > 0) {
    // Note that this check is important. It's valid for a tensor with numel 0
    // to have a null data pointer, but in some environments it's invalid to
    // pass a null pointer to memcpy() even when the size is zero.
    memcpy(out.mutable_data_ptr(), self.const_data_ptr(), self.nbytes());
  }
  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

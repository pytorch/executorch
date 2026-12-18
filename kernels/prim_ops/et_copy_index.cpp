/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/prim_ops/et_copy_index.h>

#include <cstring>

#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/assert.h>

using executorch::aten::SizesType;
using torch::executor::Error;
using torch::executor::resize_tensor;

namespace torch {
namespace executor {
namespace function {

constexpr size_t kTensorDimensionLimit = 16;

// This operator is currently only intended for use to support the map operator.
// Below is a model with the map operator in it.
// def map_fn(x,y):
//    return x+y
//
// class TestMapCond(torch.nn.Module):
//    def __init__(self):
//        super().__init__()
//
//    def forward(self, x,y):
//        return control_flow.map(map_fn, x, y)
//
// Corresponding graph:
//    def forward(self, arg0_1, arg1_1):
//        submodule_0 = self.submodule_0
//        map_1 = torch.ops.map(submodule_0, arg0_1, arg1_1);  submodule_0 =
//        arg0_1 = arg1_1 = None return [map_1]
//
//    def forward(self, arg0_1, arg1_1):
//        add_tensor = torch.ops.aten.add.Tensor(arg0_1, arg1_1);  arg0_1 =
//        arg1_1 = None
//        return add_tensor
// Post the transformations by the emitter to handle the map loop this is what
// the submodule that map calls will look like.
//   def forward(self, arg0_1, arg1_1):
//        sym_size = torch.ops.aten.sym_size(arg0_1)
//        # Emitter creates a variable here to track iteration index
//        select_copy_tensor = torch.ops.aten.select(arg0_1, 0, iteration_index)
//        add_tensor = torch.ops.aten.add.Tensor(select_copy_tensor, arg1_1);
//        arg0_1 = arg1_1 = None output_of_map =
//        torch.ops.executorch.prim.et_copy_index(output_of_map, add_tensor,
//        iteration_index) iteration_index =
//        torch.ops.executorch.prim.add.int(iteration_index, 1, iteration_index)
//        done_bool = torch.ops.executorch.prim.eq.int(iteration_index,
//        sym_size, done_bool) # Emitter inserts a instruction here, if
//        done_bool == False jump to select_copy op # if not continue. return
//        add_tensor
//
// The output of each iteration (copy_from) is copied into the copy_to tensor at
// the specified index. This operator is supported in both ATen and lean modes.
void et_copy_index(KernelRuntimeContext& context, Span<EValue*> stack) {
  ET_KERNEL_CHECK_MSG(
      context,
      stack.size() == 3,
      InvalidProgram,
      /* void */,
      "Expected %zu args, got %zu",
      (size_t)3,
      stack.size());
  SizesType expected_output_size[kTensorDimensionLimit];

  auto copy_to = (*stack[0]).toTensor();
  auto copy_from = (*stack[1]).toTensor();
  auto index = (*stack[2]).toInt();

  ET_KERNEL_CHECK_MSG(
      context,
      index >= 0,
      InvalidArgument,
      /* void */,
      "Expected index to be non-negative.");

  // Number of bytes we need to copy over from copy_from tensor.
  size_t size_copy_from = (copy_from.element_size()) * (copy_from.numel());

  ET_KERNEL_CHECK_MSG(
      context,
      (copy_to.sizes().size() - copy_from.sizes().size()) == 1,
      InvalidArgument,
      /* void */,
      "Ranks of copy_to %zu and copy_from tensor %zu should only differ by 1.",
      copy_to.sizes().size(),
      copy_from.sizes().size());

  // Here we calculate the size of the out_tensor after copy_from has
  // been copied to it. This will be passed onto the resize call.
  expected_output_size[0] = index + 1;
  for (size_t i = 0; i < copy_from.sizes().size(); i++) {
    // If we're copying past the first index then the shape of
    // copy_from and copy_to without the leading dimension should be
    // the same. i.e. copy_to.size[1:] == copy_from.size[:].
    ET_KERNEL_CHECK_MSG(
        context,
        copy_to.sizes()[i + 1] == copy_from.sizes()[i],
        InvalidArgument,
        /* void */,
        "Mismatch in shape between copy_to and copy_from tensors");
    expected_output_size[i + 1] = copy_from.sizes()[i];
  }

  // Resize `copy_to` to the expected output size. This grows the tensor
  // as we write to each index (0→1, 1→2, 2→3, etc.).
  Error err =
      resize_tensor(copy_to, {expected_output_size, copy_to.sizes().size()});
  ET_KERNEL_CHECK_MSG(
      context,
      err == Error::Ok,
      InvalidState,
      /* void */,
      "Failed to resize copy_to tensor");

  // If we've reached here, it means the copy_to tensor has been
  // successfully resized so we can now copy over the data from
  // copy_from into the copy_to tensor.

  // Check that the destination has enough space for the copy.
  ET_KERNEL_CHECK_MSG(
      context,
      size_copy_from == 0 ||
          static_cast<size_t>(index) <= SIZE_MAX / size_copy_from,
      InvalidArgument,
      /* void */,
      "Offset multiplication .");
  size_t offset = index * size_copy_from;
  size_t copy_to_size = copy_to.element_size() * copy_to.numel();
  ET_KERNEL_CHECK_MSG(
      context,
      (offset <= SIZE_MAX - size_copy_from) &&
          (offset + size_copy_from <= copy_to_size),
      InvalidArgument,
      /* void */,
      "Buffer overflow; offset overflow or copy_to tensor is smaller than copy_from tensor.");

  // The loop body may return a tensor in another dim order than copy_to, e.g.
  // channels_last, so one memcpy is only right when the strides match. The
  // stride of a dim of size 1 does not matter.
  const size_t element_size = copy_from.element_size();
  const size_t numel = copy_from.numel();
  const ssize_t dim = copy_from.dim();
  const auto from_strides = copy_from.strides();
  const auto to_strides = copy_to.strides();
  const char* from = static_cast<const char*>(copy_from.const_data_ptr());
  char* to = static_cast<char*>(copy_to.mutable_data_ptr()) + offset;
  bool same_strides = true;
  for (ssize_t d = 0; d < dim; ++d) {
    same_strides &=
        copy_from.size(d) == 1 || from_strides[d] == to_strides[d + 1];
  }
  if (same_strides) {
    memcpy(to, from, size_copy_from);
    return;
  }
  for (size_t i = 0; i < numel; ++i) {
    size_t remaining = i;
    size_t from_index = 0;
    size_t to_index = 0;
    for (ssize_t d = dim - 1; d >= 0; --d) {
      const size_t coordinate = remaining % copy_from.size(d);
      remaining /= copy_from.size(d);
      from_index += coordinate * from_strides[d];
      to_index += coordinate * to_strides[d + 1];
    }
    memcpy(
        to + to_index * element_size,
        from + from_index * element_size,
        element_size);
  }
}

} // namespace function
} // namespace executor
} // namespace torch

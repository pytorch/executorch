/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/safe_numerics.h>

#include <algorithm>
#include <cstring>

#include <executorch/kernels/portable/cpu/util/repeat_util.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/platform/assert.h>

namespace torch {
namespace executor {

using Tensor = executorch::aten::Tensor;

namespace {

bool check_repeat_args(
    const Tensor& self,
    executorch::aten::ArrayRef<int64_t> repeats,
    const Tensor& out) {
  ET_CHECK_OR_RETURN_FALSE(
      static_cast<ssize_t>(repeats.size()) >= self.dim(),
      "Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor; repeats.size() = %zu, self.dim() = %" ET_PRI_TENSOR_DIM,
      repeats.size(),
      self.dim());

  ET_CHECK_OR_RETURN_FALSE(
      static_cast<size_t>(out.dim()) == repeats.size(),
      "The dimension of out shall equal size of repeats, but now is %" ET_PRI_TENSOR_DIM
      " and %zu",
      out.dim(),
      repeats.size());

  ET_CHECK_OR_RETURN_FALSE(
      static_cast<size_t>(out.dim()) <= kTensorDimensionLimit,
      "The dimension of input and output should not be larger than %zu",
      kTensorDimensionLimit);

  ET_LOG_AND_RETURN_IF_FALSE(tensors_have_same_dtype(out, self));

  const size_t leading_dims = repeats.size() - self.dim();
  for (size_t dim = 0; dim < repeats.size(); ++dim) {
    const uint64_t input_size =
        dim < leading_dims ? 1 : self.size(dim - leading_dims);
    uint64_t expected_size;
    ET_CHECK_OR_RETURN_FALSE(
        repeats[dim] >= 0 &&
            !c10::mul_overflows(
                input_size,
                static_cast<uint64_t>(repeats[dim]),
                &expected_size) &&
            expected_size == static_cast<uint64_t>(out.size(dim)),
        "Invalid repeat %" PRId64 " for dimension %zu with input size %" PRIu64
        " and output size %" PRId64,
        repeats[dim],
        dim,
        input_size,
        static_cast<int64_t>(out.size(dim)));
  }

  return true;
}

} // namespace

Error repeat_tensor(
    const Tensor& self,
    executorch::aten::ArrayRef<int64_t> repeats,
    Tensor& out) {
  ET_CHECK_OR_RETURN_ERROR(
      check_repeat_args(self, repeats, out),
      InvalidArgument,
      "Repeat arguments are invalid.");

  if (out.numel() == 0) {
    return Error::Ok;
  }

  const char* source = static_cast<const char*>(self.const_data_ptr());
  char* dest = static_cast<char*>(out.mutable_data_ptr());
  size_t data_bytes = self.nbytes();
  size_t block_bytes = self.element_size();

  // Tile from the inside out so each block includes the full inner dimensions.
  for (size_t dim = repeats.size(); dim-- > 0;) {
    const size_t copies = repeats[dim];
    block_bytes *= out.size(dim) / copies;
    if (copies == 1) {
      continue;
    }

    // After the first tiled dimension the source is the prefix of dest.
    // Work backwards so each block is consumed before its space is reused.
    for (size_t block = data_bytes / block_bytes; block-- > 0;) {
      const char* input = source + block * block_bytes;
      char* output = dest + block * block_bytes * copies;
      if (input != output) {
        std::memcpy(output, input, block_bytes);
      }
      // Double the initialized prefix until the block has been repeated in
      // full.
      for (size_t filled = 1; filled < copies;) {
        const size_t n = std::min(filled, copies - filled);
        std::memcpy(output + filled * block_bytes, output, n * block_bytes);
        filled += n;
      }
    }
    source = dest;
    data_bytes *= copies;
    block_bytes *= copies;
  }

  // If no dimension was repeated, the output still needs a copy.
  if (source != dest) {
    std::memcpy(dest, source, data_bytes);
  }

  return Error::Ok;
}

} // namespace executor
} // namespace torch

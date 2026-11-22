/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/slice_util.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/platform/runtime.h>

#include <gtest/gtest.h>

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::runtime::Error;
using executorch::runtime::KernelRuntimeContext;
using executorch::runtime::testing::TensorFactory;
using torch::executor::compute_slice;

class SliceUtilTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

// The Cadence Fusion G3 slice_copy, built without OP_ARG_CHECK, reaches
// compute_slice without resizing out first.
TEST_F(SliceUtilTest, ComputeSliceRefusesOutWithoutTheShapeOfTheSlice) {
  TensorFactory<ScalarType::Long> tf;
  // A column-major input takes the element by element copy, which reads in at
  // the coordinates of out. The slice is [3, 1], and out is [3, 2].
  Tensor in =
      tf.make_with_dimorder({3, 2}, {0, 0, 1, 1, 2, 0}, /*dim_order=*/{1, 0});
  Tensor out = tf.zeros({3, 2});
  KernelRuntimeContext context;
  compute_slice(
      context, in, /*dim=*/1, /*start=*/0, /*length=*/1, /*step=*/1, out);
  EXPECT_EQ(context.failure_state(), Error::InvalidArgument);
}

TEST_F(SliceUtilTest, ComputeSliceRefusesOutOfAnotherDtype) {
  TensorFactory<ScalarType::Long> tf;
  TensorFactory<ScalarType::Char> tf_char;
  // A column-major input takes the element by element copy, which copies
  // elements of the size of in. out has the shape of the slice, [3, 1], but
  // elements of 1 byte.
  Tensor in =
      tf.make_with_dimorder({3, 2}, {0, 0, 1, 1, 2, 0}, /*dim_order=*/{1, 0});
  Tensor out = tf_char.zeros({3, 1});
  KernelRuntimeContext context;
  compute_slice(
      context, in, /*dim=*/1, /*start=*/0, /*length=*/1, /*step=*/1, out);
  EXPECT_EQ(context.failure_state(), Error::InvalidArgument);
}

TEST_F(SliceUtilTest, BlockCopyRefusesOutWithoutTheShapeOfTheSlice) {
  TensorFactory<ScalarType::Float> tf;
  // A contiguous input takes the block copy. The slice is [2, 2], and out has
  // as many elements but the shape [4, 1].
  Tensor in = tf.make({2, 4}, {0, 1, 2, 3, 4, 5, 6, 7});
  Tensor out = tf.zeros({4, 1});
  KernelRuntimeContext context;
  compute_slice(
      context, in, /*dim=*/1, /*start=*/0, /*length=*/2, /*step=*/1, out);
  EXPECT_EQ(context.failure_state(), Error::InvalidArgument);
  for (const auto i : c10::irange(out.numel())) {
    EXPECT_EQ(out.const_data_ptr<float>()[i], 0);
  }
}

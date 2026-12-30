/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h> // Declares the operator
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <gtest/gtest.h>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpNonzeroTest : public OperatorTest {
 protected:
  Tensor& op_nonzero_out(const Tensor& self, Tensor& out) {
    return torch::executor::aten::nonzero_outf(context_, self, out);
  }

  template <class CTYPE, executorch::aten::ScalarType DTYPE>
  void test_dtype() {
    TensorFactory<DTYPE> tf_input;
    TensorFactory<ScalarType::Long> tf_long;
    Tensor a = tf_input.make(
        /*sizes=*/{2, 2}, /*data=*/{CTYPE(2), CTYPE(0), CTYPE(2), CTYPE(4)});
    Tensor out = tf_long.zeros({3, 2});

    op_nonzero_out(a, out);
    // clang-format off
    EXPECT_TENSOR_EQ(out, tf_long.make({3, 2}, {0, 0,
                                                1, 0,
                                                1, 1}));
    // clang-format on
  }
};

TEST_F(OpNonzeroTest, AllDtypesSupported) {
#define TEST_ENTRY(ctype, dtype) test_dtype<ctype, ScalarType::dtype>();
  ET_FORALL_REALHBBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpNonzeroTest, ChannelsLastInput) {
  TensorFactory<ScalarType::Long> tf;
  // {0, 1, 0, 0}, {0, 0, 1, 0} and {1, 0, 0, 1} are not zero, in memory order.
  Tensor a = tf.make_channels_last(
      {2, 2, 2, 2}, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0});
  Tensor out = tf.zeros({3, 4});
  op_nonzero_out(a, out);
  EXPECT_TENSOR_EQ(out, tf.make({3, 4}, {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1}));
}

// Older programs declare columns. The portable kernel then still reads and
// writes in memory order, so it does not give the logical indices.
TEST_F(OpNonzeroTest, OutDeclaredInColumns) {
  TensorFactory<ScalarType::Long> tf;
  Tensor a = tf.make({3, 2}, {1, 0, 0, 1, 1, 0}, /*strides=*/{1, 3});
  Tensor out = tf.make({3, 2}, {0, 0, 0, 0, 0, 0}, /*strides=*/{1, 3});
  op_nonzero_out(a, out);
#if defined(USE_ATEN_LIB)
  const std::vector<int64_t> expected = {0, 0, 1, 0, 1, 1};
#else
  const std::vector<int64_t> expected = {0, 0, 1, 1, 2, 0};
#endif
  EXPECT_TENSOR_EQ(out, tf.make({3, 2}, expected, /*strides=*/{1, 3}));
}

#if !defined(USE_ATEN_LIB)
TEST_F(OpNonzeroTest, StaticShapeInconsistentSize) {
  TensorFactory<ScalarType::Float> tf_input;
  TensorFactory<ScalarType::Long> tf_long;
  // clang-format off
  Tensor a = tf_input.make(/*sizes=*/{2, 2}, /*data=*/{2, 0,
                                                       2, 4});
  // clang-format on
  // If we use static size here (by default), it won't work unless we know the
  // output size
  Tensor out =
      tf_long.zeros({4, 2}, torch::executor::TensorShapeDynamism::STATIC);

  ET_EXPECT_KERNEL_FAILURE(context_, op_nonzero_out(a, out));
}
#endif

TEST_F(OpNonzeroTest, DynamicShape) {
  TensorFactory<ScalarType::Float> tf_input;
  TensorFactory<ScalarType::Long> tf_long;
  // clang-format off
  Tensor a = tf_input.make(/*sizes=*/{2, 2}, /*data=*/{2, 0,
                                                       2, 4});
  // clang-format on
  Tensor out = tf_long.zeros(
      {4, 2}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);

  op_nonzero_out(a, out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf_long.make({3, 2}, {0, 0,
                                              1, 0,
                                              1, 1}));
  // clang-format on

  out = tf_long.zeros(
      {3, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  op_nonzero_out(tf_input.make({3}, {2, 0, 4}), out);
  EXPECT_TENSOR_EQ(out, tf_long.make({2, 1}, {0, 2}));

  out = tf_long.zeros(
      {1, 0}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  op_nonzero_out(tf_input.make({}, {0}), out);
  EXPECT_TENSOR_EQ(out, tf_long.make({0, 0}, {}));
}

#if !defined(USE_ATEN_LIB)
TEST_F(OpNonzeroTest, DynamicShapeInsufficientBuffer) {
  TensorFactory<ScalarType::Float> tf_input;
  TensorFactory<ScalarType::Long> tf_long;
  // clang-format off
  Tensor a = tf_input.make(/*sizes=*/{2, 2}, /*data=*/{2, 0,
                                                       2, 4});
  // clang-format on
  Tensor out = tf_long.zeros(
      {2, 2}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);

  ET_EXPECT_KERNEL_FAILURE(context_, op_nonzero_out(a, out));
}
#endif

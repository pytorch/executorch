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
using executorch::aten::Scalar;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpPowTest : public OperatorTest {
 protected:
  Tensor&
  op_pow_scalar_out(const Scalar& self, const Tensor& exponent, Tensor& out) {
    return torch::executor::aten::pow_outf(context_, self, exponent, out);
  }

  Tensor& op_pow_tensor_scalar_out(
      const Tensor& self,
      const Scalar& exponent,
      Tensor& out) {
    return torch::executor::aten::pow_outf(context_, self, exponent, out);
  }

  Tensor& op_pow_tensor_tensor_out(
      const Tensor& self,
      const Tensor& exponent,
      Tensor& out) {
    return torch::executor::aten::pow_outf(context_, self, exponent, out);
  }
};

TEST_F(OpPowTest, TensorTensorSanityCheck) {
  TensorFactory<ScalarType::Byte> tf;
  Tensor self = tf.make({2, 2}, {2, 2, 2, 2});
  Tensor exp = tf.make({2, 1}, {4, 4});
  Tensor out = tf.make({2, 2}, {16, 16, 16, 16});

  Tensor ret = op_pow_tensor_tensor_out(self, exp, out);

  EXPECT_TENSOR_EQ(out, ret);
  EXPECT_TENSOR_EQ(out, tf.make({2, 2}, {16, 16, 16, 16}));
}

TEST_F(OpPowTest, TensorTensorSanityCheckLargerNoBroadcasting) {
  TensorFactory<ScalarType::Float> tf;
  Tensor self = tf.full({18}, 2);
  Tensor exp = tf.full({18}, 4);
  Tensor out = tf.zeros({18});
  Tensor out_expected = tf.full({18}, 16);

  Tensor ret = op_pow_tensor_tensor_out(self, exp, out);

  EXPECT_TENSOR_EQ(out, ret);
  EXPECT_TENSOR_EQ(out_expected, out);
}

TEST_F(OpPowTest, TensorTensorSanityCheck2) {
  TensorFactory<ScalarType::Float> tf1;
  TensorFactory<ScalarType::Int> tf2;
  TensorFactory<ScalarType::Double> tf3;

  Tensor self = tf1.make({2, 2}, {2, 3, 4, 5});
  Tensor exp = tf2.make({2, 1}, {2, 2});
  Tensor out = tf3.zeros({2, 2});

  Tensor ret = op_pow_tensor_tensor_out(self, exp, out);

  EXPECT_TENSOR_EQ(out, ret);
  EXPECT_TENSOR_EQ(out, tf3.make({2, 2}, {4, 9, 16, 25}));
}

TEST_F(OpPowTest, TensorTensorHalfSupport) {
  TensorFactory<ScalarType::Half> tf;

  Tensor self = tf.make({2, 2}, {2.0, 3.0, 4.0, 5.0});
  Tensor exp = tf.make({2, 1}, {3.0, 2.0});
  Tensor out = tf.zeros({2, 2});

  Tensor ret = op_pow_tensor_tensor_out(self, exp, out);

  EXPECT_TENSOR_EQ(out, ret);
  EXPECT_TENSOR_EQ(out, tf.make({2, 2}, {8.0, 27.0, 16.0, 25.0}));
}

TEST_F(OpPowTest, TensorTensorIntegerOverflowWraps) {
  // Like PyTorch, integer pow wraps around on overflow.
  TensorFactory<ScalarType::Byte> tf_byte;
  Tensor out_byte = tf_byte.zeros({4});
  op_pow_tensor_tensor_out(
      tf_byte.make({4}, {3, 7, 2, 255}),
      tf_byte.make({4}, {20, 20, 9, 3}),
      out_byte);
  EXPECT_TENSOR_EQ(out_byte, tf_byte.make({4}, {145, 225, 0, 255}));

  TensorFactory<ScalarType::Char> tf_char;
  Tensor out_char = tf_char.zeros({5});
  op_pow_tensor_tensor_out(
      tf_char.make({5}, {-3, 3, 2, -1, 2}),
      tf_char.make({5}, {21, 21, 7, -3, -1}),
      out_char);
  EXPECT_TENSOR_EQ(out_char, tf_char.make({5}, {77, -77, -128, -1, 0}));
}

TEST_F(OpPowTest, TensorScalarSanityCheck) {
  TensorFactory<ScalarType::Byte> tf;
  Tensor self = tf.make({2, 2}, {2, 2, 2, 2});
  Tensor out = tf.make({2, 2}, {16, 16, 16, 16});

  Tensor ret = op_pow_tensor_scalar_out(self, 4, out);

  EXPECT_TENSOR_EQ(out, ret);
  EXPECT_TENSOR_EQ(out, tf.make({2, 2}, {16, 16, 16, 16}));
}

TEST_F(OpPowTest, TensorScalarHalfSupport) {
  TensorFactory<ScalarType::Half> tf;
  Tensor self = tf.make({2, 2}, {2.0, 2.0, 2.0, 2.0});
  Tensor out = tf.zeros({2, 2});

  Tensor ret = op_pow_tensor_scalar_out(self, 4, out);

  EXPECT_TENSOR_EQ(out, ret);
  EXPECT_TENSOR_EQ(out, tf.make({2, 2}, {16.0, 16.0, 16.0, 16.0}));
}

TEST_F(OpPowTest, TensorScalarIntegerOverflowWraps) {
  TensorFactory<ScalarType::Byte> tf;
  Tensor self = tf.make({3}, {3, 7, 255});
  Tensor out = tf.zeros({3});

  op_pow_tensor_scalar_out(self, 20, out);
  EXPECT_TENSOR_EQ(out, tf.make({3}, {145, 225, 1}));
}

TEST_F(OpPowTest, TensorScalarIntegerNegativeExponentFails) {
  TensorFactory<ScalarType::Byte> tf;
  Tensor self = tf.make({2}, {3, 1});
  Tensor out = tf.zeros({2});

  ET_EXPECT_KERNEL_FAILURE(context_, op_pow_tensor_scalar_out(self, -1, out));
}

TEST_F(OpPowTest, ScalarSanityCheck) {
  TensorFactory<ScalarType::Byte> tf;
  Tensor exp = tf.make({2, 2}, {2, 2, 2, 2});
  Tensor out = tf.make({2, 2}, {16, 16, 16, 16});

  Tensor ret = op_pow_scalar_out(4, exp, out);

  EXPECT_TENSOR_EQ(out, ret);
  EXPECT_TENSOR_EQ(out, tf.make({2, 2}, {16, 16, 16, 16}));
}

TEST_F(OpPowTest, ScalarHalfSupport) {
  TensorFactory<ScalarType::Half> tf;
  Tensor exp = tf.make({2, 2}, {2, 2, 2, 2});
  Tensor out = tf.zeros({2, 2});

  Tensor ret = op_pow_scalar_out(4, exp, out);

  EXPECT_TENSOR_EQ(out, ret);
  EXPECT_TENSOR_EQ(out, tf.make({2, 2}, {16, 16, 16, 16}));
}

TEST_F(OpPowTest, ScalarIntegerOverflowWraps) {
  TensorFactory<ScalarType::Byte> tf;
  Tensor exp = tf.make({3}, {20, 5, 9});
  Tensor out = tf.zeros({3});

  op_pow_scalar_out(3, exp, out);
  EXPECT_TENSOR_EQ(out, tf.make({3}, {145, 243, 227}));
}

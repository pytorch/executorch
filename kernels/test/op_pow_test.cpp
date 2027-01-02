/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h> // Declares the operator
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/kernels/test/supported_features.h>
#include <executorch/kernels/test/supported_features_skip.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#include <gtest/gtest.h>

using namespace ::testing;
using executorch::aten::Scalar;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::SupportedFeatures;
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

  template <ScalarType DTYPE>
  void test_integer_pow(int64_t base, int64_t exponent, int64_t expected) {
    TensorFactory<DTYPE> tf;
    TensorFactory<ScalarType::Long> tf_out;
    Tensor base_tensor = tf.full({1}, base);
    Tensor exponent_tensor = tf.full({1}, exponent);
    Tensor expected_tensor = tf_out.full({1}, expected);
    Tensor out = tf_out.zeros({1});
    op_pow_tensor_tensor_out(base_tensor, exponent_tensor, out);
    EXPECT_TENSOR_EQ(out, expected_tensor);
    out = tf_out.zeros({1});
    op_pow_tensor_scalar_out(base_tensor, exponent, out);
    EXPECT_TENSOR_EQ(out, expected_tensor);
    out = tf_out.zeros({1});
    op_pow_scalar_out(base, exponent_tensor, out);
    EXPECT_TENSOR_EQ(out, expected_tensor);
  }
};

TEST_F(OpPowTest, AllIntegerDtypesUseIntegerMath) {
  test_integer_pow<ScalarType::Byte>(3, 255, 171);
  test_integer_pow<ScalarType::Char>(-3, 21, 77);
  test_integer_pow<ScalarType::Short>(3, 21, 21171);
  test_integer_pow<ScalarType::Int>(3, 21, 1870418611);
  test_integer_pow<ScalarType::Long>(3, 40, -6289078614652622815);
}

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

TEST_F(OpPowTest, IntegerInputsWithFloatOut) {
  TensorFactory<ScalarType::Char> tf_base;
  TensorFactory<ScalarType::Int> tf_exponent;
  TensorFactory<ScalarType::Float> tf_out;
  Tensor base = tf_base.make({6}, {0, 1, -1, -1, 2, 6});
  Tensor exponent = tf_exponent.make({6}, {-1, -1, -2, -3, -1, 13});
  Tensor out = tf_out.zeros({6});
  op_pow_tensor_tensor_out(base, exponent, out);
  EXPECT_TENSOR_EQ(out, tf_out.make({6}, {0, 1, 1, -1, 0, 175792128}));
  op_pow_tensor_scalar_out(base, 13, out);
  EXPECT_TENSOR_EQ(out, tf_out.make({6}, {0, 1, -1, -1, 0, 0}));
  op_pow_scalar_out(4294967295, exponent, out); // -1 as an int32
  EXPECT_TENSOR_EQ(out, tf_out.make({6}, {-1, -1, 1, -1, -1, -1}));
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

TEST_F(OpPowTest, TensorScalarIntegerExponentOutOfRange) {
  ET_SKIP_IF(SupportedFeatures::get()->is_aten, "ATen rejects these exponents");
  TensorFactory<ScalarType::Byte> tf_byte;
  Tensor out = tf_byte.zeros({3});
  op_pow_tensor_scalar_out(tf_byte.make({3}, {0, 1, 3}), 256, out);
  EXPECT_TENSOR_EQ(out, tf_byte.make({3}, {0, 1, 1}));
  TensorFactory<ScalarType::Int> tf_int;
  out = tf_int.zeros({3});
  op_pow_tensor_scalar_out(tf_int.make({3}, {0, 1, 3}), -1, out);
  EXPECT_TENSOR_EQ(out, tf_int.make({3}, {0, 1, 0}));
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

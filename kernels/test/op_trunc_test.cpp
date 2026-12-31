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
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#include <gtest/gtest.h>

#include <limits>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpTruncTest : public OperatorTest {
 protected:
  Tensor& op_trunc_out(const Tensor& self, Tensor& out) {
    return torch::executor::aten::trunc_outf(context_, self, out);
  }

  template <ScalarType DTYPE>
  void test_trunc_float_dtype() {
    TensorFactory<DTYPE> tf;

    Tensor in = tf.make({1, 6}, {60.5, 16.25, -95.0, -36.125, 19.0, -47.75});
    Tensor out = tf.zeros({1, 6});
    Tensor expected = tf.make({1, 6}, {60.0, 16.0, -95.0, -36.0, 19.0, -47.0});

    Tensor ret = op_trunc_out(in, out);

    EXPECT_TENSOR_EQ(out, ret);
    EXPECT_TENSOR_EQ(out, expected);
  }

  template <typename CTYPE, ScalarType DTYPE>
  void test_integer_bounds_unchanged() {
    TensorFactory<DTYPE> tf;
    Tensor in = tf.make(
        {2},
        {std::numeric_limits<CTYPE>::min(), std::numeric_limits<CTYPE>::max()});
    Tensor out = tf.zeros({2});
    Tensor ret = op_trunc_out(in, out);
    EXPECT_TENSOR_EQ(out, ret);
    EXPECT_TENSOR_EQ(out, in);
  }
};

TEST_F(OpTruncTest, AllFloatDtypeSupport) {
#define TEST_ENTRY(ctype, dtype) test_trunc_float_dtype<ScalarType::dtype>();
  if (torch::executor::testing::SupportedFeatures::get()->is_aten) {
    ET_FORALL_FLOAT_TYPES(TEST_ENTRY);
  } else {
    ET_FORALL_FLOATHBF16_TYPES(TEST_ENTRY);
  }
#undef TEST_ENTRY
}

TEST_F(OpTruncTest, IntegerInputIsUnchanged) {
#define TEST_ENTRY(ctype, dtype) \
  test_integer_bounds_unchanged<ctype, ScalarType::dtype>();
  ET_FORALL_INT_TYPES(TEST_ENTRY);
#undef TEST_ENTRY

  // Values that float cannot represent.
  TensorFactory<ScalarType::Int> tf_int;
  Tensor in_int = tf_int.make({2}, {16777217, -16777217});
  Tensor out_int = tf_int.zeros({2});
  op_trunc_out(in_int, out_int);
  EXPECT_TENSOR_EQ(out_int, in_int);

  TensorFactory<ScalarType::Long> tf_long;
  Tensor in_long = tf_long.make({1}, {(int64_t(1) << 53) + 1});
  Tensor out_long = tf_long.zeros({1});
  op_trunc_out(in_long, out_long);
  EXPECT_TENSOR_EQ(out_long, in_long);
}

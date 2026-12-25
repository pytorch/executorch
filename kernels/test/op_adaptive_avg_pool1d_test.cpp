/*
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h>
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <gtest/gtest.h>
#include <initializer_list>
#include <vector>

using executorch::aten::ArrayRef;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::runtime::TensorShapeDynamism;
using executorch::runtime::testing::TensorFactory;

class OpAdaptiveAvgPool1DOutTest : public OperatorTest {
 protected:
  Tensor& pool(
      const Tensor& in,
      std::initializer_list<int64_t> output_size,
      Tensor& out) {
    return torch::executor::aten::adaptive_avg_pool1d_outf(
        context_, in, {output_size.begin(), output_size.size()}, out);
  }
};

TEST_F(OpAdaptiveAvgPool1DOutTest, UnbatchedOverlappingWindows) {
  TensorFactory<ScalarType::Float> tf;
  auto in =
      tf.make({2, 5}, {1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0});
  auto out = tf.zeros({2, 3});
  pool(in, {3}, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({2, 3}, {1.5, 3.0, 4.5, 15.0, 30.0, 45.0}));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, EvenlyDivisible) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.make({1, 6}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  auto out = tf.zeros({1, 3});
  pool(in, {3}, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({1, 3}, {1.5, 3.5, 5.5}));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, GlobalAverage) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.make({1, 2, 4}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
  auto out = tf.zeros({1, 2, 1});
  pool(in, {1}, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({1, 2, 1}, {2.5, 6.5}));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, BatchedDistinctRows) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.make(
      {2, 2, 5}, {1.0,  2.0,  3.0,  4.0,  5.0,  10.0, 20.0, 30.0, 40.0, 50.0,
                  -1.0, -2.0, -3.0, -4.0, -5.0, 5.0,  0.0,  0.0,  0.0,  10.0});
  auto out = tf.zeros({2, 2, 3});
  pool(in, {3}, out);
  EXPECT_TENSOR_CLOSE(
      out,
      tf.make(
          {2, 2, 3},
          {1.5, 3.0, 4.5, 15.0, 30.0, 45.0, -1.5, -3.0, -4.5, 2.5, 0.0, 5.0}));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, OutputLargerThanInput) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.make({1, 2}, {1.0, 2.0});
  auto out = tf.zeros({1, 5});
  pool(in, {5}, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({1, 5}, {1.0, 1.0, 1.5, 2.0, 2.0}));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, EmptyBatch) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.make({0, 2, 3}, {});
  auto out = tf.zeros({0, 2, 2});
  pool(in, {2}, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({0, 2, 2}, {}));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, DoubleDtype) {
  TensorFactory<ScalarType::Double> tf;
  auto in = tf.make({1, 5}, {1.0, 2.0, 3.0, 4.0, 5.0});
  auto out = tf.zeros({1, 3});
  pool(in, {3}, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({1, 3}, {1.5, 3.0, 4.5}));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, HalfDtype) {
  TensorFactory<ScalarType::Half> tf;
  auto in = tf.full({1, 1, 3}, 4);
  auto out = tf.zeros({1, 1, 1});
  pool(in, {1}, out);
  EXPECT_TENSOR_EQ(out, tf.full({1, 1, 1}, 4));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, BFloat16Dtype) {
  TensorFactory<ScalarType::BFloat16> tf;
  auto in = tf.full({1, 1, 3}, 4);
  auto out = tf.zeros({1, 1, 1});
  pool(in, {1}, out);
  EXPECT_TENSOR_EQ(out, tf.full({1, 1, 1}, 4));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, DynamicOutput) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.full({1, 1, 3}, 2);
  auto out = tf.zeros({1, 1, 3}, TensorShapeDynamism::DYNAMIC_BOUND);
  pool(in, {2}, out);
  EXPECT_TENSOR_EQ(out, tf.full({1, 1, 2}, 2));
}

// ---- Failure cases ----

TEST_F(OpAdaptiveAvgPool1DOutTest, EmptySpatial) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.ones({1, 1, 0});
  auto out = tf.zeros({1, 1, 3});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {3}, out));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, NegativeOutputSize) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.ones({1, 1, 3});
  auto out = tf.zeros({1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {-1}, out));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, EmptyOutputSize) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.ones({1, 1, 3});
  auto out = tf.zeros({1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {}, out));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, WrongOutputSizeRank) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.ones({1, 1, 3});
  auto out = tf.zeros({1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {2, 2}, out));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, InputRankTooLow) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.ones({3});
  auto out = tf.zeros({1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {1}, out));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, InputRankTooHigh) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.ones({1, 1, 1, 3});
  auto out = tf.zeros({1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {1}, out));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, MismatchedDtype) {
  TensorFactory<ScalarType::Float> tf;
  TensorFactory<ScalarType::Double> other;
  auto in = tf.ones({1, 1, 3});
  auto out = other.zeros({1, 1, 2});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {2}, out));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, UnsupportedDtype) {
  TensorFactory<ScalarType::Int> tf;
  auto in = tf.ones({1, 1, 3});
  auto out = tf.zeros({1, 1, 2});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {2}, out));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, UnsupportedDtypeLong) {
  TensorFactory<ScalarType::Long> tf;
  auto in = tf.ones({1, 1, 3});
  auto out = tf.zeros({1, 1, 2});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {2}, out));
}

// 16777217 is 2^24 + 1, which float cannot hold exactly.
TEST_F(OpAdaptiveAvgPool1DOutTest, DoubleAccumulatesInDouble) {
  TensorFactory<ScalarType::Double> tf;
  auto in = tf.make({1, 2}, {16777217.0, 16777217.0});
  auto out = tf.zeros({1, 1});
  pool(in, {1}, out);
  EXPECT_TENSOR_EQ(out, tf.make({1, 1}, {16777217.0}));
}

#ifndef USE_ATEN_LIB
// Summing three 60000s overflows Half (max 65504), so this only passes if the
// kernel accumulates in float.
TEST_F(OpAdaptiveAvgPool1DOutTest, HalfAccumulatesInFloat) {
  TensorFactory<ScalarType::Half> tf;
  auto in = tf.full({1, 1, 3}, 60000);
  auto out = tf.zeros({1, 1, 1});
  pool(in, {1}, out);
  EXPECT_TENSOR_EQ(out, tf.full({1, 1, 1}, 60000));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, WrongOutputRank) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.ones({1, 1, 3});
  auto out = tf.zeros({1});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {2}, out));
}

TEST_F(OpAdaptiveAvgPool1DOutTest, NonDefaultDimOrder) {
  TensorFactory<ScalarType::Float> tf;
  auto in =
      tf.make_with_dimorder({2, 2, 2}, std::vector<float>(8, 1), {0, 2, 1});
  auto out = tf.zeros({2, 2, 1});
  ET_EXPECT_KERNEL_FAILURE(context_, pool(in, {1}, out));
}

#endif
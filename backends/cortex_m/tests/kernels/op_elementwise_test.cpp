/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cortex_m/ops/NativeFunctions.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <executorch/test/utils/DeathTest.h>
#include <gtest/gtest.h>

namespace {

using executorch::aten::ScalarType;
using executorch::runtime::Error;
using executorch::runtime::KernelRuntimeContext;
using torch::executor::testing::TensorFactory;

// cppcheck-suppress syntaxError
TEST(QuantizedDivTest, ZeroAndAdjacentDenominators) {
  TensorFactory<ScalarType::Char> tf;
  auto numerator = tf.make({4}, {9, 9, 9, 1});
  auto denominator = tf.make({4}, {-3, -4, -2, -3});
  auto out = tf.zeros({4});
  KernelRuntimeContext ctx;
  cortex_m::native::quantized_div_out(
      ctx, numerator, 1, denominator, -3, 5, 0.5, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf.make({4}, {5, 1, 9, 5}));
}

// cppcheck-suppress syntaxError
TEST(QuantizedDivTest, SaturatesBothInt16Limits) {
  TensorFactory<ScalarType::Short> tf;
  auto numerator = tf.make({3}, {-32768, 32767, 1});
  auto denominator = tf.make({3}, {1, 1, -2});
  auto out = tf.zeros({3});
  KernelRuntimeContext ctx;
  cortex_m::native::quantized_div_out(
      ctx, numerator, 0, denominator, 0, 0, 3.0, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf.make({3}, {-32768, 32767, -2}));
}

// cppcheck-suppress syntaxError
TEST(QuantizedActivationTest, UsesSignedEndpointsAndScalarTail) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.make({5}, {-128, -1, 0, 127, -128});
  auto lut = tf.zeros({256});
  auto table = lut.mutable_data_ptr<int8_t>();
  table[0] = -120;
  table[127] = -3;
  table[128] = 4;
  table[255] = 119;
  auto out = tf.zeros({5});
  KernelRuntimeContext ctx;
  cortex_m::native::quantized_activation_out(ctx, input, lut, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf.make({5}, {-120, -3, 4, 119, -120}));
}

// cppcheck-suppress syntaxError
TEST(QuantizedActivationDeathTest, RejectsTruncatedLookupTable) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.zeros({1});
  auto lut = tf.zeros({255});
  auto out = tf.zeros({1});
  KernelRuntimeContext ctx;
  ET_EXPECT_DEATH(
      cortex_m::native::quantized_activation_out(ctx, input, lut, out),
      "lut must have 256 entries");
}

// cppcheck-suppress syntaxError
TEST(MinimumTest, RejectsIncompatibleBroadcastShapes) {
  TensorFactory<ScalarType::Char> tf;
  auto out = tf.full({2, 3}, 42);
  KernelRuntimeContext ctx;
  cortex_m::native::minimum_out(ctx, tf.zeros({2, 3}), tf.zeros({2}), out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, tf.full({2, 3}, 42));
}

// cppcheck-suppress syntaxError
TEST(MaximumTest, ResizesBoundedOutputToBroadcastShape) {
  TensorFactory<ScalarType::Char> tf;
  auto out =
      tf.zeros({3, 3}, executorch::aten::TensorShapeDynamism::DYNAMIC_BOUND);
  KernelRuntimeContext ctx;
  cortex_m::native::maximum_out(
      ctx, tf.make({2, 1}, {-128, 127}), tf.make({2}, {-1, 3}), out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf.make({2, 2}, {-1, 3, 127, 127}));
}

// The CMSIS-NN dimensions currently omit the leading axis of a rank-five
// tensor.
// cppcheck-suppress syntaxError
TEST(MinimumTest, DISABLED_RankFiveProcessesBothBatches) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.make({2, 1, 1, 1, 2}, {5, -8, -3, 7});
  auto rhs = tf.make({2, 1, 1, 1, 2}, {2, 6, 4, 1});
  auto out = tf.zeros({2, 1, 1, 1, 2});
  KernelRuntimeContext ctx;
  cortex_m::native::minimum_out(ctx, lhs, rhs, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf.make({2, 1, 1, 1, 2}, {2, -8, -3, 1}));
}

// cppcheck-suppress syntaxError
TEST(MaximumTest, DISABLED_RankFiveProcessesBothBatches) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.make({2, 1, 1, 1, 2}, {5, -8, -3, 7});
  auto rhs = tf.make({2, 1, 1, 1, 2}, {2, 6, 4, 1});
  auto out = tf.zeros({2, 1, 1, 1, 2});
  KernelRuntimeContext ctx;
  cortex_m::native::maximum_out(ctx, lhs, rhs, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf.make({2, 1, 1, 1, 2}, {5, 6, 4, 7}));
}

} // namespace

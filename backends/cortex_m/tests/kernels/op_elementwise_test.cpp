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

// cppcheck-suppress syntaxError
TEST(MinimumTest, BroadcastHeightChannelsLast) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.full_channels_last({1, 2, 2, 2}, 15);
  auto rhs = tf.make_with_dimorder({1, 2, 1, 2}, {1, 11, 2, 12}, {0, 2, 3, 1});
  auto out = tf.zeros_channels_last({1, 2, 2, 2});
  KernelRuntimeContext ctx;
  cortex_m::native::minimum_out(ctx, lhs, rhs, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(
      out,
      tf.make_with_dimorder(
          {1, 2, 2, 2}, {1, 11, 2, 12, 1, 11, 2, 12}, {0, 2, 3, 1}));
}

// cppcheck-suppress syntaxError
TEST(MinimumTest, BroadcastContiguousChannelBiasIntoChannelsLast) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.full_channels_last({1, 2, 2, 2}, 10);
  auto rhs = tf.make({1, 2, 1, 1}, {3, 5});
  auto out = tf.zeros_channels_last({1, 2, 2, 2});
  KernelRuntimeContext ctx;
  cortex_m::native::minimum_out(ctx, lhs, rhs, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(
      out,
      tf.make_with_dimorder(
          {1, 2, 2, 2}, {3, 5, 3, 5, 3, 5, 3, 5}, {0, 2, 3, 1}));
}

// cppcheck-suppress syntaxError
TEST(MaximumTest, BroadcastLowerRankWidthChannelsLast) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.zeros_channels_last({1, 2, 2, 3});
  auto rhs = tf.make({3}, {3, 5, 7});
  auto out = tf.zeros_channels_last({1, 2, 2, 3});
  KernelRuntimeContext ctx;
  cortex_m::native::maximum_out(ctx, lhs, rhs, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(
      out,
      tf.make_with_dimorder(
          {1, 2, 2, 3}, {3, 3, 5, 5, 7, 7, 3, 3, 5, 5, 7, 7}, {0, 2, 3, 1}));
}

// cppcheck-suppress syntaxError
TEST(MaximumTest, RejectsIncompatibleStorageOrder) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.zeros_channels_last({1, 2, 2, 3});
  auto rhs = tf.zeros({2, 2, 3});
  auto out = tf.zeros_channels_last({1, 2, 2, 3});
  KernelRuntimeContext ctx;
  cortex_m::native::maximum_out(ctx, lhs, rhs, out);

  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
}

// cppcheck-suppress syntaxError
TEST(MinimumTest, RejectsRankFive) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.make({2, 1, 1, 1, 2}, {5, -8, -3, 7});
  auto rhs = tf.make({2, 1, 1, 1, 2}, {2, 6, 4, 1});
  auto out = tf.zeros({2, 1, 1, 1, 2});
  KernelRuntimeContext ctx;
  cortex_m::native::minimum_out(ctx, lhs, rhs, out);

  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
}

// cppcheck-suppress syntaxError
TEST(MaximumTest, RejectsRankFive) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.make({2, 1, 1, 1, 2}, {5, -8, -3, 7});
  auto rhs = tf.make({2, 1, 1, 1, 2}, {2, 6, 4, 1});
  auto out = tf.zeros({2, 1, 1, 1, 2});
  KernelRuntimeContext ctx;
  cortex_m::native::maximum_out(ctx, lhs, rhs, out);

  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
}

// cppcheck-suppress syntaxError
TEST(QuantizedMulTest, ChannelBroadcast) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.full_channels_last({1, 4, 2, 2}, 2);
  auto channels = tf.make({1, 4, 1, 1}, {1, 2, 3, 4});
  auto expected = tf.make_with_dimorder(
      {1, 4, 2, 2},
      {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4},
      {0, 2, 3, 1});

  auto mul = [&](const auto& left, const auto& right, auto& out) {
    KernelRuntimeContext ctx;
    cortex_m::native::quantized_mul_out(
        ctx, left, 0, right, 0, 0, 1 << 30, 0, out);
    return ctx.failure_state();
  };

  for (bool swap : {false, true}) {
    auto out = tf.zeros_channels_last({1, 4, 2, 2});
    EXPECT_EQ(
        mul(swap ? channels : input, swap ? input : channels, out), Error::Ok);
    EXPECT_TENSOR_EQ(out, expected);
  }

  auto short_out = tf.full({1, 3, 1, 1}, 42);
  EXPECT_EQ(mul(input, channels, short_out), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(short_out, tf.full({1, 3, 1, 1}, 42));
  auto wrong_shape = tf.zeros_channels_last({1, 4, 4, 1});
  EXPECT_EQ(mul(channels, input, wrong_shape), Error::InvalidArgument);
  auto oversized = tf.zeros_channels_last({1, 4, 3, 2});
  EXPECT_EQ(mul(input, channels, oversized), Error::InvalidArgument);
  auto contiguous = tf.full({1, 4, 2, 2}, 42);
  EXPECT_EQ(mul(input, channels, contiguous), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(contiguous, tf.full({1, 4, 2, 2}, 42));
  EXPECT_EQ(mul(contiguous, channels, input), Error::InvalidArgument);

  auto empty = tf.zeros({0, 4, 2, 2});
  auto empty_out = tf.zeros({0, 4, 2, 2});
  EXPECT_EQ(mul(empty, channels, empty_out), Error::Ok);
  EXPECT_EQ(mul(channels, empty, empty_out), Error::Ok);
  auto wrong_empty = tf.zeros({0, 4, 3, 2});
  EXPECT_EQ(mul(empty, channels, wrong_empty), Error::InvalidArgument);
  auto spatial = tf.zeros({1, 4, 0, 2});
  auto spatial_out = tf.zeros({1, 4, 0, 2});
  EXPECT_EQ(mul(spatial, channels, spatial_out), Error::Ok);
  auto zero_channels = tf.zeros({2, 0, 2, 2});
  auto zero_operand = tf.zeros({1, 0, 1, 1});
  auto zero_out = tf.zeros({2, 0, 2, 2});
  EXPECT_EQ(mul(zero_channels, zero_operand, zero_out), Error::Ok);
}

} // namespace

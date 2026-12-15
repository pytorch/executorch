/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cortex_m/ops/NativeFunctions.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <gtest/gtest.h>

namespace {

using executorch::aten::ScalarType;
using executorch::runtime::Error;
using executorch::runtime::KernelRuntimeContext;
using torch::executor::testing::TensorFactory;

class Conv2dTest : public ::testing::Test {
 protected:
  TensorFactory<ScalarType::Char> i8;
  TensorFactory<ScalarType::Int> i32;
  KernelRuntimeContext ctx;
  const int64_t unit[2] = {1, 1};
  const int64_t no_padding[2] = {0, 0};
};

// cppcheck-suppress syntaxError
TEST_F(Conv2dTest, RejectsShortPerChannelShifts) {
  auto input = i8.zeros({1, 1, 2, 2});
  auto weight = i8.zeros({2, 1, 1, 1});
  auto out = i8.full_channels_last({1, 2, 2, 2}, 42);
  cortex_m::native::quantized_conv2d_out(
      ctx,
      input,
      weight,
      std::nullopt,
      unit,
      no_padding,
      unit,
      0,
      0,
      i32.full({2}, 1 << 30),
      i32.zeros({1}),
      -128,
      127,
      i8.zeros({0}),
      out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, i8.full_channels_last({1, 2, 2, 2}, 42));
}

// cppcheck-suppress syntaxError
TEST_F(Conv2dTest, AppliesDistinctPerChannelShiftsWithoutBias) {
  auto input = i8.make({1, 1, 2, 2}, {6, -8, -4, 10});
  auto weight = i8.make({2, 1, 1, 2}, {1, 0, 0, 1});
  auto out = i8.zeros({1, 1, 2, 2});
  cortex_m::native::quantized_conv2d_nhwc_out(
      ctx,
      input,
      weight,
      std::nullopt,
      unit,
      no_padding,
      unit,
      0,
      0,
      i32.full({2}, 1 << 30),
      i32.make({2}, {1, 0}),
      -128,
      127,
      i8.zeros({0}),
      out);
  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, i8.make({1, 1, 2, 2}, {6, -4, -4, 5}));
}

// cppcheck-suppress syntaxError
TEST_F(Conv2dTest, RejectsPackedWeightsOnScalarHost) {
  constexpr int64_t filter_shape[] = {4, 1, 1, 16};
  auto input = i8.zeros({1, 1, 1, 16});
  // One complete CMSIS-NN 4x16 block with a zero effective bias.
  auto weight = i8.zeros({64});
  auto out = i8.full({1, 1, 1, 4}, 42);
  cortex_m::native::quantized_conv2d_packed_nhwc_out(
      ctx,
      input,
      weight,
      i32.zeros({4}),
      unit,
      no_padding,
      unit,
      0,
      0,
      i32.full({4}, 1 << 30),
      i32.zeros({4}),
      -128,
      127,
      i8.zeros({0}),
      filter_shape,
      out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, i8.full({1, 1, 1, 4}, 42));
}

// cppcheck-suppress syntaxError
TEST_F(Conv2dTest, RejectsDepthMultiplierInconsistentWithOutputChannels) {
  auto input = i8.zeros({1, 2, 2, 3});
  auto weight = i8.zeros({1, 1, 1, 3});
  auto out = i8.full({1, 2, 2, 3}, 42);
  cortex_m::native::quantized_depthwise_conv2d_nhwc_out(
      ctx,
      input,
      weight,
      std::nullopt,
      unit,
      no_padding,
      unit,
      2,
      0,
      0,
      i32.full({3}, 1 << 30),
      i32.zeros({3}),
      -128,
      127,
      i8.zeros({0}),
      out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, i8.full({1, 2, 2, 3}, 42));
}

// cppcheck-suppress syntaxError
TEST_F(Conv2dTest, RejectsTransposeFilterWithWrongOutputChannels) {
  auto input = i8.zeros({1, 1, 2, 2});
  auto weight = i8.zeros({3, 1, 1, 1});
  auto out = i8.full_channels_last({1, 2, 2, 2}, 42);
  cortex_m::native::quantized_transpose_conv2d_out(
      ctx,
      input,
      weight,
      std::nullopt,
      unit,
      no_padding,
      no_padding,
      unit,
      0,
      0,
      i32.full({2}, 1 << 30),
      i32.zeros({2}),
      -128,
      127,
      i8.zeros({0}),
      i8.zeros({0}),
      out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, i8.full_channels_last({1, 2, 2, 2}, 42));
}

// cppcheck-suppress syntaxError
TEST_F(Conv2dTest, DepthMultiplierKeepsEachInputChannelsFiltersTogether) {
  auto input = i8.make_channels_last({1, 2, 1, 2}, {3, -5, 4, 1});
  auto weight = i8.make({1, 1, 1, 4}, {1, -1, 2, -2});
  auto out = i8.zeros_channels_last({1, 4, 1, 2});
  cortex_m::native::quantized_depthwise_conv2d_out(
      ctx,
      input,
      weight,
      std::nullopt,
      unit,
      no_padding,
      unit,
      2,
      0,
      0,
      i32.full({4}, 1 << 30),
      i32.full({4}, 1),
      -128,
      127,
      i8.zeros({0}),
      out);
  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(
      out, i8.make_channels_last({1, 4, 1, 2}, {3, -3, -10, 10, 4, -4, 2, -2}));
}

// cppcheck-suppress syntaxError
TEST_F(Conv2dTest, TransposeOutputPaddingIncludesBiasAtUncoveredPositions) {
  auto input = i8.make({1, 1, 2, 1}, {1, 3});
  auto weight = i8.make({1, 1, 1, 1}, {2});
  constexpr int64_t stride[] = {1, 2};
  constexpr int64_t output_padding[] = {0, 1};
  auto out = i8.zeros({1, 1, 4, 1});
  // The scalar transpose convolution accumulates one row of four int32s.
  auto scratch = i8.zeros({4 * sizeof(int32_t)});
  cortex_m::native::quantized_transpose_conv2d_nhwc_out(
      ctx,
      input,
      weight,
      i32.make({1}, {1}),
      stride,
      no_padding,
      output_padding,
      unit,
      0,
      0,
      i32.full({1}, 1 << 30),
      i32.full({1}, 1),
      -128,
      127,
      scratch,
      i8.zeros({0}),
      out);
  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, i8.make({1, 1, 4, 1}, {3, 1, 7, 1}));
}

} // namespace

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

constexpr int64_t kTwo[] = {2, 2};
constexpr int64_t kOne[] = {1, 1};
constexpr int64_t kNoPadding[] = {0, 0};

// cppcheck-suppress syntaxError
TEST(AvgPool2dTest, RejectsFloorSizedOutputInCeilMode) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.zeros({1, 1, 3, 3});
  auto out = tf.full({1, 1, 1, 1}, 42);
  KernelRuntimeContext ctx;
  cortex_m::native::quantized_avg_pool2d_out(
      ctx, input, kTwo, kTwo, kNoPadding, true, 0, 1, 0, tf.zeros({0}), out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, tf.full({1, 1, 1, 1}, 42));
}

// cppcheck-suppress syntaxError
TEST(AvgPool2dTest, RoundsSignedTiesAndCountsOnlyValidSamplesInLastWindow) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.make({1, 1, 3, 2}, {-3, 2, -2, 3, 9, -9});
  auto out = tf.zeros({1, 1, 2, 2});
  constexpr int64_t window[] = {1, 2};
  KernelRuntimeContext ctx;
  cortex_m::native::quantized_avg_pool2d_nhwc_out(
      ctx,
      input,
      window,
      window,
      kNoPadding,
      true,
      0,
      1,
      0,
      tf.zeros({0}),
      out);
  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf.make({1, 1, 2, 2}, {-3, 3, 9, -9}));
}

// cppcheck-suppress syntaxError
TEST(MaxPool2dTest, RejectsMismatchedZeroPoints) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.zeros({1, 1, 2, 2});
  auto out = tf.full({1, 1, 1, 1}, 42);
  KernelRuntimeContext ctx;
  cortex_m::native::quantized_max_pool2d_out(
      ctx, input, kTwo, kOne, kNoPadding, kOne, false, -7, 0, -128, 127, out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, tf.full({1, 1, 1, 1}, 42));
}

// cppcheck-suppress syntaxError
TEST(MaxPool2dTest, ClampsBothEndsOfFusedActivation) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.make({1, 1, 2, 3}, {-128, -6, 8, -10, 1, 127});
  auto out = tf.zeros({1, 1, 1, 3});
  constexpr int64_t window[] = {1, 2};
  KernelRuntimeContext ctx;
  cortex_m::native::quantized_max_pool2d_nhwc_out(
      ctx, input, window, kOne, kNoPadding, kOne, false, -4, -4, -4, 6, out);
  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf.make({1, 1, 1, 3}, {-4, 1, 6}));
}

} // namespace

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

// A unit input scale corresponds to a Q31 multiplier of 0.5 and a shift of 27.
constexpr int64_t kMultiplier = 1 << 30;
constexpr int64_t kShift = 27;
constexpr int64_t kDiffMin = -15;

// cppcheck-suppress syntaxError
TEST(SoftmaxTest, TiedLogitsGiveEqualProbabilitiesAtEitherInt8Limit) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.make({2, 2}, {-128, -128, 127, 127});
  auto out = tf.full({2, 2}, -128);
  KernelRuntimeContext ctx;
  cortex_m::native::softmax_out(
      ctx, input, -1, 3, -128, kMultiplier, kShift, kDiffMin, out);
  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  // Each probability is 1/2, encoded with scale 1/256 and zero point -128.
  EXPECT_TENSOR_EQ(out, tf.zeros({2, 2}));
}

// cppcheck-suppress syntaxError
TEST(SoftmaxTest, RejectsIncompatibleOutputZeroPoint) {
  TensorFactory<ScalarType::Char> tf;
  auto out = tf.full({1, 2}, 42);
  KernelRuntimeContext ctx;
  cortex_m::native::softmax_out(
      ctx, tf.zeros({1, 2}), -1, 3, 0, kMultiplier, kShift, kDiffMin, out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, tf.full({1, 2}, 42));
}

} // namespace

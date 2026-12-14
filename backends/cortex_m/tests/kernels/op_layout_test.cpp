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

// cppcheck-suppress syntaxError
TEST(PadTest, PadsSingletonChannelInPhysicalOrder) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.make({1, 1, 2, 2}, {3, 5, 7, 9});
  auto out = tf.zeros_channels_last({1, 2, 2, 2});
  // AOT emits NHWC padding even for a contiguous input when C == 1.
  constexpr int64_t pre_pad[] = {0, 0, 0, 1};
  constexpr int64_t post_pad[] = {0, 0, 0, 0};
  KernelRuntimeContext ctx;
  cortex_m::native::pad_out(ctx, input, pre_pad, post_pad, -128, out);
  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(
      out,
      tf.make_channels_last(
          {1, 2, 2, 2}, {-128, 3, -128, 5, -128, 7, -128, 9}));
}

// cppcheck-suppress syntaxError
TEST(PadTest, RejectsNonInt8Output) {
  TensorFactory<ScalarType::Char> tf;
  TensorFactory<ScalarType::Short> shorts;
  auto out = shorts.full({4}, 42);
  constexpr int64_t padding[] = {0, 0, 0, 1};
  KernelRuntimeContext ctx;
  cortex_m::native::pad_out(ctx, tf.zeros({2}), padding, padding, -1, out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, shorts.full({4}, 42));
}

// cppcheck-suppress syntaxError
TEST(TransposeTest, RejectsIncompletePermutation) {
  TensorFactory<ScalarType::Char> tf;
  auto input = tf.zeros({2, 3, 4});
  auto out = tf.full({2, 4, 3}, 42);
  constexpr int64_t perm[] = {0, 2};
  KernelRuntimeContext ctx;
  cortex_m::native::transpose_out(ctx, input, perm, out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, tf.full({2, 4, 3}, 42));
}

} // namespace

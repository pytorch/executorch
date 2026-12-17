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
TEST(QuantizedBatchMatmulTest, RejectsUntransposedRhs) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.zeros({1, 2, 3});
  // B x K x N is the model layout. The kernel takes B x N x K.
  auto rhs = tf.zeros({1, 3, 4});
  auto out = tf.full({1, 2, 4}, 42);
  KernelRuntimeContext ctx;
  cortex_m::native::quantized_batch_matmul_out(
      ctx, lhs, 0, rhs, 0, 0, 1 << 30, 1, tf.zeros({0}), out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, tf.full({1, 2, 4}, 42));
}

// cppcheck-suppress syntaxError
TEST(QuantizedBatchMatmulTest, RejectsSwappedOutputDimensionsWithSameNumel) {
  TensorFactory<ScalarType::Char> tf;
  auto lhs = tf.zeros({1, 2, 3});
  auto rhs_transposed = tf.zeros({1, 4, 3});
  auto out = tf.full({1, 4, 2}, 42);
  KernelRuntimeContext ctx;
  cortex_m::native::quantized_batch_matmul_out(
      ctx, lhs, 0, rhs_transposed, 0, 0, 1 << 30, 1, tf.zeros({0}), out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_TENSOR_EQ(out, tf.full({1, 4, 2}, 42));
}

} // namespace

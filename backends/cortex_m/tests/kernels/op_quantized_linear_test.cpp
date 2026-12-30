/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cortex_m/ops/NativeFunctions.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::runtime::Error;
using executorch::runtime::KernelRuntimeContext;
using torch::executor::testing::TensorFactory;

namespace {
class OpQuantizedLinearTest : public ::testing::Test {
 protected:
  void SetUp() override {
    torch::executor::runtime_init();
  }
};

void run_linear(
    bool per_channel,
    KernelRuntimeContext& context,
    const Tensor& input,
    const Tensor& weights,
    Tensor& out,
    const std::optional<Tensor>& bias = std::nullopt,
    const std::optional<Tensor>& kernel_sum = std::nullopt) {
  TensorFactory<ScalarType::Int> tf;
  if (per_channel) {
    Tensor multipliers = tf.full({static_cast<int>(weights.size(0))}, 1 << 30);
    Tensor shifts = tf.full({static_cast<int>(weights.size(0))}, 1);
    cortex_m::native::quantized_linear_per_channel_out(
        context,
        input,
        weights,
        bias,
        kernel_sum,
        0,
        0,
        0,
        multipliers,
        shifts,
        127,
        -128,
        out);
  } else {
    const int64_t multipliers[] = {1 << 30};
    const int64_t shifts[] = {1};
    cortex_m::native::quantized_linear_out(
        context,
        input,
        weights,
        bias,
        kernel_sum,
        0,
        0,
        0,
        multipliers,
        shifts,
        127,
        -128,
        out);
  }
}
} // namespace

TEST_F(OpQuantizedLinearTest, RejectsUndersizedOutput) {
  TensorFactory<ScalarType::Char> tf;
  Tensor input = tf.full({2, 4}, 1);
  Tensor weights = tf.full({3, 4}, 1);
  for (bool per_channel : {false, true}) {
    Tensor out = tf.zeros({1, 3});
    KernelRuntimeContext context;
    run_linear(per_channel, context, input, weights, out);
    EXPECT_EQ(context.failure_state(), Error::InvalidArgument);
    for (size_t i = 0; i < out.numel(); ++i) {
      EXPECT_EQ(out.const_data_ptr<int8_t>()[i], 0);
    }
  }
}

TEST_F(OpQuantizedLinearTest, RejectsIncorrectFeatureAndBatchShapes) {
  TensorFactory<ScalarType::Char> tf;
  Tensor input = tf.full({2, 1, 4}, 1);
  Tensor weights = tf.full({3, 4}, 1);
  Tensor wrong_weights = tf.full({3, 5}, 1);
  for (bool per_channel : {false, true}) {
    Tensor out = tf.zeros({1, 2, 3});
    KernelRuntimeContext context;
    run_linear(per_channel, context, input, weights, out);
    EXPECT_EQ(context.failure_state(), Error::InvalidArgument);

    Tensor valid_shape_out = tf.zeros({2, 1, 3});
    KernelRuntimeContext feature_context;
    run_linear(
        per_channel, feature_context, input, wrong_weights, valid_shape_out);
    EXPECT_EQ(feature_context.failure_state(), Error::InvalidArgument);
  }
}

TEST_F(OpQuantizedLinearTest, RejectsInvalidBiasAndKernelSum) {
  TensorFactory<ScalarType::Char> tf;
  TensorFactory<ScalarType::Int> int_tf;
  Tensor input = tf.full({2, 4}, 1);
  Tensor weights = tf.full({3, 4}, 1);
  Tensor short_int = int_tf.zeros({2});
  Tensor wrong_rank = int_tf.zeros({1, 3});
  Tensor wrong_type = tf.zeros({3});

  for (bool per_channel : {false, true}) {
    for (const Tensor* invalid : {&short_int, &wrong_rank, &wrong_type}) {
      for (bool invalid_bias : {false, true}) {
        Tensor out = tf.zeros({2, 3});
        KernelRuntimeContext context;
        if (invalid_bias) {
          run_linear(per_channel, context, input, weights, out, *invalid);
        } else {
          run_linear(
              per_channel,
              context,
              input,
              weights,
              out,
              std::nullopt,
              *invalid);
        }
        EXPECT_EQ(context.failure_state(), Error::InvalidArgument);
        for (size_t i = 0; i < out.numel(); ++i) {
          EXPECT_EQ(out.const_data_ptr<int8_t>()[i], 0);
        }
      }
    }
  }
}

TEST_F(OpQuantizedLinearTest, AcceptsRankOneAndBatchedOutput) {
  TensorFactory<ScalarType::Char> tf;
  Tensor weights = tf.full({3, 4}, 1);
  for (bool per_channel : {false, true}) {
    Tensor rank_one_input = tf.full({4}, 1);
    Tensor rank_one_out = tf.zeros({3});
    KernelRuntimeContext rank_one_context;
    run_linear(
        per_channel, rank_one_context, rank_one_input, weights, rank_one_out);
    EXPECT_EQ(rank_one_context.failure_state(), Error::Ok);

    Tensor input = tf.full({2, 4}, 1);
    Tensor out = tf.zeros({2, 3});
    KernelRuntimeContext context;
    run_linear(per_channel, context, input, weights, out);
    EXPECT_EQ(context.failure_state(), Error::Ok);
  }
}

TEST_F(OpQuantizedLinearTest, AcceptsOneOutputFeatureWithOptionalBuffers) {
  TensorFactory<ScalarType::Char> tf;
  TensorFactory<ScalarType::Int> int_tf;
  Tensor input = tf.full({4}, 1);
  Tensor weights = tf.full({1, 4}, 1);
  Tensor bias = int_tf.zeros({1});
  Tensor kernel_sum = int_tf.zeros({1});
  for (bool per_channel : {false, true}) {
    Tensor out = tf.zeros({1});
    KernelRuntimeContext context;
    run_linear(per_channel, context, input, weights, out, bias, kernel_sum);
    EXPECT_EQ(context.failure_state(), Error::Ok);
  }
}

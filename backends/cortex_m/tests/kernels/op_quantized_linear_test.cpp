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

#include <algorithm>
#include <array>
#include <vector>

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

TEST_F(OpQuantizedLinearTest, PackedS4MatchesIntegerReference) {
  TensorFactory<ScalarType::Char> tf;
  TensorFactory<ScalarType::Int> int_tf;
  constexpr std::array<int8_t, 8> kWeightValues = {-8, 7, -1, 0, 1, -3, 5, 2};
  constexpr int64_t kInputOffset = 2;
  constexpr int64_t kOutputOffset = 3;
  constexpr int64_t kMultiplier = 1 << 30;
  constexpr int64_t kShift = 0;
  constexpr int64_t kActivationMin = -9;
  constexpr int64_t kActivationMax = 9;

  for (const int in_features : {4, 5, 85, 89}) {
    for (const int out_features : {1, 5, 19, 21}) {
      for (const int batches : {1, 2}) {
        for (const bool has_bias : {false, true}) {
          Tensor input = tf.zeros({batches, in_features});
          auto* input_data = input.mutable_data_ptr<int8_t>();
          for (int i = 0; i < batches * in_features; ++i) {
            input_data[i] = static_cast<int8_t>(-8 + 4 * (i % 5));
          }

          const int weight_count = in_features * out_features;
          Tensor packed_weights = tf.zeros({(weight_count + 1) / 2});
          auto* packed_data = packed_weights.mutable_data_ptr<int8_t>();
          std::vector<int8_t> logical_weights(weight_count);
          for (int i = 0; i < weight_count; ++i) {
            const int8_t weight = kWeightValues[i % kWeightValues.size()];
            logical_weights[i] = weight;
            const uint8_t nibble = static_cast<uint8_t>(weight) & 0x0F;
            const int byte_index = i / 2;
            const int shift = (i % 2) * 4;
            packed_data[byte_index] = static_cast<int8_t>(
                static_cast<uint8_t>(packed_data[byte_index]) |
                static_cast<uint8_t>(nibble << shift));
          }

          Tensor bias = int_tf.zeros({out_features});
          auto* bias_data = bias.mutable_data_ptr<int32_t>();
          for (int i = 0; i < out_features; ++i) {
            bias_data[i] = (i - 2) * 2;
          }
          Tensor out = tf.zeros({batches, out_features});
          const int64_t weight_shape[] = {out_features, in_features};
          KernelRuntimeContext context;
          cortex_m::native::quantized_linear_s4_out(
              context,
              input,
              packed_weights,
              has_bias ? std::optional<Tensor>(bias) : std::nullopt,
              weight_shape,
              kInputOffset,
              kOutputOffset,
              kMultiplier,
              kShift,
              kActivationMax,
              kActivationMin,
              out);
          EXPECT_EQ(context.failure_state(), Error::Ok);

          const auto* output_data = out.const_data_ptr<int8_t>();
          for (int batch = 0; batch < batches; ++batch) {
            for (int output = 0; output < out_features; ++output) {
              int32_t accumulator = has_bias ? bias_data[output] : 0;
              for (int feature = 0; feature < in_features; ++feature) {
                const int32_t activation =
                    input_data[batch * in_features + feature] + kInputOffset;
                const int32_t weight =
                    logical_weights[output * in_features + feature];
                accumulator += activation * weight;
              }
              EXPECT_EQ(accumulator % 2, 0);
              int32_t expected = accumulator / 2 + kOutputOffset;
              expected = std::max<int32_t>(kActivationMin, expected);
              expected = std::min<int32_t>(kActivationMax, expected);
              EXPECT_EQ(
                  output_data[batch * out_features + output],
                  static_cast<int8_t>(expected));
            }
          }
        }
      }
    }
  }
}

TEST_F(OpQuantizedLinearTest, PackedS4RejectsInvalidPackedBuffers) {
  TensorFactory<ScalarType::Char> tf;
  Tensor input = tf.zeros({1, 5});
  Tensor out = tf.zeros({1, 1});
  const int64_t odd_weight_shape[] = {1, 5};
  const int64_t wrong_weight_shape[] = {3, 5};
  const int64_t multiplier = 1 << 30;
  const int64_t shift = 0;

  Tensor undersized = tf.zeros({2});
  KernelRuntimeContext size_context;
  cortex_m::native::quantized_linear_s4_out(
      size_context,
      input,
      undersized,
      std::nullopt,
      odd_weight_shape,
      0,
      0,
      multiplier,
      shift,
      127,
      -128,
      out);
  EXPECT_EQ(size_context.failure_state(), Error::InvalidArgument);

  Tensor wrong_shape_size = tf.zeros({5});
  Tensor wrong_shape_out = tf.zeros({1, 2});
  KernelRuntimeContext shape_context;
  cortex_m::native::quantized_linear_s4_out(
      shape_context,
      input,
      wrong_shape_size,
      std::nullopt,
      wrong_weight_shape,
      0,
      0,
      multiplier,
      shift,
      127,
      -128,
      wrong_shape_out);
  EXPECT_EQ(shape_context.failure_state(), Error::InvalidArgument);

  Tensor nonzero_padding = tf.zeros({3});
  nonzero_padding.mutable_data_ptr<int8_t>()[2] = 0x10;
  KernelRuntimeContext padding_context;
  cortex_m::native::quantized_linear_s4_out(
      padding_context,
      input,
      nonzero_padding,
      std::nullopt,
      odd_weight_shape,
      0,
      0,
      multiplier,
      shift,
      127,
      -128,
      out);
  EXPECT_EQ(padding_context.failure_state(), Error::InvalidArgument);
}

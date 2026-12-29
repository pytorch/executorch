/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cortex_m/ops/NativeFunctions.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/test/utils/DeathTest.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::runtime::Error;
using executorch::runtime::KernelRuntimeContext;
using torch::executor::testing::TensorFactory;

// cppcheck-suppress unusedFunction
TEST(QuantizedAddOutTest, ChannelBroadcastRequiresBroadcastOutputShape) {
  TensorFactory<ScalarType::Char> factory;
  Tensor input = factory.make_with_dimorder(
      {1, 4, 2, 2}, std::vector<int8_t>(16, 1), {0, 2, 3, 1});
  Tensor channels = factory.full({1, 4, 1, 1}, 1);
  Tensor output = factory.make_with_dimorder(
      {1, 4, 2, 2}, std::vector<int8_t>(16, 0), {0, 2, 3, 1});
  Tensor short_output = factory.zeros({3});
  Tensor oversized_output = factory.zeros({1, 4, 3, 2});
  Tensor wrong_shape = factory.make_with_dimorder(
      {1, 4, 4, 1}, std::vector<int8_t>(16, 0), {0, 2, 3, 1});
  Tensor zero_batch = factory.zeros({0, 4, 2, 2});
  Tensor zero_batch_output = factory.zeros({0, 4, 2, 2});
  Tensor zero_spatial = factory.zeros({1, 4, 0, 2});
  Tensor zero_spatial_output = factory.zeros({1, 4, 0, 2});
  Tensor zero_channels = factory.zeros({2, 0, 2, 2});
  Tensor zero_channel_operand = factory.zeros({1, 0, 1, 1});
  Tensor zero_channels_output = factory.zeros({2, 0, 2, 2});
  Tensor wrong_zero_shape = factory.zeros({0, 4, 3, 2});

  auto add = [&](const Tensor& left, const Tensor& right, Tensor& result) {
    KernelRuntimeContext context;
    cortex_m::native::quantized_add_out(
        context,
        left,
        0,
        1 << 30,
        0,
        right,
        0,
        1 << 30,
        0,
        0,
        1 << 30,
        0,
        -128,
        127,
        result);
    return context.failure_state();
  };

  EXPECT_EQ(add(input, channels, output), Error::Ok);
  EXPECT_EQ(add(channels, input, output), Error::Ok);
  EXPECT_EQ(add(zero_batch, channels, zero_batch_output), Error::Ok);
  EXPECT_EQ(add(channels, zero_batch, zero_batch_output), Error::Ok);
  EXPECT_EQ(add(zero_spatial, channels, zero_spatial_output), Error::Ok);
  EXPECT_EQ(add(channels, zero_spatial, zero_spatial_output), Error::Ok);
  EXPECT_EQ(
      add(zero_channels, zero_channel_operand, zero_channels_output),
      Error::Ok);
  EXPECT_EQ(
      add(zero_channel_operand, zero_channels, zero_channels_output),
      Error::Ok);
  ET_EXPECT_DEATH(
      (void)add(input, channels, short_output),
      "Output must have the same sizes as the broadcast result");
  ET_EXPECT_DEATH(
      (void)add(channels, input, short_output),
      "Output must have the same sizes as the broadcast result");
  ET_EXPECT_DEATH(
      (void)add(input, channels, wrong_shape),
      "Output must have the same sizes as the broadcast result");
  ET_EXPECT_DEATH(
      (void)add(input, channels, oversized_output),
      "Output must have the same sizes as the broadcast result");
  ET_EXPECT_DEATH(
      (void)add(zero_batch, channels, wrong_zero_shape),
      "Output must have the same sizes as the broadcast result");
}

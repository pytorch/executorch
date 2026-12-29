/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h> // Declares the operator
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/kernels/test/supported_features.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#include <gtest/gtest.h>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

Tensor& op_maximum_out(const Tensor& self, const Tensor& other, Tensor& out) {
  executorch::ET_RUNTIME_NAMESPACE::KernelRuntimeContext context{};
  return torch::executor::aten::maximum_outf(context, self, other, out);
}

TEST(OpMaximumOutTest, SameShapeDifferentLayouts) {
  TensorFactory<ScalarType::Float> tf;
  auto a = tf.make({1, 2, 1, 2}, {4, 8, 8, 16});
  auto b = tf.channels_last_like(tf.make({1, 2, 1, 2}, {2, 4, 6, 8}));
  auto out = tf.zeros({1, 2, 1, 2});
  auto expected = tf.make({1, 2, 1, 2}, {4, 8, 8, 16});
  EXPECT_TENSOR_EQ(op_maximum_out(a, b, out), expected);
}

TEST(OpMaximumOutTest, ChannelsLastWithWidthVector) {
  TensorFactory<ScalarType::Float> tf;
  auto a = tf.channels_last_like(tf.make({1, 2, 1, 2}, {2, 9, 6, 3}));
  auto b = tf.make({2}, {4, 2});
  auto out = tf.zeros_channels_last({1, 2, 1, 2});
  auto expected = tf.channels_last_like(tf.make({1, 2, 1, 2}, {4, 9, 6, 3}));
  EXPECT_TENSOR_EQ(op_maximum_out(a, b, out), expected);
  auto reversed = tf.zeros_channels_last({1, 2, 1, 2});
  EXPECT_TENSOR_EQ(op_maximum_out(b, a, reversed), expected);
}

TEST(OpMaximumOutTest, SmokeTest) {
  TensorFactory<ScalarType::Double> tfDouble;
  TensorFactory<ScalarType::Float> tfFloat;
  TensorFactory<ScalarType::Short> tfShort;

  Tensor self = tfFloat.full({}, -86.125);
  Tensor other = tfShort.full({}, 36);
  Tensor out = tfDouble.zeros({});
  Tensor out_expected = tfDouble.full({}, 36.0);
  op_maximum_out(self, other, out);
  EXPECT_TENSOR_CLOSE(out, out_expected);
}

TEST(OpMaximumOutTest, SmokeTestLarger) {
  TensorFactory<ScalarType::Float> tfFloat;

  std::vector<float> a(18);
  std::iota(a.begin(), a.end(), -8);
  Tensor self = tfFloat.make({18}, a);
  Tensor other = tfFloat.full({18}, 4);
  Tensor out = tfFloat.zeros({18});
  Tensor out_expected = tfFloat.make(
      {18}, {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 6, 7, 8, 9});
  op_maximum_out(self, other, out);
  EXPECT_TENSOR_CLOSE(out, out_expected);
}

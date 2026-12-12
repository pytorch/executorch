/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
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

#include <cmath>
#include <limits>
#include <numeric>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

Tensor& op_copysign_out(const Tensor& self, const Tensor& other, Tensor& out) {
  executorch::ET_RUNTIME_NAMESPACE::KernelRuntimeContext context{};
  return torch::executor::aten::copysign_outf(context, self, other, out);
}

TEST(OpCopysignOutTest, SmokeTest) {
  TensorFactory<ScalarType::Double> tfDouble;
  TensorFactory<ScalarType::Float> tfFloat;

  Tensor self =
      tfDouble.make({3, 2}, {20.25, 42.5, -51.625, -46.125, 80.375, -35.75});
  Tensor other = tfDouble.make({2}, {-0.625, 2.25});
  Tensor out = tfFloat.zeros({3, 2});

  Tensor out_expected =
      tfFloat.make({3, 2}, {-20.25, 42.5, -51.625, 46.125, -80.375, 35.75});

  op_copysign_out(self, other, out);
  EXPECT_TENSOR_CLOSE(out, out_expected);
}

TEST(OpCopysignOutTest, SmokeTestNoBroadcastingSameDtype) {
  TensorFactory<ScalarType::Double> tfDouble;

  std::vector<double> a(18);
  std::iota(a.begin(), a.end(), -8);

  std::vector<double> b(18, 2.0);

  Tensor self = tfDouble.make({18}, a);
  Tensor other = tfDouble.make({18}, b);
  Tensor out = tfDouble.zeros({18});

  Tensor out_expected = tfDouble.make(
      {18},
      {8.0,
       7.0,
       6.0,
       5.0,
       4.0,
       3.0,
       2.0,
       1.0,
       0.0,
       1.0,
       2.0,
       3.0,
       4.0,
       5.0,
       6.0,
       7.0,
       8.0,
       9.0});

  op_copysign_out(self, other, out);
  EXPECT_TENSOR_CLOSE(out, out_expected);
}
TEST(OpCopysignOutTest, IntFloatPromotion) {
  TensorFactory<ScalarType::Int> tfInt;
  TensorFactory<ScalarType::Float> tfFloat;

  Tensor self = tfInt.make({4}, {2, -3, 4, -5});
  Tensor other = tfFloat.make({4}, {-1.0, 1.0, -1.0, 1.0});

  Tensor out = tfFloat.zeros({4});

  Tensor out_expected = tfFloat.make({4}, {-2.0, 3.0, -4.0, 5.0});

  op_copysign_out(self, other, out);
  EXPECT_TENSOR_CLOSE(out, out_expected);
}

TEST(OpCopysignOutTest, SpecialValues) {
  TensorFactory<ScalarType::Float> tfFloat;

  float inf = std::numeric_limits<float>::infinity();
  float nan = std::numeric_limits<float>::quiet_NaN();

  Tensor self = tfFloat.make({8}, {0.0, -0.0, inf, -inf, 1.0, -1.0, nan, nan});

  Tensor other =
      tfFloat.make({8}, {-1.0, 1.0, -1.0, 1.0, -inf, inf, -1.0, 1.0});

  Tensor out = tfFloat.zeros({8});

  op_copysign_out(self, other, out);

  const float* result = out.const_data_ptr<float>();

  // Check signed zeros
  EXPECT_TRUE(std::signbit(result[0]));
  EXPECT_FALSE(std::signbit(result[1]));

  // Check infinities
  EXPECT_TRUE(std::isinf(result[2]));
  EXPECT_TRUE(std::signbit(result[2]));

  EXPECT_TRUE(std::isinf(result[3]));
  EXPECT_FALSE(std::signbit(result[3]));

  // Check sign copying for finite values
  EXPECT_EQ(result[4], -1.0f);
  EXPECT_EQ(result[5], 1.0f);

  // Check NaN values and their signs
  EXPECT_TRUE(std::isnan(result[6]));
  EXPECT_TRUE(std::signbit(result[6]));

  EXPECT_TRUE(std::isnan(result[7]));
  EXPECT_FALSE(std::signbit(result[7]));
}

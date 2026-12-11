/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/test/NativeFunctions.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/test/utils/DeathTest.h>
#include <gtest/gtest.h>

using executorch::aten::Scalar;
using executorch::aten::ScalarType;
using executorch::runtime::Error;
using executorch::runtime::KernelRuntimeContext;
using executorch::runtime::testing::TensorFactory;
namespace native = torch::executor::native;

// Distinct policies also detect a lookup using the other overload's name.
// add.out selects Half; add.Scalar_out selects BFloat16. Neither selects Float.
class AddDtypeSelectionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(AddDtypeSelectionTest, TensorHalfUsesFloatComputation) {
  TensorFactory<ScalarType::Half> tf;
  for (const auto size : {0, 2}) {
    auto a = tf.ones({size});
    auto b = tf.ones({size});
    auto out = tf.zeros({size});
    KernelRuntimeContext ctx;
    native::add_out(ctx, a, b, Scalar(2), out);
    ASSERT_EQ(ctx.failure_state(), Error::Ok);
    for (int i = 0; i < size; ++i) {
      EXPECT_EQ(
          static_cast<float>(out.const_data_ptr<executorch::aten::Half>()[i]),
          3);
    }
  }
}

TEST_F(AddDtypeSelectionTest, ScalarBFloat16UsesFloatComputation) {
  TensorFactory<ScalarType::BFloat16> tf;
  for (const auto size : {0, 2}) {
    auto a = tf.ones({size});
    auto out = tf.zeros({size});
    KernelRuntimeContext ctx;
    native::add_scalar_out(ctx, a, Scalar(3), Scalar(2), out);
    ASSERT_EQ(ctx.failure_state(), Error::Ok);
    for (int i = 0; i < size; ++i) {
      EXPECT_EQ(
          static_cast<float>(
              out.const_data_ptr<executorch::aten::BFloat16>()[i]),
          7);
    }
  }
}

TEST_F(AddDtypeSelectionTest, TensorRejectsExcludedStorage) {
  TensorFactory<ScalarType::Half> tf;
  TensorFactory<ScalarType::BFloat16> tf_bf16;
  TensorFactory<ScalarType::Float> tf_float;
  for (const auto size : {0, 2}) {
    auto a = tf.ones({size});
    auto out = tf.zeros({size});
    auto excluded = tf_float.ones({size});
    auto other_overload = tf_bf16.ones({size});
    KernelRuntimeContext ctx;
    ET_EXPECT_DEATH(
        native::add_out(ctx, excluded, a, Scalar(1), out), "not selected");
    ET_EXPECT_DEATH(
        native::add_out(ctx, a, a, Scalar(1), excluded), "not selected");
    ET_EXPECT_DEATH(
        native::add_out(
            ctx, other_overload, other_overload, Scalar(1), other_overload),
        "not selected");
  }
}

TEST_F(AddDtypeSelectionTest, ScalarRejectsExcludedStorage) {
  TensorFactory<ScalarType::Half> tf_half;
  TensorFactory<ScalarType::Float> tf_float;
  for (const auto size : {0, 2}) {
    auto excluded = tf_float.ones({size});
    auto other_overload = tf_half.ones({size});
    KernelRuntimeContext ctx;
    ET_EXPECT_DEATH(
        native::add_scalar_out(ctx, excluded, Scalar(1), Scalar(1), excluded),
        "not selected");
    ET_EXPECT_DEATH(
        native::add_scalar_out(
            ctx, other_overload, Scalar(1), Scalar(1), other_overload),
        "not selected");
  }
}

TEST_F(AddDtypeSelectionTest, InvalidShapePrecedesSelection) {
  TensorFactory<ScalarType::Float> tf;
  auto a = tf.ones({2});
  auto b = tf.ones({3});
  auto out = tf.zeros({2});
  KernelRuntimeContext ctx;
  native::add_out(ctx, a, b, Scalar(1), out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
}

TEST_F(AddDtypeSelectionTest, InvalidScalarOutputPrecedesSelection) {
  TensorFactory<ScalarType::BFloat16> tf;
  TensorFactory<ScalarType::Bool> tf_bool;
  auto a = tf.ones({2});
  auto out = tf_bool.zeros({2});
  KernelRuntimeContext ctx;
  native::add_scalar_out(ctx, a, Scalar(1), Scalar(1), out);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
}

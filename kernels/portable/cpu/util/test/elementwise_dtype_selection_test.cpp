/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/test/utils/DeathTest.h>

#include <gtest/gtest.h>

#include <functional>
#include <memory>

using executorch::aten::Half;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::runtime::dtype_bit;
using executorch::runtime::Error;
using executorch::runtime::KernelRuntimeContext;
using executorch::runtime::testing::TensorFactory;
namespace utils = torch::executor::native::utils;
using Dtypes = utils::SupportedTensorDtypes;

class ElementwiseDtypeSelectionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(ElementwiseDtypeSelectionTest, HalfStorageWithFloatComputeAndBroadcast) {
  ET_DEFINE_OPERATOR_NAME(name, "test.add");
  using Selection =
      utils::internal::DtypeSelection<dtype_bit(ScalarType::Half)>;
  TensorFactory<ScalarType::Half> tf;
  auto a = tf.make({2, 1}, {1, 2});
  auto b = tf.make({1, 3}, {3, 4, 5});
  auto out = tf.zeros({2, 3});
  KernelRuntimeContext ctx;
  const float alpha = 2;

  utils::apply_bitensor_elementwise_fn<
      float,
      name,
      Selection::From<Dtypes::REALHBBF16>>(
      [alpha](const auto& x, const auto& y) { return x + alpha * y; },
      ctx,
      a,
      b,
      out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  const float expected[] = {7, 9, 11, 8, 10, 12};
  for (size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(static_cast<float>(out.const_data_ptr<Half>()[i]), expected[i]);
  }
}

TEST_F(ElementwiseDtypeSelectionTest, DifferentInputGroupsAndBoolOutput) {
  ET_DEFINE_OPERATOR_NAME(name, "test.gt");
  constexpr auto mask = dtype_bit(ScalarType::Half) |
      dtype_bit(ScalarType::Byte) | dtype_bit(ScalarType::Bool);
  using Selection = utils::internal::DtypeSelection<mask>;
  TensorFactory<ScalarType::Half> half_tf;
  TensorFactory<ScalarType::Byte> byte_tf;
  TensorFactory<ScalarType::Bool> bool_tf;
  auto a = half_tf.make({2, 1}, {1, 4});
  auto b = byte_tf.make({1, 3}, {1, 2, 3});
  auto out = bool_tf.zeros({2, 3});
  KernelRuntimeContext ctx;

  utils::apply_bitensor_elementwise_fn<
      float,
      name,
      Selection::From<Dtypes::BOOL>,
      Selection::From<Dtypes::REALHBF16>,
      Selection::From<Dtypes::INTB>>(
      [](float x, float y) { return x > y; }, ctx, a, b, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  const bool expected[] = {false, false, false, true, true, true};
  for (size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(out.const_data_ptr<bool>()[i], expected[i]);
  }
}

TEST_F(ElementwiseDtypeSelectionTest, UnrestrictedVectorizableCallable) {
  ET_DEFINE_OPERATOR_NAME(name, "test.add");
  using Selection = utils::DtypeSelection<name>;
  TensorFactory<ScalarType::Float> tf;
  auto a = tf.ones({32});
  auto b = tf.ones({32});
  auto out = tf.zeros({32});
  KernelRuntimeContext ctx;
  const float alpha = 2;

  utils::apply_bitensor_elementwise_fn<
      float,
      name,
      Selection::From<Dtypes::REALHBBF16>>(
      [alpha](const auto& x, const auto& y) { return x + alpha * y; },
      ctx,
      a,
      b,
      out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  for (size_t i = 0; i < 32; ++i) {
    EXPECT_EQ(out.const_data_ptr<float>()[i], 3);
  }
}

TEST_F(ElementwiseDtypeSelectionTest, BorrowsAdaptedMoveOnlyCallables) {
  ET_DEFINE_OPERATOR_NAME(name, "test.offset");
  constexpr auto mask = dtype_bit(ScalarType::Half);
  using Selection = utils::internal::DtypeSelection<mask>;
  TensorFactory<ScalarType::Half> tf;
  auto in = tf.make({1}, {2});
  auto out = tf.zeros({1});
  auto fn = [offset = std::make_unique<float>(3)](float x) {
    return x + *offset;
  };
  auto adapted = [&](float x) { return fn(x); };
  const auto check = [&](const auto& callable) {
    KernelRuntimeContext ctx;
    utils::apply_unitensor_elementwise_fn<
        float,
        name,
        Selection::From<Dtypes::SAME_AS_COMMON>,
        Selection::From<Dtypes::REALHBBF16>>(callable, ctx, in, out);
    EXPECT_EQ(ctx.failure_state(), Error::Ok);
    EXPECT_EQ(static_cast<float>(out.const_data_ptr<Half>()[0]), 5);
  };

  check(fn);
  check(adapted);
  check(std::cref(fn));
}

TEST_F(
    ElementwiseDtypeSelectionTest,
    ExcludedStorageAbortsIncludingEmptyTensors) {
  ET_DEFINE_OPERATOR_NAME(name, "test.identity");
  constexpr auto mask = dtype_bit(ScalarType::Half);
  using Selection = utils::internal::DtypeSelection<mask>;
  using Output = Selection::From<Dtypes::SAME_AS_COMMON>;
  using Input = Selection::From<Dtypes::REALHBBF16>;
  TensorFactory<ScalarType::Half> half_tf;
  TensorFactory<ScalarType::Float> float_tf;
  const auto apply = [&](const Tensor& in, const Tensor& out) {
    KernelRuntimeContext ctx;
    utils::apply_unitensor_elementwise_fn<float, name, Output, Input>(
        [](float x) { return x; }, ctx, in, out);
  };

  for (int size : {0, 1}) {
    auto half = half_tf.zeros({size});
    auto excluded = float_tf.zeros({size});
    ET_EXPECT_DEATH(apply(excluded, half), "not selected");
    ET_EXPECT_DEATH(apply(half, excluded), "not selected");
    ET_EXPECT_DEATH(apply(excluded, excluded), "not selected");
  }
}

TEST_F(ElementwiseDtypeSelectionTest, UnsupportedStorageFailsValidation) {
  ET_DEFINE_OPERATOR_NAME(name, "test.identity");
  constexpr auto mask = dtype_bit(ScalarType::Half);
  using Selection = utils::internal::DtypeSelection<mask>;
  using Output = Selection::From<Dtypes::SAME_AS_COMMON>;
  using Input = Selection::From<Dtypes::REALHBF16>;
  TensorFactory<ScalarType::Bool> bool_tf;
  TensorFactory<ScalarType::Half> half_tf;
  auto in = bool_tf.ones({1});
  auto out = half_tf.make({1}, {2});
  KernelRuntimeContext ctx;
  bool called = false;

  utils::apply_unitensor_elementwise_fn<float, name, Output, Input>(
      [&](float x) {
        called = true;
        return x;
      },
      ctx,
      in,
      out);

  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
  EXPECT_FALSE(called);
  EXPECT_EQ(static_cast<float>(out.const_data_ptr<Half>()[0]), 2);
}

TEST_F(ElementwiseDtypeSelectionTest, ComparisonSharesInputSelection) {
  ET_DEFINE_OPERATOR_NAME(name, "test.gt");
  constexpr auto mask =
      dtype_bit(ScalarType::Half) | dtype_bit(ScalarType::Bool);
  using Selection = utils::internal::DtypeSelection<mask>;
  using Output = Selection::From<Dtypes::BOOL>;
  using Inputs = Selection::From<Dtypes::REALHBF16>;
  TensorFactory<ScalarType::Half> half_tf;
  TensorFactory<ScalarType::Bool> bool_tf;
  auto a = half_tf.make({2}, {1, 3});
  auto b = half_tf.make({2}, {2, 2});
  auto out = bool_tf.zeros({2});
  KernelRuntimeContext ctx;

  utils::apply_bitensor_elementwise_fn<float, name, Output, Inputs>(
      [](float x, float y) { return x > y; }, ctx, a, b, out);

  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_FALSE(out.const_data_ptr<bool>()[0]);
  EXPECT_TRUE(out.const_data_ptr<bool>()[1]);
}

TEST_F(ElementwiseDtypeSelectionTest, SameMaskRetainsSupportedGroup) {
  ET_DEFINE_OPERATOR_NAME(name, "test.identity");
  constexpr auto mask = dtype_bit(ScalarType::Half);
  using Selection = utils::internal::DtypeSelection<mask>;
  using Real = Selection::From<Dtypes::REALHBBF16>;
  using Floating = Selection::From<Dtypes::FLOATHBF16>;
  static_assert(Real::dtypes<float> == Floating::dtypes<float>);
  static_assert(!std::is_convertible_v<Real, Dtypes>);
  TensorFactory<ScalarType::Int> int_tf;
  TensorFactory<ScalarType::Half> half_tf;

  for (int size : {0, 1}) {
    auto in = int_tf.ones({size});
    auto out = half_tf.zeros({size});
    const auto apply = [&](auto input_types) {
      KernelRuntimeContext ctx;
      utils::apply_unitensor_elementwise_fn<
          float,
          name,
          Real,
          decltype(input_types)>([](float x) { return x; }, ctx, in, out);
      return ctx.failure_state();
    };

    ET_EXPECT_DEATH(apply(Real{}), "not selected");
    EXPECT_EQ(apply(Floating{}), Error::InvalidArgument);
  }
}

TEST_F(ElementwiseDtypeSelectionTest, FastPathChecksEachTensorSelection) {
  ET_DEFINE_OPERATOR_NAME(name, "test.add");
  using Selected = utils::internal::DtypeSelection<dtype_bit(
      ScalarType::Float)>::From<Dtypes::REALHBBF16>;
  using Excluded = utils::internal::DtypeSelection<dtype_bit(
      ScalarType::Half)>::From<Dtypes::REALHBBF16>;
  TensorFactory<ScalarType::Float> tf;
  const auto add = [](float x, float y) { return x + y; };

  for (int size : {0, 1}) {
    auto a = tf.ones({size});
    auto b = tf.ones({size});
    auto out = tf.zeros({size});
    const auto apply = [&](auto output_types, auto a_types, auto b_types) {
      KernelRuntimeContext ctx;
      utils::apply_bitensor_elementwise_fn<
          float,
          name,
          decltype(output_types),
          decltype(a_types),
          decltype(b_types)>(add, ctx, a, b, out);
    };

    ET_EXPECT_DEATH(apply(Excluded{}, Selected{}, Selected{}), "not selected");
    ET_EXPECT_DEATH(apply(Selected{}, Excluded{}, Selected{}), "not selected");
    ET_EXPECT_DEATH(apply(Selected{}, Selected{}, Excluded{}), "not selected");
  }
}

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <array>

// Exercise policy lookup after the core switch macros have been included.
#include <executorch/runtime/kernel/kernel_includes.h>

#include <executorch/kernels/portable/cpu/util/dtype_util.h>

#ifdef ET_INTERNAL_CHECK_SELECTIVE_BUILD
#error "dtype_selection.h must not install the legacy selection hook"
#endif

#include <executorch/kernels/portable/test/NativeFunctions.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/test/utils/DeathTest.h>
#include <gtest/gtest.h>

using executorch::aten::ScalarType;
using executorch::runtime::dtype_bit;
using executorch::runtime::Error;
using executorch::runtime::KernelRuntimeContext;
using executorch::runtime::testing::TensorFactory;
namespace utils = torch::executor::native::utils;

TEST(DtypeSelectionTest, UsesGeneratedPolicyWithDiagnosticName) {
  ET_DEFINE_OPERATOR_NAME(op_name, "flip.out");
  using SelectedDtypes = utils::DtypeSelection<op_name>;
  static_assert(SelectedDtypes::mask == dtype_bit(ScalarType::Half));
  KernelRuntimeContext ctx;
  bool called = false;
  ET_SWITCH_TENSOR_DTYPE(
      REALHBBF16,
      SelectedDtypes,
      ScalarType::Half,
      ctx,
      "diagnostic only",
      T,
      [&] {
        static_assert(std::is_same_v<T, executorch::aten::Half>);
        called = true;
      });
  EXPECT_TRUE(called);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
}

TEST(DtypeSelectionTest, UnknownOperatorHasNoSelectedTypes) {
  ET_DEFINE_OPERATOR_NAME(op_name, "unknown.out");
  using SelectedDtypes = utils::DtypeSelection<op_name>;
  static_assert(SelectedDtypes::mask == 0);
  KernelRuntimeContext ctx;
  ET_EXPECT_DEATH(
      ET_SWITCH_TENSOR_DTYPE(
          REALHBBF16,
          SelectedDtypes,
          ScalarType::Half,
          ctx,
          "unknown.out",
          T,
          [&] {}),
      "");
}

TEST(DtypeSelectionTest, FlipSelectedHalf) {
  TensorFactory<ScalarType::Half> tf;
  auto in = tf.make({4}, {1, 2, 3, 4});
  auto out = tf.zeros({4});
  KernelRuntimeContext ctx;
  torch::executor::native::flip_out(ctx, in, {0}, out);
  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  const auto* data = out.const_data_ptr<executorch::aten::Half>();
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(static_cast<float>(data[i]), 4 - i);
  }
}

TEST(DtypeSelectionTest, FlipExcludedFloatDies) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.make({4}, {1, 2, 3, 4});
  auto out = tf.zeros({4});
  KernelRuntimeContext ctx;
  ET_EXPECT_DEATH(torch::executor::native::flip_out(ctx, in, {0}, out), "");
}

TEST(DtypeSelectionTest, CatSelectedChar) {
  TensorFactory<ScalarType::Char> tf;
  auto first = tf.make({2}, {1, 2});
  auto second = tf.make({2}, {3, 4});
  const std::array<executorch::aten::Tensor, 2> inputs = {first, second};
  auto out = tf.zeros({4});
  KernelRuntimeContext ctx;
  torch::executor::native::cat_out(ctx, {inputs.data(), inputs.size()}, 0, out);
  ASSERT_EQ(ctx.failure_state(), Error::Ok);
  const auto* data = out.const_data_ptr<int8_t>();
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(data[i], i + 1);
  }
}

TEST(DtypeSelectionTest, CatExcludedFloatDies) {
  TensorFactory<ScalarType::Float> tf;
  auto in = tf.make({4}, {1, 2, 3, 4});
  auto out = tf.zeros({4});
  KernelRuntimeContext ctx;
  ET_EXPECT_DEATH(torch::executor::native::cat_out(ctx, {in}, 0, out), "");
}

TEST(DtypeSelectionTest, CatExcludedEmptyInputDies) {
  executorch::runtime::runtime_init();
  TensorFactory<ScalarType::Char> selected;
  TensorFactory<ScalarType::Byte> excluded;
  auto first = selected.make({2}, {1, 2});
  auto empty = excluded.zeros({0});
  const std::array<executorch::aten::Tensor, 2> inputs = {first, empty};
  auto out = selected.zeros({2});
  KernelRuntimeContext ctx;
  ET_EXPECT_DEATH(
      torch::executor::native::cat_out(
          ctx, {inputs.data(), inputs.size()}, 0, out),
      "not selected");
}

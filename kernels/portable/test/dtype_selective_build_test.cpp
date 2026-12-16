/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/test/utils/DeathTest.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <type_traits>

using namespace ::testing;

namespace {

template <typename T>
bool switch_inside_template(executorch::aten::ScalarType st) {
  struct {
    [[noreturn]] void fail(torch::executor::Error /* error */) {
      ET_CHECK_MSG(false, "Unsupported dtype");
    }
  } ctx;
  // @lint-ignore CLANGTIDY facebook-hte-CArray
  static constexpr const char op_name[] = "add.out";
  return ET_SWITCH_TWO_TYPES(Float, Int, st, ctx, op_name, CTYPE_OUT, [&] {
    static_assert(
        sizeof(T) != 0 && !std::is_same_v<CTYPE_OUT, int32_t>,
        "Unselected Int arm must be discarded at compile time");
    return std::is_same_v<CTYPE_OUT, T>;
  });
}

} // namespace

TEST(DtypeSelectiveBuildTest, UnknownOp) {
  // Create a minimal context for error handling in ET_SWITCH
  struct {
    [[noreturn]] void fail(torch::executor::Error /* error */) {
      ET_CHECK_MSG(false, "Unsupported dtype");
    }
  } ctx;
  ET_EXPECT_DEATH(
      ET_SWITCH_TWO_TYPES(
          Float,
          Int,
          executorch::aten::ScalarType::Float,
          ctx,
          "unknown.out",
          // @lint-ignore CLANGTIDY clang-diagnostic-unused-local-typedef
          CTYPE_OUT,
          [&] { return true; }),
      "");
}

TEST(DtypeSelectiveBuildTest, OpWithoutDtype) {
  // Create a minimal context for error handling in ET_SWITCH
  struct {
    [[noreturn]] void fail(torch::executor::Error /* error */) {
      ET_CHECK_MSG(false, "Unsupported dtype");
    }
  } ctx;
  ET_EXPECT_DEATH(
      ET_SWITCH_TWO_TYPES(
          Float,
          Int,
          executorch::aten::ScalarType::Int,
          ctx,
          "add.out",
          // @lint-ignore CLANGTIDY clang-diagnostic-unused-local-typedef
          CTYPE_OUT,
          [&] { return true; }),
      "");
}

TEST(DtypeSelectiveBuildTest, OpWithDtype) {
  // Create a minimal context for error handling in ET_SWITCH
  struct {
    [[noreturn]] void fail(torch::executor::Error /* error */) {
      ET_CHECK_MSG(false, "Unsupported dtype");
    }
  } ctx;
  ASSERT_EQ(
      ET_SWITCH_TWO_TYPES(
          Float,
          Int,
          executorch::aten::ScalarType::Float,
          ctx,
          "add.out",
          // @lint-ignore CLANGTIDY clang-diagnostic-unused-local-typedef
          CTYPE_OUT,
          [&] { return true; }),
      true);
}

TEST(DtypeSelectiveBuildTest, SwitchInsideTemplateFunction) {
  static_assert(should_include_kernel_dtype(
      "add.out", executorch::aten::ScalarType::Float));
  static_assert(!should_include_kernel_dtype(
      "add.out", executorch::aten::ScalarType::Int));
  ASSERT_TRUE(
      switch_inside_template<float>(executorch::aten::ScalarType::Float));
  ET_EXPECT_DEATH(
      switch_inside_template<int>(executorch::aten::ScalarType::Int),
      "not selected for operator add.out");
}

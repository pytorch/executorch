/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstdlib>

// Exercise policy dispatch while the legacy selection hook is active.
static int legacy_dispatch_checks = 0;
#define ET_INTERNAL_CHECK_SELECTIVE_BUILD(dtype) (++legacy_dispatch_checks)
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>

// ATen headers can introduce this namespace before dtype dispatch is included.
namespace executorch::runtime::aten {}
#include <executorch/runtime/core/exec_aten/util/dtype_dispatch.h>

#include <executorch/runtime/kernel/kernel_runtime_context.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/test/utils/DeathTest.h>
#include <gtest/gtest.h>

using executorch::aten::ScalarType;
using executorch::runtime::dtype_bit;
using executorch::runtime::Error;
using executorch::runtime::kAllDtypes;
using executorch::runtime::KernelRuntimeContext;

class DtypeDispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(DtypeDispatchTest, ExcludedBodiesAreNotInstantiated) {
  KernelRuntimeContext ctx;
  constexpr auto dtypes = dtype_bit(ScalarType::Char);
  int bytes = 0;
  ET_SELECTIVE_SWITCH(
      REALHBBF16, dtypes, ScalarType::Char, ctx, "diagnostic", T, [&] {
        static_assert(std::is_same_v<T, int8_t>);
        bytes = sizeof(T);
      });
  EXPECT_EQ(bytes, 1);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
}

TEST_F(DtypeDispatchTest, ExcludedDtypeDies) {
  KernelRuntimeContext ctx;
  constexpr auto dtypes = dtype_bit(ScalarType::Char);
  ET_EXPECT_DEATH(
      ET_SELECTIVE_SWITCH(
          REALHBBF16,
          dtypes,
          ScalarType::Float,
          ctx,
          "diagnostic",
          T,
          [&] { static_assert(std::is_same_v<T, int8_t>); }),
      "not selected");
}

TEST_F(DtypeDispatchTest, UnsupportedDtypeFailsContext) {
  KernelRuntimeContext ctx;
  bool called = false;
  ET_SELECTIVE_SWITCH(
      REALHBBF16,
      kAllDtypes,
      ScalarType::ComplexFloat,
      ctx,
      "diagnostic",
      T,
      [&] { called = true; });
  EXPECT_FALSE(called);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
}

TEST_F(DtypeDispatchTest, PoliciesBypassLegacyHookAndPermitWiderComputation) {
  KernelRuntimeContext ctx;
  constexpr auto storage = dtype_bit(ScalarType::Half);
  using Half = executorch::runtime::ScalarTypeToCppType<ScalarType::Half>::type;
  Half input(2.0f);
  float output = 0;
  legacy_dispatch_checks = 0;
  ET_SELECTIVE_SWITCH(
      REALB, kAllDtypes, ScalarType::Float, ctx, "diagnostic", Compute, [&] {
        ET_SELECTIVE_SWITCH(
            REALHBBF16,
            storage,
            ScalarType::Half,
            ctx,
            "diagnostic",
            Stored,
            [&] {
              static_assert(std::is_same_v<Stored, Half>);
              const Stored* data = &input;
              output = static_cast<float>(static_cast<Compute>(*data));
            });
      });
  EXPECT_EQ(output, 2.0f);
  EXPECT_EQ(legacy_dispatch_checks, 0);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
}

TEST_F(DtypeDispatchTest, NestedPoliciesRetainCasts) {
  KernelRuntimeContext ctx;
  constexpr auto input_types = dtype_bit(ScalarType::Char);
  constexpr auto output_types = dtype_bit(ScalarType::Float);
  float output = 0;
  ET_SELECTIVE_SWITCH(
      REALHBBF16, output_types, ScalarType::Float, ctx, "diagnostic", Out, [&] {
        ET_SELECTIVE_SWITCH(
            REALHBBF16,
            input_types,
            ScalarType::Char,
            ctx,
            "diagnostic",
            In,
            [&] {
              static_assert(std::is_same_v<In, int8_t>);
              static_assert(std::is_same_v<Out, float>);
              output = static_cast<Out>(In{7});
            });
      });
  EXPECT_EQ(output, 7.0f);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
}

TEST_F(DtypeDispatchTest, EvaluatesSelectorAndDiagnosticOnce) {
  KernelRuntimeContext ctx;
  int type_evaluations = 0;
  int name_evaluations = 0;
  const auto type = [&] {
    ++type_evaluations;
    return ScalarType::Float;
  };
  const auto name = [&] {
    ++name_evaluations;
    return "runtime diagnostic";
  };
  ET_SELECTIVE_SWITCH(FLOAT, kAllDtypes, type(), ctx, name(), T, [&] {});
  EXPECT_EQ(type_evaluations, 1);
  EXPECT_EQ(name_evaluations, 1);
}

template <typename T>
struct LegacyBox {
  template <typename U>
  int use() {
    return sizeof(U);
  }
};

TEST_F(DtypeDispatchTest, LegacyBodiesAndValueReturnsRemainValid) {
  struct Context {
    [[noreturn]] void fail(Error) {
      std::abort();
    }
  } ctx;
  legacy_dispatch_checks = 0;
  int result = ET_SWITCH_REAL_TYPES(ScalarType::Int, ctx, "diagnostic", T, [&] {
    LegacyBox<T> box;
    return box.use<int>();
  });
  EXPECT_EQ(result, sizeof(int));
  EXPECT_EQ(legacy_dispatch_checks, 1);
}

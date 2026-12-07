/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstdlib>
#include <memory>
#include <utility>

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
    legacy_dispatch_checks = 0;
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

#define CHECK_DISPATCH_GROUP(GROUP)                                      \
  for (int value = -1; value <= int(ScalarType::NumOptions); ++value) {  \
    SCOPED_TRACE(::testing::Message() << #GROUP << ": " << value);       \
    const auto dtype = static_cast<ScalarType>(value);                   \
    KernelRuntimeContext old_ctx, new_ctx;                               \
    auto old_type = ScalarType::Undefined;                               \
    auto new_type = ScalarType::Undefined;                               \
    ET_SWITCH_##GROUP##_TYPES(dtype, old_ctx, "legacy", T, [&] {         \
      old_type = executorch::runtime::CppTypeToScalarType<T>::value;     \
    });                                                                  \
    ET_SELECTIVE_SWITCH(                                                 \
        GROUP, kAllDtypes, dtype, new_ctx, "selective", T, [&] {         \
          new_type = executorch::runtime::CppTypeToScalarType<T>::value; \
        });                                                              \
    EXPECT_EQ(old_type, new_type);                                       \
    EXPECT_EQ(old_ctx.failure_state(), new_ctx.failure_state());         \
  }

TEST_F(DtypeDispatchTest, StandardGroupsMatchLegacy){
    CHECK_DISPATCH_GROUP(INT) CHECK_DISPATCH_GROUP(FLOAT)
        CHECK_DISPATCH_GROUP(FLOATH) CHECK_DISPATCH_GROUP(FLOATHBF16)
            CHECK_DISPATCH_GROUP(REAL) CHECK_DISPATCH_GROUP(REALH)
                CHECK_DISPATCH_GROUP(REALB) CHECK_DISPATCH_GROUP(REALHBF16)
                    CHECK_DISPATCH_GROUP(REALHBBF16) CHECK_DISPATCH_GROUP(QINT)
                        CHECK_DISPATCH_GROUP(COMPLEX)
                            CHECK_DISPATCH_GROUP(COMPLEXH)}
#undef CHECK_DISPATCH_GROUP

#define ET_FORALL_DISPATCH_TEST_TYPES(M) M(float, Float) M(int32_t, Int)

TEST_F(DtypeDispatchTest, NestedCustomAndStandardGroups) {
  KernelRuntimeContext ctx;
  static constexpr auto storage = dtype_bit(ScalarType::Half);
  static constexpr auto compute = dtype_bit(ScalarType::Float);
  static constexpr auto output = dtype_bit(ScalarType::Bool);
  bool result = false;
  ET_SELECTIVE_SWITCH(
      REALHBBF16, storage, ScalarType::Half, ctx, "storage", Stored, [&] {
        ET_SELECTIVE_SWITCH(
            DISPATCH_TEST,
            compute,
            ScalarType::Float,
            ctx,
            "compute",
            Compute,
            [&] {
              static_assert(std::is_same_v<Compute, float>);
              ET_SELECTIVE_SWITCH(
                  REALB, output, ScalarType::Bool, ctx, "output", Out, [&] {
                    static_assert(std::is_same_v<Out, bool>);
                    result = Out(Compute(Stored(1.25f)) > Compute(1.0f));
                  });
            });
      });
  EXPECT_TRUE(result);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_EQ(legacy_dispatch_checks, 0);
}

TEST_F(DtypeDispatchTest, CustomGroupRejectsExcludedType) {
  KernelRuntimeContext ctx;
  ET_EXPECT_DEATH(
      ET_SELECTIVE_SWITCH(
          DISPATCH_TEST,
          dtype_bit(ScalarType::Float),
          ScalarType::Int,
          ctx,
          "custom",
          T,
          [&] { static_assert(std::is_same_v<T, float>); }),
      "not selected.*custom");
}

#undef ET_FORALL_DISPATCH_TEST_TYPES

#define ET_FORALL_DISPATCH_TEST_EMPTY_TYPES(M)

TEST_F(DtypeDispatchTest, EmptyInventoryFailsContext) {
  KernelRuntimeContext ctx;
  ET_SELECTIVE_SWITCH(
      DISPATCH_TEST_EMPTY, kAllDtypes, ScalarType::Float, ctx, "empty", T, [&] {
        T{}.no_such_member();
      });
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
}

#undef ET_FORALL_DISPATCH_TEST_EMPTY_TYPES

TEST_F(DtypeDispatchTest, EmptyPolicyDoesNotInstantiateBody) {
  KernelRuntimeContext ctx;
  ET_EXPECT_DEATH(
      ET_SELECTIVE_SWITCH(
          REALHBBF16,
          0,
          ScalarType::Float,
          ctx,
          "empty",
          T,
          [&] { T{}.no_such_member(); }),
      "not selected");
}

TEST_F(DtypeDispatchTest, VoidExpressionWithMoveOnlyBody) {
  KernelRuntimeContext ctx;
  int constructions = 0;
  int calls = 0;
  int result = 0;
  const auto run = [&]() -> void {
    return ET_SELECTIVE_SWITCH(
        INT,
        dtype_bit(ScalarType::Int),
        ScalarType::Int,
        ctx,
        "move",
        T,
        [&, value = std::make_unique<T>(T(++constructions))] {
          const std::pair<T, T> pair{*value, 2};
          ++calls;
          result = pair.first + pair.second;
        });
  };
  run();
  EXPECT_EQ(constructions, 1);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(result, 3);
}

TEST_F(DtypeDispatchTest, CallerCanShadowUnqualifiedMaskType) {
  KernelRuntimeContext ctx;
  int uint64_t = 0;
  ET_SELECTIVE_SWITCH(
      FLOAT, kAllDtypes, ScalarType::Float, ctx, "shadow", T, [&] {
        uint64_t = sizeof(T);
      });
  EXPECT_EQ(uint64_t, sizeof(float));
}

#undef ET_FORALL_FLOAT_TYPES
#define ET_FORALL_FLOAT_TYPES(M) M(int32_t, Int)

TEST_F(DtypeDispatchTest, RedefinedStandardInventoryIsRespected) {
  KernelRuntimeContext ctx;
  int calls = 0;
  const auto run = [&](ScalarType dtype) {
    ET_SELECTIVE_SWITCH(FLOAT, kAllDtypes, dtype, ctx, "redefined", T, [&] {
      static_assert(std::is_same_v<T, int32_t>);
      ++calls;
    });
  };
  run(ScalarType::Int);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
  run(ScalarType::Float);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(ctx.failure_state(), Error::InvalidArgument);
}

#undef ET_FORALL_FLOAT_TYPES
#define ET_FORALL_FLOAT_TYPES(M) \
  M(float, Float)                \
  M(double, Double)              \
  M(void, Undefined)

TEST_F(DtypeDispatchTest, ZeroBitInventoryEntryRetainsExclusion) {
  KernelRuntimeContext ctx;
  ET_EXPECT_DEATH(
      ET_SELECTIVE_SWITCH(
          FLOAT,
          kAllDtypes,
          ScalarType::Undefined,
          ctx,
          "undefined",
          T,
          [&] {}),
      "not selected.*undefined");
}

#undef ET_FORALL_FLOAT_TYPES
#define ET_FORALL_FLOAT_TYPES(M) M(float, Float) M(double, Double)

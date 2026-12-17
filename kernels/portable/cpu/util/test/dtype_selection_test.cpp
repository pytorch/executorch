/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Built like a dtype selective build of the portable kernels: both
// EXECUTORCH_SELECTIVE_BUILD_DTYPE defines, the headers generated for
// dtype_selection/selected_operators.yaml, and op_add.cpp, op_cat.cpp,
// op_eq.cpp, op_flip.cpp and op_mm.cpp compiled the same way.

#include <executorch/kernels/portable/cpu/pattern/comparison_op.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/platform/runtime.h>

#include <gtest/gtest.h>

using ::executorch::aten::ArrayRef;
using ::executorch::aten::Scalar;
using ::executorch::aten::ScalarType;
using ::executorch::aten::Tensor;
using ::executorch::runtime::ArgDtypes;
using ::executorch::runtime::ComputeDtypes;
using ::executorch::runtime::dispatch_dtype;
using ::executorch::runtime::dtype_bit;
using ::executorch::runtime::DtypeTag;
using ::executorch::runtime::Error;
using ::executorch::runtime::kAllDtypes;
using ::executorch::runtime::kDispatchableDtypes;
using ::executorch::runtime::KernelRuntimeContext;
using ::executorch::runtime::ScalarDtypes;
using ::executorch::runtime::selected_dtypes;
using ::executorch::runtime::testing::TensorFactory;

namespace torch::executor::native {
Tensor& add_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    const Scalar& alpha,
    Tensor& out);
Tensor& add_scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    const Scalar& alpha,
    Tensor& out);
Tensor& cat_out(
    KernelRuntimeContext& ctx,
    ArrayRef<Tensor> tensors,
    int64_t dim,
    Tensor& out);
Tensor& eq_scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out);
Tensor& flip_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    ArrayRef<int64_t> dims,
    Tensor& out);
Tensor& mm_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    const Tensor& mat2,
    Tensor& out);
} // namespace torch::executor::native

namespace native = ::torch::executor::native;

namespace {

// add_out(ctx, a, b, alpha, out)
constexpr auto kAdd = selected_dtypes<&native::add_out>();
using AddSelection = std::remove_const_t<decltype(kAdd)>;
static_assert(kAdd.dtypes_for_arg<1>() == dtype_bit(ScalarType::Half));
static_assert(kAdd.dtypes_for_arg<2>() == dtype_bit(ScalarType::Float));
static_assert(kAdd.dtypes_for_arg<4>() == dtype_bit(ScalarType::Float));

constexpr ScalarType promoted(ScalarType a, ScalarType b) {
  return ::executorch::runtime::promoteTypes(a, b);
}
// What kAdd.compute_dtypes<&promoted>(a_dtypes, b_dtypes) returns.
using AddCompute = ComputeDtypes<
    AddSelection,
    &promoted,
    ArgDtypes<AddSelection, 1>,
    ArgDtypes<AddSelection, 2>>;
static_assert(AddCompute::dtypes() == dtype_bit(ScalarType::Float));
static_assert(
    ArgDtypes<AddSelection, 1>::dtypes_in(
        DtypeTag<ScalarType::Float, AddCompute>{}) ==
    dtype_bit(ScalarType::Half));
static_assert(
    ArgDtypes<AddSelection, 1>::dtypes_in(
        DtypeTag<ScalarType::Half, AddCompute>{}) == 0);

// A compute handle derived from another composes their recorded dtypes.
constexpr ScalarType to_half(ScalarType) {
  return ScalarType::Half;
}
using AddComputeOfCompute = ComputeDtypes<AddSelection, &to_half, AddCompute>;
static_assert(AddComputeOfCompute::dtypes() == dtype_bit(ScalarType::Half));
static_assert(
    ArgDtypes<AddSelection, 1>::dtypes_in(
        DtypeTag<ScalarType::Half, AddComputeOfCompute>{}) ==
    dtype_bit(ScalarType::Half));

// A kernel of the same type as add_out but no recorded calls keeps every dtype.
Tensor& unselected_out(
    KernelRuntimeContext&,
    const Tensor&,
    const Tensor&,
    const Scalar&,
    Tensor& out) {
  return out;
}
static_assert(
    selected_dtypes<&unselected_out>().dtypes_for_arg<1>() == kAllDtypes);

// A list's dtypes are those recorded for its first tensor.
static_assert(
    selected_dtypes<&native::cat_out>().dtypes_for_arg<1>() ==
    dtype_bit(ScalarType::Half));

// The recorder doesn't record a Scalar's dtype, so an Int tensor compared with
// a Scalar may compute in Int (an int Scalar) or Float (a floating one).
using EqScalarSelection =
    std::remove_const_t<decltype(selected_dtypes<&native::eq_scalar_out>())>;
static_assert(
    ComputeDtypes<
        EqScalarSelection,
        &native::internal::comparison_scalar_compute_dtype,
        ArgDtypes<EqScalarSelection, 1>,
        ScalarDtypes<EqScalarSelection, 2>>::dtypes() ==
    (dtype_bit(ScalarType::Int) | dtype_bit(ScalarType::Float)));

// A key with one dtype, as ops_dict writes, applies to every tensor.
static_assert(
    selected_dtypes<&native::sub_out>().dtypes_for_arg<1>() ==
    dtype_bit(ScalarType::Char));
static_assert(
    selected_dtypes<&native::sub_out>().dtypes_for_arg<4>() ==
    dtype_bit(ScalarType::Char));

class DtypeSelectionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ::executorch::runtime::runtime_init();
  }
};

TEST_F(DtypeSelectionTest, AddHalfAndFloat) {
  TensorFactory<ScalarType::Half> tf_half;
  TensorFactory<ScalarType::Float> tf_float;
  Tensor out = tf_float.zeros({2});
  KernelRuntimeContext ctx;
  native::add_out(
      ctx, tf_half.make({2}, {1, 2}), tf_float.make({2}, {3, 4}), 1, out);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf_float.make({2}, {4, 6}));
}

TEST_F(DtypeSelectionTest, AddFailsOnUnselectedDtypePerTensor) {
  TensorFactory<ScalarType::Half> tf_half;
  TensorFactory<ScalarType::Float> tf_float;
  Tensor out = tf_float.zeros({2});
  KernelRuntimeContext float_ctx;
  native::add_out(float_ctx, tf_float.ones({2}), tf_float.ones({2}), 1, out);
  EXPECT_EQ(float_ctx.failure_state(), Error::NotSupported);
  KernelRuntimeContext half_ctx;
  native::add_out(half_ctx, tf_half.ones({2}), tf_half.ones({2}), 1, out);
  EXPECT_EQ(half_ctx.failure_state(), Error::NotSupported);
}

TEST_F(DtypeSelectionTest, AddScalarInt) {
  TensorFactory<ScalarType::Int> tf;
  Tensor out = tf.zeros({2});
  KernelRuntimeContext ctx;
  native::add_scalar_out(ctx, tf.make({2}, {1, 2}), 3, 1, out);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf.make({2}, {4, 5}));
}

TEST_F(DtypeSelectionTest, CatKeepsTheListDtype) {
  TensorFactory<ScalarType::Half> tf_half;
  TensorFactory<ScalarType::Float> tf_float;
  const Tensor halves[] = {tf_half.make({1}, {1}), tf_half.make({1}, {2})};
  Tensor out = tf_half.zeros({2});
  KernelRuntimeContext ctx;
  native::cat_out(ctx, ArrayRef<Tensor>(halves, 2), 0, out);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf_half.make({2}, {1, 2}));

  const Tensor mixed[] = {tf_half.make({1}, {1}), tf_float.make({1}, {2})};
  KernelRuntimeContext mixed_ctx;
  native::cat_out(mixed_ctx, ArrayRef<Tensor>(mixed, 2), 0, out);
  EXPECT_EQ(mixed_ctx.failure_state(), Error::NotSupported);
}

TEST_F(DtypeSelectionTest, EqScalarComputesInEveryScalarDtype) {
  TensorFactory<ScalarType::Int> tf_int;
  TensorFactory<ScalarType::Bool> tf_bool;
  TensorFactory<ScalarType::Float> tf_float;
  Tensor out = tf_bool.zeros({2});
  KernelRuntimeContext ctx;
  native::eq_scalar_out(ctx, tf_int.make({2}, {1, 2}), 2, out);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf_bool.make({2}, {false, true}));

  KernelRuntimeContext float_scalar_ctx;
  native::eq_scalar_out(float_scalar_ctx, tf_int.make({2}, {1, 2}), 1.5, out);
  EXPECT_EQ(float_scalar_ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf_bool.make({2}, {false, false}));

  KernelRuntimeContext float_ctx;
  native::eq_scalar_out(float_ctx, tf_float.ones({2}), 1, out);
  EXPECT_EQ(float_ctx.failure_state(), Error::NotSupported);
}

TEST_F(DtypeSelectionTest, Flip) {
  TensorFactory<ScalarType::Half> tf_half;
  TensorFactory<ScalarType::Float> tf_float;
  const int64_t dims[] = {0};
  Tensor out = tf_half.zeros({2});
  KernelRuntimeContext ctx;
  native::flip_out(ctx, tf_half.make({2}, {1, 2}), dims, out);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf_half.make({2}, {2, 1}));

  Tensor out_float = tf_float.zeros({2});
  KernelRuntimeContext float_ctx;
  native::flip_out(float_ctx, tf_float.ones({2}), dims, out_float);
  EXPECT_EQ(float_ctx.failure_state(), Error::NotSupported);
}

// mm is not migrated, so it uses the legacy selection.
TEST_F(DtypeSelectionTest, UnmigratedOpUsesLegacySelection) {
  TensorFactory<ScalarType::Float> tf_float;
  Tensor out = tf_float.zeros({1, 1});
  KernelRuntimeContext ctx;
  native::mm_out(
      ctx, tf_float.make({1, 2}, {1, 2}), tf_float.make({2, 1}, {3, 4}), out);
  EXPECT_EQ(ctx.failure_state(), Error::Ok);
  EXPECT_TENSOR_EQ(out, tf_float.make({1, 1}, {11}));
}

// The unpruned switch has a case for each dtype in kDispatchableDtypes and no
// other.
TEST_F(DtypeSelectionTest, UnprunedDispatchCoversDispatchableDtypes) {
  for (int i = 0; i < static_cast<int>(ScalarType::NumOptions); ++i) {
    const auto t = static_cast<ScalarType>(i);
    const bool dispatchable = (dtype_bit(t) & kDispatchableDtypes) != 0;
    KernelRuntimeContext ctx;
    bool called = false;
    dispatch_dtype<kDispatchableDtypes, kAllDtypes>(
        t, ctx, "test", [&](auto) { called = true; });
    EXPECT_EQ(called, dispatchable) << i;
    EXPECT_EQ(
        ctx.failure_state(), dispatchable ? Error::Ok : Error::InvalidArgument)
        << i;
  }
}

} // namespace

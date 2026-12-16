/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <executorch/kernels/test/TestUtil.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/kernel/kernel_runtime_context.h>
#include <executorch/runtime/kernel/operator_registry.h>
#include <executorch/runtime/platform/runtime.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>

using executorch::aten::SizesType;
using torch::executor::Error;
using torch::executor::resize_tensor;
using torch::executor::Span;

namespace torch {
namespace executor {

class RegisterPrimOpsTest : public OperatorTest {
 protected:
  void SetUp() override {
    context_ = KernelRuntimeContext();
  }
};

TEST_F(RegisterPrimOpsTest, OpRegistered) {
  EXPECT_TRUE(hasOpsFn("aten::sym_size.int"));
  EXPECT_TRUE(hasOpsFn("aten::sym_numel"));
  EXPECT_TRUE(hasOpsFn("executorch_prim::sym_max.Scalar"));
  EXPECT_TRUE(hasOpsFn("executorch_prim::sym_min.Scalar"));
  EXPECT_TRUE(hasOpsFn("executorch_prim::sym_not.Scalar"));
  EXPECT_TRUE(hasOpsFn("executorch_prim::sym_int.Scalar"));
  EXPECT_TRUE(hasOpsFn("executorch_prim::sym_ite.Scalar"));
  EXPECT_TRUE(hasOpsFn("executorch_prim::floor.Scalar"));
  EXPECT_TRUE(hasOpsFn("executorch_prim::pow.Scalar"));
}

TEST_F(RegisterPrimOpsTest, SymSizeReturnsCorrectValue) {
  testing::TensorFactory<ScalarType::Int> tf;

  Tensor self_tensor = tf.ones({3, 5});
  EValue values[3];
  int64_t dim = 1;
  int64_t out = 0;
  values[0] = EValue(self_tensor);
  values[1] = EValue(dim);
  values[2] = EValue(out);

  EValue* stack[3];
  for (size_t i = 0; i < 3; i++) {
    stack[i] = &values[i];
  }

  getOpsFn("aten::sym_size.int")(context_, Span<EValue*>(stack));

  int64_t expected = 5;
  EXPECT_EQ(stack[2]->toInt(), expected);
}

TEST_F(RegisterPrimOpsTest, SymNumelReturnsCorrectValue) {
  testing::TensorFactory<ScalarType::Int> tf;

  Tensor self_tensor = tf.ones({3, 5});
  EValue values[2];
  int64_t out = 0;
  values[0] = EValue(self_tensor);
  values[1] = EValue(out);

  EValue* stack[2];
  for (size_t i = 0; i < 2; i++) {
    stack[i] = &values[i];
  }

  getOpsFn("aten::sym_numel")(context_, Span<EValue*>(stack));

  int64_t expected = 15;
  EXPECT_EQ(stack[1]->toInt(), expected);
}

TEST_F(RegisterPrimOpsTest, SymMaxReturnsCorrectValue) {
  EValue values[3];
  int64_t a = 5;
  int64_t b = 3;
  int64_t out = 0;
  values[0] = EValue(a);
  values[1] = EValue(b);
  values[2] = EValue(out);

  EValue* stack[3];
  for (size_t i = 0; i < 3; i++) {
    stack[i] = &values[i];
  }

  getOpsFn("executorch_prim::sym_max.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 5);

  // Test with swapped values
  values[0] = EValue(b);
  values[1] = EValue(a);
  values[2] = EValue(out);
  getOpsFn("executorch_prim::sym_max.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 5);

  // Test with equal values
  values[0] = EValue(a);
  values[1] = EValue(a);
  values[2] = EValue(out);
  getOpsFn("executorch_prim::sym_max.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 5);

  // Test with negative values
  a = -2;
  b = -5;
  values[0] = EValue(a);
  values[1] = EValue(b);
  values[2] = EValue(out);
  getOpsFn("executorch_prim::sym_max.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), -2);
}

TEST_F(RegisterPrimOpsTest, SymMinReturnsCorrectValue) {
  EValue values[3];
  int64_t a = 5;
  int64_t b = 3;
  int64_t out = 0;
  values[0] = EValue(a);
  values[1] = EValue(b);
  values[2] = EValue(out);

  EValue* stack[3];
  for (size_t i = 0; i < 3; i++) {
    stack[i] = &values[i];
  }

  getOpsFn("executorch_prim::sym_min.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 3);

  // Test with swapped values
  values[0] = EValue(b);
  values[1] = EValue(a);
  values[2] = EValue(out);
  getOpsFn("executorch_prim::sym_min.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 3);

  // Test with equal values
  values[0] = EValue(a);
  values[1] = EValue(a);
  values[2] = EValue(out);
  getOpsFn("executorch_prim::sym_min.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 5);

  // Test with negative values
  a = -2;
  b = -5;
  values[0] = EValue(a);
  values[1] = EValue(b);
  values[2] = EValue(out);
  getOpsFn("executorch_prim::sym_min.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), -5);
}

TEST_F(RegisterPrimOpsTest, SymNotReturnsCorrectValue) {
  EValue values[2];
  values[0] = EValue(true);
  values[1] = EValue(false);

  EValue* stack[2];
  for (size_t i = 0; i < 2; i++) {
    stack[i] = &values[i];
  }

  getOpsFn("executorch_prim::sym_not.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[1]->toBool(), false);

  // Test not(false) -> true
  values[0] = EValue(false);
  values[1] = EValue(false);
  getOpsFn("executorch_prim::sym_not.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[1]->toBool(), true);
}

TEST_F(RegisterPrimOpsTest, SymFloatHandlesBoolInput) {
  EValue values[2];
  values[0] = EValue(true);
  values[1] = EValue(0.0);
  EValue* stack[2];
  for (size_t i = 0; i < 2; i++) {
    stack[i] = &values[i];
  }
  getOpsFn("executorch_prim::sym_float.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_FLOAT_EQ(stack[1]->toDouble(), 1.0);

  values[0] = EValue(false);
  values[1] = EValue(0.0);
  getOpsFn("executorch_prim::sym_float.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_FLOAT_EQ(stack[1]->toDouble(), 0.0);
}

TEST_F(RegisterPrimOpsTest, SymIntReturnsCorrectValue) {
  EValue values[2];
  EValue* stack[2];
  for (size_t i = 0; i < 2; i++) {
    stack[i] = &values[i];
  }

  // Int passthrough
  values[0] = EValue((int64_t)7);
  values[1] = EValue((int64_t)0);
  getOpsFn("executorch_prim::sym_int.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[1]->toInt(), 7);

  // Double truncates toward zero
  values[0] = EValue(3.7);
  values[1] = EValue((int64_t)0);
  getOpsFn("executorch_prim::sym_int.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[1]->toInt(), 3);

  values[0] = EValue(-2.9);
  values[1] = EValue((int64_t)0);
  getOpsFn("executorch_prim::sym_int.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[1]->toInt(), -2);

  // Bool converts to 0/1
  values[0] = EValue(true);
  values[1] = EValue((int64_t)0);
  getOpsFn("executorch_prim::sym_int.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[1]->toInt(), 1);

  values[0] = EValue(false);
  values[1] = EValue((int64_t)0);
  getOpsFn("executorch_prim::sym_int.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[1]->toInt(), 0);
}

TEST_F(RegisterPrimOpsTest, SymIteReturnsCorrectValue) {
  EValue values[4];
  EValue* stack[4];
  for (size_t i = 0; i < 4; i++) {
    stack[i] = &values[i];
  }

  // true branch selects t (int)
  values[0] = EValue(true);
  values[1] = EValue((int64_t)42);
  values[2] = EValue((int64_t)99);
  values[3] = EValue((int64_t)0);
  getOpsFn("executorch_prim::sym_ite.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[3]->toInt(), 42);

  // false branch selects f (int)
  values[0] = EValue(false);
  values[1] = EValue((int64_t)42);
  values[2] = EValue((int64_t)99);
  values[3] = EValue((int64_t)0);
  getOpsFn("executorch_prim::sym_ite.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[3]->toInt(), 99);

  // true branch selects t (double)
  values[0] = EValue(true);
  values[1] = EValue(3.14);
  values[2] = EValue(2.72);
  values[3] = EValue(0.0);
  getOpsFn("executorch_prim::sym_ite.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_FLOAT_EQ(stack[3]->toDouble(), 3.14);

  // false branch selects f (bool)
  values[0] = EValue(false);
  values[1] = EValue(true);
  values[2] = EValue(false);
  values[3] = EValue(false);
  getOpsFn("executorch_prim::sym_ite.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[3]->toBool(), false);

  // self-aliasing: output slot aliases selected input slot
  context_ = KernelRuntimeContext();
  values[0] = EValue(true);
  values[1] = EValue(int64_t(17));
  values[2] = EValue(int64_t(29));
  EValue* aliased_stack[4] = {&values[0], &values[1], &values[2], &values[1]};
  getOpsFn("executorch_prim::sym_ite.Scalar")(
      context_, Span<EValue*>(aliased_stack));
  ASSERT_EQ(context_.failure_state(), Error::Ok);
  ASSERT_TRUE(values[1].isInt());
  EXPECT_EQ(values[1].toInt(), 17);
}

TEST_F(RegisterPrimOpsTest, TestAlgebraOps) {
  EValue values[3];
  int64_t a = 3;
  int64_t b = 4;
  int64_t out = 0;
  values[0] = EValue(a);
  values[1] = EValue(b);
  values[2] = EValue(out);

  EValue* stack[3];
  for (size_t i = 0; i < 3; i++) {
    stack[i] = &values[i];
  }

  EValue* stack2[2] = {&values[0], &values[1]};

  getOpsFn("executorch_prim::add.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 7);

  getOpsFn("executorch_prim::sub.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), -1);

  getOpsFn("executorch_prim::mul.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 12);

  getOpsFn("executorch_prim::floordiv.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 0);

  getOpsFn("executorch_prim::truediv.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_FLOAT_EQ(stack[2]->toDouble(), 0.75);

  getOpsFn("executorch_prim::mod.int")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 3);

  getOpsFn("executorch_prim::mod.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toInt(), 3);

  getOpsFn("executorch_prim::sym_float.Scalar")(
      context_, Span<EValue*>(stack2));
  EXPECT_FLOAT_EQ(stack[1]->toDouble(), 3.0);
}

TEST_F(RegisterPrimOpsTest, TestModTakesSignOfDivisor) {
  // Same results as Python's %, which these ops implement.
  const int64_t cases[][3] = {
      {7, 3, 1},
      {7, -1, 0},
      {-7, -1, 0},
      {-5, 8, 3},
      {5, -8, -3},
      {-5, -8, -5},
      {-17, 6, 1},
      {-16, 8, 0},
  };
  for (const char* op_name :
       {"executorch_prim::mod.int", "executorch_prim::mod.Scalar"}) {
    for (const auto& c : cases) {
      EValue values[3] = {EValue(c[0]), EValue(c[1]), EValue(int64_t(0))};
      EValue* stack[3] = {&values[0], &values[1], &values[2]};
      getOpsFn(op_name)(context_, Span<EValue*>(stack));
      EXPECT_EQ(stack[2]->toInt(), c[2])
          << op_name << "(" << c[0] << ", " << c[1] << ")";
    }
  }
}

TEST_F(RegisterPrimOpsTest, TestFloordivRoundsTowardNegativeInfinity) {
  // Same results as Python's //, which these ops implement.
  const int64_t cases[][3] = {
      {7, 3, 2},
      {7, -1, -7},
      {-7, -1, 7},
      {-5, 8, -1},
      {5, -8, -1},
      {-5, -8, 0},
      {-17, 6, -3},
      {-16, 8, -2},
      {0, -8, 0},
      {16, -8, -2},
  };
  for (const char* op_name :
       {"executorch_prim::floordiv.int", "executorch_prim::floordiv.Scalar"}) {
    for (const auto& c : cases) {
      EValue values[3] = {EValue(c[0]), EValue(c[1]), EValue(int64_t(0))};
      EValue* stack[3] = {&values[0], &values[1], &values[2]};
      getOpsFn(op_name)(context_, Span<EValue*>(stack));
      EXPECT_EQ(stack[2]->toInt(), c[2])
          << op_name << "(" << c[0] << ", " << c[1] << ")";
    }
  }
}

TEST_F(RegisterPrimOpsTest, TestFloordivAndModIntSatisfyDivisionIdentity) {
  const int64_t cases[][2] = {
      {7, 3},
      {-5, 8},
      {5, -8},
      {-5, -8},
      {-17, 6},
      {-16, 8},
      {0, -8},
      {16, -8},
  };
  for (const auto& c : cases) {
    EValue values[4] = {
        EValue(c[0]), EValue(c[1]), EValue(int64_t(0)), EValue(int64_t(0))};
    EValue* div_stack[3] = {&values[0], &values[1], &values[2]};
    EValue* mod_stack[3] = {&values[0], &values[1], &values[3]};
    getOpsFn("executorch_prim::floordiv.int")(
        context_, Span<EValue*>(div_stack));
    getOpsFn("executorch_prim::mod.int")(context_, Span<EValue*>(mod_stack));
    EXPECT_EQ(values[2].toInt() * c[1] + values[3].toInt(), c[0])
        << "(" << c[0] << ", " << c[1] << ")";
  }
}

TEST_F(RegisterPrimOpsTest, TestIntegerDivisionByZeroFails) {
  for (const char* op_name :
       {"executorch_prim::floordiv.int",
        "executorch_prim::floordiv.Scalar",
        "executorch_prim::mod.int",
        "executorch_prim::mod.Scalar"}) {
    context_ = KernelRuntimeContext();
    EValue values[3] = {
        EValue(int64_t(5)), EValue(int64_t(0)), EValue(int64_t(0))};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    ET_EXPECT_KERNEL_FAILURE(
        context_, getOpsFn(op_name)(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidArgument) << op_name;
  }
}

TEST_F(RegisterPrimOpsTest, TestMostNegativeByMinusOne) {
  const int64_t min = std::numeric_limits<int64_t>::min();
  // INT64_MIN // -1 has no int64 result and wraps like portable floor_divide.
  const std::pair<const char*, int64_t> cases[] = {
      {"executorch_prim::floordiv.int", min},
      {"executorch_prim::floordiv.Scalar", min},
      {"executorch_prim::mod.int", 0},
      {"executorch_prim::mod.Scalar", 0},
  };
  for (const auto& [op_name, expected] : cases) {
    EValue values[3] = {EValue(min), EValue(int64_t(-1)), EValue(int64_t(1))};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    getOpsFn(op_name)(context_, Span<EValue*>(stack));
    EXPECT_EQ(stack[2]->toInt(), expected) << op_name;
  }
}

TEST_F(RegisterPrimOpsTest, TestETCopyIndex) {
  EXPECT_TRUE(hasOpsFn("executorch_prim::et_copy_index.tensor"));

  int64_t index = 0;
  testing::TensorFactory<ScalarType::Int> tf;

#ifdef USE_ATEN_LIB
  // ATen mode tensors don't need dynamism specification.
  Tensor copy_to = tf.make({2, 2}, {0, 0, 0, 0});
#else
  std::vector<int> buf(4);
  SizesType expected_output_size[2] = {0, 2};
  Tensor copy_to =
      tf.make({2, 2}, {0, 0, 0, 0}, {}, TensorShapeDynamism::DYNAMIC_BOUND);
  // Resize the tensor to 0 size for the tests.
  Error err = resize_tensor(copy_to, {expected_output_size, 2});
  EXPECT_EQ(err, Error::Ok);
#endif

  Tensor to_copy = tf.make({2}, {3, 4});

  EValue values[3];
  EValue* stack[3];

  values[0] = EValue(copy_to);
  values[1] = EValue(to_copy);
  values[2] = EValue(index);

  stack[0] = &values[0];
  stack[1] = &values[1];
  stack[2] = &values[2];

  // Simple test to copy to index 0.
  getOpsFn("executorch_prim::et_copy_index.tensor")(
      context_, Span<EValue*>(stack));

  EXPECT_EQ(copy_to.sizes()[0], 1);
  EXPECT_EQ(copy_to.sizes()[1], 2);
  EXPECT_TENSOR_EQ(copy_to, tf.make({1, 2}, {3, 4}));

  values[1] = tf.make({2}, {5, 6});
  values[2] = EValue((int64_t)1);
  // Copy to the next index, 1.
  getOpsFn("executorch_prim::et_copy_index.tensor")(
      context_, Span<EValue*>(stack));

  EXPECT_EQ(copy_to.sizes()[0], 2);
  EXPECT_EQ(copy_to.sizes()[1], 2);
  EXPECT_TENSOR_EQ(copy_to, tf.make({2, 2}, {3, 4, 5, 6}));
}

TEST_F(RegisterPrimOpsTest, TestETCopyIndexMismatchShape) {
  int64_t index = 1;
  testing::TensorFactory<ScalarType::Int> tf;

  EValue values[3];
  EValue* stack[3];

  auto copy_to = tf.make({2, 3}, {1, 2, 3, 4, 5, 6});
  auto to_copy = tf.make({2}, {1, 2});

  values[0] = EValue(copy_to);
  values[1] = EValue(to_copy);
  values[2] = EValue(index);

  stack[0] = &values[0];
  stack[1] = &values[1];
  stack[2] = &values[2];

  // Try to copy and replace at index 1. This will fail because
  // copy_to.sizes[1:] and to_copy.sizes[:] don't match each other
  // which is a pre-requisite for this operator.
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      getOpsFn("executorch_prim::et_copy_index.tensor")(
          context_, Span<EValue*>(stack)));
}

TEST_F(RegisterPrimOpsTest, TestBooleanOps) {
  EValue values[3];
  double a = 3;
  double b = 4;
  bool out = false;
  values[0] = EValue(a);
  values[1] = EValue(b);
  values[2] = EValue(out);

  EValue* stack[3];
  for (size_t i = 0; i < 3; i++) {
    stack[i] = &values[i];
  }

  getOpsFn("executorch_prim::ge.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toBool(), false);

  getOpsFn("executorch_prim::gt.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toBool(), false);

  getOpsFn("executorch_prim::le.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toBool(), true);

  getOpsFn("executorch_prim::lt.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toBool(), true);

  getOpsFn("executorch_prim::eq.Scalar")(context_, Span<EValue*>(stack));
  EXPECT_EQ(stack[2]->toBool(), false);
}

TEST_F(RegisterPrimOpsTest, LocalScalarDenseReturnsCorrectValue) {
  testing::TensorFactory<ScalarType::Int> tf;

  Tensor self_tensor = tf.ones({1});
  const int64_t num_vals = 2;
  EValue values[num_vals];
  int64_t out = 0;
  values[0] = EValue(self_tensor);
  values[1] = EValue(out);

  EValue* stack[num_vals];
  for (size_t i = 0; i < num_vals; i++) {
    stack[i] = &values[i];
  }

  getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack));

  int64_t expected = 1;
  EXPECT_EQ(stack[1]->toInt(), expected);
}

TEST_F(RegisterPrimOpsTest, NegScalarReturnsCorrectValue) {
  EValue values[2];

  // Test with float
  values[0] = EValue(5.0f);
  values[1] = EValue(0.0f);

  EValue* stack[2];
  for (size_t i = 0; i < 2; i++) {
    stack[i] = &values[i];
  }

  getOpsFn("executorch_prim::neg.Scalar")(context_, Span<EValue*>(stack));

  EXPECT_EQ(stack[1]->toDouble(), -5.0f);

  // Test with int
  int64_t a = 5;
  int64_t b = 0;
  values[0] = EValue(a);
  values[1] = EValue(b);

  getOpsFn("executorch_prim::neg.Scalar")(context_, Span<EValue*>(stack));

  EXPECT_EQ(stack[1]->toInt(), -5l);
}

TEST_F(RegisterPrimOpsTest, TestNegScalarWithTensorFails) {
  testing::TensorFactory<ScalarType::Int> tf;

  EValue values[2];

  auto tensor = tf.make({2, 3}, {1, 2, 3, 4, 5, 6});

  int64_t zero = 0;
  values[0] = EValue(tensor);
  values[1] = EValue(zero);

  EValue* stack[2];
  for (size_t i = 0; i < 2; i++) {
    stack[i] = &values[i];
  }

  // Try to negate a tensor, which should cause a runtime error.
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      getOpsFn("executorch_prim::neg.Scalar")(context_, Span<EValue*>(stack)));
}

TEST_F(RegisterPrimOpsTest, TestETView) {
  EXPECT_TRUE(hasOpsFn("executorch_prim::et_view.default"));

  testing::TensorFactory<ScalarType::Int> tf;

  // ***************************************************************************
  // Make self for tests
  // ***************************************************************************
  auto self = tf.make({3, 2}, {1, 2, 3, 4, 5, 6});
  auto self_evalue = EValue(self);

  // ***************************************************************************
  // Make size for tests
  // ***************************************************************************
  int64_t size[3] = {1, 3, -1};
  EValue size_as_evals[3] = {EValue(size[0]), EValue(size[1]), EValue(size[2])};
  EValue* size_wrapped_vals[3] = {
      &size_as_evals[0], &size_as_evals[1], &size_as_evals[2]};
  int64_t size_unwrapped_vals[3] = {0, 0, 0};
  BoxedEvalueList<int64_t> size_boxed_list(
      size_wrapped_vals, size_unwrapped_vals, 3);
  EValue size_int_list_evalue = EValue(&size_boxed_list);

  int64_t bad_size1[3] = {-1, 3, -1}; // two inferred dimensions
  EValue bad_size_as_evals1[3] = {
      EValue(bad_size1[0]), EValue(bad_size1[1]), EValue(bad_size1[2])};
  EValue* bad_size_wrapped_vals1[3] = {
      &bad_size_as_evals1[0], &bad_size_as_evals1[1], &bad_size_as_evals1[2]};
  int64_t bad_size_unwrapped_vals1[3] = {0, 0, 0};
  BoxedEvalueList<int64_t> bad_size_boxed_list1(
      bad_size_wrapped_vals1, bad_size_unwrapped_vals1, 3);
  EValue bad_size_int_list_evalue1 = EValue(&bad_size_boxed_list1);

  int64_t bad_size2[3] = {-2, -3, 1}; // negative size not supported
  EValue bad_size_as_evals2[3] = {
      EValue(bad_size2[0]), EValue(bad_size2[1]), EValue(bad_size2[2])};
  EValue* bad_size_wrapped_vals2[3] = {
      &bad_size_as_evals2[0], &bad_size_as_evals2[1], &bad_size_as_evals2[2]};
  int64_t bad_size_unwrapped_vals2[3] = {0, 0, 0};
  BoxedEvalueList<int64_t> bad_size_boxed_list2(
      bad_size_wrapped_vals2, bad_size_unwrapped_vals2, 3);
  EValue bad_size_int_list_evalue2 = EValue(&bad_size_boxed_list2);

  // ***************************************************************************
  // Make outs for tests
  // ***************************************************************************
  constexpr int N_GOOD_OUTS = 2;
  Tensor good_outs[N_GOOD_OUTS] = {
      tf.ones({1, 3, 2}), // correct size with nullptr
      tf.ones({1, 3, 2}), // correct size with self data_ptr
  };
  internal::reset_data_ptr(good_outs[0]);
  ET_CHECK(
      internal::set_tensor_data(
          good_outs[1], self.mutable_data_ptr(), good_outs[1].nbytes()) ==
      Error::Ok);
  EValue good_out_evalues[N_GOOD_OUTS] = {
      EValue(good_outs[0]), EValue(good_outs[1])};

  // bad outs expect death
  constexpr int N_BAD_OUTS = 2;
  Tensor bad_outs[N_BAD_OUTS] = {
      tf.ones({1, 3, 2, 1}), // wrong rank
      tf.ones({1, 3, 3}) // wrong size
  };
  EValue bad_out_evalues[N_BAD_OUTS] = {
      EValue(bad_outs[0]), EValue(bad_outs[1])};

  // ***************************************************************************
  // Run tests
  // ***************************************************************************

  constexpr int N_BAD_STACKS = N_BAD_OUTS + 2;
  EValue* bad_stacks[N_BAD_STACKS][3] = {
      // Bad out stacks
      {&self_evalue, &size_int_list_evalue, &bad_out_evalues[0]},
      {&self_evalue, &size_int_list_evalue, &bad_out_evalues[1]},
      // Bad size stacks
      {&self_evalue, &bad_size_int_list_evalue1, &good_out_evalues[0]},
      {&self_evalue, &bad_size_int_list_evalue2, &good_out_evalues[0]}};

  // Bad stacks expect death
  for (int i = 0; i < N_BAD_STACKS; i++) {
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::et_view.default")(
            context_, Span<EValue*>(bad_stacks[i])));
  }

  constexpr int N_GOOD_STACKS = N_GOOD_OUTS;
  EValue* good_out_stacks[N_GOOD_STACKS][3] = {
      {&self_evalue, &size_int_list_evalue, &good_out_evalues[0]},
      {&self_evalue, &size_int_list_evalue, &good_out_evalues[1]}};

  // Good outs expect no death and correct output
  for (int i = 0; i < N_GOOD_STACKS; i++) {
    getOpsFn("executorch_prim::et_view.default")(
        context_, Span<EValue*>(good_out_stacks[i]));
    EXPECT_TENSOR_EQ(good_outs[i], tf.make({1, 3, 2}, {1, 2, 3, 4, 5, 6}));
    EXPECT_EQ(good_outs[i].const_data_ptr(), self.const_data_ptr());
  }
}

TEST_F(RegisterPrimOpsTest, TestETViewDynamic) {
  testing::TensorFactory<ScalarType::Int> tf;

  auto self = tf.make({3, 1}, {1, 2, 3});
  auto self_evalue = EValue(self);

  int64_t size[3] = {1, 3, -1}; // inferred size should be {1, 3, 1}
  // Construct the size as an EValue int_list
  EValue size_as_evals[3] = {EValue(size[0]), EValue(size[1]), EValue(size[2])};
  EValue* size_wrapped_vals[3] = {
      &size_as_evals[0], &size_as_evals[1], &size_as_evals[2]};
  int64_t size_unwrapped_vals[3] = {0, 0, 0};
  BoxedEvalueList<int64_t> size_boxed_list_2(
      size_wrapped_vals, size_unwrapped_vals, 3);
  EValue size_int_list_evalue = EValue(&size_boxed_list_2);

#ifdef USE_ATEN_LIB
  // ATen mode tensors don't need dynamism specification.
  auto out = tf.make({3, 2, 1}, {0, 0, 0, 0, 0, 0});
#else
  auto out = tf.make(
      {3, 2, 1}, {0, 0, 0, 0, 0, 0}, {}, TensorShapeDynamism::DYNAMIC_BOUND);
#endif

  internal::reset_data_ptr(out);
  EValue out_evalue = EValue(out);

  EValue* stack[3] = {&self_evalue, &size_int_list_evalue, &out_evalue};

  getOpsFn("executorch_prim::et_view.default")(context_, Span<EValue*>(stack));

  EXPECT_TENSOR_EQ(out, tf.make({1, 3, 1}, {1, 2, 3}));
  EXPECT_EQ(out.const_data_ptr(), self.const_data_ptr());
}

TEST_F(RegisterPrimOpsTest, TestETViewEmpty) {
  testing::TensorFactory<ScalarType::Int> tf;

  auto self = tf.make({3, 1, 0}, {});
  auto self_evalue = EValue(self);
  EXPECT_EQ(self.const_data_ptr(), nullptr); // empty tensor has null data

  // Construct the sizes
  int64_t size[3] = {3, 1, -1};
  EValue size_as_evals[3] = {EValue(size[0]), EValue(size[1]), EValue(size[2])};
  EValue* size_wrapped_vals[3] = {
      &size_as_evals[0], &size_as_evals[1], &size_as_evals[2]};
  int64_t size_unwrapped_vals[3] = {0, 0, 0};
  BoxedEvalueList<int64_t> size_boxed_list_3(
      size_wrapped_vals, size_unwrapped_vals, 3);
  EValue size_int_list_evalue = EValue(&size_boxed_list_3);

  int64_t bad_size[3] = {0, 1, -1}; // bad size: cannot infer with 0
  EValue bad_size_as_evals[3] = {
      EValue(bad_size[0]), EValue(bad_size[1]), EValue(bad_size[2])};
  EValue* bad_size_wrapped_vals[3] = {
      &bad_size_as_evals[0], &bad_size_as_evals[1], &bad_size_as_evals[2]};
  int64_t bad_size_unwrapped_vals[3] = {0, 0, 0};
  BoxedEvalueList<int64_t> bad_size_boxed_list(
      bad_size_wrapped_vals, bad_size_unwrapped_vals, 3);
  EValue bad_size_int_list_evalue = EValue(&bad_size_boxed_list);

  auto out = tf.make({3, 1, 0}, {}, {});
  EValue out_evalue = EValue(out);
  EXPECT_EQ(out.const_data_ptr(), nullptr);

  // good size test
  EValue* stack[3] = {&self_evalue, &size_int_list_evalue, &out_evalue};
  getOpsFn("executorch_prim::et_view.default")(context_, Span<EValue*>(stack));
  EXPECT_TENSOR_EQ(out, tf.make({3, 1, 0}, {}));
  EXPECT_EQ(out.const_data_ptr(), self.const_data_ptr());

  // bad size test
  EValue* bad_stack[3] = {&self_evalue, &bad_size_int_list_evalue, &out_evalue};
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      getOpsFn("executorch_prim::et_view.default")(
          context_, Span<EValue*>(bad_stack)));
}

TEST_F(RegisterPrimOpsTest, TestCeil) {
  std::array<double, 10> inputs = {
      0.0, 0.25, 0.5, 0.75, 1.0, 1.75, -0.5, -1.0, -1.5, 9.999999};
  std::array<int64_t, 10> expected = {0, 1, 1, 1, 1, 2, 0, -1, -1, 10};

  for (auto i = 0; i < inputs.size(); i++) {
    EValue values[2];
    values[0] = EValue(inputs[i]);
    values[1] = EValue(0.0);

    EValue* stack[2];
    for (size_t j = 0; j < 2; j++) {
      stack[j] = &values[j];
    }

    getOpsFn("executorch_prim::ceil.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(stack[1]->toInt(), expected[i]);
  }
}

TEST_F(RegisterPrimOpsTest, TestFloor) {
  constexpr double kMinInt64 =
      static_cast<double>(std::numeric_limits<int64_t>::min());
  const double kLargestValidDouble = std::nextafter(-kMinInt64, 0.0);

  const std::pair<double, int64_t> double_cases[] = {
      {0.0, 0},
      {-0.0, 0},
      {0.25, 0},
      {0.5, 0},
      {0.75, 0},
      {1.0, 1},
      {1.75, 1},
      {-std::numeric_limits<double>::denorm_min(), -1},
      {-0.001, -1},
      {-0.5, -1},
      {-1.0, -1},
      {-1.5, -2},
      {-2.5, -3},
      {9.999999, 9},
      {kMinInt64, std::numeric_limits<int64_t>::min()},
      {kLargestValidDouble, int64_t(9223372036854774784LL)},
  };
  for (const auto& [in, expected] : double_cases) {
    EValue values[2] = {EValue(in), EValue(int64_t(-999))};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("executorch_prim::floor.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(context_.failure_state(), Error::Ok) << "input=" << in;
    EXPECT_EQ(stack[1]->toInt(), expected) << "input=" << in;
  }

  for (int64_t v :
       {int64_t(0),
        int64_t(7),
        int64_t(-3),
        std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::max()}) {
    EValue values[2] = {EValue(v), EValue(int64_t(-999))};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("executorch_prim::floor.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(context_.failure_state(), Error::Ok) << "input=" << v;
    EXPECT_EQ(stack[1]->toInt(), v);
  }

  const std::pair<bool, int64_t> bool_cases[] = {{false, 0}, {true, 1}};
  for (const auto& [in, expected] : bool_cases) {
    EValue values[2] = {EValue(in), EValue()};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("executorch_prim::floor.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(context_.failure_state(), Error::Ok) << "input=" << in;
    EXPECT_TRUE(stack[1]->isInt()) << "input=" << in;
    EXPECT_EQ(stack[1]->toInt(), expected) << "input=" << in;
  }
}

TEST_F(RegisterPrimOpsTest, TestFloorInvalidInputs) {
  constexpr double kMinInt64 =
      static_cast<double>(std::numeric_limits<int64_t>::min());
  const double bad_doubles[] = {
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      -kMinInt64,
      std::nextafter(kMinInt64, -std::numeric_limits<double>::infinity()),
  };
  for (double bad : bad_doubles) {
    context_ = KernelRuntimeContext();
    EValue values[2] = {EValue(bad), EValue(int64_t(42))};
    EValue* stack[2] = {&values[0], &values[1]};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::floor.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidArgument)
        << "input=" << bad;
    ASSERT_TRUE(values[1].isInt());
    EXPECT_EQ(values[1].toInt(), 42);
  }

  context_ = KernelRuntimeContext();
  EValue values[2] = {EValue(), EValue(int64_t(42))};
  EValue* stack[2] = {&values[0], &values[1]};
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      getOpsFn("executorch_prim::floor.Scalar")(
          context_, Span<EValue*>(stack)));
  EXPECT_EQ(context_.failure_state(), Error::InvalidType);
  ASSERT_TRUE(values[1].isInt());
  EXPECT_EQ(values[1].toInt(), 42);
}

TEST_F(RegisterPrimOpsTest, TestPow) {
  struct IntPowCase {
    int64_t base;
    int64_t exp;
    int64_t expected;
  };
  const IntPowCase int_cases[] = {
      {0, 0, 1},
      {0, 5, 0},
      {1, 0, 1},
      {1, std::numeric_limits<int64_t>::max(), 1},
      {-1, 0, 1},
      {-1, std::numeric_limits<int64_t>::max(), -1},
      {-1, std::numeric_limits<int64_t>::max() - 1, 1},
      {2, 0, 1},
      {2, 10, 1024},
      {2, 62, int64_t(1) << 62},
      {-2, 62, int64_t(1) << 62},
      {-2, 63, std::numeric_limits<int64_t>::min()},
      {3, 34, int64_t(16677181699666569LL)},
      {std::numeric_limits<int64_t>::min(), 0, 1},
      {std::numeric_limits<int64_t>::min(),
       1,
       std::numeric_limits<int64_t>::min()},
  };
  for (const auto& c : int_cases) {
    EValue values[3] = {EValue(c.base), EValue(c.exp), EValue(int64_t(-999))};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    getOpsFn("executorch_prim::pow.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(context_.failure_state(), Error::Ok)
        << "base=" << c.base << " exp=" << c.exp;
    EXPECT_TRUE(stack[2]->isInt()) << "base=" << c.base << " exp=" << c.exp;
    EXPECT_EQ(stack[2]->toInt(), c.expected)
        << "base=" << c.base << " exp=" << c.exp;
  }

  // Negative integer exponent and double operands return Double.
  {
    EValue values[3] = {EValue(int64_t(2)), EValue(int64_t(-2)), EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    getOpsFn("executorch_prim::pow.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(context_.failure_state(), Error::Ok);
    EXPECT_TRUE(stack[2]->isDouble());
    EXPECT_DOUBLE_EQ(stack[2]->toDouble(), 0.25);
  }
  {
    EValue values[3] = {EValue(9.0), EValue(0.5), EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    getOpsFn("executorch_prim::pow.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(context_.failure_state(), Error::Ok);
    EXPECT_TRUE(stack[2]->isDouble());
    EXPECT_DOUBLE_EQ(stack[2]->toDouble(), 3.0);
  }
  {
    EValue values[3] = {EValue(int64_t(4)), EValue(0.5), EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    getOpsFn("executorch_prim::pow.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(context_.failure_state(), Error::Ok);
    EXPECT_TRUE(stack[2]->isDouble());
    EXPECT_DOUBLE_EQ(stack[2]->toDouble(), 2.0);
  }
  {
    EValue values[3] = {EValue(2.5), EValue(int64_t(2)), EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    getOpsFn("executorch_prim::pow.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(context_.failure_state(), Error::Ok);
    EXPECT_TRUE(stack[2]->isDouble());
    EXPECT_DOUBLE_EQ(stack[2]->toDouble(), 6.25);
  }
}

TEST_F(RegisterPrimOpsTest, TestPowInvalidInputs) {
  // Integer overflows.
  const std::pair<int64_t, int64_t> overflow_cases[] = {
      {2, 63},
      {2, 64},
      {3, 40},
      {std::numeric_limits<int64_t>::max(), 2},
      {std::numeric_limits<int64_t>::min(), 2},
      {-1000000000LL, 3},
  };
  for (const auto& [base, exp] : overflow_cases) {
    context_ = KernelRuntimeContext();
    EValue values[3] = {EValue(base), EValue(exp), EValue(int64_t(0))};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::pow.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidArgument)
        << "base=" << base << " exp=" << exp;
  }

  // Zero raised to negative power in both int and float paths.
  const std::pair<EValue, EValue> zero_neg_cases[] = {
      {EValue(int64_t(0)), EValue(int64_t(-1))},
      {EValue(0.0), EValue(-1.0)},
      {EValue(-0.0), EValue(-0.5)},
      {EValue(0.0), EValue(int64_t(-1))},
      {EValue(int64_t(0)), EValue(-1.0)},
  };
  for (const auto& [base_val, exp_val] : zero_neg_cases) {
    context_ = KernelRuntimeContext();
    EValue values[3] = {base_val, exp_val, EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::pow.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidArgument);
  }

  // Non-finite double results return InvalidArgument.
  const std::pair<EValue, EValue> non_finite_cases[] = {
      {EValue(1e200), EValue(2.0)},
      {EValue(-1.0), EValue(0.5)},
  };
  for (const auto& [base_val, exp_val] : non_finite_cases) {
    context_ = KernelRuntimeContext();
    EValue values[3] = {base_val, exp_val, EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::pow.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidArgument);
  }

  // Unsupported operand tags (including bool) return InvalidType without
  // aborting.
  const std::pair<EValue, EValue> bad_type_cases[] = {
      {EValue(), EValue(int64_t(2))},
      {EValue(int64_t(2)), EValue()},
      {EValue(), EValue(2.0)},
      {EValue(2.0), EValue()},
      {EValue(true), EValue(int64_t(2))},
      {EValue(int64_t(2)), EValue(false)},
      {EValue(true), EValue(2.0)},
      {EValue(2.0), EValue(false)},
  };
  for (const auto& [base_val, exp_val] : bad_type_cases) {
    context_ = KernelRuntimeContext();
    EValue values[3] = {base_val, exp_val, EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::pow.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidType);
  }
}

TEST_F(RegisterPrimOpsTest, TestRound) {
  // Note that Python uses round-to-even for halfway values.
  std::array<double, 10> inputs = {
      0.0, 0.25, 0.5, 0.75, 1.0, 1.5, -0.5, -1.0, -1.5, 9.999999};
  std::array<int64_t, 10> expected = {0, 0, 0, 1, 1, 2, 0, -1, -2, 10};

  for (auto i = 0; i < inputs.size(); i++) {
    EValue values[2];
    values[0] = EValue(inputs[i]);
    values[1] = EValue(0.0);

    EValue* stack[2];
    for (size_t j = 0; j < 2; j++) {
      stack[j] = &values[j];
    }

    getOpsFn("executorch_prim::round.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(stack[1]->toInt(), expected[i]);
  }
}

TEST_F(RegisterPrimOpsTest, TestTrunc) {
  std::array<double, 10> inputs = {
      0.0, 0.25, 0.5, 0.75, 1.0, 1.75, -0.5, -1.0, -1.5, 9.999999};
  std::array<int64_t, 10> expected = {0, 0, 0, 0, 1, 1, 0, -1, -1, 9};

  for (auto i = 0; i < inputs.size(); i++) {
    EValue values[2];
    values[0] = EValue(inputs[i]);
    values[1] = EValue(0.0);

    EValue* stack[2];
    for (size_t j = 0; j < 2; j++) {
      stack[j] = &values[j];
    }

    getOpsFn("executorch_prim::trunc.Scalar")(context_, Span<EValue*>(stack));
    EXPECT_EQ(stack[1]->toInt(), expected[i]);
  }
}

// Test that each prim op returns InvalidProgram error when given a stack that's
// one element shorter than expected
TEST_F(RegisterPrimOpsTest, TestInvalidProgramErrorOnShortStack) {
  // Test aten::sym_size.int with a stack of size 2 (missing output)
  {
    testing::TensorFactory<ScalarType::Int> tf;
    Tensor self_tensor = tf.ones({3, 5});
    EValue values[2];
    int64_t dim = 1;
    values[0] = EValue(self_tensor);
    values[1] = EValue(dim);

    EValue* stack[2];
    for (size_t i = 0; i < 2; i++) {
      stack[i] = &values[i];
    }

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("aten::sym_size.int")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), torch::executor::Error::InvalidProgram);
  }

  // Test aten::sym_numel with a stack of size 1 (missing output)
  {
    testing::TensorFactory<ScalarType::Int> tf;
    Tensor self_tensor = tf.ones({3, 5});
    EValue values[1];
    values[0] = EValue(self_tensor);

    EValue* stack[1];
    stack[0] = &values[0];

    ET_EXPECT_KERNEL_FAILURE(
        context_, getOpsFn("aten::sym_numel")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), torch::executor::Error::InvalidProgram);
  }

  // Test executorch_prim::sym_max.Scalar with a stack of size 2 (missing
  // output)
  {
    EValue values[2];
    int64_t a = 5;
    int64_t b = 3;
    values[0] = EValue(a);
    values[1] = EValue(b);

    EValue* stack[2];
    for (size_t i = 0; i < 2; i++) {
      stack[i] = &values[i];
    }

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::sym_max.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }

  // Test executorch_prim::sym_min.Scalar with a stack of size 2 (missing
  // output)
  {
    EValue values[2];
    int64_t a = 5;
    int64_t b = 3;
    values[0] = EValue(a);
    values[1] = EValue(b);

    EValue* stack[2];
    for (size_t i = 0; i < 2; i++) {
      stack[i] = &values[i];
    }

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::sym_min.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }

  // Test algebra ops with a stack of size 2 (missing output)
  {
    EValue values[2];
    int64_t a = 3;
    int64_t b = 4;
    values[0] = EValue(a);
    values[1] = EValue(b);

    EValue* stack[2];
    for (size_t i = 0; i < 2; i++) {
      stack[i] = &values[i];
    }

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::add.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::sub.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::mul.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::floordiv.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::floordiv.int")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::truediv.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::pow.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::mod.int")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::mod.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }

  // Test executorch_prim::sym_float.Scalar with a stack of size 1 (missing
  // output)
  {
    EValue values[1];
    int64_t a = 3;
    values[0] = EValue(a);

    EValue* stack[1];
    stack[0] = &values[0];

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::sym_float.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }

  // Test boolean ops with a stack of size 2 (missing output)
  {
    EValue values[2];
    double a = 3;
    double b = 4;
    values[0] = EValue(a);
    values[1] = EValue(b);

    EValue* stack[2];
    for (size_t i = 0; i < 2; i++) {
      stack[i] = &values[i];
    }

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::ge.Scalar")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::gt.Scalar")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::le.Scalar")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::lt.Scalar")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::eq.Scalar")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }

  // Test aten::_local_scalar_dense with a stack of size 1 (missing output)
  {
    testing::TensorFactory<ScalarType::Int> tf;
    Tensor self_tensor = tf.ones({1});
    EValue values[1];
    values[0] = EValue(self_tensor);

    EValue* stack[1];
    stack[0] = &values[0];

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }

  // Test executorch_prim::neg.Scalar with a stack of size 1 (missing output)
  {
    EValue values[1];
    values[0] = EValue(5.0f);

    EValue* stack[1];
    stack[0] = &values[0];

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::neg.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }

  // Test executorch_prim::et_copy_index.tensor with a stack of size 2 (missing
  // index)
  {
    testing::TensorFactory<ScalarType::Int> tf;
    auto copy_to = tf.make({2, 2}, {0, 0, 0, 0});
    auto to_copy = tf.make({2}, {3, 4});

    EValue values[2];
    values[0] = EValue(copy_to);
    values[1] = EValue(to_copy);

    EValue* stack[2];
    stack[0] = &values[0];
    stack[1] = &values[1];

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::et_copy_index.tensor")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }

  // Test executorch_prim::et_view.default with a stack of size 2 (missing
  // output)
  {
    testing::TensorFactory<ScalarType::Int> tf;
    auto self = tf.make({3, 2}, {1, 2, 3, 4, 5, 6});
    auto self_evalue = EValue(self);

    int64_t size[3] = {1, 3, -1};
    EValue size_as_evals[3] = {
        EValue(size[0]), EValue(size[1]), EValue(size[2])};
    EValue* size_wrapped_vals[3] = {
        &size_as_evals[0], &size_as_evals[1], &size_as_evals[2]};
    int64_t size_unwrapped_vals[3] = {0, 0, 0};
    BoxedEvalueList<int64_t> size_boxed_list_4(
        size_wrapped_vals, size_unwrapped_vals, 3);
    EValue size_int_list_evalue = EValue(&size_boxed_list_4);

    EValue* stack[2] = {&self_evalue, &size_int_list_evalue};

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::et_view.default")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }

  // Test ceil, floor, round, trunc with a stack of size 1 (missing output)
  {
    EValue values[1];
    values[0] = EValue(5.5);

    EValue* stack[1];
    stack[0] = &values[0];

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::ceil.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    context_ = KernelRuntimeContext();
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::floor.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::round.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);

    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::trunc.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidProgram);
  }
}

TEST_F(RegisterPrimOpsTest, TestBinaryScalarMixedTypesAndErrors) {
  auto run_bin = [&](const char* op, EValue a, EValue b) {
    context_ = KernelRuntimeContext();
    EValue values[3] = {std::move(a), std::move(b), EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    getOpsFn(op)(context_, Span<EValue*>(stack));
    return values[2];
  };

  // Mixed int/double and double/double arithmetic.
  struct ArithExpect {
    const char* op;
    double dd;
    double id;
    double di;
  };
  const ArithExpect arith_cases[] = {
      {"executorch_prim::add.Scalar", 5.5, 5.5, 5.5},
      {"executorch_prim::sub.Scalar", -0.5, 0.5, -0.5},
      {"executorch_prim::mul.Scalar", 7.5, 7.5, 7.5},
      {"executorch_prim::truediv.Scalar", 2.5 / 3.0, 3.0 / 2.5, 2.5 / 3.0},
  };
  for (const auto& c : arith_cases) {
    EValue dd = run_bin(c.op, EValue(2.5), EValue(3.0));
    ASSERT_EQ(context_.failure_state(), Error::Ok) << c.op;
    ASSERT_TRUE(dd.isDouble()) << c.op;
    EXPECT_DOUBLE_EQ(dd.toDouble(), c.dd) << c.op;

    EValue id = run_bin(c.op, EValue(int64_t(3)), EValue(2.5));
    ASSERT_EQ(context_.failure_state(), Error::Ok) << c.op;
    ASSERT_TRUE(id.isDouble()) << c.op;
    EXPECT_DOUBLE_EQ(id.toDouble(), c.id) << c.op;

    EValue di = run_bin(c.op, EValue(2.5), EValue(int64_t(3)));
    ASSERT_EQ(context_.failure_state(), Error::Ok) << c.op;
    ASSERT_TRUE(di.isDouble()) << c.op;
    EXPECT_DOUBLE_EQ(di.toDouble(), c.di) << c.op;
  }

  // Int (including > 2^53 where double loses precision), mixed int/double,
  // bool/bool, and NaN comparisons.
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  constexpr int64_t kTwo53 = int64_t(1) << 53;
  struct CmpCase {
    const char* op;
    EValue a;
    EValue b;
    bool expected;
  };
  const CmpCase cmp_cases[] = {
      {"executorch_prim::eq.Scalar",
       EValue(int64_t(2)),
       EValue(int64_t(5)),
       false},
      {"executorch_prim::eq.Scalar",
       EValue(int64_t(5)),
       EValue(int64_t(5)),
       true},
      {"executorch_prim::eq.Scalar", EValue(kTwo53), EValue(kTwo53 + 1), false},
      {"executorch_prim::eq.Scalar", EValue(false), EValue(true), false},
      {"executorch_prim::eq.Scalar", EValue(false), EValue(false), true},
      {"executorch_prim::eq.Scalar", EValue(int64_t(4)), EValue(4.0), true},
      {"executorch_prim::eq.Scalar", EValue(3.5), EValue(int64_t(4)), false},
      {"executorch_prim::eq.Scalar", EValue(qnan), EValue(qnan), false},
      {"executorch_prim::gt.Scalar",
       EValue(int64_t(2)),
       EValue(int64_t(5)),
       false},
      {"executorch_prim::gt.Scalar",
       EValue(int64_t(5)),
       EValue(int64_t(5)),
       false},
      {"executorch_prim::gt.Scalar",
       EValue(int64_t(5)),
       EValue(int64_t(2)),
       true},
      {"executorch_prim::gt.Scalar", EValue(false), EValue(true), false},
      {"executorch_prim::gt.Scalar", EValue(true), EValue(false), true},
      {"executorch_prim::gt.Scalar", EValue(int64_t(4)), EValue(3.5), true},
      {"executorch_prim::gt.Scalar", EValue(qnan), EValue(qnan), false},
      {"executorch_prim::lt.Scalar",
       EValue(int64_t(2)),
       EValue(int64_t(5)),
       true},
      {"executorch_prim::lt.Scalar",
       EValue(int64_t(5)),
       EValue(int64_t(5)),
       false},
      {"executorch_prim::lt.Scalar", EValue(kTwo53), EValue(kTwo53 + 1), true},
      {"executorch_prim::lt.Scalar", EValue(false), EValue(true), true},
      {"executorch_prim::lt.Scalar", EValue(true), EValue(false), false},
      {"executorch_prim::lt.Scalar", EValue(3.5), EValue(int64_t(4)), true},
      {"executorch_prim::lt.Scalar", EValue(qnan), EValue(qnan), false},
      {"executorch_prim::ge.Scalar",
       EValue(int64_t(2)),
       EValue(int64_t(5)),
       false},
      {"executorch_prim::ge.Scalar",
       EValue(int64_t(5)),
       EValue(int64_t(5)),
       true},
      {"executorch_prim::ge.Scalar",
       EValue(int64_t(5)),
       EValue(int64_t(2)),
       true},
      {"executorch_prim::ge.Scalar", EValue(false), EValue(true), false},
      {"executorch_prim::ge.Scalar", EValue(true), EValue(false), true},
      {"executorch_prim::ge.Scalar", EValue(int64_t(4)), EValue(4.0), true},
      {"executorch_prim::ge.Scalar", EValue(int64_t(4)), EValue(3.5), true},
      {"executorch_prim::ge.Scalar", EValue(qnan), EValue(qnan), false},
      {"executorch_prim::le.Scalar",
       EValue(int64_t(2)),
       EValue(int64_t(5)),
       true},
      {"executorch_prim::le.Scalar",
       EValue(int64_t(5)),
       EValue(int64_t(5)),
       true},
      {"executorch_prim::le.Scalar",
       EValue(int64_t(5)),
       EValue(int64_t(2)),
       false},
      {"executorch_prim::le.Scalar", EValue(false), EValue(true), true},
      {"executorch_prim::le.Scalar", EValue(true), EValue(false), false},
      {"executorch_prim::le.Scalar", EValue(int64_t(4)), EValue(4.0), true},
      {"executorch_prim::le.Scalar", EValue(3.5), EValue(int64_t(4)), true},
      {"executorch_prim::le.Scalar", EValue(qnan), EValue(qnan), false},
  };
  for (const auto& c : cmp_cases) {
    EValue res = run_bin(c.op, c.a, c.b);
    ASSERT_EQ(context_.failure_state(), Error::Ok) << c.op;
    ASSERT_TRUE(res.isBool()) << c.op;
    EXPECT_EQ(res.toBool(), c.expected) << c.op;
  }

  // Invalid type combinations must set Error::InvalidType.
  const std::pair<EValue, EValue> bad_arith_pairs[] = {
      {EValue(true), EValue(false)},
      {EValue(true), EValue(int64_t(1))},
      {EValue(int64_t(1)), EValue(true)},
      {EValue(1.5), EValue(true)},
      {EValue(true), EValue(1.5)},
      {EValue(), EValue(int64_t(1))},
      {EValue(int64_t(1)), EValue()},
  };
  for (const char* op :
       {"executorch_prim::add.Scalar",
        "executorch_prim::sub.Scalar",
        "executorch_prim::mul.Scalar",
        "executorch_prim::truediv.Scalar",
        "executorch_prim::floordiv.Scalar",
        "executorch_prim::mod.Scalar"}) {
    for (const auto& [a, b] : bad_arith_pairs) {
      context_ = KernelRuntimeContext();
      EValue values[3] = {a, b, EValue()};
      EValue* stack[3] = {&values[0], &values[1], &values[2]};
      ET_EXPECT_KERNEL_FAILURE(
          context_, getOpsFn(op)(context_, Span<EValue*>(stack)));
      EXPECT_EQ(context_.failure_state(), Error::InvalidType) << op;
    }
  }
  const std::pair<EValue, EValue> bad_cmp_pairs[] = {
      {EValue(int64_t(1)), EValue(true)},
      {EValue(true), EValue(int64_t(1))},
      {EValue(1.5), EValue(true)},
      {EValue(true), EValue(1.5)},
      {EValue(), EValue(true)},
      {EValue(true), EValue()},
  };
  for (const char* op :
       {"executorch_prim::eq.Scalar",
        "executorch_prim::gt.Scalar",
        "executorch_prim::lt.Scalar",
        "executorch_prim::ge.Scalar",
        "executorch_prim::le.Scalar"}) {
    for (const auto& [a, b] : bad_cmp_pairs) {
      context_ = KernelRuntimeContext();
      EValue values[3] = {a, b, EValue()};
      EValue* stack[3] = {&values[0], &values[1], &values[2]};
      ET_EXPECT_KERNEL_FAILURE(
          context_, getOpsFn(op)(context_, Span<EValue*>(stack)));
      EXPECT_EQ(context_.failure_state(), Error::InvalidType) << op;
    }
  }
}

TEST_F(RegisterPrimOpsTest, TestFloordivScalarDoubleAndMixed) {
  auto run_fdiv = [&](EValue a, EValue b) {
    context_ = KernelRuntimeContext();
    EValue values[3] = {std::move(a), std::move(b), EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    getOpsFn("executorch_prim::floordiv.Scalar")(
        context_, Span<EValue*>(stack));
    EXPECT_EQ(context_.failure_state(), Error::Ok);
    EXPECT_TRUE(values[2].isDouble());
    if (context_.failure_state() != Error::Ok || !values[2].isDouble()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return values[2].toDouble();
  };

  EXPECT_DOUBLE_EQ(run_fdiv(EValue(7.0), EValue(2.0)), 3.0);
  EXPECT_DOUBLE_EQ(run_fdiv(EValue(-7.0), EValue(2.0)), -4.0);
  EXPECT_DOUBLE_EQ(run_fdiv(EValue(int64_t(-7)), EValue(2.0)), -4.0);
  EXPECT_DOUBLE_EQ(run_fdiv(EValue(7.0), EValue(int64_t(-2))), -4.0);
  EXPECT_TRUE(std::isinf(run_fdiv(EValue(1.0), EValue(0.0))));
  EXPECT_GT(run_fdiv(EValue(1.0), EValue(0.0)), 0.0);
  EXPECT_TRUE(std::isinf(run_fdiv(EValue(-1.0), EValue(0.0))));
  EXPECT_LT(run_fdiv(EValue(-1.0), EValue(0.0)), 0.0);
}

TEST_F(RegisterPrimOpsTest, LocalScalarDenseDtypesAndErrors) {
  {
    context_ = KernelRuntimeContext();
    testing::TensorFactory<ScalarType::Bool> tf;
    Tensor t = tf.make({1}, {true});
    EValue values[2] = {EValue(t), EValue()};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack));
    ASSERT_EQ(context_.failure_state(), Error::Ok);
    ASSERT_TRUE(values[1].isBool());
    EXPECT_EQ(values[1].toBool(), true);
  }
  {
    context_ = KernelRuntimeContext();
    testing::TensorFactory<ScalarType::Float> tf;
    Tensor t = tf.make({1}, {3.5f});
    EValue values[2] = {EValue(t), EValue()};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack));
    ASSERT_EQ(context_.failure_state(), Error::Ok);
    ASSERT_TRUE(values[1].isDouble());
    EXPECT_DOUBLE_EQ(values[1].toDouble(), 3.5);
  }
  {
    context_ = KernelRuntimeContext();
    testing::TensorFactory<ScalarType::Double> tf;
    Tensor t = tf.make({1}, {-6.25});
    EValue values[2] = {EValue(t), EValue()};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack));
    ASSERT_EQ(context_.failure_state(), Error::Ok);
    ASSERT_TRUE(values[1].isDouble());
    EXPECT_DOUBLE_EQ(values[1].toDouble(), -6.25);
  }
  {
    context_ = KernelRuntimeContext();
    testing::TensorFactory<ScalarType::Byte> tf;
    Tensor t = tf.make({1}, {200});
    EValue values[2] = {EValue(t), EValue()};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack));
    ASSERT_EQ(context_.failure_state(), Error::Ok);
    ASSERT_TRUE(values[1].isInt());
    EXPECT_EQ(values[1].toInt(), 200);
  }
  {
    context_ = KernelRuntimeContext();
    testing::TensorFactory<ScalarType::Char> tf;
    Tensor t = tf.make({1}, {-12});
    EValue values[2] = {EValue(t), EValue()};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack));
    ASSERT_EQ(context_.failure_state(), Error::Ok);
    ASSERT_TRUE(values[1].isInt());
    EXPECT_EQ(values[1].toInt(), -12);
  }
  {
    context_ = KernelRuntimeContext();
    testing::TensorFactory<ScalarType::Short> tf;
    Tensor t = tf.make({1}, {-1234});
    EValue values[2] = {EValue(t), EValue()};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack));
    ASSERT_EQ(context_.failure_state(), Error::Ok);
    ASSERT_TRUE(values[1].isInt());
    EXPECT_EQ(values[1].toInt(), -1234);
  }
  {
    context_ = KernelRuntimeContext();
    testing::TensorFactory<ScalarType::Long> tf;
    Tensor t = tf.make({1}, {int64_t(1) << 54});
    EValue values[2] = {EValue(t), EValue()};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack));
    ASSERT_EQ(context_.failure_state(), Error::Ok);
    ASSERT_TRUE(values[1].isInt());
    EXPECT_EQ(values[1].toInt(), int64_t(1) << 54);
  }
  {
    // Empty tensor must fail with InvalidArgument without clobbering output.
    context_ = KernelRuntimeContext();
    testing::TensorFactory<ScalarType::Int> tf;
    Tensor t = tf.make({0}, {});
    EValue values[2] = {EValue(t), EValue(int64_t(42))};
    EValue* stack[2] = {&values[0], &values[1]};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidArgument);
    ASSERT_TRUE(values[1].isInt());
    EXPECT_EQ(values[1].toInt(), 42);
  }
  {
    // Unhandled dtype (Half) must fail without clobbering output EValue.
    context_ = KernelRuntimeContext();
    testing::TensorFactory<ScalarType::Half> tf;
    Tensor t = tf.ones({1});
    EValue values[2] = {EValue(t), EValue(int64_t(42))};
    EValue* stack[2] = {&values[0], &values[1]};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("aten::_local_scalar_dense")(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidArgument);
    ASSERT_TRUE(values[1].isInt());
    EXPECT_EQ(values[1].toInt(), 42);
  }
}

TEST_F(RegisterPrimOpsTest, TestUnaryAndSymOpInvalidTypes) {
  for (const char* op :
       {"executorch_prim::ceil.Scalar",
        "executorch_prim::round.Scalar",
        "executorch_prim::trunc.Scalar",
        "executorch_prim::sym_not.Scalar"}) {
    context_ = KernelRuntimeContext();
    EValue values[2] = {EValue(int64_t(1)), EValue(int64_t(42))};
    EValue* stack[2] = {&values[0], &values[1]};
    ET_EXPECT_KERNEL_FAILURE(
        context_, getOpsFn(op)(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidType) << op;
    ASSERT_TRUE(values[1].isInt()) << op;
    EXPECT_EQ(values[1].toInt(), 42) << op;
  }
  for (const char* op :
       {"executorch_prim::sym_float.Scalar",
        "executorch_prim::sym_int.Scalar"}) {
    context_ = KernelRuntimeContext();
    EValue values[2] = {EValue(), EValue(int64_t(42))};
    EValue* stack[2] = {&values[0], &values[1]};
    ET_EXPECT_KERNEL_FAILURE(
        context_, getOpsFn(op)(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidType) << op;
    ASSERT_TRUE(values[1].isInt()) << op;
    EXPECT_EQ(values[1].toInt(), 42) << op;
  }
  for (const char* op :
       {"executorch_prim::sym_max.Scalar", "executorch_prim::sym_min.Scalar"}) {
    context_ = KernelRuntimeContext();
    EValue values[3] = {EValue(1.5), EValue(2.5), EValue()};
    EValue* stack[3] = {&values[0], &values[1], &values[2]};
    ET_EXPECT_KERNEL_FAILURE(
        context_, getOpsFn(op)(context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidType) << op;
  }
  // sym_ite invalid condition and value types.
  {
    context_ = KernelRuntimeContext();
    EValue values[4] = {
        EValue(int64_t(1)), EValue(int64_t(2)), EValue(int64_t(3)), EValue()};
    EValue* stack[4] = {&values[0], &values[1], &values[2], &values[3]};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::sym_ite.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidType);
  }
  {
    context_ = KernelRuntimeContext();
    EValue values[4] = {EValue(true), EValue(), EValue(int64_t(3)), EValue()};
    EValue* stack[4] = {&values[0], &values[1], &values[2], &values[3]};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        getOpsFn("executorch_prim::sym_ite.Scalar")(
            context_, Span<EValue*>(stack)));
    EXPECT_EQ(context_.failure_state(), Error::InvalidType);
  }
}

TEST_F(RegisterPrimOpsTest, TestRoundScalarHalfToEvenBoundaries) {
  constexpr double kTwo52 = 4503599627370496.0; // 2^52
  const std::pair<double, int64_t> cases[] = {
      {0.5, 0},
      {-0.5, 0},
      {1.5, 2},
      {-1.5, -2},
      {2.5, 2},
      {-2.5, -2},
      {kTwo52 - 0.5, int64_t(1) << 52},
      {-(kTwo52 - 0.5), -(int64_t(1) << 52)},
      {kTwo52 - 1.5, (int64_t(1) << 52) - 2},
      {-(kTwo52 - 1.5), -((int64_t(1) << 52) - 2)},
      {kTwo52 + 1.0, (int64_t(1) << 52) + 1},
      {-(kTwo52 + 1.0), -((int64_t(1) << 52) + 1)},
  };
  for (const auto& [input, expected] : cases) {
    context_ = KernelRuntimeContext();
    EValue values[2] = {EValue(input), EValue(int64_t(0))};
    EValue* stack[2] = {&values[0], &values[1]};
    getOpsFn("executorch_prim::round.Scalar")(context_, Span<EValue*>(stack));
    ASSERT_EQ(context_.failure_state(), Error::Ok) << input;
    ASSERT_TRUE(values[1].isInt()) << input;
    EXPECT_EQ(values[1].toInt(), expected) << input;
  }
}

TEST_F(RegisterPrimOpsTest, TestScalarOutputOverwritesTensorSlot) {
  testing::TensorFactory<ScalarType::Int> tf;
  Tensor t = tf.ones({2, 2});
  EValue values[3] = {EValue(int64_t(3)), EValue(int64_t(4)), EValue(t)};
  EValue* stack[3] = {&values[0], &values[1], &values[2]};
  getOpsFn("executorch_prim::add.Scalar")(context_, Span<EValue*>(stack));
  ASSERT_EQ(context_.failure_state(), Error::Ok);
  ASSERT_TRUE(values[2].isInt());
  EXPECT_EQ(values[2].toInt(), 7);
}

} // namespace executor
} // namespace torch

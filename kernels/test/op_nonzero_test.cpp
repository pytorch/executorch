/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h> // Declares the operator
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <gtest/gtest.h>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpNonzeroTest : public OperatorTest {
 protected:
  Tensor& op_nonzero_out(const Tensor& self, Tensor& out) {
    return torch::executor::aten::nonzero_outf(context_, self, out);
  }

  template <class CTYPE, executorch::aten::ScalarType DTYPE>
  void test_dtype() {
    TensorFactory<DTYPE> tf_input;
    TensorFactory<ScalarType::Long> tf_long;
    Tensor a = tf_input.make(
        /*sizes=*/{2, 2}, /*data=*/{CTYPE(2), CTYPE(0), CTYPE(2), CTYPE(4)});
    Tensor out = tf_long.zeros({3, 2});

    op_nonzero_out(a, out);
    // clang-format off
    EXPECT_TENSOR_EQ(out, tf_long.make({3, 2}, {0, 0,
                                                1, 0,
                                                1, 1}));
    // clang-format on
  }
};

TEST_F(OpNonzeroTest, AllDtypesSupported) {
#define TEST_ENTRY(ctype, dtype) test_dtype<ctype, ScalarType::dtype>();
  ET_FORALL_REALHBBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

#if !defined(USE_ATEN_LIB)
TEST_F(OpNonzeroTest, StaticShapeInconsistentSize) {
  TensorFactory<ScalarType::Float> tf_input;
  TensorFactory<ScalarType::Long> tf_long;
  // clang-format off
  Tensor a = tf_input.make(/*sizes=*/{2, 2}, /*data=*/{2, 0,
                                                       2, 4});
  // clang-format on
  // If we use static size here (by default), it won't work unless we know the
  // output size
  Tensor out =
      tf_long.zeros({4, 2}, torch::executor::TensorShapeDynamism::STATIC);

  ET_EXPECT_KERNEL_FAILURE(context_, op_nonzero_out(a, out));
}

TEST_F(OpNonzeroTest, DynamicShape) {
  TensorFactory<ScalarType::Float> tf_input;
  TensorFactory<ScalarType::Long> tf_long;
  // clang-format off
  Tensor a = tf_input.make(/*sizes=*/{2, 2}, /*data=*/{2, 0,
                                                       2, 4});
  // clang-format on
  Tensor out = tf_long.zeros(
      {4, 2}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);

  op_nonzero_out(a, out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf_long.make({3, 2}, {0, 0,
                                              1, 0,
                                              1, 1}));
  // clang-format on
}

TEST_F(OpNonzeroTest, DynamicShapeInsufficientBuffer) {
  TensorFactory<ScalarType::Float> tf_input;
  TensorFactory<ScalarType::Long> tf_long;
  // clang-format off
  Tensor a = tf_input.make(/*sizes=*/{2, 2}, /*data=*/{2, 0,
                                                       2, 4});
  // clang-format on
  Tensor out = tf_long.zeros(
      {2, 2}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);

  ET_EXPECT_KERNEL_FAILURE(context_, op_nonzero_out(a, out));
}

TEST_F(OpNonzeroTest, TensorsWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorImpl::SizesType in_sizes[2] = {2, 2};
  float in_data[4] = {0, 3, 0, 4};
  // Without strides, the data follows the dim order, as in Method, so in is
  // [[0, 0], [3, 4]].
  TensorImpl::DimOrderType dim_order[2] = {1, 0};
  TensorImpl in_impl(ScalarType::Float, 2, in_sizes, in_data, dim_order);
  TensorImpl::SizesType out_sizes[2] = {2, 2};
  int64_t out_data[4] = {};
  TensorImpl out_impl(ScalarType::Long, 2, out_sizes, out_data, dim_order);
  Tensor in(&in_impl);
  Tensor out(&out_impl);

  op_nonzero_out(in, out);
  // The indices (1, 0) and (1, 1), stored column by column.
  EXPECT_EQ(
      std::vector<int64_t>(out_data, out_data + 4),
      std::vector<int64_t>({1, 1, 0, 1}));
}

TEST_F(OpNonzeroTest, InputWithGapsInItsStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Long> tf_long;
  // in is [1, 1, 1], with its elements 2 apart and zeros in the gaps.
  TensorImpl::SizesType sizes[1] = {3};
  TensorImpl::DimOrderType dim_order[1] = {0};
  TensorImpl::StridesType strides[1] = {2};
  float data[5] = {1, 0, 1, 0, 1};
  TensorImpl in(ScalarType::Float, 1, sizes, data, dim_order, strides);
  Tensor out = tf_long.zeros(
      {3, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);

  op_nonzero_out(Tensor(&in), out);
  EXPECT_TENSOR_EQ(out, tf_long.make({3, 1}, {0, 1, 2}));
}
#endif

TEST_F(OpNonzeroTest, ColumnMajorOut) {
  TensorFactory<ScalarType::Float> tf_input;
  TensorFactory<ScalarType::Long> tf_long;
  // clang-format off
  Tensor a = tf_input.make(/*sizes=*/{2, 3}, /*data=*/{0, 1, 2,
                                                       3, 0, 0});
  // clang-format on
  Tensor out = tf_long.make_with_dimorder(
      {4, 2},
      std::vector<int64_t>(8, 0),
      /*dim_order=*/{1, 0},
      torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);

  op_nonzero_out(a, out);
  // The indices are (0, 1), (0, 2) and (1, 0), stored column by column.
  EXPECT_TENSOR_EQ(
      out,
      tf_long.make_with_dimorder(
          {3, 2}, {0, 0, 1, 1, 2, 0}, /*dim_order=*/{1, 0}));
}

TEST_F(OpNonzeroTest, ColumnMajorInput) {
  TensorFactory<ScalarType::Long> tf;
  // self is [[0, 1], [0, 2], [1, 0]], stored column by column like the result
  // of nonzero.
  Tensor self =
      tf.make_with_dimorder({3, 2}, {0, 0, 1, 1, 2, 0}, /*dim_order=*/{1, 0});
  Tensor out = tf.zeros({3, 2});
  op_nonzero_out(self, out);
  EXPECT_TENSOR_EQ(out, tf.make({3, 2}, {0, 1, 1, 1, 2, 0}));
}

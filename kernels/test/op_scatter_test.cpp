/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h> // Declares the operator
#include <executorch/kernels/test/ScalarOverflowTestMacros.h>
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/kernels/test/supported_features.h>
#include <executorch/kernels/test/supported_features_skip.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#include <gtest/gtest.h>
#include <cmath>

using namespace ::testing;
using executorch::aten::Scalar;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpScatterSrcOutTest : public OperatorTest {
 protected:
  Tensor& op_scatter_src_out(
      const Tensor& self,
      int64_t dim,
      const Tensor& index,
      const Tensor& src,
      Tensor& out) {
    return torch::executor::aten::scatter_outf(
        context_, self, dim, index, src, out);
  }

  // Common testing for the operator
  template <ScalarType DATA_DTYPE>
  void test_scatter_src_out() {
    TensorFactory<ScalarType::Long> tf_index;
    TensorFactory<DATA_DTYPE> tf_data;
    const std::vector<int32_t> sizes = {3, 5};
    // clang-format off
    Tensor src = tf_data.make(
      /*sizes=*/{2, 5},
      {
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10
      });
    // clang-format on
    Tensor in = tf_data.zeros(sizes);
    Tensor out = tf_data.zeros(sizes);
    // clang-format off
    Tensor index = tf_index.make(
      /*sizes=*/{2, 3},
      {
        0, 1, 2,
        0, 1, 2
      });
    // clang-format on

    // Valid input should give the expected output
    op_scatter_src_out(in, 0, index, src, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out, tf_data.make(
          sizes,
          {
            6, 0, 0, 0, 0,
            0, 7, 0, 0, 0,
            0, 0, 8, 0, 0
          }));
    // clang-format on

    // Valid input should give the expected output
    op_scatter_src_out(in, 1, index, src, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out, tf_data.make(sizes,
        {
          1, 2, 3, 0, 0,
          6, 7, 8, 0, 0,
          0, 0, 0, 0, 0
        }));

    src = tf_data.make(
        /*sizes=*/{2, 3, 3},
        {
          // [0, :, :]
          1,  2,  3,
          4,  5,  6,
          7,  8,  9,

          // [1, :, :]
          10, 11, 12,
          13, 14, 15,
          16, 17, 18
        });
    // clang-format on
    in = tf_data.ones(/*sizes=*/{2, 3, 3});
    out = tf_data.zeros(/*sizes=*/{2, 3, 3});
    // clang-format off
    index = tf_index.make(
      /*sizes=*/{1, 3, 2},
      {
        0, 1,
        1, 2,
        0, 2
      });
    // clang-format on

    op_scatter_src_out(in, 1, index, src, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out,
        tf_data.make(
            /*sizes=*/{2, 3, 3},
            {
              // [0, :, :]
              7, 1,  1,
              4, 2,  1,
              1, 8, 1,

              // [1, :, :]
              1, 1,  1,
              1, 1,  1,
              1, 1,  1
            }));
    // clang-format on

    out = tf_data.zeros(/*sizes=*/{2, 3, 3});
    op_scatter_src_out(in, 2, index, src, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out,
        tf_data.make(
            /*sizes=*/{2, 3, 3},
            {
              // [0, :, :]
              1, 2, 1,
              1, 4, 5,
              7, 1, 8,

              // [1, :, :]
              1, 1, 1,
              1, 1, 1,
              1, 1, 1
            }));
    // clang-format on
  }

  // Invalid dimensions
  template <ScalarType DATA_DTYPE>
  void test_scatter_src_out_invalid_dim() {
    TensorFactory<ScalarType::Long> tf_index;
    TensorFactory<DATA_DTYPE> tf_data;
    const std::vector<int32_t> sizes = {3, 5};
    // clang-format off
    Tensor src = tf_data.make(/*sizes=*/{2, 5},
      {
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10
      });
    Tensor index = tf_index.make(/*sizes=*/{2, 3},
      {
        0, 1, 2,
        0, 1, 2
      });
    // clang-format on
    Tensor self = tf_data.zeros(sizes);
    Tensor out = tf_data.zeros(sizes);

    // Invalid dim should die
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_src_out(self, -3, index, src, out));
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_src_out(self, 2, index, src, out));

    // Self, index and src hsould have same number of dimensions
    src = tf_data.zeros(/*sizes=*/{2, 2, 2});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_src_out(self, 0, index, src, out));

    src = tf_data.zeros(/*sizes=*/{5, 5});
    index = tf_index.zeros(/*sizes=*/{2, 2, 2});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_src_out(self, 0, index, src, out));

    // Size of dimension of index should be smaller than the size of that
    // dimension of src
    index = tf_index.zeros(/*sizes=*/{4, 6});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_src_out(self, 0, index, src, out));

    // Size of dimension of index should be smaller than the size of that
    // dimension of self if dimension != dim
    index = tf_index.zeros(/*sizes=*/{4, 5});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_src_out(self, 1, index, src, out));

    // Index out of bound for self in dim
    index = tf_index.make(/*sizes=*/{2, 3}, {0, 1, 3, 0, 1, 3});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_src_out(self, 0, index, src, out));
  }
};

class OpScatterValueOutTest : public OperatorTest {
 protected:
  Tensor& op_scatter_value_out(
      const Tensor& self,
      int64_t dim,
      const Tensor& index,
      const Scalar& value,
      Tensor& out) {
    return torch::executor::aten::scatter_outf(
        context_, self, dim, index, value, out);
  }

  // Common testing for the operator
  template <ScalarType DATA_DTYPE>
  void test_scatter_value_out() {
    TensorFactory<ScalarType::Long> tf_index;
    TensorFactory<DATA_DTYPE> tf_data;

    const Scalar& value = 1;

    const std::vector<int32_t> sizes = {3, 5};
    Tensor self = tf_data.zeros(sizes);
    Tensor out = tf_data.zeros(sizes);
    Tensor index = tf_index.make({2, 3}, {0, 1, 2, 0, 1, 2});

    op_scatter_value_out(self, 0, index, value, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out, tf_data.make(
          sizes,
          {
            1, 0, 0,  0, 0,
            0, 1, 0,  0, 0,
            0, 0, 1, 0, 0
          }));
    // clang-format on

    op_scatter_value_out(self, 1, index, value, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out, tf_data.make(sizes,
        {
          1, 1, 1, 0, 0,
          1, 1, 1, 0, 0,
          0, 0, 0, 0, 0
        }));

    const Scalar& value2 = 2;
    self = tf_data.ones(/*sizes=*/{2, 3, 3});
    out = tf_data.zeros(/*sizes=*/{2, 3, 3});
    // clang-format off
    index = tf_index.make(
      /*sizes=*/{1, 3, 2},
      {
        0, 1,
        1, 2,
        0, 2
      });
    // clang-format on

    op_scatter_value_out(self, 1, index, value2, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out,
        tf_data.make(
            /*sizes=*/{2, 3, 3},
            {
              // [0, :, :]
              2, 1, 1,
              2, 2, 1,
              1, 2, 1,

              // [1, :, :]
              1, 1, 1,
              1, 1, 1,
              1, 1, 1
            }));
    // clang-format on

    out = tf_data.zeros(/*sizes=*/{2, 3, 3});
    op_scatter_value_out(self, 2, index, value2, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out,
        tf_data.make(
            /*sizes=*/{2, 3, 3},
            {
              // [0, :, :]
              2, 2, 1,
              1, 2, 2,
              2, 1, 2,

              // [1, :, :]
              1, 1, 1,
              1, 1, 1,
              1, 1, 1
            }));
    // clang-format on
  }

  // Invalid dimensions
  template <ScalarType DATA_DTYPE>
  void test_scatter_value_out_invalid_dim() {
    TensorFactory<ScalarType::Long> tf_index;
    TensorFactory<DATA_DTYPE> tf_data;
    // clang-format off
    Tensor self = tf_data.make(/*sizes=*/{2, 5},
      {
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10
      });
    const std::vector<int32_t> sizes = {2, 3};
    Tensor index = tf_index.make(sizes,
      {
        0, 1, 0,
        1, 0, 1,
      });
    // clang-format on
    const Scalar& value = 1;
    Tensor out = tf_data.zeros(sizes);

    // Invalid dim should die
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_value_out(self, -3, index, value, out));
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_value_out(self, 2, index, value, out));

    // Self and index hsould have same number of dimensions
    index = tf_index.zeros(/*sizes=*/{2, 2, 2});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_value_out(self, 0, index, value, out));

    // Size of dimension of index should be smaller than the size of that
    // dimension of self if dimension != dim
    index = tf_index.zeros(/*sizes=*/{3, 5});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_value_out(self, 1, index, value, out));

    // Index out of bound for self in dim
    index = tf_index.make(/*sizes=*/{2, 3}, {0, 1, 2, 0, 1, 2});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_value_out(self, 0, index, value, out));
  }

  void test_dynamic_shape(
      const std::vector<int32_t>& out_shape,
      enum torch::executor::TensorShapeDynamism dynamism) {
    TensorFactory<ScalarType::Int> tf;
    TensorFactory<ScalarType::Long> tf_index;

    Tensor input = tf.ones({2, 3, 4});
    Tensor index = tf_index.zeros({2, 3, 4});
    const Scalar& value = 1;
    Tensor expected = tf.ones({2, 3, 4});
    Tensor out = tf.zeros(out_shape, dynamism);

    op_scatter_value_out(input, 2, index, value, out);
    EXPECT_TENSOR_EQ(out, expected);
  }

  template <ScalarType DTYPE>
  void expect_bad_scalar_value_dies(const Scalar& bad_value) {
    TensorFactory<DTYPE> tf;
    TensorFactory<ScalarType::Long> tf_index;

    Tensor self = tf.ones({2, 2});
    Tensor index = tf_index.zeros({2, 2});
    Tensor out = tf.zeros({2, 2});

    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_value_out(self, 0, index, bad_value, out));
  }
};

TEST_F(OpScatterSrcOutTest, AllValidInputOutputSupport) {
#define TEST_ENTRY(CTYPE, DTYPE) test_scatter_src_out<ScalarType::DTYPE>();
  ET_FORALL_REALHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpScatterSrcOutTest, InvalidDimensionsDies) {
#define TEST_ENTRY(CTYPE, DTYPE) \
  test_scatter_src_out_invalid_dim<ScalarType::DTYPE>();
  ET_FORALL_REAL_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpScatterValueOutTest, AllValidInputOutputSupport) {
#define TEST_ENTRY(CTYPE, DTYPE) test_scatter_value_out<ScalarType::DTYPE>();
  ET_FORALL_REALHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpScatterValueOutTest, InfinityAndNANTest) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  // clang-format off
  Tensor self = tf_data.make(
      /*sizes=*/{2, 5},
      {
        0.0, -INFINITY,        NAN,      2.33, NAN,
        NAN,  INFINITY,  -INFINITY, -INFINITY, 2.33
      });
  // clang-format on
  Tensor index = tf_index.make({2, 3}, {0, 1, 0, 1, 0, 1});
  const Scalar& value = INFINITY;
  Tensor out = tf_data.zeros({2, 5});

  // Valid input should give the expected output
  op_scatter_value_out(self, 0, index, value, out);
  // clang-format off
  EXPECT_TENSOR_CLOSE(
      out,
      tf_data.make(/*sizes=*/{2, 5},
      {
        INFINITY, INFINITY, INFINITY,      2.33, NAN,
        INFINITY, INFINITY, INFINITY, -INFINITY, 2.33
      }));
  // clang-format on
}

TEST_F(OpScatterValueOutTest, InvalidDimensionsDies) {
#define TEST_ENTRY(CTYPE, DTYPE) \
  test_scatter_value_out_invalid_dim<ScalarType::DTYPE>();
  ET_FORALL_REAL_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpScatterValueOutTest, MismatchedInputDtypesDies) {
  TensorFactory<ScalarType::Byte> tf_byte;
  TensorFactory<ScalarType::Char> tf_char;
  TensorFactory<ScalarType::Long> tf_long;

  Tensor self = tf_char.make({2, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  const std::vector<int32_t> sizes = {2, 3};
  Tensor index = tf_byte.make(sizes, {0, 1, 0, 0, 1, 0});
  const Scalar& value = 5;
  Tensor out = tf_char.zeros(sizes);

  // Types other than long for index should die
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_value_out(self, 0, index, value, out));

  // Mismatched dtype of self and out should die
  self = tf_byte.make(/*sizes=*/{2, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  index = tf_long.make(sizes, {0, 1, 0, 1, 0, 1});
  out = tf_char.zeros(sizes);
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_value_out(self, 0, index, value, out));
}

TEST_F(OpScatterValueOutTest, DynamicShapeUpperBoundSameAsExpected) {
  test_dynamic_shape(
      {2, 3, 4}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpScatterValueOutTest, DynamicShapeUpperBoundLargerThanExpected) {
  test_dynamic_shape(
      {10, 10, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpScatterValueOutTest, DynamicShapeUnbound) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->output_resize,
      "Dynamic shape not supported");
  test_dynamic_shape(
      {1, 1, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND);
}

TEST_F(OpScatterValueOutTest, EmptyIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.ones({2, 5});
  Tensor index = tf_index.zeros({2, 0, 3});
  const Scalar& value = 5;
  Tensor out = tf_data.zeros({2, 5});
  op_scatter_value_out(self, 0, index, value, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.ones({2, 5}));
}

TEST_F(OpScatterValueOutTest, ValidZeroDim) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {3.14});
  Tensor index = tf_index.zeros({});
  const Scalar& value = 5;
  Tensor out = tf_data.zeros({});
  op_scatter_value_out(self, 0, index, value, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({}, {5}));
}

TEST_F(OpScatterValueOutTest, InvalidZeroDimInput) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.ones({});
  Tensor index = tf_index.make({2, 3}, {0, 0, 0, 0, 0, 0});
  const Scalar& value = 5;
  Tensor out = tf_data.zeros({});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_value_out(self, 0, index, value, out));
}

TEST_F(OpScatterValueOutTest, InvalidZeroDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor index = tf_index.make({}, {2});
  const Scalar& value = 5;
  Tensor out = tf_data.zeros({2, 3});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_value_out(self, 1, index, value, out));
}

TEST_F(OpScatterValueOutTest, ValidZeroDimInputAndOneDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {3.14});
  Tensor index = tf_index.make({3}, {0, 0, 0});
  const Scalar& value = 5;
  Tensor out = tf_data.make({}, {2.71});
  op_scatter_value_out(self, 0, index, value, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({}, {5}));
}

TEST_F(OpScatterValueOutTest, ValidOneDimInputAndZeroDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  Tensor index = tf_index.make({}, {2});
  const Scalar& value = 5;
  Tensor out = tf_data.make({3}, {1729, 1729, 1729});
  op_scatter_value_out(self, 0, index, value, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({3}, {10, 20, 5}));
}

TEST_F(OpScatterValueOutTest, InvalidZeroDimInputAndOneDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {3.14});
  Tensor index = tf_index.make({3}, {10, 100, 1000});
  const Scalar& value = 5;
  Tensor out = tf_data.make({}, {2.71});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_value_out(self, 0, index, value, out));
}

TEST_F(OpScatterValueOutTest, InvalidOneDimInputAndZeroDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  Tensor index = tf_index.make({}, {100});
  const Scalar& value = 5;
  Tensor out = tf_data.make({3}, {1729, 1729, 1729});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_value_out(self, 0, index, value, out));
}

TEST_F(OpScatterSrcOutTest, EmptyIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.ones({2, 5});
  Tensor index = tf_index.zeros({2, 0, 3});
  Tensor src = tf_data.ones({1, 1, 4});
  Tensor out = tf_data.zeros({2, 5});
  op_scatter_src_out(self, 0, index, src, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.ones({2, 5}));
}

TEST_F(OpScatterSrcOutTest, ValidZeroDim) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {3.14});
  Tensor index = tf_index.zeros({});
  Tensor src = tf_data.make({}, {5});
  Tensor out = tf_data.zeros({});
  op_scatter_src_out(self, 0, index, src, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({}, {5}));
}

TEST_F(OpScatterSrcOutTest, InvalidZeroDimInput) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.ones({});
  Tensor index = tf_index.make({2, 3}, {0, 0, 0, 0, 0, 0});
  Tensor src = tf_data.make({}, {5});
  Tensor out = tf_data.zeros({});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_src_out(self, 0, index, src, out));
}

TEST_F(OpScatterSrcOutTest, InvalidZeroDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor index = tf_index.make({}, {2});
  Tensor src = tf_data.make({}, {5});
  Tensor out = tf_data.zeros({2, 3});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_src_out(self, 1, index, src, out));
}

TEST_F(OpScatterSrcOutTest, ValidZeroDimInputAndOneDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {3.14});
  Tensor index = tf_index.make({3}, {0, 0, 0});
  Tensor src = tf_data.make({3}, {5, 5, 5});
  Tensor out = tf_data.make({}, {2.71});
  op_scatter_src_out(self, 0, index, src, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({}, {5}));
}

TEST_F(OpScatterSrcOutTest, ValidOneDimInputAndZeroDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  Tensor index = tf_index.make({}, {2});
  Tensor src = tf_data.make({}, {5});
  Tensor out = tf_data.make({3}, {1729, 1729, 1729});
  op_scatter_src_out(self, 0, index, src, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({3}, {10, 20, 5}));
}

TEST_F(OpScatterSrcOutTest, ValidOneDimInputAndZeroDimIndexAndOneDimSrc) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  Tensor index = tf_index.make({}, {1});
  Tensor src = tf_data.make({3}, {5, 6, 7});
  Tensor out = tf_data.make({3}, {1729, 1729, 1729});
  op_scatter_src_out(self, 0, index, src, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({3}, {10, 5, 30}));
}

TEST_F(OpScatterSrcOutTest, ValidZeroDimInputAndZeroDimIndexAndOneDimSrc) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {10});
  Tensor index = tf_index.make({}, {0});
  Tensor src = tf_data.make({3}, {5, 6, 7});
  Tensor out = tf_data.make({}, {1729});
  op_scatter_src_out(self, 0, index, src, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({}, {5}));
}

TEST_F(OpScatterSrcOutTest, InvalidZeroDimInputAndOneDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {3.14});
  Tensor index = tf_index.make({3}, {10, 100, 1000});
  Tensor src = tf_data.make({}, {5});
  Tensor out = tf_data.make({}, {2.71});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_src_out(self, 0, index, src, out));
}

TEST_F(OpScatterSrcOutTest, InvalidOneDimInputAndZeroDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  Tensor index = tf_index.make({}, {100});
  Tensor src = tf_data.make({}, {5});
  Tensor out = tf_data.make({3}, {1729, 1729, 1729});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_src_out(self, 0, index, src, out));
}

GENERATE_SCALAR_OVERFLOW_TESTS(OpScatterValueOutTest)

TEST_F(OpScatterSrcOutTest, ChannelsLastAndMixedDimOrders) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  Tensor self = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  // Channels last stores dim 1 innermost, so scatter along it as well as dim 3.
  // Each index covers part of its dim, so the rest comes from self.
  const int64_t dims[2] = {3, 1};
  const Tensor indices[2] = {
      tf_index.make(
          {2, 2, 2, 2}, {2, 0, 1, 2, 0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0}),
      tf_index.make({2, 1, 2, 3}, {1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0})};
  const Tensor srcs[2] = {
      tf_data.make(
          {2, 2, 2, 2},
          {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65}),
      tf_data.make(
          {2, 1, 2, 3}, {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61})};
  const Tensor expected[2] = {
      tf_data.make(
          {2, 2, 2, 3}, {51, 1,  50, 3,  52, 53, 54, 55, 8,  9,  57, 56,
                         59, 58, 14, 60, 16, 61, 18, 62, 63, 65, 22, 64}),
      tf_data.make(
          {2, 2, 2, 3}, {0,  51, 2,  53, 4,  5,  50, 7,  52, 9,  54, 55,
                         56, 57, 14, 15, 16, 61, 18, 19, 58, 59, 60, 23})};

  // Each operand takes either dim order, independently of the others.
  for (int i = 0; i < 2; ++i) {
    for (int layout = 0; layout < 16; ++layout) {
      const bool self_cl = layout & 1;
      const bool index_cl = layout & 2;
      const bool src_cl = layout & 4;
      const bool out_cl = layout & 8;
      Tensor out = out_cl ? tf_data.zeros_channels_last({2, 2, 2, 3})
                          : tf_data.zeros({2, 2, 2, 3});
      op_scatter_src_out(
          self_cl ? tf_data.channels_last_like(self) : self,
          dims[i],
          index_cl ? tf_index.channels_last_like(indices[i]) : indices[i],
          src_cl ? tf_data.channels_last_like(srcs[i]) : srcs[i],
          out);
      EXPECT_TENSOR_EQ(
          out, out_cl ? tf_data.channels_last_like(expected[i]) : expected[i]);
    }
  }
}

TEST_F(OpScatterValueOutTest, ChannelsLastAndMixedDimOrders) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  Tensor self = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  // Channels last stores dim 1 innermost, so scatter along it as well as dim 3.
  // Each index covers part of its dim, so the rest comes from self.
  const int64_t dims[2] = {3, 1};
  const Tensor indices[2] = {
      tf_index.make(
          {2, 2, 2, 2}, {2, 0, 1, 2, 0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0}),
      tf_index.make({2, 1, 2, 3}, {1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0})};
  const Tensor expected[2] = {
      tf_data.make(
          {2, 2, 2, 3}, {-1, 1,  -1, 3,  -1, -1, -1, -1, 8,  9,  -1, -1,
                         -1, -1, 14, -1, 16, -1, 18, -1, -1, -1, 22, -1}),
      tf_data.make(
          {2, 2, 2, 3}, {0,  -1, 2,  -1, 4,  5,  -1, 7,  -1, 9,  -1, -1,
                         -1, -1, 14, 15, 16, -1, 18, 19, -1, -1, -1, 23})};

  // Each operand takes either dim order, independently of the others.
  for (int i = 0; i < 2; ++i) {
    for (int layout = 0; layout < 8; ++layout) {
      const bool self_cl = layout & 1;
      const bool index_cl = layout & 2;
      const bool out_cl = layout & 4;
      Tensor out = out_cl ? tf_data.zeros_channels_last({2, 2, 2, 3})
                          : tf_data.zeros({2, 2, 2, 3});
      op_scatter_value_out(
          self_cl ? tf_data.channels_last_like(self) : self,
          dims[i],
          index_cl ? tf_index.channels_last_like(indices[i]) : indices[i],
          -1,
          out);
      EXPECT_TENSOR_EQ(
          out, out_cl ? tf_data.channels_last_like(expected[i]) : expected[i]);
    }
  }
}

#ifndef USE_ATEN_LIB
TEST_F(OpScatterSrcOutTest, TensorsWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  // A tensor without strides is read and written through its dim order:
  // here a channels-last input into a default-dim-order output, both without
  // strides, and a strided input into a channels-last output without strides.
  TensorImpl::SizesType sizes[4] = {2, 2, 2, 3};
  TensorImpl::DimOrderType channels_last[4] = {0, 2, 3, 1};
  Tensor input = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  Tensor index = tf_index.make(
      {2, 2, 2, 2}, {2, 0, 1, 2, 0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0});
  Tensor src = tf_data.make(
      {2, 2, 2, 2},
      {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65});
  Tensor expected = tf_data.make(
      {2, 2, 2, 3}, {51, 1,  50, 3,  52, 53, 54, 55, 8,  9,  57, 56,
                     59, 58, 14, 60, 16, 61, 18, 62, 63, 65, 22, 64});

  Tensor cl_input = tf_data.channels_last_like(input);
  std::vector<float> in_data(
      cl_input.const_data_ptr<float>(), cl_input.const_data_ptr<float>() + 24);
  TensorImpl in_impl(
      ScalarType::Float, 4, sizes, in_data.data(), channels_last);
  std::vector<float> out_data(24);
  TensorImpl out_impl(ScalarType::Float, 4, sizes, out_data.data());
  Tensor in_without_strides(&in_impl);
  Tensor out_without_strides(&out_impl);
  op_scatter_src_out(in_without_strides, 3, index, src, out_without_strides);
  EXPECT_EQ(
      out_data,
      std::vector<float>(
          expected.const_data_ptr<float>(),
          expected.const_data_ptr<float>() + 24));

  std::vector<float> cl_out_data(24);
  TensorImpl cl_out_impl(
      ScalarType::Float, 4, sizes, cl_out_data.data(), channels_last);
  Tensor cl_out_without_strides(&cl_out_impl);
  op_scatter_src_out(input, 3, index, src, cl_out_without_strides);
  Tensor cl_expected = tf_data.channels_last_like(expected);
  EXPECT_EQ(
      cl_out_data,
      std::vector<float>(
          cl_expected.const_data_ptr<float>(),
          cl_expected.const_data_ptr<float>() + 24));
}

TEST_F(OpScatterValueOutTest, TensorsWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  // The same two pairs of tensors without strides as for scatter.src above.
  TensorImpl::SizesType sizes[4] = {2, 2, 2, 3};
  TensorImpl::DimOrderType channels_last[4] = {0, 2, 3, 1};
  Tensor input = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  Tensor index = tf_index.make(
      {2, 2, 2, 2}, {2, 0, 1, 2, 0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0});
  Tensor expected = tf_data.make(
      {2, 2, 2, 3}, {50, 1,  50, 3,  50, 50, 50, 50, 8,  9,  50, 50,
                     50, 50, 14, 50, 16, 50, 18, 50, 50, 50, 22, 50});

  Tensor cl_input = tf_data.channels_last_like(input);
  std::vector<float> in_data(
      cl_input.const_data_ptr<float>(), cl_input.const_data_ptr<float>() + 24);
  TensorImpl in_impl(
      ScalarType::Float, 4, sizes, in_data.data(), channels_last);
  std::vector<float> out_data(24);
  TensorImpl out_impl(ScalarType::Float, 4, sizes, out_data.data());
  Tensor in_without_strides(&in_impl);
  Tensor out_without_strides(&out_impl);
  op_scatter_value_out(in_without_strides, 3, index, 50, out_without_strides);
  EXPECT_EQ(
      out_data,
      std::vector<float>(
          expected.const_data_ptr<float>(),
          expected.const_data_ptr<float>() + 24));

  std::vector<float> cl_out_data(24);
  TensorImpl cl_out_impl(
      ScalarType::Float, 4, sizes, cl_out_data.data(), channels_last);
  Tensor cl_out_without_strides(&cl_out_impl);
  op_scatter_value_out(input, 3, index, 50, cl_out_without_strides);
  Tensor cl_expected = tf_data.channels_last_like(expected);
  EXPECT_EQ(
      cl_out_data,
      std::vector<float>(
          cl_expected.const_data_ptr<float>(),
          cl_expected.const_data_ptr<float>() + 24));
}
#endif

TEST_F(OpScatterSrcOutTest, ChannelsLastWithSmallerIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  Tensor self = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  Tensor src = tf_data.make(
      {2, 2, 2, 3}, {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
                     62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73});
  // Each index is smaller than self and src in dims other than the one it
  // scatters along, so going through index skips over elements of both.
  const int64_t dims[2] = {3, 1};
  const Tensor indices[2] = {
      tf_index.make({1, 2, 1, 2}, {2, 1, 0, 1}),
      tf_index.make({2, 1, 2, 2}, {0, 0, 1, 0, 0, 0, 1, 1})};
  const Tensor expected[2] = {
      tf_data.make(
          {2, 2, 2, 3}, {0,  51, 50, 3,  4,  5,  56, 57, 8,  9,  10, 11,
                         12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}),
      tf_data.make(
          {2, 2, 2, 3}, {50, 51, 2,  3,  54, 5,  6,  7,  8,  53, 10, 11,
                         62, 63, 14, 15, 16, 17, 18, 19, 20, 65, 66, 23})};

  // Each operand takes either dim order, independently of the others.
  for (int i = 0; i < 2; ++i) {
    for (int layout = 0; layout < 16; ++layout) {
      const bool self_cl = layout & 1;
      const bool index_cl = layout & 2;
      const bool src_cl = layout & 4;
      const bool out_cl = layout & 8;
      Tensor out = out_cl ? tf_data.zeros_channels_last({2, 2, 2, 3})
                          : tf_data.zeros({2, 2, 2, 3});
      op_scatter_src_out(
          self_cl ? tf_data.channels_last_like(self) : self,
          dims[i],
          index_cl ? tf_index.channels_last_like(indices[i]) : indices[i],
          src_cl ? tf_data.channels_last_like(src) : src,
          out);
      EXPECT_TENSOR_EQ(
          out, out_cl ? tf_data.channels_last_like(expected[i]) : expected[i]);
    }
  }
}

TEST_F(OpScatterValueOutTest, ChannelsLastWithSmallerIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  Tensor self = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  // Each index is smaller than self in dims other than the one it scatters
  // along, so going through index skips over elements of self.
  const int64_t dims[2] = {3, 1};
  const Tensor indices[2] = {
      tf_index.make({1, 2, 1, 2}, {2, 1, 0, 1}),
      tf_index.make({2, 1, 2, 2}, {0, 0, 1, 0, 0, 0, 1, 1})};
  const Tensor expected[2] = {
      tf_data.make(
          {2, 2, 2, 3}, {0,  7,  7,  3,  4,  5,  7,  7,  8,  9,  10, 11,
                         12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}),
      tf_data.make(
          {2, 2, 2, 3}, {7, 7, 2,  3,  7,  5,  6,  7,  8,  7, 10, 11,
                         7, 7, 14, 15, 16, 17, 18, 19, 20, 7, 7,  23})};

  // Each operand takes either dim order, independently of the others.
  for (int i = 0; i < 2; ++i) {
    for (int layout = 0; layout < 8; ++layout) {
      const bool self_cl = layout & 1;
      const bool index_cl = layout & 2;
      const bool out_cl = layout & 4;
      Tensor out = out_cl ? tf_data.zeros_channels_last({2, 2, 2, 3})
                          : tf_data.zeros({2, 2, 2, 3});
      op_scatter_value_out(
          self_cl ? tf_data.channels_last_like(self) : self,
          dims[i],
          index_cl ? tf_index.channels_last_like(indices[i]) : indices[i],
          7,
          out);
      EXPECT_TENSOR_EQ(
          out, out_cl ? tf_data.channels_last_like(expected[i]) : expected[i]);
    }
  }
}

TEST_F(OpScatterSrcOutTest, ChannelsLastSelfWithDimsOfSizeOne) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  // A dim of size 1 does not move any element, so a channels-last
  // [2, 3, 1, 1] self holds its elements where a contiguous out does, while a
  // channels-last [2, 3, 1, 2] self does not.
  const std::vector<int32_t> sizes[2] = {{2, 3, 1, 1}, {2, 3, 1, 2}};
  const Tensor selfs[2] = {
      tf_data.make(sizes[0], {0, 1, 2, 3, 4, 5}),
      tf_data.make(sizes[1], {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})};
  const Tensor expected[2] = {
      tf_data.make(sizes[0], {0, 1, 90, 3, 4, 5}),
      tf_data.make(sizes[1], {0, 1, 2, 3, 90, 5, 6, 7, 8, 9, 10, 11})};
  Tensor index = tf_index.make({1, 1, 1, 1}, {2});
  Tensor src = tf_data.make({1, 1, 1, 1}, {90});

  for (int i = 0; i < 2; ++i) {
    for (const bool self_cl : {false, true}) {
      for (const bool out_cl : {false, true}) {
        Tensor out = out_cl ? tf_data.zeros_channels_last(sizes[i])
                            : tf_data.zeros(sizes[i]);
        op_scatter_src_out(
            self_cl ? tf_data.channels_last_like(selfs[i]) : selfs[i],
            1,
            index,
            src,
            out);
        EXPECT_TENSOR_EQ(
            out,
            out_cl ? tf_data.channels_last_like(expected[i]) : expected[i]);
      }
    }
  }
}

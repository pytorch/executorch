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

TEST_F(OpScatterSrcOutTest, ValidOneDimInputZeroDimIndexAndOneDimSrc) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  Tensor index = tf_index.make({}, {1});
  Tensor src = tf_data.make({3}, {5, 6, 7});
  Tensor out = tf_data.make({3}, {1729, 1729, 1729});
  op_scatter_src_out(self, 0, index, src, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({3}, {10, 5, 30}));
}

TEST_F(OpScatterSrcOutTest, ValidZeroDimInputZeroDimIndexAndOneDimSrc) {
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

TEST_F(OpScatterSrcOutTest, ColumnMajorInputs) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  // self is [[10, 20, 30], [40, 50, 60]], the index is [[2, 0], [1, 0]] and
  // src is [[1, 2], [3, 4]], all stored column by column like the result of
  // nonzero.
  Tensor self = tf_data.make_with_dimorder(
      {2, 3}, {10, 40, 20, 50, 30, 60}, /*dim_order=*/{1, 0});
  Tensor index =
      tf_index.make_with_dimorder({2, 2}, {2, 1, 0, 0}, /*dim_order=*/{1, 0});
  Tensor src =
      tf_data.make_with_dimorder({2, 2}, {1, 3, 2, 4}, /*dim_order=*/{1, 0});
  Tensor out = tf_data.zeros({2, 3});
  op_scatter_src_out(self, 1, index, src, out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf_data.make({2, 3}, {2, 20, 1,
                                              4,  3, 60}));
  // clang-format on
}

TEST_F(OpScatterSrcOutTest, ColumnMajorIndexOnly) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  // The index is [[2, 0], [1, 0]], stored column by column. src is larger
  // than the index, so its strides differ from those of the index.
  Tensor self = tf_data.make({2, 3}, {10, 20, 30, 40, 50, 60});
  Tensor index =
      tf_index.make_with_dimorder({2, 2}, {2, 1, 0, 0}, /*dim_order=*/{1, 0});
  Tensor src = tf_data.make({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor out = tf_data.zeros({2, 3});
  op_scatter_src_out(self, 1, index, src, out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf_data.make({2, 3}, {2, 20, 1,
                                              5,  4, 60}));
  // clang-format on
}

#ifndef USE_ATEN_LIB
TEST_F(OpScatterSrcOutTest, IndexWithGapsInItsStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Float> tf_data;

  // The index is stored column by column with a gap after the first column, so
  // the bounds check has to read the elements that the kernel reads.
  TensorImpl::SizesType sizes[2] = {2, 2};
  TensorImpl::DimOrderType dim_order[2] = {1, 0};
  TensorImpl::StridesType strides[2] = {1, 3};
  Tensor self = tf_data.zeros({2, 3});
  Tensor src = tf_data.make({2, 2}, {1, 2, 3, 4});
  Tensor out = tf_data.zeros({2, 3});

  // The index is [[2, 0], [1, 1]]. The gap holds 99, which is never read.
  int64_t valid_data[5] = {2, 1, 99, 0, 1};
  TensorImpl valid(ScalarType::Long, 2, sizes, valid_data, dim_order, strides);
  op_scatter_src_out(self, 1, Tensor(&valid), src, out);
  EXPECT_TENSOR_EQ(out, tf_data.make({2, 3}, {2, 0, 1, 0, 4, 0}));

  // The index is [[2, 0], [1, 3]], and 3 is out of bounds.
  int64_t invalid_data[5] = {2, 1, 0, 0, 3};
  TensorImpl invalid(
      ScalarType::Long, 2, sizes, invalid_data, dim_order, strides);
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_src_out(self, 1, Tensor(&invalid), src, out));
}
#endif // USE_ATEN_LIB

TEST_F(OpScatterSrcOutTest, ColumnMajorSrcOnly) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  // src is [[1, 2, 3], [4, 5, 6]], stored column by column.
  Tensor self = tf_data.make({2, 3}, {10, 20, 30, 40, 50, 60});
  Tensor index = tf_index.make({2, 2}, {2, 0, 1, 0});
  Tensor src = tf_data.make_with_dimorder(
      {2, 3}, {1, 4, 2, 5, 3, 6}, /*dim_order=*/{1, 0});
  Tensor out = tf_data.zeros({2, 3});
  op_scatter_src_out(self, 1, index, src, out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf_data.make({2, 3}, {2, 20, 1,
                                              5,  4, 60}));
  // clang-format on
}

TEST_F(OpScatterSrcOutTest, ChannelsLastInputs) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  // self[0, c, h, w] is 4 * c + 2 * h + w and src[0, c, h, w] is 10 more,
  // both stored channels last.
  Tensor self =
      tf_data.make_channels_last({1, 2, 2, 2}, {0, 4, 1, 5, 2, 6, 3, 7});
  Tensor index = tf_index.make({1, 1, 2, 2}, {1, 0, 0, 1});
  Tensor src = tf_data.make_channels_last(
      {1, 2, 2, 2}, {10, 14, 11, 15, 12, 16, 13, 17});
  Tensor out = tf_data.zeros({1, 2, 2, 2});
  op_scatter_src_out(self, 1, index, src, out);
  EXPECT_TENSOR_EQ(
      out, tf_data.make({1, 2, 2, 2}, {0, 11, 12, 3, 10, 5, 6, 13}));
}

TEST_F(OpScatterSrcOutTest, OutInAnotherDimOrderDies) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({2, 3}, {10, 20, 30, 40, 50, 60});
  Tensor index = tf_index.make({1, 1}, {0});
  Tensor src = tf_data.make({1, 1}, {1});
  Tensor out = tf_data.make_with_dimorder({2, 3}, {0, 0, 0, 0, 0, 0}, {1, 0});
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle non-default dim order");
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_src_out(self, 1, index, src, out));
}

TEST_F(OpScatterSrcOutTest, OutWithDataInDefaultDimOrder) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({1, 2, 1, 1}, {10, 20});
  Tensor index = tf_index.make({1, 1, 1, 1}, {1});
  Tensor src = tf_data.make({1, 1, 1, 1}, {1});
  // A dim order that differs only in dims of size 1 keeps the data in order.
  Tensor out = tf_data.full_channels_last({1, 2, 1, 1}, 0);
  op_scatter_src_out(self, 1, index, src, out);
  EXPECT_TENSOR_EQ(
      out, tf_data.make_with_dimorder({1, 2, 1, 1}, {10, 1}, {0, 2, 3, 1}));
}

#ifndef USE_ATEN_LIB
TEST_F(OpScatterSrcOutTest, InputsWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  TensorImpl::SizesType self_sizes[2] = {2, 3};
  float self_data[6] = {10, 20, 30, 40, 50, 60};
  TensorImpl self_impl(ScalarType::Float, 2, self_sizes, self_data);
  TensorImpl::SizesType src_sizes[2] = {2, 2};
  float src_data[4] = {1, 2, 3, 4};
  TensorImpl src_impl(ScalarType::Float, 2, src_sizes, src_data);
  Tensor self(&self_impl);
  Tensor src(&src_impl);
  Tensor index = tf_index.make({2, 2}, {2, 0, 1, 0});
  Tensor out = tf_data.zeros({2, 3});
  op_scatter_src_out(self, 1, index, src, out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf_data.make({2, 3}, {2, 20, 1,
                                              4,  3, 60}));
  // clang-format on
}

TEST_F(OpScatterSrcOutTest, ColumnMajorSrcWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  // src is [[1, 2], [3, 4]], stored column by column, with a dim order but no
  // strides.
  TensorImpl::SizesType src_sizes[2] = {2, 2};
  TensorImpl::DimOrderType src_dim_order[2] = {1, 0};
  float src_data[4] = {1, 3, 2, 4};
  TensorImpl src_impl(ScalarType::Float, 2, src_sizes, src_data, src_dim_order);
  Tensor src(&src_impl);
  Tensor self = tf_data.make({2, 3}, {10, 20, 30, 40, 50, 60});
  Tensor index = tf_index.make({2, 2}, {2, 0, 1, 0});
  Tensor out = tf_data.zeros({2, 3});
  op_scatter_src_out(self, 1, index, src, out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf_data.make({2, 3}, {2, 20, 1,
                                              4,  3, 60}));
  // clang-format on
}

TEST_F(OpScatterSrcOutTest, ColumnMajorInputAndOutputWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  // self is [[10, 20, 30], [40, 50, 60]], stored column by column like the
  // result of nonzero.
  Tensor self = tf_data.make_with_dimorder(
      {2, 3}, {10, 40, 20, 50, 30, 60}, /*dim_order=*/{1, 0});
  Tensor index = tf_index.make({2, 2}, {2, 0, 1, 0});
  Tensor src = tf_data.make({2, 2}, {1, 2, 3, 4});
  TensorImpl::SizesType out_sizes[2] = {2, 3};
  float out_data[6] = {};
  TensorImpl out_impl(ScalarType::Float, 2, out_sizes, out_data);
  Tensor out(&out_impl);
  op_scatter_src_out(self, 1, index, src, out);
  EXPECT_EQ(
      std::vector<float>(out_data, out_data + 6),
      std::vector<float>({2, 20, 1, 4, 3, 60}));
}
#endif // USE_ATEN_LIB

TEST_F(OpScatterValueOutTest, ColumnMajorInputs) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  // self is [[10, 20, 30], [40, 50, 60]] and the index is [[2, 0], [1, 1]],
  // both stored column by column like the result of nonzero.
  Tensor self = tf_data.make_with_dimorder(
      {2, 3}, {10, 40, 20, 50, 30, 60}, /*dim_order=*/{1, 0});
  Tensor index =
      tf_index.make_with_dimorder({2, 2}, {2, 1, 0, 1}, /*dim_order=*/{1, 0});
  Tensor out = tf_data.zeros({2, 3});
  op_scatter_value_out(self, 1, index, 1, out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf_data.make({2, 3}, {1, 20, 1,
                                              40, 1, 60}));
  // clang-format on
}

TEST_F(OpScatterValueOutTest, OutInAnotherDimOrderDies) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({2, 3}, {10, 20, 30, 40, 50, 60});
  Tensor index = tf_index.make({1, 1}, {0});
  Tensor out = tf_data.make_with_dimorder({2, 3}, {0, 0, 0, 0, 0, 0}, {1, 0});
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle non-default dim order");
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_value_out(self, 1, index, 1, out));
}

GENERATE_SCALAR_OVERFLOW_TESTS(OpScatterValueOutTest)

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h> // Declares the operator
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/kernels/test/supported_features.h>
#include <executorch/kernels/test/supported_features_skip.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#include <gtest/gtest.h>
#include <cmath>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpGatherOutTest : public OperatorTest {
 protected:
  Tensor& op_gather_out(
      const Tensor& self,
      int64_t dim,
      const Tensor& index,
      bool sparse_grad,
      Tensor& out) {
    return torch::executor::aten::gather_outf(
        context_, self, dim, index, sparse_grad, out);
  }

  // Common testing for the operator
  template <ScalarType DATA_DTYPE>
  void test_gather_out() {
    TensorFactory<ScalarType::Long> tf_index;
    TensorFactory<DATA_DTYPE> tf_data;
    const std::vector<int32_t> sizes = {2, 3};
    // clang-format off
    Tensor self = tf_data.make(
      /*sizes=*/{2, 5},
      {
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10
      });
    // clang-format on
    Tensor out = tf_data.zeros(sizes);
    // clang-format off
    bool sparse_grad = false;
    Tensor index = tf_index.make(sizes,
      {
        0, 1, 0,
        1, 0, 1,
      });
    // clang-format on

    // Valid input should give the expected output
    op_gather_out(self, 0, index, sparse_grad, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out, tf_data.make(
          sizes,
          {
            1, 7, 3,
            6, 2, 8,
          }));
    // clang-format on

    // Valid input should give the expected output
    op_gather_out(self, 1, index, sparse_grad, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out, tf_data.make(sizes,
        {
          1, 2, 1,
          7, 6, 7,
        }));

    self = tf_data.make(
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
    index = tf_index.make(
      /*sizes=*/{1, 3, 2},
      {
        0, 1,
        1, 2,
        0, 2
      });
    // clang-format on
    out = tf_data.zeros(/*sizes=*/{1, 3, 2});

    op_gather_out(self, 1, index, sparse_grad, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out,
        tf_data.make(
            /*sizes=*/{1, 3, 2},
            {
              1, 5,
              4, 8,
              1, 8,
            }));
    // clang-format on

    out = tf_data.zeros(/*sizes=*/{1, 3, 2});
    op_gather_out(self, 2, index, sparse_grad, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out,
        tf_data.make(
            /*sizes=*/{1, 3, 2},
            {
              1, 2,
              5, 6,
              7, 9,
            }));
    // clang-format on
  }

  // Invalid dimensions
  template <ScalarType DATA_DTYPE>
  void test_gather_out_invalid_dim() {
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
    bool sparse_grad = false;
    Tensor out = tf_data.zeros(sizes);

    // Invalid dim should die
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_gather_out(self, -3, index, sparse_grad, out));
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_gather_out(self, 2, index, sparse_grad, out));

    // Self and index hsould have same number of dimensions
    index = tf_index.zeros(/*sizes=*/{2, 2, 2});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_gather_out(self, 0, index, sparse_grad, out));

    // Size of dimension of index should be smaller than the size of that
    // dimension of self if dimension != dim
    index = tf_index.zeros(/*sizes=*/{3, 5});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_gather_out(self, 1, index, sparse_grad, out));

    // Index out of bound for self in dim
    index = tf_index.make(/*sizes=*/{2, 3}, {0, 1, 2, 0, 1, 2});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_gather_out(self, 0, index, sparse_grad, out));
  }

  void test_dynamic_shape(
      const std::vector<int32_t>& out_shape,
      enum torch::executor::TensorShapeDynamism dynamism) {
    TensorFactory<ScalarType::Int> tf;
    TensorFactory<ScalarType::Long> tf_index;

    Tensor input = tf.ones({2, 3, 4});
    Tensor index = tf_index.zeros({2, 3, 4});
    bool sparse_grad = false;
    Tensor expected = tf.ones({2, 3, 4});
    Tensor out = tf.zeros(out_shape, dynamism);

    op_gather_out(input, 2, index, sparse_grad, out);
    EXPECT_TENSOR_EQ(out, expected);
  }
};

TEST_F(OpGatherOutTest, AllValidInputOutputSupport) {
#define TEST_ENTRY(CTYPE, DTYPE) test_gather_out<ScalarType::DTYPE>();
  ET_FORALL_REALHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpGatherOutTest, InfinityAndNANTest) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  // clang-format off
  Tensor self = tf_data.make(
      /*sizes=*/{2, 5},
      {
        INFINITY, -INFINITY, NAN,       2.33, 3.14,
        NAN,      INFINITY,  -INFINITY, 3.14, 2.33
      });
  // clang-format on
  const std::vector<int32_t> sizes = {2, 3};
  Tensor index = tf_index.make(sizes, {0, 1, 0, 1, 0, 1});
  bool sparse_grad = false;
  Tensor out = tf_data.zeros(sizes);

  // Valid input should give the expected output
  op_gather_out(self, 0, index, sparse_grad, out);
  // clang-format off
  EXPECT_TENSOR_CLOSE(
      out,
      tf_data.make(sizes,
      {
        INFINITY, INFINITY, NAN,
        NAN, -INFINITY, -INFINITY,
      }));
  // clang-format on
}

TEST_F(OpGatherOutTest, InvalidDimensionsDies) {
#define TEST_ENTRY(CTYPE, DTYPE) \
  test_gather_out_invalid_dim<ScalarType::DTYPE>();
  ET_FORALL_REAL_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpGatherOutTest, MismatchedInputDtypesDies) {
  TensorFactory<ScalarType::Byte> tf_byte;
  TensorFactory<ScalarType::Char> tf_char;
  TensorFactory<ScalarType::Long> tf_long;

  Tensor self = tf_char.make({2, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  const std::vector<int32_t> sizes = {2, 3};
  Tensor index = tf_byte.make(sizes, {0, 1, 0, 0, 1, 0});
  bool sparse_grad = false;
  Tensor out = tf_char.zeros(sizes);

  // Types other than long for index should die
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_gather_out(self, 0, index, sparse_grad, out));

  // Mismatched dtype of self and out should die
  self = tf_byte.make(/*sizes=*/{2, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  index = tf_long.make(sizes, {0, 1, 0, 1, 0, 1});
  out = tf_char.zeros(sizes);
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_gather_out(self, 0, index, sparse_grad, out));
}

TEST_F(OpGatherOutTest, DynamicShapeUpperBoundSameAsExpected) {
  test_dynamic_shape(
      {2, 3, 4}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpGatherOutTest, DynamicShapeUpperBoundLargerThanExpected) {
  test_dynamic_shape(
      {10, 10, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpGatherOutTest, DynamicShapeUnbound) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->output_resize,
      "Dynamic shape not supported");
  test_dynamic_shape(
      {1, 1, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND);
}

TEST_F(OpGatherOutTest, EmptyIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.ones({2, 5});
  const std::vector<int32_t> sizes = {2, 0, 3};
  Tensor index = tf_index.zeros(sizes);
  bool sparse_grad = false;
  Tensor out = tf_data.zeros(sizes);
  op_gather_out(self, 0, index, sparse_grad, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.zeros(sizes));
}

TEST_F(OpGatherOutTest, ValidZeroDim) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {3.14});
  Tensor index = tf_index.zeros({});
  bool sparse_grad = false;
  Tensor out = tf_data.zeros({});
  op_gather_out(self, 0, index, sparse_grad, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({}, {3.14}));
}

TEST_F(OpGatherOutTest, InvalidZeroDimInput) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.ones({});
  const std::vector<int32_t> sizes = {2, 3};
  Tensor index = tf_index.make(sizes, {0, 0, 0, 0, 0, 0});
  bool sparse_grad = false;
  Tensor out = tf_data.zeros(sizes);
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_gather_out(self, 0, index, sparse_grad, out));
}

TEST_F(OpGatherOutTest, InvalidZeroDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({2, 3}, {1, 2, 3, 4, 5, 6});
  const std::vector<int32_t> sizes = {};
  Tensor index = tf_index.make(sizes, {2});
  bool sparse_grad = false;
  Tensor out = tf_data.zeros(sizes);
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_gather_out(self, 1, index, sparse_grad, out));
}

TEST_F(OpGatherOutTest, ValidZeroDimInputAndOneDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {3.14});
  const std::vector<int32_t> sizes = {3};
  Tensor index = tf_index.make(sizes, {0, 0, 0});
  bool sparse_grad = false;
  Tensor out = tf_data.make({3}, {2.71, 2.71, 2.71});
  op_gather_out(self, 0, index, sparse_grad, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({3}, {3.14, 3.14, 3.14}));
}

TEST_F(OpGatherOutTest, ValidOneDimInputAndZeroDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  const std::vector<int32_t> sizes = {};
  Tensor index = tf_index.make(sizes, {2});
  bool sparse_grad = false;
  Tensor out = tf_data.make(sizes, {1729});
  op_gather_out(self, 0, index, sparse_grad, out);
  EXPECT_TENSOR_CLOSE(out, tf_data.make({}, {30}));
}

TEST_F(OpGatherOutTest, InvalidZeroDimInputAndOneDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {3.14});
  const std::vector<int32_t> sizes = {3};
  Tensor index = tf_index.make(sizes, {10, 100, 1000});
  bool sparse_grad = false;
  Tensor out = tf_data.make({3}, {2.71, 2.71, 2.71});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_gather_out(self, 0, index, sparse_grad, out));
}

TEST_F(OpGatherOutTest, InvalidOneDimInputAndZeroDimIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  const std::vector<int32_t> sizes = {};
  Tensor index = tf_index.make(sizes, {100});
  bool sparse_grad = false;
  Tensor out = tf_data.make(sizes, {1729});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_gather_out(self, 0, index, sparse_grad, out));
}

TEST_F(OpGatherOutTest, SecondIndexOutOfBoundsDies) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  // A check that reads this index as 32-bit values stops halfway, so it
  // sees only 0 and 0.
  Tensor index = tf_index.make({2}, {0, 3});
  bool sparse_grad = false;
  Tensor out = tf_data.zeros({2});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_gather_out(self, 0, index, sparse_grad, out));
}

TEST_F(OpGatherOutTest, ChannelsLastAndMixedDimOrders) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  Tensor self = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  // Channels last stores dim 1 innermost, so gather along it as well as dim 3.
  const int64_t dims[2] = {3, 1};
  const Tensor indices[2] = {
      tf_index.make({2, 2, 2, 3}, {2, 0, 1, 1, 1, 0, 0, 2, 2, 2, 1, 0,
                                   1, 0, 0, 0, 1, 2, 2, 2, 1, 0, 0, 1}),
      tf_index.make({2, 2, 2, 3}, {1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0,
                                   0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1})};
  const Tensor expected[2] = {
      tf_data.make(
          {2, 2, 2, 3}, {2,  0,  1,  4,  4,  3,  6,  8,  8,  11, 10, 9,
                         13, 12, 12, 15, 16, 17, 20, 20, 19, 21, 21, 22}),
      tf_data.make(
          {2, 2, 2, 3}, {6,  1,  8,  3,  4,  11, 6,  7,  2,  3,  10, 5,
                         12, 19, 20, 21, 16, 17, 18, 19, 20, 15, 16, 23})};

  // Each operand takes either dim order, independently of the others.
  for (int i = 0; i < 2; ++i) {
    for (int layout = 0; layout < 8; ++layout) {
      const bool self_cl = layout & 1;
      const bool index_cl = layout & 2;
      const bool out_cl = layout & 4;
      Tensor out = out_cl ? tf_data.zeros_channels_last({2, 2, 2, 3})
                          : tf_data.zeros({2, 2, 2, 3});
      op_gather_out(
          self_cl ? tf_data.channels_last_like(self) : self,
          dims[i],
          index_cl ? tf_index.channels_last_like(indices[i]) : indices[i],
          false,
          out);
      EXPECT_TENSOR_EQ(
          out, out_cl ? tf_data.channels_last_like(expected[i]) : expected[i]);
    }
  }
}

TEST_F(OpGatherOutTest, ChannelsLastWithSmallerIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  Tensor self = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  // Each index is smaller than self in dims other than the one it gathers
  // along, so going through index skips over elements of self.
  const int64_t dims[4] = {3, 1, 0, 2};
  const std::vector<int32_t> sizes[4] = {
      {1, 2, 1, 2}, {2, 1, 2, 2}, {2, 1, 1, 3}, {1, 2, 2, 1}};
  const Tensor indices[4] = {
      tf_index.make(sizes[0], {1, 2, 0, 2}),
      tf_index.make(sizes[1], {1, 1, 1, 1, 1, 0, 0, 1}),
      tf_index.make(sizes[2], {0, 1, 1, 0, 0, 1}),
      tf_index.make(sizes[3], {0, 0, 0, 1})};
  const Tensor expected[4] = {
      tf_data.make(sizes[0], {1, 2, 6, 8}),
      tf_data.make(sizes[1], {6, 7, 9, 10, 18, 13, 15, 22}),
      tf_data.make(sizes[2], {0, 13, 14, 0, 1, 14}),
      tf_data.make(sizes[3], {0, 0, 6, 9})};

  // Each operand takes either dim order, independently of the others.
  for (int i = 0; i < 4; ++i) {
    for (int layout = 0; layout < 8; ++layout) {
      const bool self_cl = layout & 1;
      const bool index_cl = layout & 2;
      const bool out_cl = layout & 4;
      Tensor out = out_cl ? tf_data.zeros_channels_last(sizes[i])
                          : tf_data.zeros(sizes[i]);
      op_gather_out(
          self_cl ? tf_data.channels_last_like(self) : self,
          dims[i],
          index_cl ? tf_index.channels_last_like(indices[i]) : indices[i],
          false,
          out);
      EXPECT_TENSOR_EQ(
          out, out_cl ? tf_data.channels_last_like(expected[i]) : expected[i]);
    }
  }
}

#ifndef USE_ATEN_LIB
TEST_F(OpGatherOutTest, TensorsWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  // A tensor without strides is read and written through its dim order:
  // here a channels-last input and index into a default-dim-order output, all
  // without strides, and strided ones into a channels-last output without
  // strides.
  TensorImpl::SizesType sizes[4] = {2, 2, 2, 3};
  TensorImpl::DimOrderType channels_last[4] = {0, 2, 3, 1};
  Tensor input = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  Tensor index = tf_index.make(
      {2, 2, 2, 3},
      {2, 0, 1, 1, 1, 0, 0, 2, 2, 2, 1, 0, 1, 0, 0, 0, 1, 2, 2, 2, 1, 0, 0, 1});
  Tensor expected = tf_data.make(
      {2, 2, 2, 3}, {2,  0,  1,  4,  4,  3,  6,  8,  8,  11, 10, 9,
                     13, 12, 12, 15, 16, 17, 20, 20, 19, 21, 21, 22});

  Tensor cl_input = tf_data.channels_last_like(input);
  std::vector<float> in_data(
      cl_input.const_data_ptr<float>(), cl_input.const_data_ptr<float>() + 24);
  TensorImpl in_impl(
      ScalarType::Float, 4, sizes, in_data.data(), channels_last);
  Tensor cl_index = tf_index.channels_last_like(index);
  std::vector<int64_t> index_data(
      cl_index.const_data_ptr<int64_t>(),
      cl_index.const_data_ptr<int64_t>() + 24);
  TensorImpl index_impl(
      ScalarType::Long, 4, sizes, index_data.data(), channels_last);
  std::vector<float> out_data(24);
  TensorImpl out_impl(ScalarType::Float, 4, sizes, out_data.data());
  Tensor in_without_strides(&in_impl);
  Tensor index_without_strides(&index_impl);
  Tensor out_without_strides(&out_impl);
  op_gather_out(
      in_without_strides, 3, index_without_strides, false, out_without_strides);
  EXPECT_EQ(
      out_data,
      std::vector<float>(
          expected.const_data_ptr<float>(),
          expected.const_data_ptr<float>() + 24));

  std::vector<float> cl_out_data(24);
  TensorImpl cl_out_impl(
      ScalarType::Float, 4, sizes, cl_out_data.data(), channels_last);
  Tensor cl_out_without_strides(&cl_out_impl);
  op_gather_out(input, 3, index, false, cl_out_without_strides);
  Tensor cl_expected = tf_data.channels_last_like(expected);
  EXPECT_EQ(
      cl_out_data,
      std::vector<float>(
          cl_expected.const_data_ptr<float>(),
          cl_expected.const_data_ptr<float>() + 24));
}
#endif

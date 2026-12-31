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

class OpScatterAddOutTest : public OperatorTest {
 protected:
  Tensor& op_scatter_add_out(
      const Tensor& self,
      int64_t dim,
      const Tensor& index,
      const Tensor& src,
      Tensor& out) {
    return torch::executor::aten::scatter_add_outf(
        context_, self, dim, index, src, out);
  }

  // Common testing for the operator
  template <ScalarType DATA_DTYPE>
  void test_scatter_add_out() {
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
    Tensor self = tf_data.zeros(sizes);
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
    op_scatter_add_out(self, 0, index, src, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out, tf_data.make(
          sizes,
          {
            7, 0, 0,  0, 0,
            0, 9, 0,  0, 0,
            0, 0, 11, 0, 0
          }));
    // clang-format on

    // Valid input should give the expected output
    op_scatter_add_out(self, 1, index, src, out);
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

    op_scatter_add_out(self, 1, index, src, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out,
        tf_data.make(
            /*sizes=*/{2, 3, 3},
            {
              // [0, :, :]
              9, 1,  1,
              5, 3,  1,
              1, 14, 1,

              // [1, :, :]
              1, 1,  1,
              1, 1,  1,
              1, 1,  1
            }));
    // clang-format on

    out = tf_data.zeros(/*sizes=*/{2, 3, 3});
    op_scatter_add_out(self, 2, index, src, out);
    // clang-format off
    EXPECT_TENSOR_EQ(
        out,
        tf_data.make(
            /*sizes=*/{2, 3, 3},
            {
              // [0, :, :]
              2, 3, 1,
              1, 5, 6,
              8, 1, 9,

              // [1, :, :]
              1, 1, 1,
              1, 1, 1,
              1, 1, 1
            }));
    // clang-format on
  }

  // Invalid dimensions
  template <ScalarType DATA_DTYPE>
  void test_scatter_add_out_invalid_dim() {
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
        context_, op_scatter_add_out(self, -3, index, src, out));
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_add_out(self, 2, index, src, out));

    // Self, index and src hsould have same number of dimensions
    src = tf_data.zeros(/*sizes=*/{2, 2, 2});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_add_out(self, 0, index, src, out));

    src = tf_data.zeros(/*sizes=*/{5, 5});
    index = tf_index.zeros(/*sizes=*/{2, 2, 2});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_add_out(self, 0, index, src, out));

    // Size of dimension of index should be smaller than the size of that
    // dimension of src
    index = tf_index.zeros(/*sizes=*/{4, 6});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_add_out(self, 0, index, src, out));

    // Size of dimension of index should be smaller than the size of that
    // dimension of self if dimension != dim
    index = tf_index.zeros(/*sizes=*/{4, 5});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_add_out(self, 1, index, src, out));

    // Index out of bound for self in dim
    index = tf_index.make(/*sizes=*/{2, 3}, {0, 1, 3, 0, 1, 3});
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_add_out(self, 0, index, src, out));
  }

  // Mismatched shape
  template <ScalarType DATA_DTYPE>
  void test_scatter_add_out_mismatched_shape() {
    TensorFactory<ScalarType::Long> tf_index;
    TensorFactory<DATA_DTYPE> tf_data;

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
    Tensor self = tf_data.zeros(/*sizes=*/{3, 5});
    Tensor out = tf_data.zeros(/*sizes=*/{2, 5});

    // self and out should be of the same shape
    ET_EXPECT_KERNEL_FAILURE(
        context_, op_scatter_add_out(self, 0, index, src, out));
  }

  /* %python
  import torch
  torch.manual_seed(0)
  input_shape = (2, 3, 4)
  input = torch.randint(10, input_shape)
  dim = 2
  index = torch.randint(input.size(dim), input_shape)
  src = torch.randint(10, input_shape)
  expected = torch.scatter_add(input, dim, index, src)

  scatter_add_template = f"""
    {declare_tensor_factory("ScalarType::Int", "tf")}
    {declare_tensor_factory("ScalarType::Long", "tf_index")}

    {declare_tensor_make_t("input", "tf")}
    {declare_tensor_make_t("index", "tf_index")}
    {declare_tensor_make_t("src", "tf")}
    {declare_tensor_make_t("expected", "tf")}
    {declare_tensor_zeros("out_shape, dynamism", "tf", "out")}

    op_scatter_add_out(input, $dim$, index, src, out);
    EXPECT_TENSOR_EQ(out, expected);""" */

  void test_dynamic_shape(
      const std::vector<int32_t>& out_shape,
      enum torch::executor::TensorShapeDynamism dynamism) {
    /* %python
    %rewrite(scatter_add_template) */

    TensorFactory<ScalarType::Int> tf;
    TensorFactory<ScalarType::Long> tf_index;

    Tensor input = tf.make({2, 3, 4}, {4, 9, 3, 0, 3, 9, 7, 3, 7, 3, 1, 6,
                                       6, 9, 8, 6, 6, 8, 4, 3, 6, 9, 1, 4});
    Tensor index =
        tf_index.make({2, 3, 4}, {0, 1, 1, 1, 1, 0, 1, 0, 3, 0, 3, 1,
                                  2, 3, 3, 0, 2, 3, 0, 1, 3, 1, 3, 3});
    Tensor src = tf.make({2, 3, 4}, {2, 1, 0, 9, 3, 1, 1, 0, 3, 6, 6, 7,
                                     9, 6, 3, 4, 5, 0, 8, 2, 8, 2, 7, 5});
    Tensor expected =
        tf.make({2, 3, 4}, {6,  19, 3,  0,  4,  13, 7, 3, 13, 10, 1, 15,
                            10, 9,  17, 15, 14, 10, 9, 3, 6,  11, 1, 24});
    Tensor out = tf.zeros(out_shape, dynamism);

    op_scatter_add_out(input, 2, index, src, out);
    EXPECT_TENSOR_EQ(out, expected);
  }
};

TEST_F(OpScatterAddOutTest, AllValidInputOutputSupport) {
#define TEST_ENTRY(CTYPE, DTYPE) test_scatter_add_out<ScalarType::DTYPE>();
  ET_FORALL_REALHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpScatterAddOutTest, InfinityAndNANTest) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  const std::vector<int32_t> sizes = {3, 5};

  // clang-format off
  Tensor src = tf_data.make(
      /*sizes=*/{2, 5},
      {
        INFINITY, -INFINITY, NAN,       2.33, 3.14,
        NAN,      INFINITY,  -INFINITY, 3.14, 2.33
      });
  // clang-format on
  Tensor self = tf_data.ones(sizes);
  Tensor out = tf_data.zeros(sizes);
  Tensor index = tf_index.make(/*sizes=*/{2, 3}, {0, 1, 2, 0, 1, 2});

  // Valid input should give the expected output
  op_scatter_add_out(self, 0, index, src, out);
  // clang-format off
  EXPECT_TENSOR_CLOSE(
      out,
      tf_data.make(sizes,
      {
        NAN, 1,   1,   1, 1,
        1,   NAN, 1,   1, 1,
        1,   1,   NAN, 1, 1
      }));
  // clang-format on
}

TEST_F(OpScatterAddOutTest, InvalidDimensionsDies) {
#define TEST_ENTRY(CTYPE, DTYPE) \
  test_scatter_add_out_invalid_dim<ScalarType::DTYPE>();
  ET_FORALL_REAL_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpScatterAddOutTest, MismatchedShapeDies) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle mismatched shape");
#define TEST_ENTRY(CTYPE, DTYPE) \
  test_scatter_add_out_mismatched_shape<ScalarType::DTYPE>();
  ET_FORALL_REAL_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpScatterAddOutTest, MismatchedInputDtypesDies) {
  TensorFactory<ScalarType::Byte> tf_byte;
  TensorFactory<ScalarType::Char> tf_char;
  TensorFactory<ScalarType::Long> tf_long;
  const std::vector<int32_t> sizes = {3, 5};
  // clang-format off
  Tensor src = tf_char.make(/*sizes=*/{2, 5},
    {
      1, 2, 3, 4, 5,
      6, 7, 8, 9, 10
    });
  Tensor index = tf_byte.make(/*sizes=*/{2, 3},
    {
      0, 1, 2,
      0, 1, 2
    });
  // clang-format on
  Tensor self = tf_char.zeros(sizes);
  Tensor out = tf_char.zeros(sizes);

  // Types other than long for index should die
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_add_out(self, 0, index, src, out));

  // Mismatched dtype of src and self should die
  // clang-format off
  src = tf_char.make(/*sizes=*/{2, 5},
    {
      1, 2, 3, 4, 5,
      6, 7, 8, 9, 10
    });
  // clang-format on
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_add_out(self, 0, index, src, out));
  // clang-format off
  src = tf_byte.make(/*sizes=*/{2, 5},
    {
      1, 2, 3, 4, 5,
      6, 7, 8, 9, 10
    });
  // clang-format on
  self = tf_byte.zeros(sizes);
  out = tf_char.zeros(sizes);

  // Mismatched dtype of self and out should die
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_add_out(self, 0, index, src, out));
}

TEST_F(OpScatterAddOutTest, DynamicShapeUpperBoundSameAsExpected) {
  test_dynamic_shape(
      {2, 3, 4}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpScatterAddOutTest, DynamicShapeUpperBoundLargerThanExpected) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->output_resize,
      "Dynamic shape not supported");
  test_dynamic_shape(
      {10, 10, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpScatterAddOutTest, DynamicShapeUnbound) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->output_resize,
      "Dynamic shape not supported");
  test_dynamic_shape(
      {1, 1, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND);
}

TEST_F(OpScatterAddOutTest, ValidOneDimInputAndZeroDimIndexAndOneDimSrc) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  Tensor index = tf_index.make({}, {1});
  Tensor src = tf_data.make({3}, {5, 6, 7});
  Tensor out = tf_data.zeros({3});
  op_scatter_add_out(self, 0, index, src, out);
  EXPECT_TENSOR_EQ(out, tf_data.make({3}, {10, 25, 30}));
}

TEST_F(OpScatterAddOutTest, ValidZeroDimInputAndZeroDimIndexAndOneDimSrc) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {10});
  Tensor index = tf_index.make({}, {0});
  Tensor src = tf_data.make({3}, {5, 6, 7});
  Tensor out = tf_data.zeros({});
  op_scatter_add_out(self, 0, index, src, out);
  EXPECT_TENSOR_EQ(out, tf_data.make({}, {15}));
}

TEST_F(OpScatterAddOutTest, ValidZeroDimInputAndOneDimIndexAndOneDimSrc) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({}, {10});
  Tensor index = tf_index.make({3}, {0, 0, 0});
  Tensor src = tf_data.make({3}, {1, 2, 3});
  Tensor out = tf_data.zeros({});
  op_scatter_add_out(self, 0, index, src, out);
  EXPECT_TENSOR_EQ(out, tf_data.make({}, {16}));
}

TEST_F(OpScatterAddOutTest, InvalidOneDimInputAndZeroDimIndexAndOneDimSrc) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  Tensor index = tf_index.make({}, {3});
  Tensor src = tf_data.make({3}, {5, 6, 7});
  Tensor out = tf_data.zeros({3});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_add_out(self, 0, index, src, out));
}

TEST_F(OpScatterAddOutTest, SecondIndexOutOfBoundsDies) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;

  Tensor self = tf_data.make({3}, {10, 20, 30});
  // A check that reads this index as 32-bit values stops halfway, so it
  // sees only 0 and 0.
  Tensor index = tf_index.make({2}, {0, 3});
  Tensor src = tf_data.make({3}, {1, 2, 3});
  Tensor out = tf_data.zeros({3});
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_scatter_add_out(self, 0, index, src, out));
}

TEST_F(OpScatterAddOutTest, ChannelsLastAndMixedDimOrders) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  Tensor self = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  // Channels last stores dim 1 innermost, so scatter along it as well as dim 3.
  // The dim 3 index covers 2 of the 3 columns, so the rest comes from self.
  const int64_t dims[2] = {3, 1};
  const Tensor indices[2] = {
      tf_index.make(
          {2, 2, 2, 2}, {2, 2, 1, 0, 0, 0, 2, 1, 1, 1, 0, 2, 1, 2, 0, 0}),
      tf_index.make({2, 2, 2, 3}, {1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1,
                                   0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1})};
  const Tensor srcs[2] = {
      tf_data.make(
          {2, 2, 2, 2},
          {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65}),
      tf_data.make(
          {2, 2, 2, 3}, {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
                         62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73})};
  const Tensor expected[2] = {
      tf_data.make(
          {2, 2, 2, 3}, {0,  1,   103, 56, 56, 5,  115, 7,  8,  9,   67, 67,
                         12, 130, 14,  75, 16, 78, 18,  81, 83, 150, 22, 23}),
      tf_data.make({2, 2, 2, 3}, {0,   58, 112, 56, 4,   60, 112, 58,
                                  8,   68, 124, 72, 142, 76, 84,  86,
                                  154, 17, 18,  88, 84,  86, 22,  163})};

  // Each operand takes either dim order, independently of the others.
  for (int i = 0; i < 2; ++i) {
    for (int layout = 0; layout < 16; ++layout) {
      const bool self_cl = layout & 1;
      const bool index_cl = layout & 2;
      const bool src_cl = layout & 4;
      const bool out_cl = layout & 8;
      Tensor out = out_cl ? tf_data.zeros_channels_last({2, 2, 2, 3})
                          : tf_data.zeros({2, 2, 2, 3});
      op_scatter_add_out(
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

#ifndef USE_ATEN_LIB
TEST_F(OpScatterAddOutTest, TensorsWithoutStrides) {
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
      {2, 2, 2, 2}, {2, 2, 1, 0, 0, 0, 2, 1, 1, 1, 0, 2, 1, 2, 0, 0});
  Tensor src = tf_data.make(
      {2, 2, 2, 2},
      {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65});
  Tensor expected = tf_data.make(
      {2, 2, 2, 3}, {0,  1,   103, 56, 56, 5,  115, 7,  8,  9,   67, 67,
                     12, 130, 14,  75, 16, 78, 18,  81, 83, 150, 22, 23});

  Tensor cl_input = tf_data.channels_last_like(input);
  std::vector<float> in_data(
      cl_input.const_data_ptr<float>(), cl_input.const_data_ptr<float>() + 24);
  TensorImpl in_impl(
      ScalarType::Float, 4, sizes, in_data.data(), channels_last);
  std::vector<float> out_data(24);
  TensorImpl out_impl(ScalarType::Float, 4, sizes, out_data.data());
  Tensor in_without_strides(&in_impl);
  Tensor out_without_strides(&out_impl);
  op_scatter_add_out(in_without_strides, 3, index, src, out_without_strides);
  EXPECT_EQ(
      out_data,
      std::vector<float>(
          expected.const_data_ptr<float>(),
          expected.const_data_ptr<float>() + 24));

  std::vector<float> cl_out_data(24);
  TensorImpl cl_out_impl(
      ScalarType::Float, 4, sizes, cl_out_data.data(), channels_last);
  Tensor cl_out_without_strides(&cl_out_impl);
  op_scatter_add_out(input, 3, index, src, cl_out_without_strides);
  Tensor cl_expected = tf_data.channels_last_like(expected);
  EXPECT_EQ(
      cl_out_data,
      std::vector<float>(
          cl_expected.const_data_ptr<float>(),
          cl_expected.const_data_ptr<float>() + 24));
}
#endif

TEST_F(OpScatterAddOutTest, ChannelsLastWithSmallerIndex) {
  TensorFactory<ScalarType::Long> tf_index;
  TensorFactory<ScalarType::Float> tf_data;
  Tensor self = tf_data.make(
      {2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  Tensor src = tf_data.make(
      {2, 2, 2, 3}, {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
                     62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73});
  // Each index is smaller than self and src in dims other than the one it
  // scatters along, so going through index skips over elements of both. The
  // last one adds two elements of src to the same element of out.
  const int64_t dims[3] = {3, 1, 3};
  const Tensor indices[3] = {
      tf_index.make({1, 2, 1, 2}, {2, 1, 0, 1}),
      tf_index.make({2, 1, 2, 2}, {0, 0, 1, 0, 0, 0, 1, 1}),
      tf_index.make({1, 2, 1, 2}, {0, 0, 2, 2})};
  const Tensor expected[3] = {
      tf_data.make(
          {2, 2, 2, 3}, {0,  52, 52, 3,  4,  5,  62, 64, 8,  9,  10, 11,
                         12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}),
      tf_data.make(
          {2, 2, 2, 3}, {50, 52, 2,  3,  58, 5,  6,  7,  8,  62, 10, 11,
                         74, 76, 14, 15, 16, 17, 18, 19, 20, 86, 88, 23}),
      tf_data.make(
          {2, 2, 2, 3}, {101, 1,  2,  3,  4,  5,  6,  7,  121, 9,  10, 11,
                         12,  13, 14, 15, 16, 17, 18, 19, 20,  21, 22, 23})};

  // Each operand takes either dim order, independently of the others.
  for (int i = 0; i < 3; ++i) {
    for (int layout = 0; layout < 16; ++layout) {
      const bool self_cl = layout & 1;
      const bool index_cl = layout & 2;
      const bool src_cl = layout & 4;
      const bool out_cl = layout & 8;
      Tensor out = out_cl ? tf_data.zeros_channels_last({2, 2, 2, 3})
                          : tf_data.zeros({2, 2, 2, 3});
      op_scatter_add_out(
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

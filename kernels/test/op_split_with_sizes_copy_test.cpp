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

using namespace ::testing;

class OpSplitWithSizesCopyOutTest : public OperatorTest {
 protected:
  void op_split_with_sizes_copy_out(
      const executorch::aten::Tensor& self,
      executorch::aten::ArrayRef<int64_t> split_sizes,
      int64_t dim,
      executorch::aten::TensorList out) {
    return torch::executor::aten::split_with_sizes_copy_outf(
        context_, self, split_sizes, dim, out);
  }

  void test_tensor_shape_dynamism(
      executorch::aten::TensorShapeDynamism dynamism) {
    torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Float>
        tfFloat;

    executorch::aten::Tensor self = tfFloat.make(
        {2, 6, 3},
        {-31.25,  -92.75,  -39.75,  -3.25,   53.875,  88.25,   -0.625,  -1.125,
         14.75,   42.0,    89.875,  -21.125, -8.0,    -64.125, 23.0,    37.0,
         46.125,  -83.25,  -58.125, 19.625,  -71.125, 64.75,   -1.375,  -83.5,
         -61.375, 13.125,  28.625,  -94.0,   -67.0,   -8.625,  -88.875, -79.125,
         0.375,   -61.375, 65.0,    -99.375});
    ::std::vector<int64_t> split_sizes_vec = {3, 1, 2};
    executorch::aten::ArrayRef<int64_t> split_sizes =
        executorch::aten::ArrayRef<int64_t>(
            split_sizes_vec.data(), split_sizes_vec.size());
    int64_t dim = 1;

    ::std::vector<executorch::aten::Tensor> out_vec;
    if (dynamism == executorch::aten::TensorShapeDynamism::STATIC) {
      out_vec = {
          tfFloat.zeros({2, 3, 3}),
          tfFloat.zeros({2, 1, 3}),
          tfFloat.zeros({2, 2, 3})};
    } else { // dynamism == executorch::aten::TensorShapeDynamism::DYNAMIC_BOUND
      out_vec = {
          tfFloat.zeros(
              {2, 3, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND),
          tfFloat.zeros(
              {2, 1, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND),
          tfFloat.zeros(
              {2, 2, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND)};
    }

    executorch::aten::TensorList out =
        executorch::aten::TensorList(out_vec.data(), out_vec.size());
    ::std::vector<executorch::aten::Tensor> out_expected_vec = {
        tfFloat.make(
            {2, 3, 3},
            {-31.25,
             -92.75,
             -39.75,
             -3.25,
             53.875,
             88.25,
             -0.625,
             -1.125,
             14.75,
             -58.125,
             19.625,
             -71.125,
             64.75,
             -1.375,
             -83.5,
             -61.375,
             13.125,
             28.625}),
        tfFloat.make({2, 1, 3}, {42.0, 89.875, -21.125, -94.0, -67.0, -8.625}),
        tfFloat.make(
            {2, 2, 3},
            {-8.0,
             -64.125,
             23.0,
             37.0,
             46.125,
             -83.25,
             -88.875,
             -79.125,
             0.375,
             -61.375,
             65.0,
             -99.375})};
    executorch::aten::TensorList out_expected = executorch::aten::TensorList(
        out_expected_vec.data(), out_expected_vec.size());
    op_split_with_sizes_copy_out(self, split_sizes, dim, out);
    EXPECT_TENSOR_LISTS_CLOSE(out, out_expected);
  }
};

TEST_F(OpSplitWithSizesCopyOutTest, SanityCheckDim1) {
  test_tensor_shape_dynamism(executorch::aten::TensorShapeDynamism::STATIC);
}

TEST_F(OpSplitWithSizesCopyOutTest, DynamicShape) {
  test_tensor_shape_dynamism(
      executorch::aten::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpSplitWithSizesCopyOutTest, NonDefaultDimOrderDies) {
  torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Float>
      tf;

  executorch::aten::Tensor self = tf.channels_last_like(tf.make(
      {1, 4, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}));
  std::vector<executorch::aten::Tensor> outs = {
      tf.zeros_channels_last({1, 2, 2, 2}),
      tf.zeros_channels_last({1, 2, 2, 2})};
  const std::vector<int64_t> split_sizes = {2, 2};

  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle non-default dim order");

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_split_with_sizes_copy_out(
          self,
          executorch::aten::ArrayRef<int64_t>(
              split_sizes.data(), split_sizes.size()),
          1,
          executorch::aten::TensorList(outs.data(), outs.size())));
}

TEST_F(OpSplitWithSizesCopyOutTest, EmptySplit) {
  torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Float>
      tf;
  executorch::aten::Tensor self = tf.make({4}, {1, 2, 3, 4});
  std::vector<executorch::aten::Tensor> outs = {
      tf.zeros({2}), tf.zeros({0}), tf.zeros({2})};
  const std::vector<int64_t> split_sizes = {2, 0, 2};

  op_split_with_sizes_copy_out(
      self,
      executorch::aten::ArrayRef<int64_t>(
          split_sizes.data(), split_sizes.size()),
      0,
      executorch::aten::TensorList(outs.data(), outs.size()));
  EXPECT_TENSOR_EQ(outs[0], tf.make({2}, {1, 2}));
  EXPECT_TENSOR_EQ(outs[2], tf.make({2}, {3, 4}));
}

TEST_F(OpSplitWithSizesCopyOutTest, SplitSizesMustFitTheDim) {
  torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Float>
      tf;
  executorch::aten::Tensor self = tf.make({4}, {1, 2, 3, 4});
  std::vector<executorch::aten::Tensor> outs = {tf.zeros({3}), tf.zeros({2})};
  // Each split size fits the dim on its own; together they do not.
  const std::vector<int64_t> split_sizes = {3, 2};

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_split_with_sizes_copy_out(
          self,
          executorch::aten::ArrayRef<int64_t>(
              split_sizes.data(), split_sizes.size()),
          0,
          executorch::aten::TensorList(outs.data(), outs.size())));
}

TEST_F(OpSplitWithSizesCopyOutTest, DimOutOfRange) {
  torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Float>
      tf;
  executorch::aten::Tensor self = tf.make({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
  std::vector<executorch::aten::Tensor> outs = {
      tf.zeros({2, 2}), tf.zeros({2, 2})};
  const std::vector<int64_t> split_sizes = {2, 2};

  // Normalizing -3 once leaves it negative on a two-dim tensor.
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_split_with_sizes_copy_out(
          self,
          executorch::aten::ArrayRef<int64_t>(
              split_sizes.data(), split_sizes.size()),
          -3,
          executorch::aten::TensorList(outs.data(), outs.size())));
}

TEST_F(OpSplitWithSizesCopyOutTest, WrappingSplitSizes) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "The ATen target runs ATen's kernel, not this check");
  torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Float>
      tf;
  executorch::aten::Tensor self = tf.make({4}, {1, 2, 3, 4});

  // These split sizes sum to 2^64 + 4, so an unchecked int64 sum wraps back
  // to the dim size of 4. Narrowed to 32-bit SizesType they are
  // {0, 0, 0, 3, 1}, which is what the outputs below are shaped for, while
  // the copy itself would run the full int64 counts.
  const int64_t huge = int64_t{1} << 62;
  const int64_t wrap = int64_t{1} << 32;
  const std::vector<int64_t> split_sizes = {
      huge, huge, huge, huge - wrap + 3, wrap + 1};
  std::vector<executorch::aten::Tensor> outs = {
      tf.zeros({0}), tf.zeros({0}), tf.zeros({0}), tf.zeros({3}), tf.zeros({1})};

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_split_with_sizes_copy_out(
          self,
          executorch::aten::ArrayRef<int64_t>(
              split_sizes.data(), split_sizes.size()),
          0,
          executorch::aten::TensorList(outs.data(), outs.size())));
}

TEST_F(OpSplitWithSizesCopyOutTest, OutputsMustShareADtype) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "The ATen target runs ATen's kernel, not this check");
  torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Float>
      tf;
  torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Double>
      tf_double;
  torch::executor::testing::TensorFactory<executorch::aten::ScalarType::Byte>
      tf_byte;
  executorch::aten::Tensor self = tf.make({4}, {1, 2, 3, 4});
  const std::vector<int64_t> split_sizes = {2, 2};

  // Converting the input on the way out stays valid.
  std::vector<executorch::aten::Tensor> outs = {
      tf_double.zeros({2}), tf_double.zeros({2})};
  op_split_with_sizes_copy_out(
      self,
      executorch::aten::ArrayRef<int64_t>(
          split_sizes.data(), split_sizes.size()),
      0,
      executorch::aten::TensorList(outs.data(), outs.size()));
  EXPECT_TENSOR_EQ(outs[0], tf_double.make({2}, {1, 2}));
  EXPECT_TENSOR_EQ(outs[1], tf_double.make({2}, {3, 4}));

  // The kernel writes every output as out[0]'s dtype, so a Byte second
  // output would take eight-byte elements in a buffer sized for one.
  std::vector<executorch::aten::Tensor> mixed_outs = {
      tf_double.zeros({2}), tf_byte.zeros({2})};
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_split_with_sizes_copy_out(
          self,
          executorch::aten::ArrayRef<int64_t>(
              split_sizes.data(), split_sizes.size()),
          0,
          executorch::aten::TensorList(
              mixed_outs.data(), mixed_outs.size())));
}

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h>
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/kernels/test/supported_features.h>
#include <executorch/kernels/test/supported_features_skip.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::aten::sort_outf;
using torch::executor::testing::TensorFactory;

class OpSortTest : public OperatorTest {
 protected:
  TensorFactory<ScalarType::Long> longs;

  template <ScalarType dtype>
  void check_dtype() {
    TensorFactory<dtype> tf;
    auto x = tf.make({2, 3}, {3, 1, 2, 1, 3, 2});
    auto values = tf.zeros({2, 3});
    auto indices = longs.zeros({2, 3});
    sort_outf(context_, x, -1, false, values, indices);
    EXPECT_TENSOR_EQ(values, tf.make({2, 3}, {1, 2, 3, 1, 2, 3}));
    EXPECT_TENSOR_EQ(indices, longs.make({2, 3}, {1, 2, 0, 0, 2, 1}));
  }

  template <ScalarType dtype>
  void check_default_nan_order() {
    TensorFactory<dtype> tf;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto x = tf.make({5}, {nan, 1, 3, nan, -2});
    auto values = tf.zeros({5});
    auto indices = longs.zeros({5});
    sort_outf(context_, x, -1, false, values, indices);
    EXPECT_TENSOR_EQ(values, tf.make({5}, {-2, 1, 3, nan, nan}));
    sort_outf(context_, x, -1, true, values, indices);
    EXPECT_TENSOR_EQ(values, tf.make({5}, {nan, nan, 3, 1, -2}));
  }
};

TEST_F(OpSortTest, LastDim) {
#define CHECK_DTYPE(ctype, dtype) check_dtype<ScalarType::dtype>();
  ET_FORALL_REALHBF16_TYPES(CHECK_DTYPE)
#undef CHECK_DTYPE
  check_dtype<ScalarType::UInt16>();
  check_dtype<ScalarType::UInt32>();
  check_dtype<ScalarType::UInt64>();
}

TEST_F(OpSortTest, StableBool) {
  TensorFactory<ScalarType::Bool> tf;
  auto x = tf.make({4}, {false, true, false, true});
  auto values = tf.zeros({4});
  auto indices = longs.zeros({4});
  sort_outf(context_, x, true, 0, true, values, indices);
  EXPECT_TENSOR_EQ(values, tf.make({4}, {true, true, false, false}));
  EXPECT_TENSOR_EQ(indices, longs.make({4}, {1, 3, 0, 2}));
}

TEST_F(OpSortTest, DefaultNaNOrder) {
  check_default_nan_order<ScalarType::Float>();
  check_default_nan_order<ScalarType::Half>();
  check_default_nan_order<ScalarType::BFloat16>();
}

TEST_F(OpSortTest, DefaultSortWithDuplicateValues) {
  constexpr int32_t size = 24;
  std::vector<int64_t> data;
  for (int32_t i = 0; i < size; ++i) {
    data.push_back(i % 5 - 2);
  }
  auto x = longs.make({size}, data);
  auto values = longs.zeros({size});
  auto indices = longs.zeros({size});
  for (bool descending : {false, true}) {
    SCOPED_TRACE(descending);
    sort_outf(context_, x, 0, descending, values, indices);
    const auto* sorted = values.const_data_ptr<int64_t>();
    EXPECT_TRUE(
        std::is_sorted(
            sorted, sorted + size, [descending](int64_t a, int64_t b) {
              return descending ? a > b : a < b;
            }));
    std::array<bool, size> seen{};
    for (int32_t i = 0; i < size; ++i) {
      const int64_t index = indices.const_data_ptr<int64_t>()[i];
      ASSERT_GE(index, 0);
      ASSERT_LT(index, size);
      EXPECT_FALSE(seen[index]);
      seen[index] = true;
      EXPECT_EQ(sorted[i], data[index]);
    }
  }
}

TEST_F(OpSortTest, StableTiesOnStridedDim) {
  auto x = longs.make({4, 2}, {2, 1, 1, 3, 2, 3, 1, 2});
  auto values = longs.zeros({4, 2});
  auto indices = longs.zeros({4, 2});
  sort_outf(context_, x, true, 0, false, values, indices);
  EXPECT_TENSOR_EQ(values, longs.make({4, 2}, {1, 1, 1, 2, 2, 3, 2, 3}));
  EXPECT_TENSOR_EQ(indices, longs.make({4, 2}, {1, 0, 3, 3, 0, 1, 2, 2}));
}

TEST_F(OpSortTest, MiddleDimAndDynamicOutputs) {
  using torch::executor::TensorShapeDynamism;
  auto x = longs.make({2, 3, 2}, {1, 9, 3, 8, 2, 7, 6, 2, 5, 1, 4, 3});
  auto values = longs.zeros({3, 4, 3}, TensorShapeDynamism::DYNAMIC_BOUND);
  auto indices = longs.zeros({3, 4, 3}, TensorShapeDynamism::DYNAMIC_BOUND);
  sort_outf(context_, x, std::nullopt, -2, true, values, indices);
  EXPECT_TENSOR_EQ(
      values, longs.make({2, 3, 2}, {3, 9, 2, 8, 1, 7, 6, 3, 5, 2, 4, 1}));
  EXPECT_TENSOR_EQ(
      indices, longs.make({2, 3, 2}, {1, 0, 2, 1, 0, 2, 0, 2, 1, 0, 2, 1}));
}

TEST_F(OpSortTest, StableAcrossManySlices) {
  constexpr int rows = 96;
  constexpr int width = 1024;
  TensorFactory<ScalarType::Int> tf;
  std::vector<int32_t> data;
  std::vector<int32_t> expected_values;
  std::vector<int64_t> expected_indices;
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < width; ++col) {
      data.push_back(row + col % 2);
      expected_values.push_back(row + col / (width / 2));
      expected_indices.push_back(2 * (col % (width / 2)) + col / (width / 2));
    }
  }
  auto x = tf.make({rows, width}, data);
  auto values = tf.zeros({rows, width});
  auto indices = longs.zeros({rows, width});
  sort_outf(context_, x, true, 1, false, values, indices);
  EXPECT_TENSOR_EQ(values, tf.make({rows, width}, expected_values));
  EXPECT_TENSOR_EQ(indices, longs.make({rows, width}, expected_indices));
}

TEST_F(OpSortTest, StableNaNsAndSignedZero) {
  TensorFactory<ScalarType::Float> tf;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  auto x = tf.make({7}, {nan, -0.f, inf, 0.f, nan, -inf, -0.f});
  auto values = tf.zeros({7});
  auto indices = longs.zeros({7});
  for (bool descending : {false, true}) {
    sort_outf(context_, x, true, 0, descending, values, indices);
    auto expected = descending ? longs.make({7}, {0, 4, 2, 1, 3, 6, 5})
                               : longs.make({7}, {5, 1, 3, 6, 2, 0, 4});
    ASSERT_TENSOR_EQ(indices, expected);
    for (int i = 0; i < 7; ++i) {
      const float want =
          x.const_data_ptr<float>()[expected.const_data_ptr<int64_t>()[i]];
      const float got = values.const_data_ptr<float>()[i];
      if (std::isnan(want)) {
        EXPECT_TRUE(std::isnan(got));
      } else {
        EXPECT_EQ(got, want);
        EXPECT_EQ(std::signbit(got), std::signbit(want));
      }
    }
  }
}

TEST_F(OpSortTest, ChannelsLast) {
  auto x =
      longs.channels_last_like(longs.make({1, 2, 1, 3}, {2, 1, 3, 1, 4, 0}));
  auto values = longs.zeros_channels_last({1, 2, 1, 3});
  auto indices = longs.zeros_channels_last({1, 2, 1, 3});
  sort_outf(context_, x, 3, false, values, indices);
  EXPECT_TENSOR_EQ(
      values,
      longs.channels_last_like(longs.make({1, 2, 1, 3}, {1, 2, 3, 0, 1, 4})));
  EXPECT_TENSOR_EQ(
      indices,
      longs.channels_last_like(longs.make({1, 2, 1, 3}, {1, 0, 2, 2, 0, 1})));

  sort_outf(context_, x, 1, false, values, indices);
  EXPECT_TENSOR_EQ(
      values,
      longs.channels_last_like(longs.make({1, 2, 1, 3}, {1, 1, 0, 2, 4, 3})));
  EXPECT_TENSOR_EQ(
      indices,
      longs.channels_last_like(longs.make({1, 2, 1, 3}, {1, 0, 1, 0, 1, 0})));
}

TEST_F(OpSortTest, ValuesAliasInput) {
  auto x = longs.make({4}, {7, 2, 9, 3});
  auto indices = longs.zeros({4});
  sort_outf(context_, x, 0, false, x, indices);
  EXPECT_TENSOR_EQ(x, longs.make({4}, {2, 3, 7, 9}));
  EXPECT_TENSOR_EQ(indices, longs.make({4}, {1, 3, 0, 2}));
}

TEST_F(OpSortTest, IndicesAliasInput) {
  auto x = longs.make({4}, {7, 2, 9, 3});
  auto values = longs.zeros({4});
  sort_outf(context_, x, 0, true, values, x);
  EXPECT_TENSOR_EQ(values, longs.make({4}, {9, 7, 3, 2}));
  EXPECT_TENSOR_EQ(x, longs.make({4}, {2, 0, 3, 1}));
}

TEST_F(OpSortTest, ScalarAndEmpty) {
  auto x = longs.make({}, {7});
  auto values = longs.zeros({});
  auto indices = longs.ones({});
  for (auto dim : {0, -1}) {
    sort_outf(context_, x, dim, true, values, indices);
    EXPECT_TENSOR_EQ(values, x);
    EXPECT_TENSOR_EQ(indices, longs.zeros({}));
  }
  auto empty = longs.zeros({2, 0});
  auto empty_values = longs.zeros({2, 0});
  auto empty_indices = longs.zeros({2, 0});
  for (auto dim : {0, 1}) {
    sort_outf(context_, empty, dim, false, empty_values, empty_indices);
    EXPECT_TENSOR_EQ(empty_values, empty);
    EXPECT_TENSOR_EQ(empty_indices, empty);
  }
}

TEST_F(OpSortTest, InvalidDim) {
  auto x = longs.ones({2, 3});
  auto values = longs.zeros({2, 3});
  auto indices = longs.zeros({2, 3});
  ET_EXPECT_KERNEL_FAILURE(
      context_, sort_outf(context_, x, -3, false, values, indices));
}

TEST_F(OpSortTest, MixedDimOrder) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen supports outputs with a different dim order");
  auto x = longs.ones({1, 2, 2, 3});
  auto values = longs.zeros_channels_last({1, 2, 2, 3});
  auto indices = longs.zeros({1, 2, 2, 3});
  ET_EXPECT_KERNEL_FAILURE(
      context_, sort_outf(context_, x, -1, false, values, indices));
}

TEST_F(OpSortTest, InvalidIndicesDtype) {
  TensorFactory<ScalarType::Int> tf;
  auto x = tf.ones({2});
  auto values = tf.zeros({2});
  auto indices = tf.zeros({2});
  ET_EXPECT_KERNEL_FAILURE(
      context_, sort_outf(context_, x, 0, false, values, indices));
}

TEST_F(OpSortTest, InvalidValuesDtype) {
  TensorFactory<ScalarType::Float> tf;
  auto x = tf.ones({2});
  auto values = longs.zeros({2});
  auto indices = longs.zeros({2});
  ET_EXPECT_KERNEL_FAILURE(
      context_, sort_outf(context_, x, 0, false, values, indices));
}

TEST_F(OpSortTest, MismatchedStaticValuesSize) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen resizes output tensors");
  auto x = longs.ones({3});
  auto values = longs.zeros({2});
  auto indices = longs.zeros({3});
  ET_EXPECT_KERNEL_FAILURE(
      context_, sort_outf(context_, x, 0, false, values, indices));
}

TEST_F(OpSortTest, MismatchedStaticIndicesSize) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen resizes output tensors");
  auto x = longs.ones({3});
  auto values = longs.zeros({3});
  auto indices = longs.zeros({2});
  ET_EXPECT_KERNEL_FAILURE(
      context_, sort_outf(context_, x, 0, false, values, indices));
}

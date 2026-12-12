/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/test/utils/DeathTest.h>
#include <cmath>
#include <limits>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::ET_RUNTIME_NAMESPACE::extract_scalar_tensor;
using executorch::runtime::Error;
using executorch::runtime::testing::TensorFactory;

class TensorUtilTest : public ::testing::Test {
 protected:
  // Factories for tests to use. These will be torn down and recreated for each
  // test case.
  TensorFactory<ScalarType::Byte> tf_byte_;
  TensorFactory<ScalarType::Int> tf_int_;
  TensorFactory<ScalarType::Float> tf_float_;
  TensorFactory<ScalarType::Double> tf_double_;
  TensorFactory<ScalarType::Bool> tf_bool_;

  static void SetUpTestSuite() {
    // Fork-based death tests deadlock when libtorch's thread pool (~40
    // threads) is active; use threadsafe style.
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  }

  void SetUp() override {
    // As some of these tests cause ET_LOG to be called, the PAL must be
    // initialized first by calling runtime_init();
    executorch::runtime::runtime_init();
  }
};

TEST_F(TensorUtilTest, IdentityChecks) {
  Tensor t = tf_byte_.ones({2, 2});

  // A tensor is the same shape as itself.
  ET_CHECK_SAME_SHAPE2(t, t);
  ET_CHECK_SAME_SHAPE3(t, t, t);

  // A tensor is the same dtype as itself.
  ET_CHECK_SAME_DTYPE2(t, t);
  ET_CHECK_SAME_DTYPE3(t, t, t);

  // A tensor is the same shape and dtype as itself.
  ET_CHECK_SAME_SHAPE_AND_DTYPE2(t, t);
  ET_CHECK_SAME_SHAPE_AND_DTYPE3(t, t, t);
}

TEST_F(TensorUtilTest, SameShapesDifferentDtypes) {
  // Three different tensors with the same shape but different dtypes.
  Tensor a = tf_byte_.ones({2, 2});
  Tensor b = tf_int_.ones({2, 2});
  Tensor c = tf_float_.ones({2, 2});

  // The tensors have the same shapes.
  ET_CHECK_SAME_SHAPE2(a, b);
  ET_CHECK_SAME_SHAPE3(a, b, c);

  // Not the same dtypes. Check both positions.
  ET_EXPECT_DEATH(ET_CHECK_SAME_DTYPE2(a, b), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_DTYPE2(b, a), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE_AND_DTYPE2(a, b), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE_AND_DTYPE2(b, a), "Tensors do not match");

  // Test with a mismatching tensor in all positions, where the other two agree.
  ET_EXPECT_DEATH(ET_CHECK_SAME_DTYPE3(a, b, b), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_DTYPE3(b, a, b), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_DTYPE3(b, b, a), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE_AND_DTYPE3(a, b, b), "");
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE_AND_DTYPE3(b, a, b), "");
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE_AND_DTYPE3(b, b, a), "");
}

TEST_F(TensorUtilTest, DifferentShapesSameDtypes) {
  // Two different tensors with different shapes but the same dtypes,
  // dimensions, and number of elements.
  Tensor a = tf_int_.ones({1, 4});
  Tensor b = tf_int_.ones({2, 2});
  // A third tensor with the same shape and dtype as b.
  Tensor b2 = tf_int_.ones({2, 2});

  // The different tensors are not the same shape. Check both positions.
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE2(a, b), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE2(b, a), "Tensors do not match");

  // Test with the different tensor in all positions.
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE3(a, b, b2), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE3(b, a, b2), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE3(b, b2, a), "Tensors do not match");

  // They are the same dtypes.
  ET_CHECK_SAME_DTYPE2(a, b);
  ET_CHECK_SAME_DTYPE2(b, a);
  ET_CHECK_SAME_DTYPE3(a, b, b2);
  ET_CHECK_SAME_DTYPE3(b, a, b2);
  ET_CHECK_SAME_DTYPE3(b, b2, a);

  // But not the same shape-and-dtype.
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE_AND_DTYPE2(a, b), "Tensors do not match");
  ET_EXPECT_DEATH(ET_CHECK_SAME_SHAPE_AND_DTYPE2(b, a), "Tensors do not match");
  ET_EXPECT_DEATH(
      ET_CHECK_SAME_SHAPE_AND_DTYPE3(a, b, b2), "Tensors do not match");
  ET_EXPECT_DEATH(
      ET_CHECK_SAME_SHAPE_AND_DTYPE3(b, a, b2), "Tensors do not match");
  ET_EXPECT_DEATH(
      ET_CHECK_SAME_SHAPE_AND_DTYPE3(b, b2, a), "Tensors do not match");
}

TEST_F(TensorUtilTest, ZeroDimensionalTensor) {
  // Create a zero-dimensional tensor.
  Tensor t = tf_int_.ones({});

  // Demonstrate that the tensor has zero dimensions.
  EXPECT_EQ(t.dim(), 0);

  // Make sure nothing blows up when the tensor has zero dimensions.
  ET_CHECK_SAME_SHAPE2(t, t);
  ET_CHECK_SAME_SHAPE3(t, t, t);
  ET_CHECK_SAME_DTYPE2(t, t);
  ET_CHECK_SAME_DTYPE3(t, t, t);
  ET_CHECK_SAME_SHAPE_AND_DTYPE2(t, t);
  ET_CHECK_SAME_SHAPE_AND_DTYPE3(t, t, t);
}

TEST_F(TensorUtilTest, EmptyTensor) {
  // Create a tensor with no elements by providing a zero-width dimension.
  Tensor t = tf_int_.ones({0});

  // Demonstrate that the tensor has no elements.
  EXPECT_EQ(t.nbytes(), 0);
  EXPECT_EQ(t.numel(), 0);

  // Make sure nothing blows up when the tensor has no elements.
  ET_CHECK_SAME_SHAPE2(t, t);
  ET_CHECK_SAME_SHAPE3(t, t, t);
  ET_CHECK_SAME_DTYPE2(t, t);
  ET_CHECK_SAME_DTYPE3(t, t, t);
  ET_CHECK_SAME_SHAPE_AND_DTYPE2(t, t);
  ET_CHECK_SAME_SHAPE_AND_DTYPE3(t, t, t);
}

TEST_F(TensorUtilTest, CopyEmptyTensorData) {
  Tensor destination = tf_int_.zeros({3, 0});
  Tensor source = tf_int_.zeros({3, 0});

  EXPECT_EQ(
      executorch::ET_RUNTIME_NAMESPACE::internal::copy_tensor_data(
          destination, source),
      executorch::runtime::Error::Ok);
}

TEST_F(TensorUtilTest, CopyEmptyTensorDataToNonEmptyDestinationIsNoOp) {
  Tensor destination = tf_int_.zeros({1});
  Tensor source = tf_int_.zeros({0});

  EXPECT_EQ(
      executorch::ET_RUNTIME_NAMESPACE::internal::copy_tensor_data(
          destination, source),
      executorch::runtime::Error::Ok);
}

TEST_F(TensorUtilTest, GetLeadingDimsSmokeTest) {
  // Create a tensor with some dimensions
  Tensor t = tf_int_.ones({2, 3, 4});

  // getLeadingDims(t, 1) => t.size(0)
  EXPECT_EQ(executorch::ET_RUNTIME_NAMESPACE::getLeadingDims(t, 1), 2);

  // getLeadingDims(t, 2) => t.size(0) * t.size(1)
  EXPECT_EQ(executorch::ET_RUNTIME_NAMESPACE::getLeadingDims(t, 2), 6);

  // getLeadingDims(t, 3) => t.size(0) * t.size(1) * t.size(2)
  EXPECT_EQ(executorch::ET_RUNTIME_NAMESPACE::getLeadingDims(t, 3), 24);
}

TEST_F(TensorUtilTest, GetLeadingDimsInputOutOfBoundDies) {
  // Create a tensor with some dimensions
  Tensor t = tf_int_.ones({2, 3, 4});

  // dim needs to be in the range [0, t.dim()]
  ET_EXPECT_DEATH(
      executorch::ET_RUNTIME_NAMESPACE::getLeadingDims(t, -2),
      "Ending dimension.*should be in the range");
  ET_EXPECT_DEATH(
      executorch::ET_RUNTIME_NAMESPACE::getLeadingDims(t, -1),
      "Ending dimension.*should be in the range");
  ET_EXPECT_DEATH(
      executorch::ET_RUNTIME_NAMESPACE::getLeadingDims(t, 4),
      "Ending dimension.*should be in the range");
}

TEST_F(TensorUtilTest, GetTrailingDimsSmokeTest) {
  // Create a tensor with some dimensions
  Tensor t = tf_int_.ones({2, 3, 4});

  // getTrailingDims(t, 1) => t.size(2)
  EXPECT_EQ(executorch::ET_RUNTIME_NAMESPACE::getTrailingDims(t, 1), 4);

  // getTrailingDims(t, 0) => t.size(1) * t.size(2)
  EXPECT_EQ(executorch::ET_RUNTIME_NAMESPACE::getTrailingDims(t, 0), 12);

  // getTrailingDims(t, -1) => t.size(0) * t.size(1) * t.size(2)
  EXPECT_EQ(executorch::ET_RUNTIME_NAMESPACE::getTrailingDims(t, -1), 24);
}

TEST_F(TensorUtilTest, GetTrailingDimsInputOutOfBoundDies) {
  // Create a tensor with some dimensions
  Tensor t = tf_int_.ones({2, 3, 4});

  // dim needs to be in the range [-1, t.dim() - 1)
  ET_EXPECT_DEATH(
      executorch::ET_RUNTIME_NAMESPACE::getTrailingDims(t, -2),
      "Starting dimension.*should be in the range");
  ET_EXPECT_DEATH(
      executorch::ET_RUNTIME_NAMESPACE::getTrailingDims(t, 3),
      "Starting dimension.*should be in the range");
  ET_EXPECT_DEATH(
      executorch::ET_RUNTIME_NAMESPACE::getTrailingDims(t, 4),
      "Starting dimension.*should be in the range");
}

TEST_F(TensorUtilTest, ContiguousCheckSupported) {
  std::vector<float> data = {1, 2, 3, 4, 5, 6};
  std::vector<int32_t> sizes = {1, 2, 3};

  Tensor t_contiguous = tf_float_.make(sizes, data);

  // t_incontiguous = tf.make(sizes=(1, 2, 3)).permute(2, 0, 1)
  // {3, 1, 2}
  // changed stride {1, 3, 1} => {2, 1, 2} because {1, 3, 1} is not
  // the right value.
  Tensor t_incontiguous = tf_float_.make(sizes, data, /*strides=*/{2, 1, 2});

  // Assert t_contiguous is contiguous.
  ET_CHECK_CONTIGUOUS(t_contiguous);

  // Assert t_incontiguous is incontiguous.
  ET_EXPECT_DEATH(
      ET_CHECK_CONTIGUOUS(t_incontiguous), "stride of the.*dimension shall");
}

TEST_F(TensorUtilTest, CheckSameContiguousStrideSupported) {
  // Tensors in the following list share same stride.
  std::vector<Tensor> same_stride_tensor_list = {
      tf_float_.ones(/*sizes=*/{1, 2, 3, 4}),
      tf_byte_.ones(/*sizes=*/{4, 2, 3, 4}),
      tf_int_.ones(/*sizes=*/{10, 2, 3, 4}),
      tf_float_.make(
          /*sizes=*/{0, 2, 3, 4}, /*data=*/{}, /*strides=*/{24, 12, 4, 1})};

  // different_stride = tensor(size=(0,2,3,4)).permute(0, 2, 3, 1)
  // {0, 3, 4, 2}
  // stride for (0, 2, 3, 4) with permute = (24, 1, 8, 2)
  // So change stride from {24, 3, 1, 6} => {24, 1, 8, 2}
  Tensor different_stride = tf_float_.make(
      /*sizes=*/{0, 2, 3, 4}, /*data=*/{}, /*strides=*/{24, 1, 8, 2});

  // Any two tensors in `same_stride_tensor_list` have same strides. The two
  // could contain duplicate tensors.
  for (const auto i : c10::irange(same_stride_tensor_list.size())) {
    for (const auto j : c10::irange(i, same_stride_tensor_list.size())) {
      auto ti = same_stride_tensor_list[i];
      auto tj = same_stride_tensor_list[j];
      ET_CHECK_SAME_STRIDES2(ti, tj);
    }
  }

  // Any tensor in `same_stride_tensor_list` shall not have same stride with
  // `different_stride`.
  for (const auto i : c10::irange(same_stride_tensor_list.size())) {
    auto ti = same_stride_tensor_list[i];
    ET_EXPECT_DEATH(ET_CHECK_SAME_STRIDES2(ti, different_stride), "");
  }

  // Any three tensors in same_stride_tensor_list have same strides. The three
  // could contain duplicate tensors.
  for (const auto i : c10::irange(same_stride_tensor_list.size())) {
    for (const auto j : c10::irange(i, same_stride_tensor_list.size())) {
      for (const auto k : c10::irange(j, same_stride_tensor_list.size())) {
        auto ti = same_stride_tensor_list[i];
        auto tj = same_stride_tensor_list[j];
        auto tk = same_stride_tensor_list[k];
        ET_CHECK_SAME_STRIDES3(ti, tj, tk);
      }
    }
  }

  // Any two tensors in same_stride_tensor_list shall not have same strides with
  // `different_stride`. The two could contain duplicate tensors.
  for (const auto i : c10::irange(same_stride_tensor_list.size())) {
    for (const auto j : c10::irange(i, same_stride_tensor_list.size())) {
      auto ti = same_stride_tensor_list[i];
      auto tj = same_stride_tensor_list[j];
      ET_EXPECT_DEATH(ET_CHECK_SAME_STRIDES3(ti, tj, different_stride), "");
    }
  }
}

TEST_F(TensorUtilTest, ExtractIntScalarTensorSmoke) {
  Tensor t = tf_int_.ones({1});
  bool ok;
#define CASE_INT_DTYPE(ctype, unused)          \
  ctype out_##ctype;                           \
  ok = extract_scalar_tensor(t, &out_##ctype); \
  ASSERT_TRUE(ok);                             \
  EXPECT_EQ(out_##ctype, 1);

  ET_FORALL_INT_TYPES(CASE_INT_DTYPE);
#undef CASE_INT_DTYPE
}

TEST_F(TensorUtilTest, ExtractFloatScalarTensorFloatingTypeSmoke) {
  Tensor t = tf_float_.ones({1});
  bool ok;
#define CASE_FLOAT_DTYPE(ctype, unused)        \
  ctype out_##ctype;                           \
  ok = extract_scalar_tensor(t, &out_##ctype); \
  ASSERT_TRUE(ok);                             \
  EXPECT_EQ(out_##ctype, 1.0);

  ET_FORALL_FLOAT_TYPES(CASE_FLOAT_DTYPE);
#undef CASE_FLOAT_DTYPE
}

TEST_F(TensorUtilTest, ExtractFloatScalarTensorIntegralTypeSmoke) {
  Tensor t = tf_int_.ones({1});
  bool ok;
#define CASE_FLOAT_DTYPE(ctype, unused)        \
  ctype out_##ctype;                           \
  ok = extract_scalar_tensor(t, &out_##ctype); \
  ASSERT_TRUE(ok);                             \
  EXPECT_EQ(out_##ctype, 1.0);

  ET_FORALL_INT_TYPES(CASE_FLOAT_DTYPE);
#undef CASE_FLOAT_DTYPE
}

TEST_F(TensorUtilTest, ExtractBoolScalarTensorSmoke) {
  Tensor t = tf_bool_.ones({1});
  bool out;
  bool ok;
  ok = extract_scalar_tensor(t, &out);
  ASSERT_TRUE(ok);
  EXPECT_EQ(out, true);
}

TEST_F(TensorUtilTest, FloatScalarTensorStressTests) {
  float value;
  bool ok;

  // Case: Positive Infinity
  Tensor t_pos_inf = tf_double_.make({1}, {INFINITY});
  ok = extract_scalar_tensor(t_pos_inf, &value);
  EXPECT_TRUE(ok);
  EXPECT_TRUE(std::isinf(value));

  // Case: Negative Infinity
  Tensor t_neg_inf = tf_double_.make({1}, {-INFINITY});
  ok = extract_scalar_tensor(t_neg_inf, &value);
  EXPECT_TRUE(ok);
  EXPECT_TRUE(std::isinf(value));

  // Case: Not a Number (NaN) - ex: sqrt(-1.0)
  Tensor t_nan = tf_double_.make({1}, {NAN});
  ok = extract_scalar_tensor(t_nan, &value);
  EXPECT_TRUE(ok);
  EXPECT_TRUE(std::isnan(value));
}

TEST_F(TensorUtilTest, IntScalarTensorNotIntegralTypeFails) {
  Tensor t = tf_float_.ones({1});
  int64_t out;
  // Fails since tensor is floating type but attempting to extract integer
  // value.
  bool ok = extract_scalar_tensor(t, &out);
  EXPECT_FALSE(ok);
}

TEST_F(TensorUtilTest, FloatScalarTensorNotFloatingTypeFails) {
  Tensor t = tf_bool_.ones({1});
  double out;
  // Fails since tensor is boolean type but attempting to extract float value.
  bool ok = extract_scalar_tensor(t, &out);
  EXPECT_FALSE(ok);
}

TEST_F(TensorUtilTest, IntTensorNotScalarFails) {
  Tensor t = tf_int_.ones({2, 3});
  int64_t out;
  // Fails since tensor has multiple dims and values.
  bool ok = extract_scalar_tensor(t, &out);
  EXPECT_FALSE(ok);
}

TEST_F(TensorUtilTest, FloatTensorNotScalarFails) {
  Tensor t = tf_float_.ones({2, 3});
  double out;
  // Fails since tensor has multiple dims and values.
  bool ok = extract_scalar_tensor(t, &out);
  EXPECT_FALSE(ok);
}

TEST_F(TensorUtilTest, IntTensorOutOfBoundFails) {
  Tensor t = tf_int_.make({1}, {256});
  int8_t out;
  // Fails since 256 is out of bounds for `int8_t` (-128 to 127).
  bool ok = extract_scalar_tensor(t, &out);
  EXPECT_FALSE(ok);
}

TEST_F(TensorUtilTest, FloatTensorOutOfBoundFails) {
  Tensor t = tf_double_.make({1}, {1.0}); // Placeholder value.
  float out;
  bool ok;

#define CASE_FLOAT(value)              \
  t = tf_double_.make({1}, {value});   \
  ok = extract_scalar_tensor(t, &out); \
  EXPECT_FALSE(ok);

  // Float tensor can't handle double's largest negative value (note the use of
  // `lowest` rather than `min`).
  CASE_FLOAT(std::numeric_limits<double>::lowest());

  // Float tensor can't handle double's largest positive value.
  CASE_FLOAT(std::numeric_limits<double>::max());

#undef CASE_FLOAT
}

TEST_F(TensorUtilTest, BoolScalarTensorNotBooleanTypeFails) {
  Tensor c = tf_byte_.ones({1});
  bool out;
  // Fails since tensor is integral type but attempting to extract boolean
  // value.
  bool ok = extract_scalar_tensor(c, &out);
  EXPECT_FALSE(ok);
}

TEST_F(TensorUtilTest, BoolTensorNotScalarFails) {
  Tensor c = tf_bool_.ones({2, 3});
  bool out;
  // Fails since tensor has multiple dims and values.
  bool ok = extract_scalar_tensor(c, &out);
  EXPECT_FALSE(ok);
}

//
// Tests for utility functions that check tensor attributes
//

TEST_F(TensorUtilTest, TensorIsRankTest) {
  using executorch::ET_RUNTIME_NAMESPACE::tensor_is_rank;
  Tensor a = tf_float_.ones({2, 3, 5});

  EXPECT_TRUE(tensor_is_rank(a, 3));
  EXPECT_FALSE(tensor_is_rank(a, 0));
  EXPECT_FALSE(tensor_is_rank(a, 5));
}

TEST_F(TensorUtilTest, TensorHasDimTest) {
  using executorch::ET_RUNTIME_NAMESPACE::tensor_has_dim;
  Tensor a = tf_float_.ones({2, 3, 5});

  EXPECT_TRUE(tensor_has_dim(a, 2));
  EXPECT_TRUE(tensor_has_dim(a, 1));
  EXPECT_TRUE(tensor_has_dim(a, 0));
  EXPECT_TRUE(tensor_has_dim(a, -1));
  EXPECT_TRUE(tensor_has_dim(a, -2));
  EXPECT_TRUE(tensor_has_dim(a, -3));

  EXPECT_FALSE(tensor_has_dim(a, -4));
  EXPECT_FALSE(tensor_has_dim(a, 3));
}

TEST_F(TensorUtilTest, TensorsHaveSameDtypeTest) {
  using executorch::ET_RUNTIME_NAMESPACE::tensors_have_same_dtype;
  Tensor a = tf_float_.ones({2, 3});
  Tensor b = tf_float_.ones({2, 3});
  Tensor c = tf_float_.ones({3, 3});
  Tensor d = tf_int_.ones({4, 3});

  EXPECT_TRUE(tensors_have_same_dtype(a, b));
  EXPECT_FALSE(tensors_have_same_dtype(a, d));
  EXPECT_TRUE(tensors_have_same_dtype(a, b, c));
  EXPECT_FALSE(tensors_have_same_dtype(a, b, d));
}

TEST_F(TensorUtilTest, TensorsHaveSameSizeAtDimTest) {
  using executorch::ET_RUNTIME_NAMESPACE::tensors_have_same_size_at_dims;
  Tensor a = tf_float_.ones({2, 3, 4, 5});
  Tensor b = tf_float_.ones({5, 4, 3, 2});

  EXPECT_TRUE(tensors_have_same_size_at_dims(a, 0, b, 3));
  EXPECT_TRUE(tensors_have_same_size_at_dims(a, 1, b, 2));
  EXPECT_FALSE(tensors_have_same_size_at_dims(a, 1, b, 0));
  EXPECT_FALSE(tensors_have_same_size_at_dims(a, 4, b, 0));
  EXPECT_FALSE(tensors_have_same_size_at_dims(a, 2, b, 3));
}

TEST_F(TensorUtilTest, TensorsHaveSameShapeTest) {
  using executorch::ET_RUNTIME_NAMESPACE::tensors_have_same_shape;
  Tensor a = tf_float_.ones({2, 3});
  Tensor b = tf_int_.ones({2, 3});
  Tensor c = tf_byte_.ones({2, 3});
  Tensor d = tf_double_.ones({3, 2});
  Tensor e = tf_bool_.ones({3, 2});

  EXPECT_TRUE(tensors_have_same_shape(a, b));
  EXPECT_FALSE(tensors_have_same_shape(a, d));
  EXPECT_TRUE(tensors_have_same_shape(d, e));
  EXPECT_TRUE(tensors_have_same_shape(a, b, c));
  EXPECT_FALSE(tensors_have_same_shape(a, b, d));
  EXPECT_FALSE(tensors_have_same_shape(a, d, e));

  Tensor scalar_a = tf_float_.ones({1, 1});
  Tensor scalar_b = tf_double_.ones({1});
  Tensor scalar_c = tf_int_.ones({1, 1, 1, 1});

  EXPECT_TRUE(tensors_have_same_shape(scalar_a, scalar_b));
  EXPECT_TRUE(tensors_have_same_shape(scalar_a, scalar_b, scalar_c));
}

TEST_F(TensorUtilTest, TensorsHaveSameShapeAndDtypeTest) {
  using executorch::ET_RUNTIME_NAMESPACE::tensors_have_same_shape_and_dtype;
  Tensor a = tf_float_.ones({2, 3});
  Tensor b = tf_float_.ones({2, 3});
  Tensor c = tf_float_.ones({2, 3});
  Tensor d = tf_double_.ones({2, 3});
  Tensor e = tf_float_.ones({3, 2});

  EXPECT_TRUE(tensors_have_same_shape_and_dtype(a, b));
  EXPECT_FALSE(tensors_have_same_shape_and_dtype(a, d));
  EXPECT_TRUE(tensors_have_same_shape_and_dtype(a, b, c));
  EXPECT_FALSE(tensors_have_same_shape_and_dtype(a, b, d));
  EXPECT_FALSE(tensors_have_same_shape_and_dtype(a, d, e));

  Tensor scalar_a = tf_float_.ones({1, 1});
  Tensor scalar_b = tf_float_.ones({1});
  Tensor scalar_c = tf_float_.ones({1, 1, 1, 1});

  EXPECT_TRUE(tensors_have_same_shape_and_dtype(scalar_a, scalar_b));
  EXPECT_TRUE(tensors_have_same_shape_and_dtype(scalar_a, scalar_b, scalar_c));
}

TEST_F(TensorUtilTest, TensorsHaveSameStridesTest) {
  using executorch::ET_RUNTIME_NAMESPACE::tensors_have_same_strides;
  Tensor a = tf_float_.full_channels_last({4, 5, 2, 3}, 1);
  Tensor b = tf_float_.full_channels_last({4, 5, 2, 3}, 2);
  Tensor c = tf_float_.full_channels_last({4, 5, 2, 3}, 3);
  Tensor d = tf_double_.ones({4, 5, 2, 3});
  Tensor e = tf_float_.ones({4, 5, 2, 3});

  EXPECT_TRUE(tensors_have_same_strides(a, b));
  EXPECT_FALSE(tensors_have_same_strides(a, d));
  EXPECT_TRUE(tensors_have_same_strides(a, b, c));
  EXPECT_FALSE(tensors_have_same_strides(a, b, d));
  EXPECT_FALSE(tensors_have_same_strides(a, d, e));
}

TEST_F(TensorUtilTest, TensorIsContiguous) {
  using executorch::ET_RUNTIME_NAMESPACE::tensor_is_contiguous;
  // Note that the strides.size() == 0 case is not tested, since
  Tensor a = tf_float_.full_channels_last({4, 5, 2, 3}, 1);
  Tensor b = tf_float_.ones({4, 5, 2, 3});
  Tensor c = tf_float_.full_channels_last({1, 1, 1, 1}, 1);
  Tensor d = tf_float_.ones({});

  EXPECT_FALSE(tensor_is_contiguous(a));
  EXPECT_TRUE(tensor_is_contiguous(b));
  EXPECT_TRUE(tensor_is_contiguous(c));
  EXPECT_TRUE(tensor_is_contiguous(d));
}

TEST_F(TensorUtilTest, TensorDataIsInDefaultDimOrder) {
  using namespace executorch::ET_RUNTIME_NAMESPACE;
  EXPECT_TRUE(
      tensor_data_is_in_default_dim_order(tf_float_.ones({2, 3, 4, 5})));
  EXPECT_FALSE(tensor_data_is_in_default_dim_order(
      tf_float_.full_channels_last({2, 3, 4, 5}, 1)));
  // These dim orders differ from the default one only in dims of size 1.
  EXPECT_TRUE(tensor_data_is_in_default_dim_order(
      tf_float_.full_channels_last({8, 3, 1, 1}, 1)));
  EXPECT_TRUE(tensor_data_is_in_default_dim_order(
      tf_float_.make_with_dimorder({3, 1}, {1, 2, 3}, {1, 0})));
  // A tensor with no dims or no elements has no element out of place.
  EXPECT_TRUE(tensor_data_is_in_default_dim_order(tf_float_.ones({})));
  EXPECT_TRUE(tensor_data_is_in_default_dim_order(
      tf_float_.full_channels_last({0, 3, 2, 2}, 1)));
}

namespace {

// Copies a [2, 3, 4, 5] tensor stored in each dim order to and from a buffer
// in the default dim order. With 4 dims, dim 2 wraps around while dim 0 is 1,
// not only while it is 0.
template <ScalarType DTYPE>
void expect_copies_with_default_dim_order() {
  using namespace executorch::ET_RUNTIME_NAMESPACE;
  using CTYPE = typename TensorFactory<DTYPE>::ctype;
  TensorFactory<DTYPE> tf;
  std::vector<CTYPE> storage(120);
  for (const auto i : c10::irange(storage.size())) {
    storage[i] = static_cast<CTYPE>(i);
  }
  // Outputs start filled with 0xA5 bytes, which no element holds, so a byte the
  // copy misses fails the test.
  std::vector<CTYPE> unwritten(storage.size());
  std::memset(
      static_cast<void*>(unwritten.data()),
      0xA5,
      unwritten.size() * sizeof(CTYPE));
  std::vector<uint8_t> dim_order = {0, 1, 2, 3};
  do {
    Tensor stored = tf.make_with_dimorder({2, 3, 4, 5}, storage, dim_order);
    const auto strides = stored.strides();
    std::vector<CTYPE> expected;
    for (const auto i : c10::irange(2)) {
      for (const auto j : c10::irange(3)) {
        for (const auto k : c10::irange(4)) {
          for (const auto l : c10::irange(5)) {
            expected.push_back(storage
                                   [i * strides[0] + j * strides[1] +
                                    k * strides[2] + l * strides[3]]);
          }
        }
      }
    }
    std::vector<CTYPE> buffer = unwritten;
    EXPECT_EQ(copy_to_default_dim_order(stored, buffer.data()), Error::Ok);
    EXPECT_EQ(buffer, expected);

    Tensor written = tf.make_with_dimorder({2, 3, 4, 5}, unwritten, dim_order);
    EXPECT_EQ(copy_from_default_dim_order(expected.data(), written), Error::Ok);
    const CTYPE* data = written.const_data_ptr<CTYPE>();
    EXPECT_EQ(std::vector<CTYPE>(data, data + written.numel()), storage);

    // The same copies with the element size known only at run time.
    std::vector<CTYPE> runtime_buffer = unwritten;
    executorch::ET_RUNTIME_NAMESPACE::internal::
        copy_with_default_dim_order_impl</*kToBuffer=*/true, 0>(
            stored,
            stored.strides().data(),
            static_cast<const char*>(stored.const_data_ptr()),
            reinterpret_cast<char*>(runtime_buffer.data()));
    EXPECT_EQ(runtime_buffer, expected);
    Tensor runtime_written =
        tf.make_with_dimorder({2, 3, 4, 5}, unwritten, dim_order);
    executorch::ET_RUNTIME_NAMESPACE::internal::
        copy_with_default_dim_order_impl</*kToBuffer=*/false, 0>(
            runtime_written,
            runtime_written.strides().data(),
            reinterpret_cast<const char*>(expected.data()),
            static_cast<char*>(runtime_written.mutable_data_ptr()));
    data = runtime_written.const_data_ptr<CTYPE>();
    EXPECT_EQ(
        std::vector<CTYPE>(data, data + runtime_written.numel()), storage);
  } while (std::next_permutation(dim_order.begin(), dim_order.end()));
}

// Copies a float tensor that holds 0, 1, 2 and so on in the given dim order to
// and from a buffer, which holds `expected` in the default dim order.
void expect_float_copies_with_default_dim_order(
    const std::vector<int32_t>& sizes,
    const std::vector<uint8_t>& dim_order,
    const std::vector<float>& expected) {
  using namespace executorch::ET_RUNTIME_NAMESPACE;
  TensorFactory<ScalarType::Float> tf;
  std::vector<float> storage(expected.size());
  for (const auto i : c10::irange(storage.size())) {
    storage[i] = static_cast<float>(i);
  }
  Tensor stored = tf.make_with_dimorder(sizes, storage, dim_order);
  EXPECT_FALSE(tensor_data_is_in_default_dim_order(stored));
  std::vector<float> buffer(expected.size(), -1);
  EXPECT_EQ(copy_to_default_dim_order(stored, buffer.data()), Error::Ok);
  EXPECT_EQ(buffer, expected);

  Tensor written = tf.make_with_dimorder(
      sizes, std::vector<float>(expected.size(), -1), dim_order);
  EXPECT_EQ(copy_from_default_dim_order(expected.data(), written), Error::Ok);
  const float* data = written.const_data_ptr<float>();
  EXPECT_EQ(std::vector<float>(data, data + written.numel()), storage);
}

} // namespace

TEST_F(TensorUtilTest, CopyWithDefaultDimOrder) {
  expect_copies_with_default_dim_order<ScalarType::Byte>();
  expect_copies_with_default_dim_order<ScalarType::Short>();
  expect_copies_with_default_dim_order<ScalarType::Float>();
  expect_copies_with_default_dim_order<ScalarType::Double>();
  expect_copies_with_default_dim_order<ScalarType::ComplexDouble>();
}

TEST_F(TensorUtilTest, CopyWithDefaultDimOrderOfOtherRanksAndDimsOfSize1) {
  // The 2-dim result of nonzero.
  expect_float_copies_with_default_dim_order(
      {4, 2}, {1, 0}, {0, 4, 1, 5, 2, 6, 3, 7});
  // A dim of size 1 between the others, and a last dim of size 1.
  expect_float_copies_with_default_dim_order(
      {2, 1, 3}, {2, 1, 0}, {0, 2, 4, 1, 3, 5});
  expect_float_copies_with_default_dim_order(
      {3, 4, 1}, {2, 1, 0}, {0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11});
}

TEST_F(TensorUtilTest, CopyWithDefaultDimOrderOfScalarAndEmptyTensors) {
  using namespace executorch::ET_RUNTIME_NAMESPACE;
  Tensor scalar = tf_float_.make({}, {5});
  float value = 0;
  EXPECT_EQ(copy_to_default_dim_order(scalar, &value), Error::Ok);
  EXPECT_EQ(value, 5);
  value = 7;
  EXPECT_EQ(copy_from_default_dim_order(&value, scalar), Error::Ok);
  EXPECT_EQ(scalar.const_data_ptr<float>()[0], 7);
  // An empty tensor reads and writes nothing.
  Tensor empty = tf_float_.full_channels_last({0, 3, 2, 2}, 1);
  EXPECT_EQ(copy_to_default_dim_order(empty, nullptr), Error::Ok);
  EXPECT_EQ(copy_from_default_dim_order(nullptr, empty), Error::Ok);
  // Its strides are not the default ones, and its last dim is 0.
  Tensor empty_rows = tf_float_.make_with_dimorder({3, 0}, {}, {1, 0});
  EXPECT_TRUE(tensor_data_is_in_default_dim_order(empty_rows));
  EXPECT_EQ(copy_to_default_dim_order(empty_rows, nullptr), Error::Ok);
  EXPECT_EQ(copy_from_default_dim_order(nullptr, empty_rows), Error::Ok);
}

#ifndef USE_ATEN_LIB
TEST_F(TensorUtilTest, CopyWithDefaultDimOrderOfTensorWithoutStrides) {
  using namespace executorch::ET_RUNTIME_NAMESPACE;
  using executorch::runtime::etensor::TensorImpl;
  TensorImpl::SizesType sizes[2] = {2, 3};
  // Without a dim order either, the tensor is in the default dim order.
  float data[6] = {0, 1, 2, 3, 4, 5};
  TensorImpl impl(ScalarType::Float, 2, sizes, data);
  Tensor tensor(&impl);
  EXPECT_TRUE(tensor_data_is_in_default_dim_order(tensor));
  float buffer[6] = {};
  EXPECT_EQ(copy_to_default_dim_order(tensor, buffer), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(buffer, buffer + 6),
      std::vector<float>({0, 1, 2, 3, 4, 5}));
  const float written[6] = {6, 7, 8, 9, 10, 11};
  EXPECT_EQ(copy_from_default_dim_order(written, tensor), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(data, data + 6),
      std::vector<float>({6, 7, 8, 9, 10, 11}));
  // With a dim order, the tensor is read and written through it, as Method
  // reads it.
  float transposed_data[6] = {0, 1, 2, 3, 4, 5};
  TensorImpl::DimOrderType dim_order[2] = {1, 0};
  TensorImpl transposed_impl(
      ScalarType::Float, 2, sizes, transposed_data, dim_order);
  Tensor transposed(&transposed_impl);
  EXPECT_FALSE(tensor_data_is_in_default_dim_order(transposed));
  EXPECT_EQ(copy_to_default_dim_order(transposed, buffer), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(buffer, buffer + 6),
      std::vector<float>({0, 2, 4, 1, 3, 5}));
  const float default_order[6] = {0, 1, 2, 3, 4, 5};
  EXPECT_EQ(copy_from_default_dim_order(default_order, transposed), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(transposed_data, transposed_data + 6),
      std::vector<float>({0, 3, 1, 4, 2, 5}));
  // An invalid dim order gives no strides to read or write through.
  TensorImpl::DimOrderType invalid_dim_order[2] = {0, 0};
  TensorImpl invalid_impl(
      ScalarType::Float, 2, sizes, transposed_data, invalid_dim_order);
  Tensor invalid(&invalid_impl);
  EXPECT_FALSE(tensor_data_is_in_default_dim_order(invalid));
  std::fill(buffer, buffer + 6, -1);
  EXPECT_EQ(copy_to_default_dim_order(invalid, buffer), Error::InvalidArgument);
  EXPECT_EQ(std::vector<float>(buffer, buffer + 6), std::vector<float>(6, -1));
  EXPECT_EQ(
      copy_from_default_dim_order(default_order, invalid),
      Error::InvalidArgument);
  EXPECT_EQ(
      std::vector<float>(transposed_data, transposed_data + 6),
      std::vector<float>({0, 3, 1, 4, 2, 5}));
}

TEST_F(TensorUtilTest, CopyWithDefaultDimOrderOfStridesNotFromADimOrder) {
  using namespace executorch::ET_RUNTIME_NAMESPACE;
  using executorch::runtime::etensor::TensorImpl;
  TensorImpl::SizesType sizes[2] = {3, 5};
  TensorImpl::DimOrderType dim_order[2] = {0, 1};
  // Rows padded to 10 elements, as in a slice of a wider tensor.
  float padded_data[30];
  for (const auto i : c10::irange(30)) {
    padded_data[i] = i;
  }
  TensorImpl::StridesType padded_strides[2] = {10, 1};
  TensorImpl padded_impl(
      ScalarType::Float, 2, sizes, padded_data, dim_order, padded_strides);
  Tensor padded(&padded_impl);
  EXPECT_FALSE(tensor_data_is_in_default_dim_order(padded));
  std::vector<float> buffer(15, -1);
  EXPECT_EQ(copy_to_default_dim_order(padded, buffer.data()), Error::Ok);
  EXPECT_EQ(
      buffer,
      std::vector<float>(
          {0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24}));
  // Writing it leaves the padding alone.
  std::fill(padded_data, padded_data + 30, -1);
  std::vector<float> rows(15);
  for (const auto i : c10::irange(15)) {
    rows[i] = i;
  }
  EXPECT_EQ(copy_from_default_dim_order(rows.data(), padded), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(padded_data, padded_data + 30),
      std::vector<float>({0,  1,  2,  3,  4,  -1, -1, -1, -1, -1,
                          5,  6,  7,  8,  9,  -1, -1, -1, -1, -1,
                          10, 11, 12, 13, 14, -1, -1, -1, -1, -1}));
  // One row repeated through a stride of 0, as in an expanded tensor.
  float row[5] = {0, 1, 2, 3, 4};
  TensorImpl::StridesType repeated_strides[2] = {0, 1};
  TensorImpl repeated_impl(
      ScalarType::Float, 2, sizes, row, dim_order, repeated_strides);
  Tensor repeated(&repeated_impl);
  EXPECT_FALSE(tensor_data_is_in_default_dim_order(repeated));
  std::vector<float> repeated_buffer(15, -1);
  EXPECT_EQ(
      copy_to_default_dim_order(repeated, repeated_buffer.data()), Error::Ok);
  EXPECT_EQ(
      repeated_buffer,
      std::vector<float>({0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4}));
  // Writing it keeps the last row, as the doc says.
  EXPECT_EQ(copy_from_default_dim_order(rows.data(), repeated), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(row, row + 5),
      std::vector<float>({10, 11, 12, 13, 14}));
  // Every other element of 1 dim, as in a strided slice.
  TensorImpl::SizesType slice_sizes[1] = {3};
  TensorImpl::DimOrderType slice_dim_order[1] = {0};
  TensorImpl::StridesType slice_strides[1] = {2};
  float slice_data[6] = {0, 1, 2, 3, 4, 5};
  TensorImpl slice_impl(
      ScalarType::Float,
      1,
      slice_sizes,
      slice_data,
      slice_dim_order,
      slice_strides);
  Tensor slice(&slice_impl);
  EXPECT_FALSE(tensor_data_is_in_default_dim_order(slice));
  float slice_buffer[3] = {-1, -1, -1};
  EXPECT_EQ(copy_to_default_dim_order(slice, slice_buffer), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(slice_buffer, slice_buffer + 3),
      std::vector<float>({0, 2, 4}));
  const float slice_values[3] = {10, 11, 12};
  EXPECT_EQ(copy_from_default_dim_order(slice_values, slice), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(slice_data, slice_data + 6),
      std::vector<float>({10, 1, 11, 3, 12, 5}));
}

TEST_F(TensorUtilTest, CopyWithDefaultDimOrderAtDimensionLimit) {
  using namespace executorch::ET_RUNTIME_NAMESPACE;
  using executorch::runtime::etensor::TensorImpl;
  // Dims 0 and 1 are swapped and all the others have size 1.
  constexpr size_t kDims = kTensorDimensionLimit + 1;
  TensorImpl::SizesType sizes[kDims];
  TensorImpl::DimOrderType dim_order[kDims];
  TensorImpl::StridesType strides[kDims];
  for (const auto d : c10::irange(kDims)) {
    sizes[d] = d < 2 ? 2 : 1;
    dim_order[d] = d;
    strides[d] = 1;
  }
  dim_order[0] = 1;
  dim_order[1] = 0;
  strides[1] = 2;
  float data[4] = {0, 1, 2, 3};
  float buffer[4] = {-1, -1, -1, -1};
  TensorImpl at_limit_impl(
      ScalarType::Float,
      kTensorDimensionLimit,
      sizes,
      data,
      dim_order,
      strides);
  Tensor at_limit(&at_limit_impl);
  EXPECT_EQ(copy_to_default_dim_order(at_limit, buffer), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(buffer, buffer + 4), std::vector<float>({0, 2, 1, 3}));
  const float values[4] = {10, 11, 12, 13};
  EXPECT_EQ(copy_from_default_dim_order(values, at_limit), Error::Ok);
  EXPECT_EQ(
      std::vector<float>(data, data + 4), std::vector<float>({10, 12, 11, 13}));

  // Above the limit, nothing is copied, also for the default strides.
  TensorImpl::DimOrderType default_dim_order[kDims];
  TensorImpl::StridesType default_strides[kDims];
  for (const auto d : c10::irange(kDims)) {
    default_dim_order[d] = d;
    default_strides[d] = d == 0 ? 2 : 1;
  }
  TensorImpl above_limit_impls[2] = {
      TensorImpl(ScalarType::Float, kDims, sizes, data, dim_order, strides),
      TensorImpl(
          ScalarType::Float,
          kDims,
          sizes,
          data,
          default_dim_order,
          default_strides)};
  const float unread[4] = {-1, -1, -1, -1};
  for (auto& above_limit_impl : above_limit_impls) {
    Tensor above_limit(&above_limit_impl);
    EXPECT_FALSE(tensor_data_is_in_default_dim_order(above_limit));
    std::fill(buffer, buffer + 4, -1);
    EXPECT_EQ(
        copy_to_default_dim_order(above_limit, buffer), Error::InvalidArgument);
    EXPECT_EQ(
        std::vector<float>(buffer, buffer + 4), std::vector<float>(4, -1));
    EXPECT_EQ(
        copy_from_default_dim_order(unread, above_limit),
        Error::InvalidArgument);
    EXPECT_EQ(
        std::vector<float>(data, data + 4),
        std::vector<float>({10, 12, 11, 13}));
  }
}

TEST_F(TensorUtilTest, GetDataStridesOfTensorWithoutStrides) {
  using executorch::ET_RUNTIME_NAMESPACE::get_data_strides;
  using executorch::runtime::etensor::TensorImpl;
  TensorImpl::SizesType sizes[2] = {2, 3};
  TensorImpl impl(ScalarType::Float, 2, sizes);
  size_t strides[executorch::runtime::kTensorDimensionLimit];
  ASSERT_EQ(get_data_strides(Tensor(&impl), strides), Error::Ok);
  EXPECT_EQ(
      std::vector<size_t>(strides, strides + 2), std::vector<size_t>({3, 1}));

  // The strides come from the dim order, as in Method.
  TensorImpl::DimOrderType dim_order[2] = {1, 0};
  TensorImpl column_major(
      ScalarType::Float, 2, sizes, /*data=*/nullptr, dim_order);
  ASSERT_EQ(get_data_strides(Tensor(&column_major), strides), Error::Ok);
  EXPECT_EQ(
      std::vector<size_t>(strides, strides + 2), std::vector<size_t>({1, 2}));
}

TEST_F(TensorUtilTest, GetDataStridesOfTensorAboveInt32MaxElements) {
  using namespace executorch::ET_RUNTIME_NAMESPACE;
  using executorch::runtime::etensor::TensorImpl;
  // 46341 * 46341 is above INT32_MAX, so the 32-bit stride of dim 0 wraps.
  TensorImpl::SizesType sizes[3] = {2, 46341, 46341};
  size_t strides[executorch::runtime::kTensorDimensionLimit];
  TensorImpl without_strides(ScalarType::Char, 3, sizes);
  EXPECT_EQ(
      get_data_strides(Tensor(&without_strides), strides),
      Error::InvalidArgument);

  TensorImpl::DimOrderType dim_order[3] = {0, 1, 2};
  TensorImpl::StridesType wrapped_strides[3] = {-2147479015, 46341, 1};
  TensorImpl with_strides(
      ScalarType::Char, 3, sizes, /*data=*/nullptr, dim_order, wrapped_strides);
  EXPECT_EQ(
      get_data_strides(Tensor(&with_strides), strides), Error::InvalidArgument);
  EXPECT_EQ(
      copy_to_default_dim_order(Tensor(&with_strides), /*buffer=*/nullptr),
      Error::InvalidArgument);

  // 65536 * 65537 wraps to a positive 32-bit stride, so the strides of the dim
  // order catch it.
  TensorImpl::SizesType positive_wrap_sizes[3] = {2, 65536, 65537};
  TensorImpl::StridesType positive_wrap_strides[3] = {65536, 65537, 1};
  TensorImpl positive_wrap(
      ScalarType::Char,
      3,
      positive_wrap_sizes,
      /*data=*/nullptr,
      dim_order,
      positive_wrap_strides);
  EXPECT_EQ(
      get_data_strides(Tensor(&positive_wrap), strides),
      Error::InvalidArgument);

  // These have more than INT32_MAX elements too, but every stride that moves
  // an element fits. The data is never read.
  TensorImpl::SizesType wide_sizes[2] = {4, 1000000000};
  TensorImpl wide(ScalarType::Char, 2, wide_sizes);
  ASSERT_EQ(get_data_strides(Tensor(&wide), strides), Error::Ok);
  EXPECT_EQ(
      std::vector<size_t>(strides, strides + 2),
      std::vector<size_t>({1000000000, 1}));
  EXPECT_TRUE(tensor_data_is_in_default_dim_order(Tensor(&wide)));

  // A dim of size 1 moves no element, so its stride is not checked, even when
  // it wraps, as when the runtime derives the strides of this tensor.
  TensorImpl::SizesType leading_1_sizes[3] = {1, 4, 1000000000};
  TensorImpl leading_1(ScalarType::Char, 3, leading_1_sizes);
  ASSERT_EQ(get_data_strides(Tensor(&leading_1), strides), Error::Ok);
  EXPECT_EQ(
      std::vector<size_t>(strides + 1, strides + 3),
      std::vector<size_t>({1000000000, 1}));
  TensorImpl::StridesType leading_1_strides[3] = {-294967296, 1000000000, 1};
  TensorImpl leading_1_with_strides(
      ScalarType::Char,
      3,
      leading_1_sizes,
      /*data=*/nullptr,
      dim_order,
      leading_1_strides);
  EXPECT_TRUE(
      tensor_data_is_in_default_dim_order(Tensor(&leading_1_with_strides)));

  TensorImpl::SizesType middle_1_sizes[3] = {4, 1, 1000000000};
  TensorImpl middle_1(ScalarType::Char, 3, middle_1_sizes);
  ASSERT_EQ(get_data_strides(Tensor(&middle_1), strides), Error::Ok);
  EXPECT_EQ(
      std::vector<size_t>(strides, strides + 3),
      std::vector<size_t>({1000000000, 1000000000, 1}));

  TensorImpl::SizesType odd_sizes[3] = {1, 2, 1073741825};
  TensorImpl odd(ScalarType::Char, 3, odd_sizes);
  EXPECT_EQ(get_data_strides(Tensor(&odd), strides), Error::Ok);
}

TEST_F(TensorUtilTest, GetDataStridesOfTensorWithNegativeStride) {
  using executorch::ET_RUNTIME_NAMESPACE::get_data_strides;
  using executorch::runtime::etensor::TensorImpl;
  // A negative stride would put elements before the data of the tensor.
  TensorImpl::SizesType sizes[2] = {2, 3};
  TensorImpl::DimOrderType dim_order[2] = {0, 1};
  TensorImpl::StridesType negative_strides[2] = {-3, 1};
  TensorImpl tensor(
      ScalarType::Float,
      2,
      sizes,
      /*data=*/nullptr,
      dim_order,
      negative_strides);
  size_t strides[executorch::runtime::kTensorDimensionLimit];
  EXPECT_EQ(get_data_strides(Tensor(&tensor), strides), Error::InvalidArgument);
}
#endif // USE_ATEN_LIB

TEST_F(TensorUtilTest, GetDataStrides) {
  using executorch::ET_RUNTIME_NAMESPACE::get_data_strides;
  size_t strides[executorch::runtime::kTensorDimensionLimit];
  ASSERT_EQ(
      get_data_strides(tf_float_.full_channels_last({2, 3, 4, 5}, 1), strides),
      Error::Ok);
  EXPECT_EQ(
      std::vector<size_t>(strides, strides + 4),
      std::vector<size_t>({60, 1, 15, 3}));
}

TEST_F(TensorUtilTest, ResizeZeroDimTensor) {
  Tensor a = tf_float_.ones({});

  EXPECT_EQ(
      executorch::ET_RUNTIME_NAMESPACE::resize_tensor(a, {}),
      executorch::runtime::Error::Ok);
  EXPECT_EQ(a.dim(), 0);
}

TEST_F(TensorUtilTest, SameDimOrderContiguous) {
  using namespace torch::executor;
  // Three different tensors with the same shape and same dim order
  // ([0, 1, 2, 3]), but different dtypes and contents.
  std::vector<int32_t> sizes = {3, 5, 2, 1};
  Tensor a = tf_byte_.ones(sizes);
  Tensor b = tf_int_.zeros(sizes);
  Tensor c = tf_float_.full(sizes, 0.1);

  // The tensors have the same dim order, should pass the following checks.
  EXPECT_TRUE(tensors_have_same_dim_order(a, b));
  EXPECT_TRUE(tensors_have_same_dim_order(b, a));
  EXPECT_TRUE(tensors_have_same_dim_order(a, b, c));
  EXPECT_TRUE(tensors_have_same_dim_order(b, c, a));
  EXPECT_TRUE(tensors_have_same_dim_order(c, a, b));
}

TEST_F(TensorUtilTest, SameDimOrderChannelsLast) {
  using namespace torch::executor;
  // Three different tensors with the same shape and same dim order
  // ([0, 2, 3, 1]), but different dtypes and contents.
  std::vector<int32_t> sizes = {3, 5, 2, 1};
  Tensor a = tf_byte_.full_channels_last(sizes, 1);
  Tensor b = tf_int_.full_channels_last(sizes, 0);
  Tensor c = tf_float_.full_channels_last(sizes, 0.1);

  // The tensors have the same dim order, should pass the following checks.
  EXPECT_TRUE(tensors_have_same_dim_order(a, b));
  EXPECT_TRUE(tensors_have_same_dim_order(b, a));
  EXPECT_TRUE(tensors_have_same_dim_order(a, b, c));
  EXPECT_TRUE(tensors_have_same_dim_order(b, c, a));
  EXPECT_TRUE(tensors_have_same_dim_order(c, a, b));
}

TEST_F(TensorUtilTest, SameShapesDifferentDimOrder) {
  using namespace torch::executor;
  // Three different tensors with the same shape but different dtypes and
  // contents, where b and c have the same dim order ([0, 2, 3, 1]) while a is
  // different ([0, 1, 2, 3]).
  std::vector<int32_t> sizes = {3, 5, 2, 1};
  Tensor a = tf_byte_.ones(sizes);
  Tensor b = tf_int_.full_channels_last(sizes, 0);
  Tensor c = tf_float_.full_channels_last(sizes, 0.1);

  // Not the same dim order. Chec
  EXPECT_FALSE(tensors_have_same_dim_order(a, b));
  EXPECT_FALSE(tensors_have_same_dim_order(b, a));

  // Test with a mismatching tensor in all positions, where the other two agree.
  EXPECT_FALSE(tensors_have_same_dim_order(a, b, c));
  EXPECT_FALSE(tensors_have_same_dim_order(a, c, b));
  EXPECT_FALSE(tensors_have_same_dim_order(c, b, a));
}

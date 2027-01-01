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
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpSoftmaxOutTest : public OperatorTest {
 protected:
  Tensor& op_softmax_out(
      const Tensor& self,
      int64_t dim,
      bool half_to_float,
      Tensor& out) {
    return torch::executor::aten::_softmax_outf(
        context_, self, dim, half_to_float, out);
  }

  // A generic smoke test that works for the supported dtypes.
  template <class CTYPE, executorch::aten::ScalarType DTYPE>
  void test_dtype() {
    TensorFactory<DTYPE> tf;

    // Input tensor with shape (2, 3) and values (0, 1, 2, 3, 4, 5).
    // clang-format off
    Tensor x = tf.make(
      {2, 3},
      {
        0, 1, 2,
        3, 4, 5
      });
    // clang-format on

    Tensor out = tf.zeros({2, 3});

    op_softmax_out(x, /*dim=*/1, /*half_to_float*/ false, out);

    // clang-format off
    Tensor expected = tf.make(
      {2, 3},
      {
        0.0900306, 0.244728, 0.665241,
        0.0900306, 0.244728, 0.665241
      });
    // clang-format on

    if (DTYPE == ScalarType::BFloat16) {
      EXPECT_TENSOR_CLOSE_WITH_TOL(
          out,
          expected,
          1e-2,
          executorch::runtime::testing::internal::kDefaultAtol);
    } else {
      EXPECT_TENSOR_CLOSE(out, expected);
    }
  }
};

TEST_F(OpSoftmaxOutTest, Smoke) {
  TensorFactory<ScalarType::Float> tff;
  std::vector<int32_t> sizes = {1, 3};
  Tensor in = tff.make(sizes, {0, 1, 2});
  Tensor out = tff.zeros(sizes);

  Tensor ret = op_softmax_out(in, /*dim=*/1, /*half_to_float=*/false, out);

  // Should always return the provided out Tensor.
  EXPECT_TENSOR_EQ(ret, out);

  // Expected tensor.
  Tensor expected = tff.make({1, 3}, {0.0900306, 0.244728, 0.665241});

  EXPECT_TENSOR_CLOSE(out, expected);
}

TEST_F(OpSoftmaxOutTest, HalfSupport) {
  TensorFactory<ScalarType::Half> tfh;
  std::vector<int32_t> sizes = {1, 4};
  Tensor in = tfh.ones(sizes);
  Tensor out = tfh.zeros(sizes);

  Tensor ret = op_softmax_out(in, /*dim=*/1, /*half_to_float=*/false, out);

  // Should always return the provided out Tensor.
  EXPECT_TENSOR_EQ(ret, out);

  // Expected tensor.
  Tensor expected = tfh.make({1, 4}, {0.25, 0.25, 0.25, 0.25});

  EXPECT_TENSOR_CLOSE(out, expected);
}

TEST_F(OpSoftmaxOutTest, AllDtypesSupported) {
#define TEST_ENTRY(ctype, dtype) test_dtype<ctype, ScalarType::dtype>();
  ET_FORALL_FLOATHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
  // TODO: Also add tests for complex, quantized, and other types. Easiest
  // way to do that would be to make TensorFactory support zeros() and ones()
  // for those types.
}

TEST_F(OpSoftmaxOutTest, MismatchedDimensionsDies) {
  TensorFactory<ScalarType::Float> tff;

  // Input tensor with shape (1, 3) and values (0, 1, 2).
  Tensor x = tff.make({1, 3}, {0, 1, 2});

  // Output shape should be (1, 3)
  Tensor out = tff.zeros({1, 3});

  // Dim out of bounds
  ET_EXPECT_KERNEL_FAILURE(
      context_, op_softmax_out(x, /*dim=*/3, /*half_to_float*/ false, out));
}

TEST_F(OpSoftmaxOutTest, MismatchedDimensionSizeDies) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle mismatched dimension size");
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.ones({3, 4});

  // wrong_out has incompatible dim
  Tensor wrong_out = tf.zeros({2, 10, 4});

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_softmax_out(x, /*dim=*/1, /*half_to_float*/ false, wrong_out));
}

TEST_F(OpSoftmaxOutTest, ChannelsLastInputAndOutputDies) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen supports channels last inputs");
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.make_channels_last({1, 2, 1, 3}, {0, 10, 1, 11, 2, 12});
  Tensor out = tf.zeros_channels_last({1, 2, 1, 3});

  ET_EXPECT_KERNEL_FAILURE(
      context_, op_softmax_out(x, /*dim=*/1, /*half_to_float*/ false, out));
}

TEST_F(OpSoftmaxOutTest, ChannelsLastUnitSpatialDims) {
  TensorFactory<ScalarType::Float> tf;

  // With H = W = 1 the memory layout is the same as with the default dim order.
  Tensor x =
      tf.make_channels_last({2, 3, 1, 1}, {0, 0, 0, 0, 0.6931472, 1.0986123});
  Tensor out = tf.zeros_channels_last({2, 3, 1, 1});

  op_softmax_out(x, /*dim=*/1, /*half_to_float*/ false, out);

  Tensor expected = tf.make_channels_last(
      {2, 3, 1, 1},
      {0.3333333, 0.3333333, 0.3333333, 0.1666667, 0.3333333, 0.5});
  EXPECT_TENSOR_CLOSE(out, expected);
}

TEST_F(OpSoftmaxOutTest, NegativeDim) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel test fails");
  TensorFactory<ScalarType::Float> tf;

  // Input tensor with shape (2, 3) and values (0, 1, 2, 3, 4, 5).
  // clang-format off
  Tensor x = tf.make(
    {2, 3},
    {
      0, 1, 2,
      3, 4, 5
    });
  // clang-format on

  Tensor out = tf.zeros({2, 3});
  Tensor out_negative_dim = tf.zeros({2, 3});

  op_softmax_out(x, /*dim=*/1, /*half_to_float=*/false, out);
  op_softmax_out(x, /*dim=*/-1, /*half_to_float=*/false, out_negative_dim);

  // clang-format off
  Tensor expected = tf.make(
    {2, 3},
    {
      0.0900306, 0.244728, 0.665241,
      0.0900306, 0.244728, 0.665241
    });
  // clang-format on

  EXPECT_TENSOR_CLOSE(out, expected);
  EXPECT_TENSOR_CLOSE(out_negative_dim, expected);

  op_softmax_out(x, /*dim=*/0, /*half_to_float=*/false, out);
  op_softmax_out(x, /*dim=*/-2, /*half_to_float=*/false, out_negative_dim);

  // clang-format off
  expected = tf.make(
    {2, 3},
    {
        0.0474259, 0.0474259, 0.0474259,
        0.952574, 0.952574, 0.952574
    });
  // clang-format on

  EXPECT_TENSOR_CLOSE(out, expected);
  EXPECT_TENSOR_CLOSE(out_negative_dim, expected);
}

TEST_F(OpSoftmaxOutTest, SimpleGeneratedCase) {
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.make(
      {10, 10},
      {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
       1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
       1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
       1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
       1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
       1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
       1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
       1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0});
  Tensor expected_result = tf.make(
      {10, 10}, {0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612, 0.10000000149011612, 0.10000000149011612,
                 0.10000000149011612});

  Tensor out = tf.zeros({10, 10});
  Tensor ret = op_softmax_out(x, 1, false, out);
  EXPECT_TENSOR_CLOSE(out, expected_result);
}

TEST_F(OpSoftmaxOutTest, BFloat16LargeDimAccumulatesInFloat) {
  TensorFactory<ScalarType::BFloat16> tf;
  // N=512: without fp32 accumulation the exp-sum saturates at BFloat16's
  // precision limit (~256), so the output is ~1/256 instead of 1/512.
  // 1e-3 is tight enough to catch pre-fix error: |1/256 - 1/512| ≈ 0.00195
  constexpr int N = 512;
  Tensor x = tf.zeros({1, N});
  Tensor out = tf.zeros({1, N});
  op_softmax_out(x, /*dim=*/1, /*half_to_float=*/false, out);
  Tensor expected = tf.full({1, N}, 1.0f / N);
  EXPECT_TENSOR_CLOSE_WITH_TOL(out, expected, /*rtol=*/1e-5, /*atol=*/1e-3);
}

TEST_F(OpSoftmaxOutTest, DynamicShapeUpperBoundSameAsExpected) {
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.make(
      {3, 2},
      {0.3893158435821533,
       0.4583776593208313,
       0.14476794004440308,
       0.44050133228302,
       0.2491583228111267,
       0.8098345994949341});
  Tensor expected_result = tf.make(
      {3, 2},
      {0.4827413856983185,
       0.5172585844993591,
       0.426600843667984,
       0.5733991861343384,
       0.3633909821510315,
       0.6366089582443237});

  Tensor out =
      tf.zeros({3, 2}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  Tensor ret = op_softmax_out(x, 1, false, out);
  EXPECT_TENSOR_CLOSE(out, expected_result);
}

TEST_F(OpSoftmaxOutTest, DynamicShapeUpperBoundLargerThanExpected) {
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.make(
      {3, 2},
      {0.3893158435821533,
       0.4583776593208313,
       0.14476794004440308,
       0.44050133228302,
       0.2491583228111267,
       0.8098345994949341});
  Tensor expected_result = tf.make(
      {3, 2},
      {0.4827413856983185,
       0.5172585844993591,
       0.426600843667984,
       0.5733991861343384,
       0.3633909821510315,
       0.6366089582443237});

  Tensor out =
      tf.zeros({10, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  Tensor ret = op_softmax_out(x, 1, false, out);
  EXPECT_TENSOR_CLOSE(out, expected_result);
}

// DISABLED: Dynamic shape unbound not supported
TEST_F(OpSoftmaxOutTest, DISABLED_DynamicShapeUnbound) {
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.make(
      {3, 2},
      {0.3893158435821533,
       0.4583776593208313,
       0.14476794004440308,
       0.44050133228302,
       0.2491583228111267,
       0.8098345994949341});
  Tensor expected_result = tf.make(
      {3, 2},
      {0.4827413856983185,
       0.5172585844993591,
       0.426600843667984,
       0.5733991861343384,
       0.3633909821510315,
       0.6366089582443237});

  Tensor out =
      tf.zeros({1, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND);
  Tensor ret = op_softmax_out(x, 1, false, out);
  EXPECT_TENSOR_CLOSE(out, expected_result);
}

// Compares with a softmax computed in double, over every dim, on sizes that
// cover whole vectors, partial vectors and more than one block of columns.
TEST_F(OpSoftmaxOutTest, MatchesReferenceOnEveryDim) {
  const auto run = [&](auto dtype, double spread, double rtol, double atol) {
    constexpr ScalarType DTYPE = decltype(dtype)::value;
    TensorFactory<DTYPE> tf;
    using CTYPE = typename TensorFactory<DTYPE>::ctype;
    for (const std::vector<int32_t>& sizes : std::vector<std::vector<int32_t>>{
             {2, 5, 259}, {3, 21, 16}, {2, 300, 3}, {1, 7, 1}}) {
      const int64_t numel = int64_t(sizes[0]) * sizes[1] * sizes[2];
      std::vector<CTYPE> data;
      for (int64_t i = 0; i < numel; ++i) {
        data.push_back(static_cast<CTYPE>(
            spread * (static_cast<double>((i * 7919) % 1009) / 1009 - 0.5)));
      }
      Tensor in = tf.make(sizes, data);
      for (int64_t dim = 0; dim < 3; ++dim) {
        int64_t stride = 1;
        for (int64_t d = dim + 1; d < 3; ++d) {
          stride *= sizes[d];
        }
        std::vector<CTYPE> expected(numel);
        for (int64_t i = 0; i < numel; ++i) {
          const int64_t first = i - (i / stride) % sizes[dim] * stride;
          double sum = 0;
          for (int64_t k = 0; k < sizes[dim]; ++k) {
            sum += std::exp(
                static_cast<double>(data[first + k * stride]) -
                static_cast<double>(data[i]));
          }
          expected[i] = static_cast<CTYPE>(1 / sum);
        }
        Tensor out = tf.zeros(sizes);
        op_softmax_out(in, dim, /*half_to_float=*/false, out);
        EXPECT_TENSOR_CLOSE_WITH_TOL(out, tf.make(sizes, expected), rtol, atol);
      }
    }
  };
  using std::integral_constant;
  // The second spread puts many values more than 87.3 below the maximum.
  for (const double spread : {8.0, 400.0}) {
    run(integral_constant<ScalarType, ScalarType::Float>(), spread, 1e-5, 1e-7);
    run(integral_constant<ScalarType, ScalarType::Double>(),
        spread,
        1e-12,
        1e-14);
    run(integral_constant<ScalarType, ScalarType::Half>(), spread, 2e-3, 1e-6);
    run(integral_constant<ScalarType, ScalarType::BFloat16>(),
        spread,
        1.6e-2,
        1e-6);
  }
}

TEST_F(OpSoftmaxOutTest, InfinityAndNaN) {
  TensorFactory<ScalarType::Float> tf;
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();

  // One case per column: -inf gets probability 0, and a slice with +inf, NaN
  // or only -inf is all NaN.
  Tensor columns = tf.make(
      {3, 5},
      {1,
       1,
       1,
       nan,
       -inf, //
       1,
       -inf,
       inf,
       1,
       -inf, //
       1,
       1,
       1,
       1,
       -inf});
  Tensor expected_columns = tf.make(
      {3, 5},
      {1.0f / 3,
       0.5,
       nan,
       nan,
       nan, //
       1.0f / 3,
       0,
       nan,
       nan,
       nan, //
       1.0f / 3,
       0.5,
       nan,
       nan,
       nan});
  Tensor out = tf.zeros({3, 5});
  op_softmax_out(columns, /*dim=*/0, /*half_to_float=*/false, out);
  EXPECT_TENSOR_CLOSE(out, expected_columns);
  EXPECT_EQ(out.const_data_ptr<float>()[6], 0.0f);

  // The same cases over the innermost dimension, at every position of a row
  // longer than a vector.
  constexpr int N = 19;
  for (const float special : {-inf, inf, nan}) {
    for (int position = 0; position < N; ++position) {
      std::vector<float> row(N, 1.0f);
      row[position] = special;
      std::vector<float> expected(N, special == -inf ? 1.0f / (N - 1) : nan);
      if (special == -inf) {
        expected[position] = 0;
      }
      Tensor row_out = tf.zeros({1, N});
      op_softmax_out(
          tf.make({1, N}, row), /*dim=*/1, /*half_to_float=*/false, row_out);
      EXPECT_TENSOR_CLOSE(row_out, tf.make({1, N}, expected));
    }
  }
}

TEST_F(OpSoftmaxOutTest, EmptyInput) {
  TensorFactory<ScalarType::Float> tf;
  for (const std::vector<int32_t>& sizes :
       std::vector<std::vector<int32_t>>{{0, 3}, {3, 0}, {2, 0, 4}}) {
    for (size_t dim = 0; dim < sizes.size(); ++dim) {
      Tensor out = tf.zeros(sizes);
      op_softmax_out(tf.zeros(sizes), dim, /*half_to_float=*/false, out);
      EXPECT_EQ(out.numel(), 0);
    }
  }
}

TEST_F(OpSoftmaxOutTest, ZeroDimInput) {
  TensorFactory<ScalarType::Float> tf;
  Tensor out = tf.zeros({});
  op_softmax_out(tf.make({}, {5}), /*dim=*/0, /*half_to_float=*/false, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({}, {1}));
}

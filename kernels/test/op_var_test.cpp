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
#include <executorch/test/utils/DeathTest.h>
#include <gtest/gtest.h>
#include <cmath>
#include <vector>

using namespace ::testing;
using executorch::aten::ArrayRef;
using executorch::aten::Scalar;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using std::optional;
using torch::executor::testing::TensorFactory;

namespace {
void expect_tensor_close_with_increased_tol(
    const Tensor& actual,
    const Tensor& expected) {
  if (actual.scalar_type() == ScalarType::BFloat16 ||
      actual.scalar_type() == ScalarType::Half) {
    EXPECT_TENSOR_CLOSE_WITH_TOL(expected, actual, 1e-2, 1e-2);
  } else {
    EXPECT_TENSOR_CLOSE(expected, actual);
  }
}
} // namespace

class OpVarOutTest : public OperatorTest {
 protected:
  Tensor& op_var_out(
      const Tensor& self,
      optional<ArrayRef<int64_t>> dim,
      bool unbiased,
      bool keepdim,
      Tensor& out) {
    return torch::executor::aten::var_outf(
        context_, self, dim, unbiased, keepdim, out);
  }

  template <ScalarType IN_DTYPE, ScalarType OUT_DTYPE>
  void test_var_out_invalid_dimensions() {
    TensorFactory<IN_DTYPE> tf_in;
    TensorFactory<OUT_DTYPE> tf_out;

    // clang-format off
    Tensor self = tf_in.make(
      {2, 3, 4},
      {
        0, 1, 2,  3,
        4, 5, 6,  7,
        8, 9, 10, 11,

        12, 13, 14, 15,
        16, 17, 18, 19,
        20, 21, 22, 23,
      });
    // clang-format on
    Tensor out = tf_out.zeros({2, 3, 1});
    optional<ScalarType> dtype = OUT_DTYPE;

    // out-of-bound dim in dim list
    int64_t dims_1[1] = {3};
    optional<ArrayRef<int64_t>> optional_dim_list{ArrayRef<int64_t>{dims_1, 1}};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        op_var_out(
            self,
            optional_dim_list,
            /*unbiased=*/true,
            /*keepdim=*/true,
            out));

    // the same dim appears multiple times in list of dims
    int64_t dims_2[2] = {2, 2};
    optional_dim_list = ArrayRef<int64_t>{dims_2, 2};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        op_var_out(
            self,
            optional_dim_list,
            /*unbiased=*/true,
            /*keepdim=*/true,
            out));
  }

  template <ScalarType IN_DTYPE, ScalarType OUT_DTYPE>
  void test_var_out_invalid_shape() {
    TensorFactory<IN_DTYPE> tf_in;
    TensorFactory<OUT_DTYPE> tf_out;

    // clang-format off
    Tensor self = tf_in.make(
      {2, 3, 4},
      {
        0, 1, 2,  3,
        4, 5, 6,  7,
        8, 9, 10, 11,

        12, 13, 14, 15,
        16, 17, 18, 19,
        20, 21, 22, 23,
      });
    // clang-format on

    // dimension size mismatch when keepdim is true
    Tensor out = tf_out.zeros({2, 4});
    optional<ScalarType> dtype = OUT_DTYPE;
    int64_t dims_1[1] = {1};
    optional<ArrayRef<int64_t>> optional_dim_list{ArrayRef<int64_t>{dims_1, 1}};
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        op_var_out(
            self,
            optional_dim_list,
            /*unbiased=*/true,
            /*keepdim=*/true,
            out));

    // dimension size mismatch when keepdim is false
    out = tf_out.zeros({2, 1, 4});
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        op_var_out(
            self,
            optional_dim_list,
            /*unbiased=*/true,
            /*keepdim=*/false,
            out));
  }

  template <ScalarType IN_DTYPE, ScalarType OUT_DTYPE>
  void test_var_out_dtype() {
    TensorFactory<IN_DTYPE> tf_in;
    TensorFactory<OUT_DTYPE> tf_out;
    // clang-format off
    Tensor self = tf_in.make(
      {2, 3, 4},
      {
        0, 1, 2,  3,
        4, 5, 6,  7,
        8, 9, 10, 11,

        12, 13, 14, 15,
        16, 17, 18, 19,
        20, 21, 22, 23,
      });
    // clang-format on

    // keepdim=true should work
    Tensor out = tf_out.zeros({2, 3, 1});
    int64_t dims_1[1] = {2};
    optional<ArrayRef<int64_t>> optional_dim_list{ArrayRef<int64_t>{dims_1, 1}};
    optional<ScalarType> dtype = OUT_DTYPE;
    op_var_out(
        self, optional_dim_list, /*unbiased=*/true, /*keepdim=*/true, out);
    // clang-format off
    expect_tensor_close_with_increased_tol(out, tf_out.make(
      {2, 3, 1},
      {
        1.666667,
        1.666667,
        1.666667,

        1.666667,
        1.666667,
        1.666667
      }));
    // clang-format on

    // keepdim=false should work
    out = tf_out.zeros({2, 3});
    op_var_out(
        self,
        optional_dim_list,
        /*unbiased=*/true,
        /*keepdim=*/false,
        out);
    // clang-format off
    expect_tensor_close_with_increased_tol(out, tf_out.make(
      {2, 3},
      {
        1.666667, 1.666667, 1.666667,
        1.666667, 1.666667, 1.666667
      }));
    // clang-format on

    // dim list with multiple dimensions should work
    out = tf_out.zeros({1, 1, 4});
    int64_t dims_2[2] = {0, 1};
    optional_dim_list = ArrayRef<int64_t>{dims_2, 2};
    op_var_out(
        self, optional_dim_list, /*unbiased=*/true, /*keepdim=*/true, out);
    expect_tensor_close_with_increased_tol(
        out, tf_out.make({1, 1, 4}, {56.0, 56.0, 56.0, 56.0}));

    out = tf_out.zeros({4});
    op_var_out(
        self,
        optional_dim_list,
        /*unbiased=*/true,
        /*keepdim=*/false,
        out);
    expect_tensor_close_with_increased_tol(
        out, tf_out.make({4}, {56.0, 56.0, 56.0, 56.0}));

    // dim list with negative dimensions should work
    out = tf_out.zeros({2, 1, 4});
    int64_t dims_3[1] = {-2};
    optional_dim_list = ArrayRef<int64_t>{dims_3, 1};
    op_var_out(
        self,
        optional_dim_list,
        /*unbiased=*/false,
        /*keepdim=*/true,
        out);
    // clang-format off
    expect_tensor_close_with_increased_tol(out, tf_out.make(
      {2, 1, 4},
      {
        10.666667, 10.666667, 10.666667, 10.666667,

        10.666667, 10.666667, 10.666667, 10.666667,
      }));
    // clang-format on

    // empty/null dim list should work
    out = tf_out.zeros({1, 1, 1});
    optional<ArrayRef<int64_t>> null_dim_list;
    op_var_out(self, null_dim_list, /*unbiased=*/true, /*keepdim=*/true, out);
    expect_tensor_close_with_increased_tol(out, tf_out.make({1, 1, 1}, {50.0}));

    optional<ArrayRef<int64_t>> empty_dim_list{ArrayRef<int64_t>{}};
    op_var_out(self, empty_dim_list, /*unbiased=*/false, /*keepdim=*/true, out);
    expect_tensor_close_with_increased_tol(
        out, tf_out.make({1, 1, 1}, {47.916668}));

    out = tf_out.zeros({});
    op_var_out(self, null_dim_list, /*unbiased=*/false, /*keepdim=*/false, out);
    expect_tensor_close_with_increased_tol(out, tf_out.make({}, {47.916668}));

    op_var_out(self, empty_dim_list, /*unbiased=*/true, /*keepdim=*/false, out);
    expect_tensor_close_with_increased_tol(out, tf_out.make({}, {50.0}));
  }
};

class OpVarCorrectionOutTest : public OperatorTest {
 protected:
  Tensor& op_var_correction_out(
      const Tensor& self,
      optional<ArrayRef<int64_t>> dim,
      optional<Scalar>& correction,
      bool keepdim,
      Tensor& out) {
    return torch::executor::aten::var_outf(
        context_, self, dim, correction, keepdim, out);
  }

  template <ScalarType DTYPE>
  void test_dtype() {
    TensorFactory<DTYPE> tf;

    Tensor x = tf.make({2, 3}, {4.9, 4.0, 5.6, 3.8, 4.9, 5.6});
    Tensor expected = tf.make({2}, {0.72693, 0.93032});
    optional<Scalar> correction(1.23);
    Tensor out = tf.zeros({2});

    op_var_correction_out(
        x, ArrayRef<int64_t>{1}, correction, /*keepdim=*/false, out);
    expect_tensor_close_with_increased_tol(out, expected);
  }
};

TEST_F(OpVarOutTest, InvalidDimensionListDies) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel test fails");
  // Use a two layer switch to hanldle each possible data pair
#define TEST_KERNEL(INPUT_CTYPE, INPUT_DTYPE, OUTPUT_CTYPE, OUTPUT_DTYPE) \
  test_var_out_invalid_dimensions<                                        \
      ScalarType::INPUT_DTYPE,                                            \
      ScalarType::OUTPUT_DTYPE>();

#define TEST_ENTRY(INPUT_CTYPE, INPUT_DTYPE) \
  ET_FORALL_FLOAT_TYPES_WITH2(INPUT_CTYPE, INPUT_DTYPE, TEST_KERNEL);

  ET_FORALL_FLOAT_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
#undef TEST_KERNEL
}

TEST_F(OpVarOutTest, InvalidShapeDies) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel test fails");
  // Use a two layer switch to hanldle each possible data pair
#define TEST_KERNEL(INPUT_CTYPE, INPUT_DTYPE, OUTPUT_CTYPE, OUTPUT_DTYPE) \
  test_var_out_invalid_shape<                                             \
      ScalarType::INPUT_DTYPE,                                            \
      ScalarType::OUTPUT_DTYPE>();

#define TEST_ENTRY(INPUT_CTYPE, INPUT_DTYPE) \
  ET_FORALL_FLOAT_TYPES_WITH2(INPUT_CTYPE, INPUT_DTYPE, TEST_KERNEL);

  ET_FORALL_FLOAT_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
#undef TEST_KERNEL
}

TEST_F(OpVarOutTest, InvalidDTypeDies) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel test fails");
  TensorFactory<ScalarType::Float> tf_float;
  TensorFactory<ScalarType::Int> tf_int;

  // clang-format off
  Tensor self = tf_int.make(
    {2, 3, 4},
    {
      0, 1, 2,  3,
      4, 5, 6,  7,
      8, 9, 10, 11,

      12, 13, 14, 15,
      16, 17, 18, 19,
      20, 21, 22, 23,
    });
  // clang-format on

  // keepdim=true should work
  Tensor out = tf_float.zeros({2, 3, 1});
  int64_t dims_1[1] = {2};
  optional<ArrayRef<int64_t>> optional_dim_list{ArrayRef<int64_t>{dims_1, 1}};

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_var_out(
          self,
          optional_dim_list,
          /*unbiased=*/true,
          /*keepdim=*/true,
          out));
}

TEST_F(OpVarOutTest, AllFloatInputFloatOutputPasses) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen supports fewer dtypes");
  // Use a two layer switch to hanldle each possible data pair
#define TEST_KERNEL(INPUT_CTYPE, INPUT_DTYPE, OUTPUT_CTYPE, OUTPUT_DTYPE) \
  test_var_out_dtype<ScalarType::INPUT_DTYPE, ScalarType::OUTPUT_DTYPE>();

#define TEST_ENTRY(INPUT_CTYPE, INPUT_DTYPE) \
  ET_FORALL_FLOATHBF16_TYPES_WITH2(INPUT_CTYPE, INPUT_DTYPE, TEST_KERNEL);

  ET_FORALL_FLOATHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
#undef TEST_KERNEL
}

TEST_F(OpVarOutTest, AllFloatInputFloatOutputPasses_Aten) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen-specific variant of test case");
  // Use a two layer switch to hanldle each possible data pair
#define TEST_KERNEL(INPUT_CTYPE, INPUT_DTYPE, OUTPUT_CTYPE, OUTPUT_DTYPE) \
  test_var_out_dtype<ScalarType::INPUT_DTYPE, ScalarType::OUTPUT_DTYPE>();

#define TEST_ENTRY(INPUT_CTYPE, INPUT_DTYPE) \
  ET_FORALL_FLOAT_TYPES_WITH2(INPUT_CTYPE, INPUT_DTYPE, TEST_KERNEL);

  ET_FORALL_FLOAT_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
#undef TEST_KERNEL
}

TEST_F(OpVarOutTest, InfinityAndNANTest) {
  TensorFactory<ScalarType::Float> tf_float;
  // clang-format off
  Tensor self = tf_float.make(
    {2, 3, 4},
    {
      0,        1,         2,        INFINITY,
      INFINITY, -INFINITY, 1,        0,
      NAN,      INFINITY, -INFINITY, 2,

      NAN, NAN,      1,    0,
      0,   INFINITY, NAN,  4,
      1,   NAN,      3.14, 2,
    });
  // clang-format on

  Tensor out = tf_float.zeros({2, 3, 1});
  int64_t dims[1] = {-1};
  optional<ArrayRef<int64_t>> optional_dim_list{ArrayRef<int64_t>{dims, 1}};
  optional<ScalarType> dtype;
  op_var_out(self, optional_dim_list, /*unbiased=*/true, /*keepdim=*/true, out);
  // clang-format off
  EXPECT_TENSOR_CLOSE(out, tf_float.make(
    {2, 3, 1},
    {
      NAN,
      NAN,
      NAN,

      NAN,
      NAN,
      NAN
    }));
  // clang-format on
}

TEST_F(OpVarOutTest, DynamicShapeUpperBoundSameAsExpected) {
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.make({3, 2}, {0.49, 0.40, 0.56, 0.38, 0.49, 0.56});
  Tensor expected_result = tf.make({3}, {0.004050, 0.016200, 0.002450});

  Tensor out =
      tf.zeros({3}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  Tensor ret = op_var_out(
      x, ArrayRef<int64_t>{1}, /*unbiased=*/true, /*keepdim=*/false, out);
  EXPECT_TENSOR_CLOSE(out, expected_result);
}

TEST_F(OpVarOutTest, DynamicShapeUpperBoundLargerThanExpected) {
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.make({3, 2}, {0.49, 0.40, 0.56, 0.38, 0.49, 0.56});
  Tensor expected_result = tf.make({3}, {0.004050, 0.016200, 0.002450});

  Tensor out =
      tf.zeros({10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  Tensor ret = op_var_out(
      x, ArrayRef<int64_t>{1}, /*unbiased=*/true, /*keepdim=*/false, out);
  EXPECT_TENSOR_CLOSE(out, expected_result);
}

// DISABLED: Dynamic shape unbound not supported
TEST_F(OpVarOutTest, DISABLED_DynamicShapeUnbound) {
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.make({3, 2}, {0.49, 0.40, 0.56, 0.38, 0.49, 0.56});
  Tensor expected_result = tf.make({3}, {0.004050, 0.016200, 0.002450});

  Tensor out =
      tf.zeros({1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND);
  Tensor ret = op_var_out(
      x, ArrayRef<int64_t>{1}, /*unbiased=*/true, /*keepdim=*/false, out);
  EXPECT_TENSOR_CLOSE(out, expected_result);
}

TEST_F(OpVarCorrectionOutTest, SmokeTest) {
#define TEST_ENTRY(ctype, dtype) test_dtype<ScalarType::dtype>();
  ET_FORALL_FLOATHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpVarOutTest, BFloat16LargeDimAccumulatesInFloat) {
  TensorFactory<ScalarType::BFloat16> tf;
  // 100, 102, 100, 102, ... has mean 101 and variance 1. A BFloat16 running
  // sum would stop growing long before the last of the 2058 terms. BFloat16
  // also rounds 2058 and 2057 to 2064, and dividing by 2064 would give a mean
  // of about 100.7 and a variance of about 1.09 or 0.997.
  constexpr int N = 2058;
  std::vector<executorch::aten::BFloat16> data(N);
  for (int i = 0; i < N; ++i) {
    data[i] = i % 2 == 0 ? 100.0f : 102.0f;
  }
  Tensor out = tf.zeros({1});
  op_var_out(
      tf.make({1, N}, data),
      ArrayRef<int64_t>{1},
      /*unbiased=*/false,
      /*keepdim=*/false,
      out);
  EXPECT_TENSOR_EQ(out, tf.full({1}, 1));
}

TEST_F(OpVarOutTest, MixedDtypesConvertInputsFirst) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen supports fewer dtypes");
  TensorFactory<ScalarType::Float> tf;
  TensorFactory<ScalarType::BFloat16> tf_out;
  // BFloat16 holds 1000, 1001, 1002, 1003 as 1000, 1000, 1000, 1004, whose
  // unbiased variance is 4. The variance of the float values is about 1.67.
  Tensor out = tf_out.zeros({1});
  op_var_out(
      tf.make({1, 4}, {1000, 1001, 1002, 1003}),
      ArrayRef<int64_t>{1},
      /*unbiased=*/true,
      /*keepdim=*/false,
      out);
  EXPECT_TENSOR_EQ(out, tf_out.full({1}, 4));
}

TEST_F(OpVarOutTest, EmptyInput) {
  TensorFactory<ScalarType::Float> tf;

  Tensor x = tf.make({2, 0, 3}, {});
  bool unbiased = true;
  optional<ArrayRef<int64_t>> dim_list = ArrayRef<int64_t>{};
  Tensor out = tf.zeros({1, 1, 1});
  op_var_out(x, dim_list, unbiased, /*keepdim=*/true, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({1, 1, 1}, {NAN}));

  out = tf.zeros({});
  op_var_out(x, dim_list, unbiased, /*keepdim=*/false, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({}, {NAN}));

  int64_t dims1[1] = {1};
  dim_list = ArrayRef<int64_t>{dims1, 1};
  out = tf.zeros({2, 3});
  op_var_out(x, dim_list, unbiased, /*keepdim=*/false, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({2, 3}, {NAN, NAN, NAN, NAN, NAN, NAN}));

  int64_t dims2[1] = {2};
  dim_list = ArrayRef<int64_t>{dims2, 1};
  out = tf.make({2, 0, 1}, {});
  op_var_out(x, dim_list, unbiased, /*keepdim=*/true, out);
  EXPECT_TENSOR_CLOSE(out, tf.make({2, 0, 1}, {}));
}

TEST_F(OpVarCorrectionOutTest, CorrectionAtLeastNumDividesByZero) {
  TensorFactory<ScalarType::Float> tf;
  Tensor x = tf.make({2, 2}, {1, 2, 3, 3});
  for (const double c : {2.0, 2.5, 3.0}) {
    optional<Scalar> correction(c);
    Tensor out = tf.zeros({2});
    op_var_correction_out(
        x, ArrayRef<int64_t>{1}, correction, /*keepdim=*/false, out);
    EXPECT_TENSOR_CLOSE(out, tf.make({2}, {INFINITY, NAN}));
  }
}

TEST_F(OpVarCorrectionOutTest, ZeroDivisorIgnoresRoundingAndUnderflow) {
  TensorFactory<ScalarType::Float> tf;
  // Equal values whose float sum does not divide back to exactly 0.1.
  optional<Scalar> correction(7);
  Tensor out = tf.zeros({2});
  op_var_correction_out(
      tf.full({2, 7}, 0.1),
      ArrayRef<int64_t>{1},
      correction,
      /*keepdim=*/false,
      out);
  EXPECT_TENSOR_CLOSE(out, tf.make({2}, {NAN, NAN}));

  // Distinct values whose squared deviations underflow in float.
  correction = 2;
  out = tf.zeros({2});
  op_var_correction_out(
      tf.make({2, 2}, {0, 1e-25, 0, 1e-25}),
      ArrayRef<int64_t>{1},
      correction,
      /*keepdim=*/false,
      out);
  EXPECT_TENSOR_CLOSE(out, tf.make({2}, {INFINITY, INFINITY}));
}

TEST_F(OpVarCorrectionOutTest, SingleResultSumsDeviationsFromMeanInDouble) {
  // A single result takes the mean first, as ATen's std_var_all_cpu does, so
  // equal values whose float mean is not exactly 0.1 have nonzero deviations.
  TensorFactory<ScalarType::Float> tf;
  optional<Scalar> correction(7);
  Tensor out = tf.zeros({1});
  op_var_correction_out(
      tf.full({1, 7}, 0.1),
      ArrayRef<int64_t>{1},
      correction,
      /*keepdim=*/false,
      out);
  EXPECT_TENSOR_CLOSE(out, tf.make({1}, {INFINITY}));

  // The mean of opposite extremes is 0 rather than an overflowed update.
  TensorFactory<ScalarType::Double> tf_double;
  correction = 2;
  Tensor out_double = tf_double.zeros({});
  op_var_correction_out(
      tf_double.make({2}, {1e308, -1e308}),
      ArrayRef<int64_t>{0},
      correction,
      /*keepdim=*/false,
      out_double);
  EXPECT_TENSOR_CLOSE(out_double, tf_double.make({}, {INFINITY}));
}

TEST_F(OpVarCorrectionOutTest, ChannelsLastOutputs) {
  TensorFactory<ScalarType::Float> tf;
  // Channel 0 is constant, so a zero divisor gives NaN there and +inf in the
  // other channels, whose values vary, so a misplaced output shows.
  std::vector<float> data(120);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = (i / 20) % 3 == 0 ? 5.0f : static_cast<float>((i * 7) % 11);
  }
  Tensor contiguous = tf.make({2, 3, 4, 5}, data);
  Tensor channels_last = tf.channels_last_like(contiguous);

  // The default correction, then one that leaves a zero divisor.
  for (const double c : {1.0, 1000.0}) {
    SCOPED_TRACE(c);
    optional<Scalar> correction(c);
    for (int mask = 1; mask < 16; ++mask) {
      SCOPED_TRACE(mask);
      std::vector<int64_t> dims;
      std::vector<int32_t> sizes;
      for (int d = 0; d < 4; ++d) {
        if (mask & (1 << d)) {
          dims.push_back(d);
          sizes.push_back(1);
        } else {
          sizes.push_back(contiguous.size(d));
        }
      }
      const ArrayRef<int64_t> dim_list(dims.data(), dims.size());
      Tensor expected = tf.zeros(sizes);
      op_var_correction_out(
          contiguous, dim_list, correction, /*keepdim=*/true, expected);
      Tensor expected_channels_last = tf.channels_last_like(expected);
      for (const Tensor& input : {contiguous, channels_last}) {
        Tensor out = tf.zeros_channels_last(sizes);
        op_var_correction_out(
            input, dim_list, correction, /*keepdim=*/true, out);
        EXPECT_TENSOR_CLOSE(out, expected_channels_last);
      }
    }
  }
}

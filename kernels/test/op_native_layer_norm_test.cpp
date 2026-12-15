/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <array>
#include <cmath>
#include <cstring>
#include <ostream>
#include <vector>

#ifdef ET_USE_THREADPOOL
#include <executorch/extension/threadpool/threadpool.h>
#include <executorch/runtime/kernel/thread_parallel_interface.h>
#endif
#include <executorch/kernels/test/FunctionHeaderWrapper.h> // Declares the operator
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/kernels/test/supported_features.h>
#include <executorch/kernels/test/supported_features_skip.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>

#include <gtest/gtest.h>

using namespace ::testing;
using executorch::aten::IntArrayRef;
using executorch::aten::Scalar;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using std::optional;
using torch::executor::testing::TensorFactory;

using OptScalar = std::optional<Scalar>;

class OpNativeLayerNormTest : public OperatorTest {
 protected:
  ::std::tuple<Tensor&, Tensor&, Tensor&> op_native_layer_norm_out(
      const Tensor& input,
      IntArrayRef normalized_shape,
      const optional<Tensor>& weight,
      const optional<Tensor>& bias,
      double eps,
      Tensor& out0,
      Tensor& out1,
      Tensor& out2) {
    return torch::executor::aten::native_layer_norm_outf(
        context_, input, normalized_shape, weight, bias, eps, out0, out1, out2);
  }

#ifdef ET_USE_THREADPOOL
  template <ScalarType DTYPE>
  void test_thread_count_parity(
      int32_t rows,
      int32_t width,
      bool use_weight,
      bool use_bias) {
    SCOPED_TRACE(
        ::testing::Message()
        << "rows=" << rows << " width=" << width << " weight=" << use_weight
        << " bias=" << use_bias);
    TensorFactory<DTYPE> tf;
    using T = typename TensorFactory<DTYPE>::ctype;
    std::vector<T> values(rows * width), weights(width), biases(width);
    for (int32_t col = 0; col < width; ++col) {
      weights[col] = (col % 11 + 1) * 0.125f;
      biases[col] = (col % 7 - 3) * 0.25f;
    }
    for (int32_t row = 0; row < rows; ++row) {
      for (int32_t col = 0; col < width; ++col) {
        values[row * width + col] = ((row * 13 + col * 17) % 97 - 48) * 0.125f;
      }
    }
    auto input = tf.make({rows, width}, values);
    optional<Tensor> weight, bias;
    if (use_weight) {
      weight = tf.make({width}, weights);
    }
    if (use_bias) {
      bias = tf.make({width}, biases);
    }
    auto run = [&](int fill) {
      std::array<Tensor, 3> result = {
          tf.full({rows, width}, fill),
          tf.full({rows, 1}, fill),
          tf.full({rows, 1}, fill)};
      op_native_layer_norm_out(
          input, {width}, weight, bias, 1e-5, result[0], result[1], result[2]);
      return result;
    };
    auto* pool = ::executorch::extension::threadpool::get_threadpool();
    ASSERT_TRUE(pool->_unsafe_reset_threadpool(1));
    ASSERT_EQ(pool->get_thread_count(), 1);
    const auto serial = run(1);
    ASSERT_TRUE(pool->_unsafe_reset_threadpool(4));
    ASSERT_EQ(pool->get_thread_count(), 4);
    const auto parallel = run(2);
    for (size_t i = 0; i < serial.size(); ++i) {
      ASSERT_EQ(serial[i].nbytes(), parallel[i].nbytes());
      if (serial[i].nbytes() > 0) {
        EXPECT_EQ(
            0,
            std::memcmp(
                serial[i].const_data_ptr(),
                parallel[i].const_data_ptr(),
                serial[i].nbytes()))
            << "output " << i;
      }
    }
  }
#endif

  template <ScalarType DTYPE>
  void test_reduced_precision_large_rows() {
    TensorFactory<DTYPE> tf;
    using CTYPE = typename TensorFactory<DTYPE>::ctype;
    // PyTorch native_layer_norm: rows alternating -1/1 and 1/5 have
    // mean 0/3 and variance 1/4. After rounding, rstd is exactly 1/0.5.
    for (const int32_t width : {128, 256, 512, 514}) {
      for (const bool affine : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message() << "width=" << width << " affine=" << affine);
        std::vector<CTYPE> values(2 * width);
        std::vector<CTYPE> expected_values(2 * width);
        for (int32_t i = 0; i < width; ++i) {
          const float sign = i % 2 == 0 ? -1.0f : 1.0f;
          values[i] = sign;
          values[width + i] = 3 + 2 * sign;
          expected_values[i] = expected_values[width + i] =
              affine ? 2 * sign + 0.5f : sign;
        }
        auto input = tf.make({2, width}, values);
        optional<Tensor> weight;
        optional<Tensor> bias;
        if (affine) {
          weight = tf.full({width}, 2);
          bias = tf.full({width}, 0.5);
        }
        auto out = tf.zeros({2, width});
        auto mean = tf.zeros({2, 1});
        auto rstd = tf.zeros({2, 1});
        op_native_layer_norm_out(
            input, {width}, weight, bias, 1e-5, out, mean, rstd);
        EXPECT_TENSOR_EQ(out, tf.make({2, width}, expected_values));
        EXPECT_TENSOR_CLOSE(mean, tf.make({2, 1}, {0, 3}));
        EXPECT_TENSOR_EQ(rstd, tf.make({2, 1}, {1, 0.5}));
      }
    }
  }

  template <ScalarType DTYPE>
  void test_large_mean_rows(
      double base,
      double step,
      const std::vector<int32_t>& widths,
      double tolerance) {
    TensorFactory<DTYPE> tf;
    using CTYPE = typename TensorFactory<DTYPE>::ctype;
    constexpr double eps = 1e-5;
    for (const int32_t width : widths) {
      // Exact moments for two-valued and constant rows, independent of the
      // kernel's reduction algorithm.
      const double fraction = static_cast<double>(width / 2) / width;
      const double expected_mean = base + step * fraction;
      const double variance = step * step * fraction * (1 - fraction);
      const double expected_rstd = 1 / std::sqrt(variance + eps);
      for (const bool affine : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message() << "width=" << width << " affine=" << affine);
        std::vector<CTYPE> values(2 * width);
        std::vector<CTYPE> expected_values(2 * width);
        const double scale = affine ? 1.5 : 1;
        const double offset = affine ? 0.125 : 0;
        for (int32_t j = 0; j < width; ++j) {
          values[j] = base + (j % 2) * step;
          values[width + j] = base;
          expected_values[j] =
              (static_cast<double>(values[j]) - expected_mean) * expected_rstd *
                  scale +
              offset;
          expected_values[width + j] = offset;
        }
        auto input = tf.make({2, width}, values);
        optional<Tensor> weight;
        optional<Tensor> bias;
        if (affine) {
          weight = tf.full({width}, scale);
          bias = tf.full({width}, offset);
        }
        auto out = tf.zeros({2, width});
        auto mean = tf.zeros({2, 1});
        auto rstd = tf.zeros({2, 1});
        op_native_layer_norm_out(
            input, {width}, weight, bias, eps, out, mean, rstd);
        EXPECT_TENSOR_CLOSE_WITH_TOL(
            out, tf.make({2, width}, expected_values), 0, tolerance);
        EXPECT_TENSOR_CLOSE(
            mean,
            tf.make(
                {2, 1},
                {static_cast<CTYPE>(expected_mean), static_cast<CTYPE>(base)}));
        EXPECT_TENSOR_CLOSE_WITH_TOL(
            rstd,
            tf.make(
                {2, 1},
                {static_cast<CTYPE>(expected_rstd),
                 static_cast<CTYPE>(1 / std::sqrt(eps))}),
            tolerance,
            tolerance);
      }
    }
  }

  template <ScalarType DTYPE>
  void test_tiny_epsilon(double eps) {
    TensorFactory<DTYPE> tf;
    auto input = tf.ones({1, 192});
    auto out = tf.ones({1, 192});
    auto mean = tf.zeros({1, 1});
    auto rstd = tf.zeros({1, 1});
    op_native_layer_norm_out(
        input, {192}, std::nullopt, std::nullopt, eps, out, mean, rstd);
    EXPECT_TENSOR_EQ(out, tf.zeros({1, 192}));
    EXPECT_TENSOR_EQ(mean, tf.ones({1, 1}));
    EXPECT_TENSOR_CLOSE(rstd, tf.full({1, 1}, 1 / std::sqrt(eps)));
  }

  template <ScalarType DTYPE>
  struct NativeLayerNormTestCase {
    using ctype = typename TensorFactory<DTYPE>::ctype;

    // Human-readable, unique title for the test case. Printed if the test
    // fails.
    const std::string title;
    // Size vector for the input/output
    const std::vector<int32_t> sizes;
    // Data for the input tensor; must agree with `sizes`.
    const std::vector<ctype> input_data;
    // The normalized shape. Only the last dim is accepted.
    const std::vector<int32_t> normalized_shape;
    // Affine transform weight.
    const std::vector<ctype> weight_data;
    // Affine transform bias.
    const std::vector<ctype> bias_data;
    // a value added to the denominator for numerical stability
    const ctype eps;
    // The expected output data.
    const std::vector<ctype> expected_data;
  };

  /// Runs the provided test cases.
  template <ScalarType DTYPE>
  void run_test_cases(std::vector<NativeLayerNormTestCase<DTYPE>> test_cases) {
    TensorFactory<DTYPE> tf;
    for (const auto& test_case : test_cases) {
      SCOPED_TRACE(test_case.title); // Printed if the test fails

      Tensor in = tf.make(test_case.sizes, test_case.input_data);
      Tensor weight =
          tf.make(test_case.normalized_shape, test_case.weight_data);
      Tensor bias = tf.make(test_case.normalized_shape, test_case.bias_data);
      Tensor out0 = tf.zeros(test_case.sizes);
      Tensor out1 = tf.zeros(
          test_case.sizes, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
      Tensor out2 = tf.zeros(
          test_case.sizes, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
      auto normalized_shape_vec = std::vector<int64_t>(
          test_case.normalized_shape.begin(), test_case.normalized_shape.end());
      auto normalized_shape = executorch::aten::ArrayRef<int64_t>(
          normalized_shape_vec.data(), normalized_shape_vec.size());
      auto result = op_native_layer_norm_out(
          in, normalized_shape, weight, bias, test_case.eps, out0, out1, out2);
      EXPECT_TENSOR_CLOSE(out0, std::get<0>(result));

      Tensor expected = tf.make(test_case.sizes, test_case.expected_data);
      if constexpr (DTYPE == ScalarType::BFloat16) {
        EXPECT_TENSOR_CLOSE_WITH_TOL(
            out0,
            expected,
            1e-2,
            executorch::runtime::testing::internal::kDefaultBFloat16Atol);
      } else if constexpr (DTYPE == ScalarType::Half) {
        EXPECT_TENSOR_CLOSE_WITH_TOL(
            out0,
            expected,
            1e-3,
            executorch::runtime::testing::internal::kDefaultHalfAtol);
      } else {
        EXPECT_TENSOR_CLOSE(out0, expected);
      }
    }
  }

  // Test cases that are compatible with float and double.
  template <ScalarType DTYPE>
  void run_floating_point_test_cases() {
    constexpr auto kInfinity =
        std::numeric_limits<typename TensorFactory<DTYPE>::ctype>::infinity();
    // Reference colab note:
    // https://colab.research.google.com/drive/1KZT6sEY-h7lwZlwBanbLl77M5OuzzsZI#scrollTo=18WtUPCXYCPx
    std::vector<NativeLayerNormTestCase<DTYPE>> test_cases = {
        {
            std::string(__func__) + ": Simple negative/positive layer norm",
            {2, 3}, // sizes
            {1.0, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {3}, // normalized shape
            {1.0, 1.0, 1.0}, // weights
            {0.0, 0.0, 0.0}, // bias
            1.0e-5, // eps
            {1.22474,
             0.0000,
             -1.22474,
             -0.925819,
             1.38873,
             -0.46291}, // expected_data
        },
        {
            std::string(__func__) + ": non-default eps",
            {2, 3}, // sizes
            {1.0, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {3}, // normalized shape
            {1.0, 1.0, 1.0}, // weights
            {0.0, 0.0, 0.0}, // bias
            1.0e-3, // eps
            {1.22383,
             0,
             -1.22383,
             -0.925721,
             1.38858,
             -0.46286}, // expected_data
        },
        {
            std::string(__func__) + ": non-default weights",
            {2, 3}, // sizes
            {1.0, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {3}, // normalized shape
            {2.0, 2.0, 2.0}, // weights
            {0.0, 0.0, 0.0}, // bias
            1.0e-5, // eps
            {2.44947,
             0,
             -2.44947,
             -1.85164,
             2.77746,
             -0.925819}, // expected_data
        },
        {
            std::string(__func__) + ": non-default bias",
            {2, 3}, // sizes
            {1.0, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {3}, // normalized shape
            {1.0, 1.0, 1.0}, // weights
            {1.0, 1.0, 1.0}, // bias
            1.0e-5, // eps
            {2.22474,
             1,
             -0.224736,
             0.0741809,
             2.38873,
             0.53709}, // expected_data
        },
        {
            std::string(__func__) + ": infinite input brings NAN results",
            {2, 3}, // sizes
            {kInfinity, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {3}, // normalized shape
            {1.0, 1.0, 1.0}, // weights
            {1.0, 1.0, 1.0}, // bias
            1.0e-5, // eps
            {-NAN, -NAN, -NAN, 0.0741809, 2.38873, 0.53709}, // expected_data
        },
        {
            std::string(__func__) + ": NAN input brings NAN results",
            {2, 3}, // sizes
            {NAN, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {3}, // normalized shape
            {1.0, 1.0, 1.0}, // weights
            {1.0, 1.0, 1.0}, // bias
            1.0e-5, // eps
            {-NAN, -NAN, -NAN, 0.0741809, 2.38873, 0.53709}, // expected_data
        },
        {
            std::string(__func__) + ": NAN weight brings NAN results",
            {2, 3}, // sizes
            {1.0, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {3}, // normalized shape
            {NAN, 1.0, 1.0}, // weights
            {1.0, 1.0, 1.0}, // bias
            1.0e-5, // eps
            {NAN, 1, -0.224736, NAN, 2.38873, 0.53709}, // expected_data
        },
        {
            std::string(__func__) + ": inf weight brings inf results",
            {2, 3}, // sizes
            {1.0, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {3}, // normalized shape
            {kInfinity, 1.0, 1.0}, // weights
            {0.0, 0.0, 0.0}, // bias
            1.0e-5, // eps
            {kInfinity,
             0,
             -1.22474,
             -kInfinity,
             1.38873,
             -0.46291}, // expected_data
        },
        {
            std::string(__func__) + ": inf bias brings inf results",
            {2, 3}, // sizes
            {1.0, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {3}, // normalized shape
            {kInfinity, 1.0, 1.0}, // weights
            {0.0, 0.0, 0.0}, // bias
            1.0e-5, // eps
            {kInfinity,
             0,
             -1.22474,
             -kInfinity,
             1.38873,
             -0.46291}, // expected_data
        },
        {
            std::string(__func__) + ": Large variance",
            {1, 2, 3}, // sizes
            {0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0}, // input_data
            {1, 2, 3}, // normalized shape
            {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}, // weights
            {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, // bias
            1.0e-5, // eps
            {-1.46385,
             -0.87831,
             -0.29277,
             0.29277,
             0.87831,
             1.46385}, // expected_data
        },
    };

    run_test_cases(test_cases);
  }

  // Runs death test cases.
  template <ScalarType DTYPE>
  void run_death_test_cases(
      std::vector<NativeLayerNormTestCase<DTYPE>> test_cases) {
    TensorFactory<DTYPE> tf;
    for (const auto& test_case : test_cases) {
      SCOPED_TRACE(test_case.title); // Printed if the test fails

      Tensor in = tf.make(test_case.sizes, test_case.input_data);
      std::optional<Tensor> weight, bias;
      if (!test_case.weight_data.empty()) {
        weight = tf.make(test_case.normalized_shape, test_case.weight_data);
      }
      if (!test_case.bias_data.empty()) {
        bias = tf.make(test_case.normalized_shape, test_case.bias_data);
      }
      Tensor out0 = tf.zeros(test_case.sizes);
      Tensor out1 = tf.zeros(test_case.sizes);
      Tensor out2 = tf.zeros(test_case.sizes);
      auto normalized_shape_vec = std::vector<int64_t>(
          test_case.normalized_shape.begin(), test_case.normalized_shape.end());
      auto normalized_shape = executorch::aten::ArrayRef<int64_t>(
          normalized_shape_vec.data(), normalized_shape_vec.size());
      ET_EXPECT_KERNEL_FAILURE(
          context_,
          op_native_layer_norm_out(
              in,
              normalized_shape,
              weight,
              bias,
              test_case.eps,
              out0,
              out1,
              out2));
    }
  }

  // Test cases with imcompatible types.
  template <ScalarType DTYPE>
  void run_int_test_cases() {
    std::vector<NativeLayerNormTestCase<DTYPE>> test_cases = {
        {
            std::string(__func__) + ": Simple negative/positive layer norm",
            // Cannot be represented by a type other than float.
            {2, 3}, // sizes
            {1, 0, -1, -1, 4, 0}, // input_data
            {3}, // normalized shape
            {1, 1, 1}, // weights
            {0, 0, 0}, // bias
            1, // eps
            {0, 0, 0, 0, 0, 0}, // expected_data
        },
    };
    run_death_test_cases(test_cases);
  }

  // Test cases with wrong normalized shape.
  template <ScalarType DTYPE>
  void run_wrong_shape_test_cases() {
    std::vector<NativeLayerNormTestCase<DTYPE>> test_cases = {
        {
            std::string(__func__) + ": Test with wrong normalized shape",
            {2, 3}, // sizes
            {1.0, 0.0, -1.0, -1.0, 4.0, 0.0}, // input_data
            {1}, // wrong normalized shape
            {1.0}, // weights
            {0.0}, // bias
            1.0e-5, // eps
            {1.22474,
             0.0000,
             -1.22474,
             -0.925819,
             1.38873,
             -0.46291}, // expected_data
        },
    };
    run_death_test_cases(test_cases);
  }

  /* %python
  import torch
  torch.manual_seed(0)

  input = torch.rand(2, 3)
  normalized_shape = [3]
  weight = torch.tensor([1.0, 1.0, 1.0])
  bias = torch.tensor([0.0, 0.0, 0.0])
  eps = 1e-05
  expected = torch.nn.functional.layer_norm(
    input, normalized_shape, weight=weight, bias=bias, eps=eps)

  native_layer_norm_template = f"""
    {declare_tensor_factory("ScalarType::Float", "tf")}

    {declare_tensor_make_t("input", "tf")}
    {declare_optional_tensor_make_t("weight", "tf")}
    {declare_optional_tensor_make_t("bias", "tf")}
    {declare_tensor_make_t("expected", "tf")}
    {declare_tensor_zeros("out_shape, dynamism", "tf", "out0")}
    {declare_tensor_zeros("out_shape, dynamism", "tf", "out1")}
    {declare_tensor_zeros("out_shape, dynamism", "tf", "out2")}

    int64_t normalized_shape[] = $normalized_shape$;

    op_native_layer_norm_out(
      input, normalized_shape, weight, bias, $eps$, out0, out1, out2);
    EXPECT_TENSOR_CLOSE(out0, expected);""" */
  void test_dynamic_shape(
      const std::vector<int32_t>& out_shape,
      enum torch::executor::TensorShapeDynamism dynamism) {
    /* %python
    %rewrite(native_layer_norm_template) */

    TensorFactory<ScalarType::Float> tf;

    Tensor input = tf.make(
        {2, 3},
        {0.49625658988952637,
         0.7682217955589294,
         0.08847743272781372,
         0.13203048706054688,
         0.30742281675338745,
         0.6340786814689636});
    optional<Tensor> weight(tf.make({3}, {1.0, 1.0, 1.0}));
    optional<Tensor> bias(tf.make({3}, {0.0, 0.0, 0.0}));
    Tensor expected = tf.make(
        {2, 3},
        {0.16205203533172607,
         1.1355723142623901,
         -1.2976245880126953,
         -1.0853172540664673,
         -0.24233698844909668,
         1.3276543617248535});
    Tensor out0 = tf.zeros(out_shape, dynamism);
    Tensor out1 = tf.zeros(out_shape, dynamism);
    Tensor out2 = tf.zeros(out_shape, dynamism);

    int64_t normalized_shape[] = {3};

    op_native_layer_norm_out(
        input, normalized_shape, weight, bias, 1e-05, out0, out1, out2);
    EXPECT_TENSOR_CLOSE(out0, expected);
  }
};

namespace {
std::vector<int64_t> vector_32_to_64(std::vector<int32_t> vector_32) {
  std::vector<int64_t> vector_64(vector_32.size());
  std::transform(
      vector_32.begin(), vector_32.end(), vector_64.begin(), [](int32_t x) {
        return static_cast<int64_t>(x);
      });
  return vector_64;
}

} // namespace

/// Describes a test case, using tensors of the specified DTYPE.
TEST_F(OpNativeLayerNormTest, FloatTensors) {
  run_floating_point_test_cases<ScalarType::Float>();
  run_floating_point_test_cases<ScalarType::Double>();
  run_floating_point_test_cases<ScalarType::Half>();
  run_floating_point_test_cases<ScalarType::BFloat16>();
}

TEST_F(OpNativeLayerNormTest, IntTensorsDies) {
  // Cannot be represented by a type other than float.
  run_int_test_cases<ScalarType::Int>();
}

TEST_F(OpNativeLayerNormTest, WrongNomalizedShape) {
  // Normalized shape does not match last dim of input.
  run_wrong_shape_test_cases<ScalarType::Float>();
}

TEST_F(OpNativeLayerNormTest, DynamicShapeUpperBoundSameAsExpected) {
  test_dynamic_shape(
      {2, 3}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpNativeLayerNormTest, DynamicShapeUpperBoundLargerThanExpected) {
  test_dynamic_shape(
      {10, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpNativeLayerNormTest, DynamicShapeUnbound) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->output_resize,
      "Dynamic shape unbound not supported");
  test_dynamic_shape(
      {1, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND);
}

TEST_F(OpNativeLayerNormTest, NonDefaultDimOrderDies) {
  TensorFactory<ScalarType::Float> tf;

  // mean and rstd share the input's rank with the normalized dims set to 1.
  // All four are channels-last so the same-dim-order check passes and only the
  // default dim order check can reject.
  Tensor input = tf.channels_last_like(
      tf.make({1, 3, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
  Tensor out0 = tf.zeros_channels_last({1, 3, 2, 2});
  Tensor out1 = tf.zeros_channels_last({1, 3, 2, 1});
  Tensor out2 = tf.zeros_channels_last({1, 3, 2, 1});
  const std::vector<int64_t> normalized_shape = {2};

  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle non-default dim order");

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_native_layer_norm_out(
          input,
          IntArrayRef(normalized_shape.data(), normalized_shape.size()),
          exec_aten::optional<Tensor>(),
          exec_aten::optional<Tensor>(),
          1e-5,
          out0,
          out1,
          out2));
}

TEST_F(OpNativeLayerNormTest, NonDefaultDimOrderWeightDies) {
  TensorFactory<ScalarType::Float> tf;

  // weight takes the shape of normalized_shape, so it has to be rank 4 to carry
  // a channels-last dim order, which makes the input rank 5. Everything else is
  // default, so the same dim order check on weight shall be what rejects.
  Tensor input = tf.make({2, 2, 2, 2, 2}, std::vector<float>(32, 1));
  Tensor weight = tf.make_with_dimorder(
      {2, 2, 2, 2}, std::vector<float>(16, 1), {0, 2, 3, 1});
  Tensor out0 = tf.zeros({2, 2, 2, 2, 2});
  Tensor out1 = tf.zeros({2, 1, 1, 1, 1});
  Tensor out2 = tf.zeros({2, 1, 1, 1, 1});
  const std::vector<int64_t> normalized_shape = {2, 2, 2, 2};

  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle non-default dim order");

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_native_layer_norm_out(
          input,
          IntArrayRef(normalized_shape.data(), normalized_shape.size()),
          exec_aten::optional<Tensor>(weight),
          exec_aten::optional<Tensor>(),
          1e-5,
          out0,
          out1,
          out2));
}

TEST_F(OpNativeLayerNormTest, NonDefaultDimOrderBiasDies) {
  TensorFactory<ScalarType::Float> tf;

  // bias takes the shape of normalized_shape, so it has to be rank 4 to carry
  // a channels-last dim order, which makes the input rank 5. Everything else is
  // default, so the same dim order check on bias shall be what rejects.
  Tensor input = tf.make({2, 2, 2, 2, 2}, std::vector<float>(32, 1));
  Tensor bias = tf.make_with_dimorder(
      {2, 2, 2, 2}, std::vector<float>(16, 1), {0, 2, 3, 1});
  Tensor out0 = tf.zeros({2, 2, 2, 2, 2});
  Tensor out1 = tf.zeros({2, 1, 1, 1, 1});
  Tensor out2 = tf.zeros({2, 1, 1, 1, 1});
  const std::vector<int64_t> normalized_shape = {2, 2, 2, 2};

  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle non-default dim order");

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_native_layer_norm_out(
          input,
          IntArrayRef(normalized_shape.data(), normalized_shape.size()),
          exec_aten::optional<Tensor>(),
          exec_aten::optional<Tensor>(bias),
          1e-5,
          out0,
          out1,
          out2));
}

TEST_F(OpNativeLayerNormTest, HalfLargeRows) {
  test_reduced_precision_large_rows<ScalarType::Half>();
}

TEST_F(OpNativeLayerNormTest, BFloat16LargeRows) {
  test_reduced_precision_large_rows<ScalarType::BFloat16>();
}

TEST_F(OpNativeLayerNormTest, BFloat16ManyRows) {
  TensorFactory<ScalarType::BFloat16> tf;
  using T = decltype(tf)::ctype;
  constexpr int32_t rows = 137;
  constexpr int32_t width = 514;
  std::vector<T> values(rows * width), expected(rows * width);
  std::vector<T> means(rows), rstds(rows);
  for (int32_t row = 0; row < rows; ++row) {
    const float center = 1 + row % 13;
    const float amplitude = 1 + row % 2;
    means[row] = center;
    rstds[row] = 1 / amplitude;
    for (int32_t col = 0; col < width; ++col) {
      const float sign = (row + col) % 2 == 0 ? -1.0f : 1.0f;
      values[row * width + col] = center + amplitude * sign;
      expected[row * width + col] = sign;
    }
  }
  auto input = tf.make({rows, width}, values);
  auto out = tf.zeros({rows, width});
  auto mean = tf.zeros({rows, 1});
  auto rstd = tf.zeros({rows, 1});
  op_native_layer_norm_out(
      input, {width}, std::nullopt, std::nullopt, 0.0, out, mean, rstd);
  EXPECT_TENSOR_EQ(out, tf.make({rows, width}, expected));
  EXPECT_TENSOR_EQ(mean, tf.make({rows, 1}, means));
  EXPECT_TENSOR_EQ(rstd, tf.make({rows, 1}, rstds));
}

TEST_F(OpNativeLayerNormTest, ThreadCountParity) {
#ifdef ET_USE_THREADPOOL
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen uses its own thread pool");
  auto* pool = ::executorch::extension::threadpool::get_threadpool();
  ASSERT_NE(pool, nullptr);
  const auto previous = pool->get_thread_count();
  test_thread_count_parity<ScalarType::Float>(0, 256, false, false);
  test_thread_count_parity<ScalarType::Float>(4, 0, false, false);
  test_thread_count_parity<ScalarType::Half>(257, 768, false, false);
  test_thread_count_parity<ScalarType::BFloat16>(257, 514, true, true);
  test_thread_count_parity<ScalarType::Float>(513, 255, true, false);
  test_thread_count_parity<ScalarType::Double>(513, 255, false, true);
  // One grain, then the first workload that splits at this SIMD width.
  constexpr int32_t rows_per_grain =
      ::executorch::extension::internal::GRAIN_SIZE / 256;
  test_thread_count_parity<ScalarType::Float>(rows_per_grain, 256, true, true);
  test_thread_count_parity<ScalarType::Float>(
      rows_per_grain + 1, 256, true, true);
  test_thread_count_parity<ScalarType::Double>(513, 769, false, true);
  test_thread_count_parity<ScalarType::Float>(1, 65536, true, true);
  EXPECT_TRUE(pool->_unsafe_reset_threadpool(previous));
#else
  ET_SKIP_IF(true, "ExecuTorch thread pool is disabled");
#endif
}

TEST_F(OpNativeLayerNormTest, FloatLargeMeanRows) {
  test_large_mean_rows<ScalarType::Float>(3000, 0.125, {192}, 1e-3);
}

TEST_F(OpNativeLayerNormTest, DoubleLargeMeanRows) {
  // ATen's vectorized Welford reduction rounds when merging large means.
  const double tolerance =
      torch::executor::testing::SupportedFeatures::get()->is_aten ? 1e-7
                                                                  : 1e-10;
  test_large_mean_rows<ScalarType::Double>(1e8, 0.5, {192}, tolerance);
}

TEST_F(OpNativeLayerNormTest, HalfLargeMeanRows) {
  test_large_mean_rows<ScalarType::Half>(
      1000, 0.5, {192, 257, 512, 4096}, 4e-3);
}

TEST_F(OpNativeLayerNormTest, BFloat16LargeMeanRows) {
  test_large_mean_rows<ScalarType::BFloat16>(
      300, 2, {192, 257, 512, 4096}, 1.6e-2);
}

TEST_F(OpNativeLayerNormTest, HalfTinyEpsilon) {
  test_tiny_epsilon<ScalarType::Half>(1e-12);
}

TEST_F(OpNativeLayerNormTest, DoubleTinyEpsilon) {
  test_tiny_epsilon<ScalarType::Double>(1e-100);
}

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
using executorch::aten::ArrayRef;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using std::optional;
using torch::executor::testing::TensorFactory;

class OpConvOutTest : public OperatorTest {
 protected:
  Tensor& op_convolution_out(
      const Tensor& input,
      const Tensor& weight,
      const optional<Tensor>& bias,
      ArrayRef<int64_t> stride,
      ArrayRef<int64_t> padding,
      ArrayRef<int64_t> dilation,
      bool transposed,
      ArrayRef<int64_t> output_padding,
      int64_t groups,
      Tensor& out) {
    return torch::executor::aten::convolution_outf(
        context_,
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        out);
  }

  template <ScalarType DTYPE>
  void test_accumulation(bool transposed) {
    TensorFactory<DTYPE> tf;
    using CTYPE = typename TensorFactory<DTYPE>::ctype;
    // PyTorch FP32 references: 1024 input channels with a 3-tap/3x3 kernel.
    for (const bool two_dimensional : {false, true}) {
      for (const bool with_bias : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message()
            << "2D=" << two_dimensional << " bias=" << with_bias);
        std::vector<int32_t> input_sizes = {1, 1024, 3};
        std::vector<int32_t> weight_sizes = transposed
            ? std::vector<int32_t>{1024, 1, 3}
            : std::vector<int32_t>{1, 1024, 3};
        std::vector<int32_t> output_sizes = {1, 1, 3};
        std::vector<CTYPE> expected_data = {2048, 3072, 2048};
        if (two_dimensional) {
          input_sizes.push_back(3);
          weight_sizes.push_back(3);
          output_sizes.push_back(3);
          expected_data = {
              4096, 6144, 4096, 6144, 9216, 6144, 4096, 6144, 4096};
        }
        optional<Tensor> bias;
        if (with_bias) {
          bias = tf.full({1}, 32);
          for (auto& value : expected_data) {
            value = static_cast<CTYPE>(static_cast<float>(value) + 32);
          }
        }
        auto input = tf.ones(input_sizes);
        auto weight = tf.ones(weight_sizes);
        auto out = tf.full(output_sizes, -1);
        auto expected = tf.make(output_sizes, expected_data);
        const size_t dims = two_dimensional ? 2 : 1;
        const int64_t ones[] = {1, 1};
        const int64_t zeros[] = {0, 0};
        op_convolution_out(
            input,
            weight,
            bias,
            {ones, dims},
            {ones, dims},
            {ones, dims},
            transposed,
            {zeros, dims},
            1,
            out);
        EXPECT_TENSOR_EQ(out, expected);
      }
    }
  }

  template <ScalarType DTYPE>
  void test_float_bias_accumulation(float bias_value, float expected_value) {
    ET_SKIP_IF(
        torch::executor::testing::SupportedFeatures::get()->is_aten,
        "ATen can round mixed-dtype bias before accumulation");
    TensorFactory<DTYPE> tf;
    TensorFactory<ScalarType::Float> tf_float;
    auto input = tf.ones({1, 1, 1});
    auto weight = tf.ones({1, 1, 1});
    auto bias = tf_float.full({1}, bias_value);
    auto expected = tf.full({1, 1, 1}, expected_value);
    for (const bool transposed : {false, true}) {
      SCOPED_TRACE(transposed);
      auto out = tf.zeros({1, 1, 1});
      op_convolution_out(
          input, weight, bias, {1}, {0}, {1}, transposed, {0}, 1, out);
      EXPECT_TENSOR_EQ(out, expected);
    }
  }

  template <ScalarType DTYPE>
  void test_grouped_transposed_accumulation(int32_t channels_per_group) {
    TensorFactory<DTYPE> tf;
    using CTYPE = typename TensorFactory<DTYPE>::ctype;
    std::vector<CTYPE> input_data;
    std::vector<CTYPE> weight_data;
    for (int32_t channel = 0; channel < 2 * channels_per_group; ++channel) {
      for (int32_t i = 0; i < 4; ++i) {
        input_data.push_back(channel < channels_per_group ? i + 1 : 1);
        weight_data.push_back(
            channel < channels_per_group ? i + 1 : (i == 0 || i == 3 ? 1 : -1));
      }
    }
    auto input = tf.make({1, 2 * channels_per_group, 2, 2}, input_data);
    auto weight = tf.make({2 * channels_per_group, 1, 2, 2}, weight_data);
    auto bias = tf.make({2}, {0.5, -0.5});
    const int64_t stride[] = {2, 2};
    const int64_t padding[] = {1, 1};
    const int64_t dilation[] = {2, 2};
    const int64_t output_padding[] = {1, 1};
    // PyTorch FP32 reference for one input channel per group, before bias.
    // Repeating channels lengthens the reduction; gaps must retain the bias.
    const float sums[] = {0, 0, 0, 0, 0, 20, 0, 16, 0, 0, 0, 0, 0, 24, 0, 16,
                          0, 0, 0, 0, 0, 0,  0, 0,  0, 0, 0, 0, 0, 0,  0, 1};
    std::vector<CTYPE> expected_data;
    for (int32_t i = 0; i < 32; ++i) {
      expected_data.push_back(
          sums[i] * channels_per_group + (i < 16 ? 0.5f : -0.5f));
    }
    auto expected = tf.make({1, 2, 4, 4}, expected_data);
    for (const bool channels_last : {false, true}) {
      SCOPED_TRACE(channels_last);
      auto in = channels_last ? tf.channels_last_like(input) : input;
      auto exp = channels_last ? tf.channels_last_like(expected) : expected;
      auto out = tf.zeros_like(exp);
      if (channels_last) {
        out = tf.channels_last_like(out);
      }
      op_convolution_out(
          in,
          weight,
          bias,
          stride,
          padding,
          dilation,
          true,
          output_padding,
          2,
          out);
      EXPECT_TENSOR_EQ(out, exp);
    }
  }

  /* Correctness Test Template for test code generation via Python */
  /* %python
  correctness_test_template = f"""
    {declare_tensor_factory("ScalarType::$DTYPE$", "tf")}

    {declare_tensor_make_t("input", "tf")}
    {declare_tensor_make_t("weight", "tf")}
    {declare_optional_tensor_make_t("bias", "tf")}
    {declare_tensor_make_t("expected", "tf")}
    Tensor out = tf.zeros($out_size$, $dynamism$);

    {declare_array_ref_t("stride", "int64_t")}
    {declare_array_ref_t("padding", "int64_t")}
    {declare_array_ref_t("dilation", "int64_t")}
    {declare_array_ref_t("output_padding", "int64_t")}

    op_convolution_out(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        $transposed$,
        output_padding,
        $groups$,
        out);
    EXPECT_TENSOR_CLOSE(out, expected);"""
  */

  /* %python
  import torch
  torch.manual_seed(0)
  input = (torch.randint(10, 100, (1, 2, 5)).to(torch.double) / 10.0);
  weight = (torch.randint(10, 100, (4, 2, 3)).to(torch.double) / 10.0);
  bias = torch.ones(4).to(torch.double)
  stride = [2]
  padding = [0]
  dilation = [1]
  transposed = False
  output_padding = [0]
  groups = 1
  expected = torch.nn.functional.conv1d(
      input, weight, bias, stride, padding, dilation, groups)

  DTYPE = "Float"
  out_size = "out_shape"
  dynamism = "dynamism"
  */

  void test_dynamic_shape(
      const std::vector<int32_t>& out_shape,
      enum torch::executor::TensorShapeDynamism dynamism) {
    /* %python
    %past-rewrite(correctness_test_template) */

    TensorFactory<ScalarType::Float> tf;

    Tensor input =
        tf.make({1, 2, 5}, {5.4, 1.9, 9.3, 7.0, 5.3, 7.9, 1.7, 8.3, 4.7, 7.3});
    Tensor weight =
        tf.make({4, 2, 3}, {8.1, 6.6, 1.6, 4.9, 3.8, 6.6, 4.6, 2.8,
                            2.4, 1.3, 3.6, 3.9, 8.1, 8.4, 5.4, 5.1,
                            8.9, 9.9, 7.9, 1.0, 1.1, 8.2, 6.3, 7.0});
    optional<Tensor> bias(tf.make({4}, {1.0, 1.0, 1.0, 1.0}));
    Tensor expected = tf.make(
        {1, 4, 2},
        {172.11, 237.72, 102.24, 132.28, 248.51, 320.18, 189.38, 236.07});
    Tensor out = tf.zeros(out_shape, dynamism);

    int64_t stride[] = {2};
    int64_t padding[] = {0};
    int64_t dilation[] = {1};
    int64_t output_padding[] = {0};

    op_convolution_out(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        false,
        output_padding,
        1,
        out);
    EXPECT_TENSOR_CLOSE(out, expected);
  }
};

class OpConvCorrectnessTest : public OpConvOutTest {};

//
// Correctness Tests
//

TEST_F(OpConvCorrectnessTest, GenericSmokeTest) {
  TensorFactory<ScalarType::Int> tf;

  auto input = tf.make({1, 2, 5}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  auto weight =
      tf.make({4, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                          12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  auto bias = tf.ones({4});
  auto expected = tf.make({1, 4, 2}, {80, 110, 206, 308, 332, 506, 458, 704});
  auto out = tf.zeros({1, 4, 2});

  int64_t stride[1] = {2};
  int64_t padding[1] = {0};
  int64_t dilation[1] = {1};
  int64_t output_padding[1] = {0};

  op_convolution_out(
      input,
      weight,
      bias,
      executorch::aten::ArrayRef<int64_t>{stride, 1},
      executorch::aten::ArrayRef<int64_t>{padding, 1},
      executorch::aten::ArrayRef<int64_t>{dilation, 1},
      false,
      executorch::aten::ArrayRef<int64_t>{output_padding, 1},
      int64_t(1),
      out);
  EXPECT_TENSOR_CLOSE(out, expected);
}

/* %python
import torch
torch.manual_seed(0)
input = (torch.randint(10, 100, (1, 2, 5)).to(torch.double) / 10.0);
weight = (torch.randint(10, 100, (4, 2, 3)).to(torch.double) / 10.0);
bias = torch.ones(4).to(torch.double)
stride = [2]
padding = [2]
dilation = [1]
transposed = False
output_padding = [0]
groups = 1
expected = torch.nn.functional.conv1d(
    input, weight, bias, stride, padding, dilation, groups)

DTYPE = "Float"
out_size = expected.size()
dynamism = "torch::executor::TensorShapeDynamism::STATIC"
*/
TEST_F(OpConvCorrectnessTest, NonZeroPadding) {
  /* %python
  %past-rewrite(correctness_test_template) */

  TensorFactory<ScalarType::Float> tf;

  Tensor input =
      tf.make({1, 2, 5}, {5.4, 1.9, 9.3, 7.0, 5.3, 7.9, 1.7, 8.3, 4.7, 7.3});
  Tensor weight = tf.make(
      {4, 2, 3}, {8.1, 6.6, 1.6, 4.9, 3.8, 6.6, 4.6, 2.8, 2.4, 1.3, 3.6, 3.9,
                  8.1, 8.4, 5.4, 5.1, 8.9, 9.9, 7.9, 1.0, 1.1, 8.2, 6.3, 7.0});
  optional<Tensor> bias(tf.make({4}, {1.0, 1.0, 1.0, 1.0}));
  Tensor expected = tf.make(
      {1, 4, 4},
      {61.78,
       172.11,
       237.72,
       79.7,
       44.77,
       102.24,
       132.28,
       34.87,
       108.37,
       248.51,
       320.18,
       81.16,
       62.24,
       189.38,
       236.07,
       102.73});
  Tensor out =
      tf.zeros({1, 4, 4}, torch::executor::TensorShapeDynamism::STATIC);

  int64_t stride[] = {2};
  int64_t padding[] = {2};
  int64_t dilation[] = {1};
  int64_t output_padding[] = {0};

  op_convolution_out(
      input,
      weight,
      bias,
      stride,
      padding,
      dilation,
      false,
      output_padding,
      1,
      out);
  EXPECT_TENSOR_CLOSE(out, expected);
}

/* %python
import torch
torch.manual_seed(0)
input = (torch.randint(10, 100, (3, 2, 5)).to(torch.double) / 10.0);
weight = (torch.randint(10, 100, (4, 2, 3)).to(torch.double) / 10.0);
bias = torch.ones(4).to(torch.double)
stride = [2]
padding = [2]
dilation = [1]
transposed = False
output_padding = [0]
groups = 1
expected = torch.nn.functional.conv1d(
    input, weight, bias, stride, padding, dilation, groups)

DTYPE = "Float"
out_size = expected.size()
dynamism = "torch::executor::TensorShapeDynamism::STATIC"
*/
TEST_F(OpConvCorrectnessTest, MultipleInputBatches) {
  /* %python
  %past-rewrite(correctness_test_template) */

  TensorFactory<ScalarType::Float> tf;

  Tensor input =
      tf.make({3, 2, 5}, {5.4, 1.9, 9.3, 7.0, 5.3, 7.9, 1.7, 8.3, 4.7, 7.3,
                          8.1, 6.6, 1.6, 4.9, 3.8, 6.6, 4.6, 2.8, 2.4, 1.3,
                          3.6, 3.9, 8.1, 8.4, 5.4, 5.1, 8.9, 9.9, 7.9, 1.0});
  Tensor weight = tf.make(
      {4, 2, 3}, {1.1, 8.2, 6.3, 7.0, 6.5, 2.5, 9.2, 9.9, 8.1, 9.8, 4.8, 1.3,
                  2.6, 8.9, 1.1, 8.7, 2.3, 3.5, 4.2, 7.1, 5.0, 3.9, 3.3, 4.1});
  optional<Tensor> bias(tf.make({4}, {1.0, 1.0, 1.0, 1.0}));
  Tensor expected = tf.make(
      {3, 4, 4}, {54.77, 168.21, 208.92, 57.93, 55.01, 241.19, 312.18, 121.3,
                  34.59, 143.87, 201.88, 78.29, 60.39, 154.12, 194.07, 51.73,
                  68.53, 157.21, 105.33, 14.28, 75.19, 244.22, 135.66, 48.70,
                  33.01, 160.36, 87.38,  22.19, 68.56, 142.28, 85.68,  22.03,
                  36.43, 206.27, 235.96, 13.94, 36.79, 243.91, 338.66, 60.48,
                  22.81, 153.47, 210.56, 23.74, 39.91, 174.16, 190.44, 27.58});
  Tensor out =
      tf.zeros({3, 4, 4}, torch::executor::TensorShapeDynamism::STATIC);

  int64_t stride[] = {2};
  int64_t padding[] = {2};
  int64_t dilation[] = {1};
  int64_t output_padding[] = {0};

  op_convolution_out(
      input,
      weight,
      bias,
      stride,
      padding,
      dilation,
      false,
      output_padding,
      1,
      out);
  EXPECT_TENSOR_CLOSE(out, expected);
}

/* %python
import torch
torch.manual_seed(0)
input = (torch.randint(10, 100, (1, 4, 8, 8)).to(torch.double) / 10.0);
weight = (torch.randint(10, 100, (2, 4, 3, 3)).to(torch.double) / 10.0);
bias = torch.ones(2).to(torch.double)
stride = [2, 2]
padding = [1, 1]
dilation = [1, 1]
transposed = False
output_padding = [0]
groups = 1
expected = torch.nn.functional.conv2d(
    input, weight, bias, stride, padding, dilation, groups)

DTYPE = "Float"
out_size = expected.size()
dynamism = "torch::executor::TensorShapeDynamism::STATIC"
*/
TEST_F(OpConvCorrectnessTest, 2DSanityCheck) {
  /* %python
  %past-rewrite(correctness_test_template) */

  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.make(
      {1, 4, 8, 8},
      {5.4, 1.9, 9.3, 7.0, 5.3, 7.9, 1.7, 8.3, 4.7, 7.3, 8.1, 6.6, 1.6, 4.9,
       3.8, 6.6, 4.6, 2.8, 2.4, 1.3, 3.6, 3.9, 8.1, 8.4, 5.4, 5.1, 8.9, 9.9,
       7.9, 1.0, 1.1, 8.2, 6.3, 7.0, 6.5, 2.5, 9.2, 9.9, 8.1, 9.8, 4.8, 1.3,
       2.6, 8.9, 1.1, 8.7, 2.3, 3.5, 4.2, 7.1, 5.0, 3.9, 3.3, 4.1, 8.1, 6.0,
       3.3, 8.6, 6.6, 5.7, 5.9, 8.6, 7.3, 3.4, 9.5, 6.0, 6.8, 6.2, 1.8, 3.2,
       2.7, 7.5, 7.0, 8.0, 2.8, 5.1, 4.9, 8.6, 1.1, 9.0, 4.2, 9.9, 2.4, 5.3,
       4.9, 9.3, 2.9, 5.3, 8.9, 4.8, 9.5, 2.3, 9.2, 3.8, 6.5, 9.6, 2.6, 3.5,
       2.7, 9.2, 1.5, 7.6, 5.6, 8.5, 5.4, 7.0, 8.8, 5.1, 2.7, 1.8, 7.5, 4.4,
       2.4, 4.8, 1.4, 3.4, 8.9, 4.0, 4.7, 3.4, 2.5, 8.3, 8.3, 1.7, 2.3, 9.0,
       2.9, 2.9, 5.3, 7.1, 3.8, 7.1, 1.7, 9.8, 2.4, 4.1, 6.0, 8.4, 4.0, 1.4,
       7.9, 7.7, 4.0, 4.0, 9.1, 7.4, 4.9, 3.9, 3.5, 8.9, 2.2, 3.2, 8.2, 7.1,
       5.4, 2.9, 8.1, 5.1, 3.0, 9.3, 2.0, 3.6, 8.7, 6.6, 9.9, 3.1, 7.6, 3.4,
       4.1, 5.0, 8.5, 9.2, 7.5, 5.8, 6.1, 5.8, 4.1, 4.2, 9.8, 2.0, 7.3, 2.8,
       7.9, 8.2, 9.7, 9.0, 4.8, 7.8, 6.6, 5.8, 4.5, 7.8, 4.6, 8.5, 7.2, 4.4,
       1.2, 7.7, 2.2, 2.4, 2.9, 1.8, 2.5, 2.6, 3.4, 6.3, 9.3, 8.4, 3.0, 8.2,
       1.5, 2.1, 3.2, 5.8, 5.2, 6.4, 1.8, 7.3, 7.6, 1.5, 2.8, 7.8, 9.0, 5.5,
       4.1, 2.3, 3.0, 8.8, 7.1, 7.1, 9.1, 3.7, 6.2, 6.2, 2.2, 1.3, 4.3, 5.6,
       8.7, 6.8, 5.0, 9.5, 5.0, 5.3, 5.5, 4.5, 3.3, 6.6, 6.2, 8.2, 5.5, 8.5,
       2.9, 9.4, 8.3, 8.3});
  Tensor weight = tf.make(
      {2, 4, 3, 3},
      {4.7, 1.3, 7.8, 3.0, 9.7, 2.5, 3.8, 5.2, 4.4, 7.7, 2.3, 6.2,
       1.5, 9.5, 6.3, 4.9, 8.1, 9.8, 2.0, 6.6, 4.7, 2.4, 6.7, 5.6,
       2.9, 1.3, 7.8, 5.4, 2.4, 6.9, 6.4, 1.4, 8.9, 7.9, 7.5, 6.7,
       4.0, 8.3, 5.2, 4.0, 4.8, 7.6, 7.1, 5.9, 9.1, 9.6, 3.9, 6.8,
       7.6, 2.5, 8.1, 7.3, 7.5, 7.5, 9.3, 5.6, 5.2, 4.7, 4.5, 8.7,
       8.7, 1.3, 4.1, 4.5, 4.9, 6.5, 7.9, 4.6, 7.0, 8.0, 1.6, 3.5});
  optional<Tensor> bias(tf.make({2}, {1.0, 1.0}));
  Tensor expected = tf.make(
      {1, 2, 4, 4},
      {642.33, 714.6,   687.96,  717.12,  859.79, 939.27,  996.79,  1189.59,
       700.73, 1083.28, 1010.33, 1167.78, 776.33, 1138.92, 1073.43, 1140.64,
       539.83, 851.42,  754.16,  815.01,  822.66, 1191.95, 1063.46, 1330.28,
       662.97, 1240.69, 1254.52, 1281.46, 766.25, 1273.41, 1148.57, 1217.47});
  Tensor out =
      tf.zeros({1, 2, 4, 4}, torch::executor::TensorShapeDynamism::STATIC);

  int64_t stride[] = {2, 2};
  int64_t padding[] = {1, 1};
  int64_t dilation[] = {1, 1};
  int64_t output_padding[] = {0};

  op_convolution_out(
      input,
      weight,
      bias,
      stride,
      padding,
      dilation,
      false,
      output_padding,
      1,
      out);
  EXPECT_TENSOR_CLOSE(out, expected);
}

TEST_F(OpConvCorrectnessTest, Conv1dChannelsLast) {
  TensorFactory<ScalarType::Float> tf;
  const std::vector<uint8_t> nwc{0, 2, 1};
  auto input = tf.make_with_dimorder({1, 2, 3}, {1, 10, 2, 20, 3, 30}, nwc);
  auto weight = tf.make_with_dimorder({2, 2, 2}, {1, 0, 0, 1, 0, 1, 1, 0}, nwc);
  auto out = tf.make_with_dimorder({1, 2, 2}, {0, 0, 0, 0}, nwc);
  auto expected = tf.make_with_dimorder({1, 2, 2}, {21, 12, 32, 23}, nwc);

  op_convolution_out(input, weight, std::nullopt, 1, 0, 1, false, 0, 1, out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST_F(OpConvCorrectnessTest, 2DSanityCheckChannelsLast) {
  /* %python
  %past-rewrite(correctness_test_template) */

  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.make_channels_last(
      {1, 4, 8, 8},
      {5.4, 1.9, 9.3, 7.0, 5.3, 7.9, 1.7, 8.3, 4.7, 7.3, 8.1, 6.6, 1.6, 4.9,
       3.8, 6.6, 4.6, 2.8, 2.4, 1.3, 3.6, 3.9, 8.1, 8.4, 5.4, 5.1, 8.9, 9.9,
       7.9, 1.0, 1.1, 8.2, 6.3, 7.0, 6.5, 2.5, 9.2, 9.9, 8.1, 9.8, 4.8, 1.3,
       2.6, 8.9, 1.1, 8.7, 2.3, 3.5, 4.2, 7.1, 5.0, 3.9, 3.3, 4.1, 8.1, 6.0,
       3.3, 8.6, 6.6, 5.7, 5.9, 8.6, 7.3, 3.4, 9.5, 6.0, 6.8, 6.2, 1.8, 3.2,
       2.7, 7.5, 7.0, 8.0, 2.8, 5.1, 4.9, 8.6, 1.1, 9.0, 4.2, 9.9, 2.4, 5.3,
       4.9, 9.3, 2.9, 5.3, 8.9, 4.8, 9.5, 2.3, 9.2, 3.8, 6.5, 9.6, 2.6, 3.5,
       2.7, 9.2, 1.5, 7.6, 5.6, 8.5, 5.4, 7.0, 8.8, 5.1, 2.7, 1.8, 7.5, 4.4,
       2.4, 4.8, 1.4, 3.4, 8.9, 4.0, 4.7, 3.4, 2.5, 8.3, 8.3, 1.7, 2.3, 9.0,
       2.9, 2.9, 5.3, 7.1, 3.8, 7.1, 1.7, 9.8, 2.4, 4.1, 6.0, 8.4, 4.0, 1.4,
       7.9, 7.7, 4.0, 4.0, 9.1, 7.4, 4.9, 3.9, 3.5, 8.9, 2.2, 3.2, 8.2, 7.1,
       5.4, 2.9, 8.1, 5.1, 3.0, 9.3, 2.0, 3.6, 8.7, 6.6, 9.9, 3.1, 7.6, 3.4,
       4.1, 5.0, 8.5, 9.2, 7.5, 5.8, 6.1, 5.8, 4.1, 4.2, 9.8, 2.0, 7.3, 2.8,
       7.9, 8.2, 9.7, 9.0, 4.8, 7.8, 6.6, 5.8, 4.5, 7.8, 4.6, 8.5, 7.2, 4.4,
       1.2, 7.7, 2.2, 2.4, 2.9, 1.8, 2.5, 2.6, 3.4, 6.3, 9.3, 8.4, 3.0, 8.2,
       1.5, 2.1, 3.2, 5.8, 5.2, 6.4, 1.8, 7.3, 7.6, 1.5, 2.8, 7.8, 9.0, 5.5,
       4.1, 2.3, 3.0, 8.8, 7.1, 7.1, 9.1, 3.7, 6.2, 6.2, 2.2, 1.3, 4.3, 5.6,
       8.7, 6.8, 5.0, 9.5, 5.0, 5.3, 5.5, 4.5, 3.3, 6.6, 6.2, 8.2, 5.5, 8.5,
       2.9, 9.4, 8.3, 8.3});
  Tensor weight = tf.make_channels_last(
      {2, 4, 3, 3},
      {4.7, 1.3, 7.8, 3.0, 9.7, 2.5, 3.8, 5.2, 4.4, 7.7, 2.3, 6.2,
       1.5, 9.5, 6.3, 4.9, 8.1, 9.8, 2.0, 6.6, 4.7, 2.4, 6.7, 5.6,
       2.9, 1.3, 7.8, 5.4, 2.4, 6.9, 6.4, 1.4, 8.9, 7.9, 7.5, 6.7,
       4.0, 8.3, 5.2, 4.0, 4.8, 7.6, 7.1, 5.9, 9.1, 9.6, 3.9, 6.8,
       7.6, 2.5, 8.1, 7.3, 7.5, 7.5, 9.3, 5.6, 5.2, 4.7, 4.5, 8.7,
       8.7, 1.3, 4.1, 4.5, 4.9, 6.5, 7.9, 4.6, 7.0, 8.0, 1.6, 3.5});
  optional<Tensor> bias(tf.make({2}, {1.0, 1.0}));
  Tensor expected = tf.make_channels_last(
      {1, 2, 4, 4},
      {624.92, 656.07, 710.91,  800.45,  622.48,  596.14,  831.26,  882.43,
       812.8,  947.49, 1069.65, 1155.81, 964.84,  1057.19, 1121.77, 1328.68,
       748.23, 799.7,  1090.23, 1203.45, 1043.71, 1124.75, 1140.41, 1265.35,
       688.62, 807.57, 1073.07, 1109.53, 1110,    1221.82, 1210.86, 1324.26});
  Tensor out = tf.full_channels_last({1, 2, 4, 4}, 0);

  int64_t stride[] = {2, 2};
  int64_t padding[] = {1, 1};
  int64_t dilation[] = {1, 1};
  int64_t output_padding[] = {0};

  op_convolution_out(
      input,
      weight,
      bias,
      stride,
      padding,
      dilation,
      false,
      output_padding,
      1,
      out);

  EXPECT_TENSOR_CLOSE(out, expected);
}

TEST_F(OpConvOutTest, DynamicShapeUpperBoundSameAsExpected) {
  test_dynamic_shape(
      {1, 4, 2}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpConvOutTest, DynamicShapeUpperBoundLargerThanExpected) {
  test_dynamic_shape(
      {10, 10, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpConvOutTest, DynamicShapeUnbound) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->output_resize,
      "Dynamic shape unbound not supported");
  test_dynamic_shape(
      {1, 1, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND);
}

TEST_F(OpConvCorrectnessTest, InvalidInputShape) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.ones({2, 4, 4, 5});
  Tensor weight = tf.ones({8, 3, 2, 2});
  optional<Tensor> bias;
  Tensor out = tf.zeros({2, 8, 3, 4});

  int64_t stride[1] = {1};
  int64_t padding[1] = {0};
  int64_t dilation[1] = {1};
  int64_t output_padding[1] = {0};
  int64_t groups = 2;

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input,
          weight,
          bias,
          executorch::aten::ArrayRef<int64_t>{stride, 1},
          executorch::aten::ArrayRef<int64_t>{padding, 1},
          executorch::aten::ArrayRef<int64_t>{dilation, 1},
          false,
          executorch::aten::ArrayRef<int64_t>{output_padding, 1},
          groups,
          out));

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input,
          weight,
          bias,
          executorch::aten::ArrayRef<int64_t>{stride, 1},
          executorch::aten::ArrayRef<int64_t>{padding, 1},
          executorch::aten::ArrayRef<int64_t>{dilation, 1},
          true,
          executorch::aten::ArrayRef<int64_t>{output_padding, 1},
          groups,
          out));

  // A 3-D convolution takes one stride, padding and dilation for all spatial
  // dims or one per dim, and no input has more than three spatial dims.
  Tensor input_3d = tf.ones({1, 2, 3, 3, 3});
  Tensor weight_3d = tf.ones({4, 2, 2, 2, 2});
  Tensor out_3d = tf.zeros({1, 4, 2, 2, 2});
  auto conv_3d = [&](executorch::aten::ArrayRef<int64_t> stride_3d,
                     executorch::aten::ArrayRef<int64_t> padding_3d,
                     executorch::aten::ArrayRef<int64_t> dilation_3d) {
    context_ = torch::executor::KernelRuntimeContext();
    return op_convolution_out(
        input_3d,
        weight_3d,
        bias,
        stride_3d,
        padding_3d,
        dilation_3d,
        false,
        {0},
        1,
        out_3d);
  };
  const int64_t one[] = {1};
  const int64_t two[] = {2};
  const int64_t four_ones[] = {1, 1, 1, 1};
  const int64_t four_twos[] = {2, 2, 2, 2};
  // Single values apply to every spatial dim. With stride 2, padding 1 and
  // dilation 2, each output sees one kernel tap per dim. The calls below differ
  // only in the length of one list.
  conv_3d(two, one, two);
  EXPECT_TENSOR_EQ(out_3d, tf.full({1, 4, 2, 2, 2}, 2));
  ET_EXPECT_KERNEL_FAILURE(context_, conv_3d(four_twos, one, two));
  ET_EXPECT_KERNEL_FAILURE(context_, conv_3d(two, four_ones, two));
  ET_EXPECT_KERNEL_FAILURE(context_, conv_3d(two, one, four_twos));

  Tensor input_6d = tf.ones({1, 2, 3, 3, 3, 3});
  Tensor weight_6d = tf.ones({4, 2, 2, 2, 2, 2});
  Tensor out_6d = tf.zeros({1, 4, 2, 2, 2, 2});
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input_6d, weight_6d, bias, {1}, {0}, {1}, false, {0}, 1, out_6d));

  // Like PyTorch, a kernel dim must not be empty.
  Tensor narrow_input = tf.ones({1, 1, 3});
  Tensor empty_weight = tf.ones({1, 1, 0});
  Tensor wide_out = tf.zeros({1, 1, 4});
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          narrow_input,
          empty_weight,
          bias,
          {1},
          {0},
          {1},
          false,
          {0},
          1,
          wide_out));

  // Like PyTorch, an empty spatial dim is rejected even when padding would
  // give it an output.
  Tensor empty_input = tf.ones({1, 1, 0});
  Tensor point_weight = tf.ones({1, 1, 1});
  Tensor padded_out = tf.zeros({1, 1, 2});
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          empty_input,
          point_weight,
          bias,
          {1},
          {1},
          {1},
          false,
          {0},
          1,
          padded_out));
}

TEST_F(OpConvCorrectnessTest, EmptyBatchOrChannelWithEmptySpatialDim) {
  TensorFactory<ScalarType::Float> tf;
  optional<Tensor> bias;

  // Like PyTorch, an empty spatial dim is fine when the batch or channel dim is
  // empty too.
  Tensor input = tf.ones({0, 1, 0});
  Tensor weight = tf.ones({1, 1, 1});
  Tensor out = tf.zeros({0, 1, 2});
  op_convolution_out(input, weight, bias, {1}, {1}, {1}, false, {0}, 1, out);

  Tensor channelless_input = tf.ones({1, 0, 0});
  Tensor channelless_weight = tf.ones({1, 0, 1});
  Tensor channelless_out = tf.zeros({1, 0, 2});
  op_convolution_out(
      channelless_input,
      channelless_weight,
      bias,
      {1},
      {1},
      {1},
      false,
      {0},
      1,
      channelless_out);

  Tensor transposed_input = tf.ones({0, 2, 0});
  Tensor transposed_weight = tf.ones({2, 1, 3});
  Tensor transposed_out = tf.zeros({0, 1, 2});
  op_convolution_out(
      transposed_input,
      transposed_weight,
      bias,
      {1},
      {0},
      {1},
      true,
      {0},
      1,
      transposed_out);
}

TEST_F(OpConvCorrectnessTest, InvalidBiasLength) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.ones({1, 2, 3, 3});
  Tensor bias = tf.ones({1});

  Tensor weight = tf.ones({4, 2, 2, 2});
  Tensor out = tf.zeros({1, 4, 2, 2});
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input, weight, bias, {1}, {0}, {1}, false, {0}, 1, out));

  Tensor transposed_weight = tf.ones({2, 4, 2, 2});
  Tensor transposed_out = tf.zeros({1, 4, 4, 4});
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input,
          transposed_weight,
          bias,
          {1},
          {0},
          {1},
          true,
          {0},
          1,
          transposed_out));
}

TEST_F(OpConvCorrectnessTest, InvalidBiasDtype) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen accepts a Bool bias");
  TensorFactory<ScalarType::Float> tf;
  TensorFactory<ScalarType::Bool> tf_bool;

  Tensor input = tf.ones({1, 2, 3, 3});
  Tensor weight = tf.ones({4, 2, 2, 2});
  Tensor bias = tf_bool.ones({4});
  Tensor out = tf.zeros({1, 4, 2, 2});
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input, weight, bias, {1}, {0}, {1}, false, {0}, 1, out));
}

TEST_F(OpConvCorrectnessTest, InvalidGroups) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.ones({1, 2, 3, 3});
  Tensor weight = tf.ones({4, 2, 2, 2});
  optional<Tensor> bias;
  Tensor out = tf.zeros({1, 4, 2, 2});

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input, weight, bias, {1}, {0}, {1}, false, {0}, 0, out));

  // A transposed bias has groups * weight.size(1) elements, so groups must be
  // in range before that product is formed. Only an UndefinedBehaviorSanitizer
  // build that halts on errors fails here when the order is wrong.
  Tensor transposed_weight = tf.ones({2, 4, 2, 2});
  Tensor transposed_bias = tf.ones({4});
  Tensor transposed_out = tf.zeros({1, 4, 4, 4});
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input,
          transposed_weight,
          transposed_bias,
          {1},
          {0},
          {1},
          true,
          {0},
          std::numeric_limits<int64_t>::max(),
          transposed_out));
}

TEST_F(OpConvCorrectnessTest, KernelLargerThanPaddedInput) {
  TensorFactory<ScalarType::Float> tf;

  // Depth dilation 2 stretches the kernel depth of 2 to 3.
  Tensor input = tf.ones({1, 1, 2, 2, 2});
  Tensor weight = tf.ones({1, 1, 2, 2, 2});
  optional<Tensor> bias;
  Tensor out = tf.zeros({1, 1, 1, 1, 1});
  const int64_t stride[] = {2, 1, 1};
  const int64_t dilation[] = {2, 1, 1};

  // Padding makes the input depth 4, so the kernel fits.
  const int64_t padding[] = {1, 0, 0};
  op_convolution_out(
      input, weight, bias, stride, padding, dilation, false, {0}, 1, out);
  EXPECT_TENSOR_EQ(out, tf.full({1, 1, 1, 1, 1}, 4));

  // Without padding the input depth of 2 is too small. Stride 2 must not round
  // the output depth up to 1.
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input, weight, bias, stride, {0}, dilation, false, {0}, 1, out));

  // The same holds in 1-D.
  Tensor input_1d = tf.ones({1, 1, 2});
  Tensor weight_1d = tf.ones({1, 1, 3});
  Tensor out_1d = tf.zeros({1, 1, 1});
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input_1d, weight_1d, bias, {2}, {0}, {1}, false, {0}, 1, out_1d));
}

TEST_F(OpConvCorrectnessTest, HugePaddingAndDilation) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen does not reject all of these values");
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.ones({1, 1, 3});
  Tensor weight = tf.ones({1, 1, 5});
  Tensor point_weight = tf.ones({1, 1, 1});
  optional<Tensor> bias;
  const int64_t int32_max[] = {std::numeric_limits<int32_t>::max()};
  const int64_t huge[] = {std::numeric_limits<int64_t>::max() / 2 + 1};

  // The dilated kernel size would wrap around to 1, which fits the input.
  Tensor out = tf.zeros({1, 1, 3});
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input, weight, bias, {1}, {0}, huge, false, {0}, 1, out));

  // These output sizes, 2^32 + 1 and 5 - 2^32, would turn into 1 and 5 in
  // 32-bit sizes.
  Tensor out_1 = tf.zeros({1, 1, 1});
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input,
          point_weight,
          bias,
          {1},
          int32_max,
          {1},
          false,
          {0},
          1,
          out_1));
  Tensor out_5 = tf.zeros({1, 1, 5});
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input, point_weight, bias, {1}, int32_max, {1}, true, {0}, 1, out_5));

  // A huge stride or padding would wrap these transposed output sizes around to
  // 1 and 5 in 64 bits.
  Tensor input_5 = tf.ones({1, 1, 5});
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input_5, point_weight, bias, huge, {0}, {1}, true, {0}, 1, out_1));
  const int64_t int64_max[] = {std::numeric_limits<int64_t>::max()};
  context_ = torch::executor::KernelRuntimeContext();
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input, point_weight, bias, {1}, int64_max, {1}, true, {0}, 1, out_5));
}

TEST_F(OpConvCorrectnessTest, TransposedDefaultParams) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.full({2, 4, 3, 2}, 2.0);
  Tensor weight = tf.full({4, 1, 2, 2}, 0.5);
  optional<Tensor> bias;
  Tensor out = tf.full({2, 2, 4, 3}, 0.7);
  Tensor expected =
      tf.make({2, 2, 4, 3}, {2, 4, 2, 4, 8, 4, 4, 8, 4, 2, 4, 2, 2, 4, 2, 4,
                             8, 4, 4, 8, 4, 2, 4, 2, 2, 4, 2, 4, 8, 4, 4, 8,
                             4, 2, 4, 2, 2, 4, 2, 4, 8, 4, 4, 8, 4, 2, 4, 2});

  int64_t stride[1] = {1};
  int64_t padding[1] = {0};
  int64_t dilation[1] = {1};
  bool transposed = true;
  int64_t output_padding[1] = {0};
  int64_t groups = 2;

  op_convolution_out(
      input,
      weight,
      bias,
      executorch::aten::ArrayRef<int64_t>{stride, 1},
      executorch::aten::ArrayRef<int64_t>{padding, 1},
      executorch::aten::ArrayRef<int64_t>{dilation, 1},
      transposed,
      executorch::aten::ArrayRef<int64_t>{output_padding, 1},
      groups,
      out);

  EXPECT_TENSOR_CLOSE(out, expected);
}

TEST_F(OpConvCorrectnessTest, TransposedNonDefaultParams) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.full({2, 6, 4, 5}, 2.0);
  Tensor weight = tf.full({6, 1, 2, 2}, 0.5);
  Tensor bias = tf.make({3}, {1, 2, 3});
  Tensor out = tf.full({2, 3, 3, 6}, 0.7);
  Tensor expected = tf.make(
      {2, 3, 3, 6},
      {1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 3, 3, 1, 3, 3, 1, 3, 3, 2, 2, 2, 2,
       2, 2, 2, 4, 4, 2, 4, 4, 2, 4, 4, 2, 4, 4, 3, 3, 3, 3, 3, 3, 3, 5,
       5, 3, 5, 5, 3, 5, 5, 3, 5, 5, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 3, 3,
       1, 3, 3, 1, 3, 3, 2, 2, 2, 2, 2, 2, 2, 4, 4, 2, 4, 4, 2, 4, 4, 2,
       4, 4, 3, 3, 3, 3, 3, 3, 3, 5, 5, 3, 5, 5, 3, 5, 5, 3, 5, 5});

  int64_t stride[1] = {3};
  int64_t padding[1] = {7};
  int64_t dilation[1] = {5};
  bool transposed = true;
  int64_t output_padding[1] = {2};
  int64_t groups = 3;

  op_convolution_out(
      input,
      weight,
      bias,
      executorch::aten::ArrayRef<int64_t>{stride, 1},
      executorch::aten::ArrayRef<int64_t>{padding, 1},
      executorch::aten::ArrayRef<int64_t>{dilation, 1},
      transposed,
      executorch::aten::ArrayRef<int64_t>{output_padding, 1},
      groups,
      out);

  EXPECT_TENSOR_CLOSE(out, expected);
}

template <typename T>
std::vector<T> get_channels_last_data(const Tensor& t) {
  const std::vector<int32_t> sizes(t.sizes().begin(), t.sizes().end());
  std::vector<T> contiguous_data(
      t.const_data_ptr<T>(), t.const_data_ptr<T>() + t.numel());
  std::vector<T> channels_last_data(t.numel());
  int32_t N = sizes[0];
  int32_t C = sizes[1];
  int32_t H = sizes[2];
  int32_t W = sizes[3];
  for (int32_t n = 0; n < N; ++n) {
    for (int32_t c = 0; c < C; ++c) {
      for (int32_t h = 0; h < H; ++h) {
        for (int32_t w = 0; w < W; ++w) {
          // Calculate the index in the original blob
          int32_t old_index = ((n * C + c) * H + h) * W + w;
          // Calculate the index in the new blob
          int32_t new_index = ((n * H + h) * W + w) * C + c;
          // Copy the data
          channels_last_data[new_index] = contiguous_data[old_index];
        }
      }
    }
  }
  return channels_last_data;
}

TEST_F(OpConvCorrectnessTest, TransposedDefaultParamsChannelsLast) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.full_channels_last({2, 4, 3, 2}, 2.0);
  Tensor weight = tf.full_channels_last({4, 1, 2, 2}, 0.5);
  optional<Tensor> bias;
  Tensor out = tf.full_channels_last({2, 2, 4, 3}, 0.7);
  Tensor expected =
      tf.make({2, 2, 4, 3}, {2, 4, 2, 4, 8, 4, 4, 8, 4, 2, 4, 2, 2, 4, 2, 4,
                             8, 4, 4, 8, 4, 2, 4, 2, 2, 4, 2, 4, 8, 4, 4, 8,
                             4, 2, 4, 2, 2, 4, 2, 4, 8, 4, 4, 8, 4, 2, 4, 2});

  const std::vector<int32_t> sizes(
      expected.sizes().begin(), expected.sizes().end());
  std::vector<float> channels_last_data =
      get_channels_last_data<float>(expected);
  Tensor expected_channels_last =
      tf.make_channels_last(sizes, channels_last_data);

  int64_t stride[1] = {1};
  int64_t padding[1] = {0};
  int64_t dilation[1] = {1};
  bool transposed = true;
  int64_t output_padding[1] = {0};
  int64_t groups = 2;

  op_convolution_out(
      input,
      weight,
      bias,
      executorch::aten::ArrayRef<int64_t>{stride, 1},
      executorch::aten::ArrayRef<int64_t>{padding, 1},
      executorch::aten::ArrayRef<int64_t>{dilation, 1},
      transposed,
      executorch::aten::ArrayRef<int64_t>{output_padding, 1},
      groups,
      out);

  EXPECT_TENSOR_CLOSE(out, expected_channels_last);
}

TEST_F(OpConvCorrectnessTest, TransposedNonDefaultParamsChannelsLast) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.full_channels_last({2, 6, 4, 5}, 2.0);
  Tensor weight = tf.full_channels_last({6, 1, 2, 2}, 0.5);
  Tensor bias = tf.make({3}, {1, 2, 3});
  Tensor out = tf.full_channels_last({2, 3, 3, 6}, 0.7);
  Tensor expected = tf.make(
      {2, 3, 3, 6},
      {1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 3, 3, 1, 3, 3, 1, 3, 3, 2, 2, 2, 2,
       2, 2, 2, 4, 4, 2, 4, 4, 2, 4, 4, 2, 4, 4, 3, 3, 3, 3, 3, 3, 3, 5,
       5, 3, 5, 5, 3, 5, 5, 3, 5, 5, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 3, 3,
       1, 3, 3, 1, 3, 3, 2, 2, 2, 2, 2, 2, 2, 4, 4, 2, 4, 4, 2, 4, 4, 2,
       4, 4, 3, 3, 3, 3, 3, 3, 3, 5, 5, 3, 5, 5, 3, 5, 5, 3, 5, 5});

  const std::vector<int32_t> sizes(
      expected.sizes().begin(), expected.sizes().end());
  std::vector<float> channels_last_data =
      get_channels_last_data<float>(expected);
  Tensor expected_channels_last =
      tf.make_channels_last(sizes, channels_last_data);

  int64_t stride[1] = {3};
  int64_t padding[1] = {7};
  int64_t dilation[1] = {5};
  bool transposed = true;
  int64_t output_padding[1] = {2};
  int64_t groups = 3;

  op_convolution_out(
      input,
      weight,
      bias,
      executorch::aten::ArrayRef<int64_t>{stride, 1},
      executorch::aten::ArrayRef<int64_t>{padding, 1},
      executorch::aten::ArrayRef<int64_t>{dilation, 1},
      transposed,
      executorch::aten::ArrayRef<int64_t>{output_padding, 1},
      groups,
      out);

  EXPECT_TENSOR_CLOSE(out, expected_channels_last);
}

TEST_F(OpConvCorrectnessTest, InvalidOutputPadding) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.full({2, 6, 4, 5}, 2.0);
  Tensor weight = tf.full({6, 1, 2, 2}, 0.5);
  Tensor bias = tf.make({3}, {1, 2, 3});
  Tensor out = tf.zeros({2, 3, 6, 9});

  int64_t stride[1] = {3};
  int64_t padding[1] = {7};
  int64_t dilation[1] = {5};
  bool transposed = true;
  int64_t output_padding[1] = {5};
  int64_t groups = 3;

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_convolution_out(
          input,
          weight,
          bias,
          executorch::aten::ArrayRef<int64_t>{stride, 1},
          executorch::aten::ArrayRef<int64_t>{padding, 1},
          executorch::aten::ArrayRef<int64_t>{dilation, 1},
          transposed,
          executorch::aten::ArrayRef<int64_t>{output_padding, 1},
          groups,
          out));
}

TEST_F(OpConvCorrectnessTest, HalfTypeSmokeTest) {
  TensorFactory<ScalarType::Half> tf;

  auto input = tf.make({1, 2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  auto weight = tf.make({2, 2, 2}, {0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0});
  optional<Tensor> bias;
  auto expected = tf.make({1, 2, 2}, {6.0, 8.0, 12.0, 16.0});
  auto out = tf.zeros({1, 2, 2});

  int64_t stride[1] = {1};
  int64_t padding[1] = {0};
  int64_t dilation[1] = {1};
  int64_t output_padding[1] = {0};

  op_convolution_out(
      input,
      weight,
      bias,
      executorch::aten::ArrayRef<int64_t>{stride, 1},
      executorch::aten::ArrayRef<int64_t>{padding, 1},
      executorch::aten::ArrayRef<int64_t>{dilation, 1},
      false,
      executorch::aten::ArrayRef<int64_t>{output_padding, 1},
      int64_t(1),
      out);
  EXPECT_TENSOR_CLOSE(out, expected);
}

TEST_F(OpConvCorrectnessTest, BFloat16TypeSmokeTest) {
  TensorFactory<ScalarType::BFloat16> tf;

  auto input = tf.make({1, 2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  auto weight = tf.make({2, 2, 2}, {0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0});
  optional<Tensor> bias;
  auto expected = tf.make({1, 2, 2}, {6.0, 8.0, 12.0, 16.0});
  auto out = tf.zeros({1, 2, 2});

  int64_t stride[1] = {1};
  int64_t padding[1] = {0};
  int64_t dilation[1] = {1};
  int64_t output_padding[1] = {0};

  op_convolution_out(
      input,
      weight,
      bias,
      executorch::aten::ArrayRef<int64_t>{stride, 1},
      executorch::aten::ArrayRef<int64_t>{padding, 1},
      executorch::aten::ArrayRef<int64_t>{dilation, 1},
      false,
      executorch::aten::ArrayRef<int64_t>{output_padding, 1},
      int64_t(1),
      out);
  EXPECT_TENSOR_CLOSE(out, expected);
}

// Regression test for #20804: a transposed convolution weight with
// out_channels == 1 arrives with a non-default dim order (e.g. [1, 0, 2, 3],
// since the weight is laid out as (in_channels, out_channels / groups, kH,
// kW)). The kernel indexes the weight through its strides, so it must run and
// produce the same result as a default-order weight.
TEST_F(OpConvCorrectnessTest, TransposedWeightNonDefaultDimOrder) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input = tf.make({1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});

  // Weight (in_channels=2, out_channels=1, kH=2, kW=2)
  // in dim order [1, 0, 2, 3].
  Tensor weight = tf.make_with_dimorder(
      {2, 1, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, /*dim_order=*/{1, 0, 2, 3});

  optional<Tensor> bias;
  Tensor out = tf.zeros({1, 1, 3, 3});
  Tensor expected =
      tf.make({1, 1, 3, 3}, {26, 64, 40, 76, 184, 112, 58, 136, 80});

  int64_t stride[2] = {1, 1};
  int64_t padding[2] = {0, 0};
  int64_t dilation[2] = {1, 1};
  bool transposed = true;
  int64_t output_padding[2] = {0, 0};
  int64_t groups = 1;

  op_convolution_out(
      input,
      weight,
      std::optional<Tensor>(bias),
      executorch::aten::ArrayRef<int64_t>{stride, 2},
      executorch::aten::ArrayRef<int64_t>{padding, 2},
      executorch::aten::ArrayRef<int64_t>{dilation, 2},
      transposed,
      executorch::aten::ArrayRef<int64_t>{output_padding, 2},
      groups,
      out);

  EXPECT_TENSOR_CLOSE(out, expected);
}

TEST_F(OpConvCorrectnessTest, HalfAccumulation) {
  test_accumulation<ScalarType::Half>(false);
}

TEST_F(OpConvCorrectnessTest, BFloat16Accumulation) {
  test_accumulation<ScalarType::BFloat16>(false);
}

TEST_F(OpConvCorrectnessTest, HalfTransposedAccumulation) {
  test_accumulation<ScalarType::Half>(true);
}

TEST_F(OpConvCorrectnessTest, BFloat16TransposedAccumulation) {
  test_accumulation<ScalarType::BFloat16>(true);
}

TEST_F(OpConvCorrectnessTest, HalfFloatBiasAccumulation) {
  test_float_bias_accumulation<ScalarType::Half>(0.0004884f, 1.0009765625f);
}

TEST_F(OpConvCorrectnessTest, BFloat16FloatBiasAccumulation) {
  test_float_bias_accumulation<ScalarType::BFloat16>(0.00392f, 1.0078125f);
}

TEST_F(OpConvCorrectnessTest, GroupedTransposedStrideDilationAndOutputPadding) {
  test_grouped_transposed_accumulation<ScalarType::Float>(1);
}

TEST_F(OpConvCorrectnessTest, HalfGroupedTransposedAccumulation) {
  test_grouped_transposed_accumulation<ScalarType::Half>(1024);
}

TEST_F(OpConvCorrectnessTest, BFloat16GroupedTransposedAccumulation) {
  test_grouped_transposed_accumulation<ScalarType::BFloat16>(1024);
}

TEST_F(OpConvCorrectnessTest, TransposedCoprimeStrideDilation) {
  TensorFactory<ScalarType::Float> tf;
  const int64_t stride[] = {2, 3};
  const int64_t padding[] = {2, 2};
  const int64_t dilation[] = {3, 2};
  const int64_t output_padding[] = {1, 2};
  auto input = tf.make({1, 1, 2, 2}, {1, 2, 3, 4});
  auto weight = tf.make({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  auto bias = tf.make({1}, {0.5});
  // PyTorch reference, including cropped taps and bias-only output positions.
  auto expected = tf.make(
      {1, 1, 6, 6},
      {6.5, 4.5,  9.5, 8.5,  0.5, 12.5, 5.5,  8.5,  6.5,  10.5, 0.5, 12.5,
       0.5, 0.5,  0.5, 0.5,  0.5, 0.5,  15.5, 16.5, 18.5, 20.5, 0.5, 24.5,
       8.5, 14.5, 9.5, 16.5, 0.5, 18.5, 0.5,  0.5,  0.5,  0.5,  0.5, 0.5});
  auto out = tf.zeros_like(expected);
  op_convolution_out(
      input,
      weight,
      bias,
      stride,
      padding,
      dilation,
      true,
      output_padding,
      1,
      out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST_F(OpConvCorrectnessTest, TransposedNonCoprimeStrideDilation) {
  TensorFactory<ScalarType::Float> tf;
  auto input = tf.make({1, 1, 3}, {1, 2, 3});
  auto weight = tf.make({1, 1, 5}, {1, 2, 3, 4, 5});
  auto bias = tf.make({1}, {0.5});
  auto expected =
      tf.make({1, 1, 26}, {0.5, 2.5, 0.5, 3.5,  0.5, 4.5,  0.5, 3.5, 0.5,
                           6.5, 0.5, 6.5, 0.5,  4.5, 0.5,  9.5, 0.5, 8.5,
                           0.5, 5.5, 0.5, 12.5, 0.5, 10.5, 0.5, 0.5});
  auto out = tf.full({1, 1, 26}, -1);
  op_convolution_out(input, weight, bias, {4}, {5}, {6}, true, {3}, 1, out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST_F(OpConvCorrectnessTest, TransposedStrideLargerThanTile) {
  TensorFactory<ScalarType::Float> tf;
  auto input = tf.make({1, 1, 2}, {1, 2});
  auto weight = tf.make({1, 1, 2}, {3, 4});
  auto bias = tf.make({1}, {0.5});
  std::vector<float> expected_data(164, 0.5);
  expected_data[0] = 3.5;
  expected_data[34] = 4.5;
  expected_data[65] = 6.5;
  expected_data[99] = 8.5;
  auto expected = tf.make({1, 1, 164}, expected_data);
  auto out = tf.full({1, 1, 164}, -1);
  op_convolution_out(input, weight, bias, {65}, {0}, {34}, true, {64}, 1, out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST_F(OpConvCorrectnessTest, TransposedOutputTiles) {
  TensorFactory<ScalarType::Float> tf;
  const int64_t stride[] = {1, 2};
  const int64_t padding[] = {0, 1};
  const int64_t dilation[] = {1, 1};
  const int64_t output_padding[] = {0, 1};
  auto input = tf.ones({1, 2, 9, 33});
  auto weight = tf.make({2, 2, 1, 3}, {1, 2, 3, 2, 4, 6, 1, 2, 3, 2, 4, 6});
  auto bias = tf.make({2}, {-0.5, 0.5});
  // PyTorch reference spans full and partial tiles along both spatial axes.
  std::vector<float> expected_data;
  for (const int channel : {0, 1}) {
    for (int row = 0; row < 9; ++row) {
      for (int x = 0; x < 66; ++x) {
        const float sum = x == 65 ? 6 : (x % 2 == 0 ? 4 : 8);
        expected_data.push_back(
            sum * (channel + 1) + (channel == 0 ? -0.5 : 0.5));
      }
    }
  }
  auto expected = tf.make({1, 2, 9, 66}, expected_data);
  for (const bool channels_last : {false, true}) {
    SCOPED_TRACE(channels_last);
    auto in = channels_last ? tf.channels_last_like(input) : input;
    auto w = channels_last ? tf.channels_last_like(weight) : weight;
    auto exp = channels_last ? tf.channels_last_like(expected) : expected;
    auto out = tf.zeros_like(exp);
    if (channels_last) {
      out = tf.channels_last_like(out);
    }
    op_convolution_out(
        in, w, bias, stride, padding, dilation, true, output_padding, 1, out);
    EXPECT_TENSOR_EQ(out, exp);
  }
}

namespace {
// Small integers that keep every sum exact in float. The tests pick periods
// that leave no repeats along any dim, so reading the wrong element changes the
// result.
std::vector<float> cycling_values(size_t count, int period) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = static_cast<float>(static_cast<int>(i) % period - period / 2);
  }
  return values;
}
} // namespace

TEST_F(OpConvCorrectnessTest, Grouped3DStridePaddingDilation) {
  TensorFactory<ScalarType::Float> tf;
  // Each spatial dim has its own size, kernel size, stride, padding and
  // dilation, none of which is 1 (or 0 for padding), so mixing up dims or
  // dropping a factor changes the result.
  const int64_t stride[] = {2, 3, 4};
  const int64_t padding[] = {1, 2, 3};
  const int64_t dilation[] = {3, 4, 2};
  auto input = tf.make({1, 4, 10, 8, 5}, cycling_values(1600, 23));
  auto weight = tf.make({2, 2, 4, 2, 3}, cycling_values(96, 11));
  auto bias = tf.make({2}, {1, -1});
  // PyTorch reference.
  auto expected =
      tf.make({1, 2, 2, 3, 2}, {-52, -34, -31, 64,  86, 62,   -38, -87,
                                81,  0,   19,  62,  56, -21,  -19, -60,
                                49,  26,  -63, -44, 40, -173, 24,  74});
  for (const bool channels_last : {false, true}) {
    SCOPED_TRACE(channels_last);
    auto in = channels_last ? tf.channels_last_like(input) : input;
    auto w = channels_last ? tf.channels_last_like(weight) : weight;
    auto exp = channels_last ? tf.channels_last_like(expected) : expected;
    auto out = tf.zeros_like(exp);
    if (channels_last) {
      out = tf.channels_last_like(out);
    }
    op_convolution_out(
        in, w, bias, stride, padding, dilation, false, {0}, 2, out);
    EXPECT_TENSOR_EQ(out, exp);
  }
  // Export gives a channels-last 5-D input a contiguous output, and the
  // weight may keep its contiguous layout.
  for (const Tensor& w : {weight, tf.channels_last_like(weight)}) {
    auto out = tf.zeros_like(expected);
    op_convolution_out(
        tf.channels_last_like(input),
        w,
        bias,
        stride,
        padding,
        dilation,
        false,
        {0},
        2,
        out);
    EXPECT_TENSOR_EQ(out, expected);
  }
}

TEST_F(OpConvCorrectnessTest, GroupedTransposed3DStridePaddingDilation) {
  TensorFactory<ScalarType::Float> tf;
  // Depth has its own stride, padding, dilation and output padding, and height
  // and width have their own padding and dilation. Two output channels per
  // group make every weight stride matter in the channels-last layout.
  const int64_t stride[] = {2, 1, 1};
  const int64_t padding[] = {3, 1, 2};
  const int64_t dilation[] = {4, 2, 3};
  const int64_t output_padding[] = {1, 0, 0};
  auto input = tf.make({1, 4, 4, 2, 3}, cycling_values(96, 13));
  auto weight = tf.make({4, 2, 2, 2, 2}, cycling_values(64, 11));
  auto bias = tf.make({4}, {1, -1, 2, -2});
  // PyTorch reference. Even output depths get only the bias.
  auto expected = tf.make(
      {1, 4, 6, 2, 2},
      {1,  1,  1,  1,  0,   -14, 54,  -31, 1,  1,  1,  1,  -12, -2,  -2,  2,
       1,  1,  1,  1,  -13, -29, -34, -3,  -1, -1, -1, -1, 6,   -6,  -42, -5,
       -1, -1, -1, -1, -12, 0,   1,   -4,  -1, -1, -1, -1, 3,   -1,  27,  9,
       2,  2,  2,  2,  -5,  -13, 3,   -6,  2,  2,  2,  2,  -1,  1,   -11, 55,
       2,  2,  2,  2,  29,  9,   12,  4,   -2, -2, -2, -2, -9,  -16, 1,   5,
       -2, -2, -2, -2, 1,   5,   -6,  -43, -2, -2, -2, -2, 28,  -19, -10, -6});
  for (const bool channels_last : {false, true}) {
    SCOPED_TRACE(channels_last);
    auto in = channels_last ? tf.channels_last_like(input) : input;
    auto w = channels_last ? tf.channels_last_like(weight) : weight;
    auto exp = channels_last ? tf.channels_last_like(expected) : expected;
    auto out = tf.zeros_like(exp);
    if (channels_last) {
      out = tf.channels_last_like(out);
    }
    op_convolution_out(
        in, w, bias, stride, padding, dilation, true, output_padding, 2, out);
    EXPECT_TENSOR_EQ(out, exp);
  }
  // Export gives a channels-last 5-D input a contiguous output, and the
  // weight may keep its contiguous layout.
  for (const Tensor& w : {weight, tf.channels_last_like(weight)}) {
    auto out = tf.zeros_like(expected);
    op_convolution_out(
        tf.channels_last_like(input),
        w,
        bias,
        stride,
        padding,
        dilation,
        true,
        output_padding,
        2,
        out);
    EXPECT_TENSOR_EQ(out, expected);
  }
}

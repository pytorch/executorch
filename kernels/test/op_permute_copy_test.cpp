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
using executorch::aten::IntArrayRef;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpPermuteCopyTest : public OperatorTest {
 protected:
  Tensor&
  op_permute_copy_out(const Tensor& self, IntArrayRef dims, Tensor& out) {
    return torch::executor::aten::permute_copy_outf(context_, self, dims, out);
  }
};

TEST_F(OpPermuteCopyTest, OneDPermute) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {0};

  const std::vector<int32_t> sizes = {2};
  Tensor t_int = tf.make(sizes, {1, 2});

  Tensor out = tf.zeros(sizes);

  op_permute_copy_out(
      t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out);
  EXPECT_TENSOR_EQ(out, tf.make(sizes, {1, 2}));
}

TEST_F(OpPermuteCopyTest, PermuteWithNoDataReorder) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {1, 0, 2};

  // clang-format off
  Tensor t_int = tf.make({1,4,5}, {
    0,  1,  2,  3,  4,
    5,  6,  7,  8,  9,
    10, 11, 12, 13, 14,
    15, 16, 17,18, 19});
  // clang-format on

  const std::vector<int32_t> new_sizes = {4, 1, 5};
  Tensor out = tf.zeros(new_sizes);

  op_permute_copy_out(
      t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf.make(new_sizes, {
    0,  1,  2,  3,  4,
    5,  6,  7,  8,  9,
    10, 11, 12, 13, 14,
    15, 16, 17, 18, 19}));
  // clang-format on
}

TEST_F(OpPermuteCopyTest, TwoDPermute) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {1, 0};

  // clang-format off
  Tensor t_int = tf.make({2, 3}, {
    // 2x3 data block
    0, 1, 2,
    3, 4, 5
  });
  // clang-format on

  const std::vector<int32_t> new_sizes = {3, 2};
  Tensor out = tf.zeros(new_sizes);

  op_permute_copy_out(
      t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf.make(new_sizes, {
    // 3x2 data block
    0, 3,
    1, 4,
    2, 5
  }));
  // clang-format on
}

TEST_F(OpPermuteCopyTest, ThreeDPermute) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {2, 0, 1};

  // clang-format off
  Tensor t_int = tf.make({2, 1, 3}, {
    // 2 1x3 data blocks
    0, 1, 2,

    3, 4, 5
  });
  // clang-format on

  const std::vector<int32_t> new_sizes = {3, 2, 1};
  Tensor out = tf.zeros(new_sizes);

  op_permute_copy_out(
      t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out);
  // clang-format off
  EXPECT_TENSOR_EQ(out, tf.make(new_sizes, {
  // 3 2x1 data blocks
    0,
    3,

    1,
    4,

    2,
    5
  }));
  // clang-format on
}

TEST_F(OpPermuteCopyTest, FourDPermute) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {0, 3, 2, 1};

  // clang-format off
  Tensor t_int = tf.make(
      {2, 3, 3, 4},
      // 2 groupings of 3 3x4 data blocks
      {0,  1,  2,  3,
       4,  5,  6,  7,
       8,  9,  10, 11,

       12, 13, 14, 15,
       16, 17, 18, 19,
       20, 21, 22, 23,

       24, 25, 26, 27,
       28, 29, 30, 31,
       32, 33, 34, 35,


       36, 37, 38, 39,
       40, 41, 42, 43,
       44, 45, 46, 47,

       48, 49, 50, 51,
       52, 53, 54, 55,
       56, 57, 58, 59,

       60, 61, 62, 63,
       64, 65, 66, 67,
       68, 69, 70, 71});
  // clang-format on

  const std::vector<int32_t> new_sizes = {2, 4, 3, 3};
  Tensor out = tf.zeros(new_sizes);

  // Long results like this are gotten by running torch.permute in a notebook
  // and copy pasting the result. Ex:
  //   import torch
  //   x = torch.arange(0, 72, 1).view(2, 3, 3, 4).contiguous()
  //   print(x.flatten().contiguous())
  //   z = torch.permute(x, (0, 3, 2, 1))
  //   print(z.flatten().contiguous())
  op_permute_copy_out(
      t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out);
  EXPECT_TENSOR_EQ(
      out,
      // clang-format off
      tf.make(new_sizes, {
        // 2 groupings of 4 3x3 data blocks
        0, 12, 24,
        4, 16, 28,
        8, 20, 32,

        1, 13, 25,
        5, 17, 29,
        9, 21, 33,

        2, 14, 26,
        6, 18, 30,
        10, 22, 34,

        3, 15, 27,
        7, 19, 31,
        11, 23, 35,


        36, 48, 60,
        40, 52, 64,
        44, 56, 68,

        37, 49, 61,
        41, 53, 65,
        45, 57, 69,

        38, 50, 62,
        42, 54, 66,
        46, 58, 70,

        39, 51, 63,
        43, 55, 67,
        47, 59, 71}));
  // clang-format on
}

TEST_F(OpPermuteCopyTest, FiveDPermute) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {4, 3, 2, 1, 0};

  const std::vector<int32_t> sizes = {2, 2, 2, 2, 2};
  // clang-format off
  Tensor t_int = tf.make(
      sizes, {
        0,  1,
        2,  3,

        4,  5,
        6,  7,


        8,  9,
        10, 11,

        12, 13,
        14, 15,


        16, 17,
        18, 19,

        20, 21,
        22, 23,


        24, 25,
        26, 27,

        28, 29,
        30, 31});
  // clang-format on

  Tensor out = tf.zeros(sizes);

  op_permute_copy_out(
      t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out);
  // Long results like this are gotten by running torch.permute in a notebook
  // and copy pasting the result. Ex:
  //   import torch
  //   x = torch.arange(0, 32, 1).view(2, 2, 2, 2, 2).contiguous()
  //   print(x.flatten().contiguous())
  //   z = torch.permute(x, (4, 3, 2, 1, 0))
  //   print(z.flatten().contiguous())
  // clang-format off
  EXPECT_TENSOR_EQ(
      out, tf.make(sizes, {
        0,  16,
        8,  24,

        4,  20,
        12, 28,


        2,  18,
        10, 26,

        6,  22,
        14, 30,


        1,  17,
        9,  25,

        5,  21,
        13, 29,


        3,  19,
        11, 27,

        7,  23,
        15, 31}));
  // clang-format on
}

TEST_F(OpPermuteCopyTest, AllDimensionsSizeOne) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {4, 3, 2, 1, 0};

  const std::vector<int32_t> sizes = {1, 1, 1, 1, 1};
  Tensor t_int = tf.make(sizes, {1});

  Tensor out = tf.zeros(sizes);

  op_permute_copy_out(
      t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out);
  EXPECT_TENSOR_EQ(out, tf.make(sizes, {1}));
}

TEST_F(OpPermuteCopyTest, DupeDimensionPos) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {0, 1, 1};

  const std::vector<int32_t> sizes = {1, 1, 1};
  Tensor t_int = tf.make(sizes, {1});

  Tensor out = tf.zeros(sizes);

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_permute_copy_out(
          t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out));
}

TEST_F(OpPermuteCopyTest, DupeDimensionPos2) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {1, 1, 1};

  const std::vector<int32_t> sizes = {1, 1, 1};
  Tensor t_int = tf.make(sizes, {1});

  Tensor out = tf.zeros(sizes);

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_permute_copy_out(
          t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out));
}

TEST_F(OpPermuteCopyTest, DupeDimensionNeg) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {0, 1, -2};

  const std::vector<int32_t> sizes = {1, 1, 1};
  Tensor t_int = tf.make(sizes, {1});

  Tensor out = tf.zeros(sizes);

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_permute_copy_out(
          t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out));
}

TEST_F(OpPermuteCopyTest, DupeDimensionNeg2) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {0, 1, -5};

  const std::vector<int32_t> sizes = {1, 1, 1};
  Tensor t_int = tf.make(sizes, {1});

  Tensor out = tf.zeros(sizes);

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_permute_copy_out(
          t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out));
}

TEST_F(OpPermuteCopyTest, MismatchDim) {
  TensorFactory<ScalarType::Int> tf;

  const std::vector<int64_t> new_dim = {0, 1, 2};

  const std::vector<int32_t> sizes = {1, 1};
  Tensor t_int = tf.make(sizes, {1});

  Tensor out = tf.zeros(sizes);

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_permute_copy_out(
          t_int, ArrayRef<int64_t>(new_dim.data(), new_dim.size()), out));
}

/* %python
import torch
torch.manual_seed(0)
x = torch.randint(10, (2, 3, 4))
res = torch.permute(x, (2, 0, 1))
op = "op_permute_copy_out"
opt_setup_params = f"""
  {declare_array_ref([2, 0, 1], "int64_t", "perm_aref")}
"""
opt_extra_params = "perm_aref,"
dtype = "ScalarType::Int"
check = "EXPECT_TENSOR_EQ" */

TEST_F(OpPermuteCopyTest, DynamicShapeUpperBoundSameAsExpected) {
  /* %python
  out_args = "{4, 2, 3}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND"
  %rewrite(unary_op) */

  TensorFactory<ScalarType::Int> tf;

  Tensor x = tf.make({2, 3, 4}, {4, 9, 3, 0, 3, 9, 7, 3, 7, 3, 1, 6,
                                 6, 9, 8, 6, 6, 8, 4, 3, 6, 9, 1, 4});
  Tensor expected = tf.make({4, 2, 3}, {4, 3, 7, 6, 6, 6, 9, 9, 3, 9, 8, 9,
                                        3, 7, 1, 8, 4, 1, 0, 3, 6, 6, 3, 4});

  std::vector<int64_t> perm_arefv = {2, 0, 1};
  ArrayRef<int64_t> perm_aref(perm_arefv.data(), perm_arefv.size());

  Tensor out =
      tf.zeros({4, 2, 3}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  op_permute_copy_out(x, perm_aref, out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST_F(OpPermuteCopyTest, DynamicShapeUpperBoundLargerThanExpected) {
  /* %python
  out_args = "{5, 5, 5}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND"
  %rewrite(unary_op) */

  TensorFactory<ScalarType::Int> tf;

  Tensor x = tf.make({2, 3, 4}, {4, 9, 3, 0, 3, 9, 7, 3, 7, 3, 1, 6,
                                 6, 9, 8, 6, 6, 8, 4, 3, 6, 9, 1, 4});
  Tensor expected = tf.make({4, 2, 3}, {4, 3, 7, 6, 6, 6, 9, 9, 3, 9, 8, 9,
                                        3, 7, 1, 8, 4, 1, 0, 3, 6, 6, 3, 4});

  std::vector<int64_t> perm_arefv = {2, 0, 1};
  ArrayRef<int64_t> perm_aref(perm_arefv.data(), perm_arefv.size());

  Tensor out =
      tf.zeros({5, 5, 5}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  op_permute_copy_out(x, perm_aref, out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST_F(OpPermuteCopyTest, DynamicShapeUnbound) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->output_resize,
      "Dynamic shape unbound not supported");
  /* %python
  out_args = "{1, 1, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND"
  %rewrite(unary_op) */

  TensorFactory<ScalarType::Int> tf;

  Tensor x = tf.make({2, 3, 4}, {4, 9, 3, 0, 3, 9, 7, 3, 7, 3, 1, 6,
                                 6, 9, 8, 6, 6, 8, 4, 3, 6, 9, 1, 4});
  Tensor expected = tf.make({4, 2, 3}, {4, 3, 7, 6, 6, 6, 9, 9, 3, 9, 8, 9,
                                        3, 7, 1, 8, 4, 1, 0, 3, 6, 6, 3, 4});

  std::vector<int64_t> perm_arefv = {2, 0, 1};
  ArrayRef<int64_t> perm_aref(perm_arefv.data(), perm_arefv.size());

  Tensor out = tf.zeros(
      {1, 1, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND);
  op_permute_copy_out(x, perm_aref, out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST_F(OpPermuteCopyTest, ChannelsLastAndMixedDimOrders) {
  // Permutes a [2, 2, 2, 3] tensor in every combination of a contiguous and a
  // channels-last input and output.
  const auto test_dtype = [this](auto& tf) {
    Tensor input =
        tf.make({2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                               12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
    Tensor expected =
        tf.make({2, 2, 3, 2}, {0,  6,  1,  7,  2,  8,  3,  9,  4,  10, 5,  11,
                               12, 18, 13, 19, 14, 20, 15, 21, 16, 22, 17, 23});
    const std::vector<int64_t> dims = {0, 2, 3, 1};

    for (const bool in_cl : {false, true}) {
      for (const bool out_cl : {false, true}) {
        Tensor out = out_cl ? tf.zeros_channels_last({2, 2, 3, 2})
                            : tf.zeros({2, 2, 3, 2});
        op_permute_copy_out(
            in_cl ? tf.channels_last_like(input) : input,
            IntArrayRef(dims.data(), dims.size()),
            out);
        EXPECT_TENSOR_EQ(
            out, out_cl ? tf.channels_last_like(expected) : expected);
      }
    }
  };
  // An out in another dim order is written as bytes, with a loop for each
  // element size of 1, 2, 4 and 8 bytes.
  TensorFactory<ScalarType::Byte> tf_byte;
  TensorFactory<ScalarType::Short> tf_short;
  TensorFactory<ScalarType::Float> tf_float;
  TensorFactory<ScalarType::Double> tf_double;
  test_dtype(tf_byte);
  test_dtype(tf_short);
  test_dtype(tf_float);
  test_dtype(tf_double);
}

TEST_F(OpPermuteCopyTest, ChannelsLastComplexDouble) {
  // An element of 16 bytes goes through the loop for any other element size.
  using Complex = executorch::aten::complex<double>;
  TensorFactory<ScalarType::ComplexDouble> tf;
  const Complex a(1, -1), b(2, -2), c(3, -3), d(4, -4);
  Tensor input = tf.make({1, 2, 2, 1}, {a, b, c, d});
  Tensor expected = tf.make({1, 2, 1, 2}, {a, c, b, d});
  const std::vector<int64_t> dims = {0, 2, 3, 1};

  for (const bool in_cl : {false, true}) {
    for (const bool out_cl : {false, true}) {
      Tensor out = out_cl ? tf.zeros_channels_last({1, 2, 1, 2})
                          : tf.zeros({1, 2, 1, 2});
      op_permute_copy_out(
          in_cl ? tf.channels_last_like(input) : input,
          IntArrayRef(dims.data(), dims.size()),
          out);
      EXPECT_TENSOR_EQ(
          out, out_cl ? tf.channels_last_like(expected) : expected);
    }
  }
}

#ifndef USE_ATEN_LIB
TEST_F(OpPermuteCopyTest, TensorsWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Float> tf;
  // A tensor without strides is read and written through its dim order:
  // here a channels-last input into a default-dim-order output, both without
  // strides, and a strided input into a channels-last output without strides.
  TensorImpl::SizesType in_sizes[4] = {2, 2, 2, 3};
  TensorImpl::SizesType out_sizes[4] = {2, 2, 3, 2};
  TensorImpl::DimOrderType channels_last[4] = {0, 2, 3, 1};
  Tensor input =
      tf.make({2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                             12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  Tensor expected =
      tf.make({2, 2, 3, 2}, {0,  6,  1,  7,  2,  8,  3,  9,  4,  10, 5,  11,
                             12, 18, 13, 19, 14, 20, 15, 21, 16, 22, 17, 23});
  const std::vector<int64_t> dims = {0, 2, 3, 1};

  Tensor cl_input = tf.channels_last_like(input);
  std::vector<float> in_data(
      cl_input.const_data_ptr<float>(), cl_input.const_data_ptr<float>() + 24);
  TensorImpl in_impl(
      ScalarType::Float, 4, in_sizes, in_data.data(), channels_last);
  std::vector<float> out_data(24);
  TensorImpl out_impl(ScalarType::Float, 4, out_sizes, out_data.data());
  Tensor in_without_strides(&in_impl);
  Tensor out_without_strides(&out_impl);
  op_permute_copy_out(
      in_without_strides,
      IntArrayRef(dims.data(), dims.size()),
      out_without_strides);
  EXPECT_EQ(
      out_data,
      std::vector<float>(
          expected.const_data_ptr<float>(),
          expected.const_data_ptr<float>() + 24));

  std::vector<float> cl_out_data(24);
  TensorImpl cl_out_impl(
      ScalarType::Float, 4, out_sizes, cl_out_data.data(), channels_last);
  Tensor cl_out_without_strides(&cl_out_impl);
  op_permute_copy_out(
      input, IntArrayRef(dims.data(), dims.size()), cl_out_without_strides);
  Tensor cl_expected = tf.channels_last_like(expected);
  EXPECT_EQ(
      cl_out_data,
      std::vector<float>(
          cl_expected.const_data_ptr<float>(),
          cl_expected.const_data_ptr<float>() + 24));
}
#endif

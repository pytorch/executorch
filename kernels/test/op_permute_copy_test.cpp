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

#include <algorithm>
#include <array>
#include <numeric>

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

TEST_F(OpPermuteCopyTest, EveryPermutationMovesEachElementToItsPlace) {
  TensorFactory<ScalarType::Int> tf;
  // Sizes with a 1 and with repeated values, so that dimensions get dropped and
  // merged in every way a permutation allows.
  const std::vector<std::vector<int32_t>> shapes = {
      {2, 3, 4, 5}, {3, 1, 2, 3}, {1, 2, 1, 4}, {2, 2, 2, 2}, {7, 1, 1, 1}};
  for (const auto& sizes : shapes) {
    std::vector<int32_t> data(
        static_cast<size_t>(sizes[0]) * sizes[1] * sizes[2] * sizes[3]);
    std::iota(data.begin(), data.end(), 0);
    const Tensor in = tf.make(sizes, data);
    const std::vector<int32_t> strides = {
        sizes[1] * sizes[2] * sizes[3], sizes[2] * sizes[3], sizes[3], 1};

    std::vector<int64_t> dims = {0, 1, 2, 3};
    do {
      std::vector<int32_t> out_sizes;
      out_sizes.reserve(dims.size());
      for (const int64_t d : dims) {
        out_sizes.push_back(sizes[d]);
      }
      std::vector<int32_t> expected;
      for (int32_t a = 0; a < out_sizes[0]; ++a) {
        for (int32_t b = 0; b < out_sizes[1]; ++b) {
          for (int32_t c = 0; c < out_sizes[2]; ++c) {
            for (int32_t d = 0; d < out_sizes[3]; ++d) {
              expected.push_back(
                  a * strides[dims[0]] + b * strides[dims[1]] +
                  c * strides[dims[2]] + d * strides[dims[3]]);
            }
          }
        }
      }
      Tensor out = tf.zeros(out_sizes);
      op_permute_copy_out(in, ArrayRef<int64_t>(dims.data(), dims.size()), out);
      EXPECT_TENSOR_EQ(out, tf.make(out_sizes, expected));
    } while (std::next_permutation(dims.begin(), dims.end()));
  }
}

TEST_F(OpPermuteCopyTest, NegativeDimsCountFromTheEnd) {
  TensorFactory<ScalarType::Byte> tf;
  const Tensor in = tf.make({2, 2, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
  const std::vector<int64_t> dims = {-1, 0, -2};
  Tensor out = tf.zeros({3, 2, 2});
  op_permute_copy_out(in, ArrayRef<int64_t>(dims.data(), dims.size()), out);
  EXPECT_TENSOR_EQ(
      out, tf.make({3, 2, 2}, {0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11}));
}

TEST_F(OpPermuteCopyTest, EmptyTensorStaysEmpty) {
  TensorFactory<ScalarType::Float> tf;
  const Tensor in = tf.make({2, 0, 3}, {});
  const std::vector<int64_t> dims = {2, 1, 0};
  Tensor out = tf.zeros({3, 0, 2});
  op_permute_copy_out(in, ArrayRef<int64_t>(dims.data(), dims.size()), out);
  EXPECT_TENSOR_EQ(out, tf.make({3, 0, 2}, {}));
}

TEST_F(OpPermuteCopyTest, EmptyTensorOfUnsupportedTypeFails) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel supports this type");
  TensorFactory<ScalarType::UInt16> tf;
  const Tensor in = tf.make({0}, {});
  const std::vector<int64_t> dims = {0};
  Tensor out = tf.zeros({0});
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_permute_copy_out(
          in, ArrayRef<int64_t>(dims.data(), dims.size()), out));
}

#ifndef USE_ATEN_LIB
TEST_F(OpPermuteCopyTest, OverflowingShapeFails) {
  using executorch::aten::TensorImpl;
  std::array<int32_t, 4> in_data = {1, 2, 3, 4};
  std::array<int32_t, 4> out_data = {};
  std::array<TensorImpl::DimOrderType, 4> dim_order = {0, 1, 2, 3};
  std::array<TensorImpl::SizesType, 4> in_sizes = {4, 1, 1, 1};
  std::array<TensorImpl::SizesType, 4> out_sizes = {1, 1, 1, 4};
  TensorImpl in_impl(
      ScalarType::Int, 4, in_sizes.data(), in_data.data(), dim_order.data());
  TensorImpl out_impl(
      ScalarType::Int, 4, out_sizes.data(), out_data.data(), dim_order.data());
  // These sizes multiply to 2^64 + 4, which wraps to the 4 elements the tensors
  // hold. They are set afterwards because the constructor would overflow.
  in_sizes = {384773, 49477, 34724, 27905};
  out_sizes = {27905, 49477, 34724, 384773};

  const std::vector<int64_t> dims = {3, 1, 2, 0};
  Tensor out(&out_impl);
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_permute_copy_out(
          Tensor(&in_impl), ArrayRef<int64_t>(dims.data(), dims.size()), out));
}
#endif

TEST_F(OpPermuteCopyTest, ScalarIsCopied) {
  TensorFactory<ScalarType::Float> tf;
  const Tensor in = tf.make({}, {2.5f});
  Tensor out = tf.zeros({});
  op_permute_copy_out(in, ArrayRef<int64_t>(), out);
  EXPECT_TENSOR_EQ(out, tf.make({}, {2.5f}));
}

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h>
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::runtime::TensorShapeDynamism;
using executorch::runtime::testing::TensorFactory;

class OpMaxPool3DWithIndicesOutTest : public OperatorTest {
 protected:
  TensorFactory<ScalarType::Float> tf;
  TensorFactory<ScalarType::Long> ti;

  template <ScalarType DTYPE>
  void check_dtype() {
    TensorFactory<DTYPE> factory;
    auto in = factory.make({1, 2, 2, 2}, {1, 7, 3, 2, 5, 7, 4, 0});
    auto out = factory.zeros({1, 1, 1, 1});
    auto idx = ti.zeros({1, 1, 1, 1});
    pool(in, {2}, {}, {0}, {1}, false, out, idx);
    EXPECT_TENSOR_EQ(out, factory.full({1, 1, 1, 1}, 7));
    EXPECT_TENSOR_EQ(idx, ti.full({1, 1, 1, 1}, 1));
  }

  template <ScalarType DTYPE>
  void check_special_values() {
    TensorFactory<DTYPE> factory;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float low = -std::numeric_limits<float>::infinity();
    auto in = factory.make({2, 1, 1, 3}, {nan, 1, nan, low, low, low});
    auto out = factory.zeros({2, 1, 1, 1});
    auto idx = ti.zeros({2, 1, 1, 1});
    pool(in, {1, 1, 3}, {}, {0}, {1}, false, out, idx);
    using T = typename TensorFactory<DTYPE>::ctype;
    const auto* values = out.template const_data_ptr<T>();
    EXPECT_TRUE(std::isnan(static_cast<double>(values[0])));
    EXPECT_EQ(static_cast<double>(values[1]), low);
    EXPECT_TENSOR_EQ(idx, ti.make({2, 1, 1, 1}, {2, 0}));
  }

  std::tuple<Tensor&, Tensor&> pool(
      const Tensor& input,
      std::initializer_list<int64_t> kernel,
      std::initializer_list<int64_t> stride,
      std::initializer_list<int64_t> padding,
      std::initializer_list<int64_t> dilation,
      bool ceil_mode,
      Tensor& out,
      Tensor& indices) {
    return torch::executor::aten::max_pool3d_with_indices_outf(
        context_,
        input,
        {kernel.begin(), kernel.size()},
        {stride.begin(), stride.size()},
        {padding.begin(), padding.size()},
        {dilation.begin(), dilation.size()},
        ceil_mode,
        out,
        indices);
  }

  void expect_invalid_params(
      std::initializer_list<int64_t> kernel,
      std::initializer_list<int64_t> stride,
      std::initializer_list<int64_t> padding,
      std::initializer_list<int64_t> dilation) {
    auto in = tf.ones({1, 2, 2, 2});
    auto out = tf.zeros({1, 1, 1, 1});
    auto idx = ti.zeros({1, 1, 1, 1});
    ET_EXPECT_KERNEL_FAILURE(
        context_, pool(in, kernel, stride, padding, dilation, false, out, idx));
  }
};

TEST_F(OpMaxPool3DWithIndicesOutTest, CeilModeAndResize) {
  std::vector<float> data(27);
  std::iota(data.begin(), data.end(), 0.0f);
  auto in = tf.make({1, 1, 3, 3, 3}, data);
  auto out = tf.zeros({1, 1, 3, 3, 3}, TensorShapeDynamism::DYNAMIC_BOUND);
  auto idx = ti.zeros({1, 1, 3, 3, 3}, TensorShapeDynamism::DYNAMIC_BOUND);
  pool(in, {2}, {2}, {0}, {1}, true, out, idx);
  EXPECT_TENSOR_EQ(
      out, tf.make({1, 1, 2, 2, 2}, {13, 14, 16, 17, 22, 23, 25, 26}));
  EXPECT_TENSOR_EQ(
      idx, ti.make({1, 1, 2, 2, 2}, {13, 14, 16, 17, 22, 23, 25, 26}));
}

TEST_F(
    OpMaxPool3DWithIndicesOutTest,
    AllDtypesUnbatchedDefaultStrideFirstMaximum) {
  check_dtype<ScalarType::Float>();
  check_dtype<ScalarType::Double>();
  check_dtype<ScalarType::Half>();
  check_dtype<ScalarType::BFloat16>();
  check_dtype<ScalarType::Byte>();
  check_dtype<ScalarType::Char>();
  check_dtype<ScalarType::Short>();
  check_dtype<ScalarType::Int>();
  check_dtype<ScalarType::Long>();
}

TEST_F(OpMaxPool3DWithIndicesOutTest, CeilModeKernelWiderThanInput) {
  auto in = tf.make({1, 1, 1, 3}, {1, 3, 2});
  auto out = tf.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1});
  pool(in, {1, 1, 4}, {}, {0}, {1}, true, out, idx);
  EXPECT_TENSOR_EQ(out, tf.full({1, 1, 1, 1}, 3));
  EXPECT_TENSOR_EQ(idx, ti.full({1, 1, 1, 1}, 1));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, ContiguousBatchesAndChannels) {
  auto in = tf.make({2, 2, 1, 1, 3}, {3, 1, 2, 4, 6, 5, 7, 8, 9, 12, 10, 11});
  auto out = tf.zeros({2, 2, 1, 1, 1});
  auto idx = ti.zeros({2, 2, 1, 1, 1});
  auto result = pool(in, {1, 1, 3}, {}, {0}, {1}, false, out, idx);
  EXPECT_EQ(&std::get<0>(result), &out);
  EXPECT_EQ(&std::get<1>(result), &idx);
  EXPECT_TENSOR_EQ(out, tf.make({2, 2, 1, 1, 1}, {3, 6, 9, 12}));
  EXPECT_TENSOR_EQ(idx, ti.make({2, 2, 1, 1, 1}, {0, 1, 2, 0}));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, ChannelsLast3D) {
  std::vector<float> data(108);
  std::iota(data.begin(), data.end(), 0.0f);
  auto in = tf.channels_last_like(tf.make({2, 2, 3, 3, 3}, data));
  auto out = tf.channels_last_like(tf.zeros({2, 2, 1, 1, 2}));
  auto idx = ti.channels_last_like(ti.zeros({2, 2, 1, 1, 2}));
  pool(in, {2}, {2, 2, 1}, {0}, {1}, false, out, idx);
  EXPECT_TENSOR_EQ(
      out,
      tf.channels_last_like(
          tf.make({2, 2, 1, 1, 2}, {13, 14, 40, 41, 67, 68, 94, 95})));
  EXPECT_TENSOR_EQ(
      idx,
      ti.channels_last_like(
          ti.make({2, 2, 1, 1, 2}, {13, 14, 13, 14, 13, 14, 13, 14})));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, LastNaNWins) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto in = tf.make({5, 1, 1, 4}, {nan, 2,   3, 4,   1, nan, 3,   4,   1,  2, 3,
                                   nan, nan, 2, nan, 4, nan, nan, nan, nan});
  auto out = tf.zeros({5, 1, 1, 1});
  auto idx = ti.zeros({5, 1, 1, 1});
  pool(in, {1, 1, 4}, {}, {0}, {1}, false, out, idx);
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(std::isnan(out.const_data_ptr<float>()[i]));
  }
  EXPECT_TENSOR_EQ(idx, ti.make({5, 1, 1, 1}, {0, 1, 3, 2, 3}));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, PaddedNegativeAndNegativeInfinityInputs) {
  const float low = -std::numeric_limits<float>::infinity();
  auto in = tf.make({2, 1, 1, 3}, {-5, -3, -4, low, low, low});
  auto out = tf.zeros({2, 1, 1, 2});
  auto idx = ti.zeros({2, 1, 1, 2});
  pool(in, {1, 1, 2}, {}, {0, 0, 1}, {1}, true, out, idx);
  EXPECT_TENSOR_EQ(out, tf.make({2, 1, 1, 2}, {-5, -3, low, low}));
  EXPECT_TENSOR_EQ(idx, ti.make({2, 1, 1, 2}, {0, 1, 0, 1}));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, NoSampleOnDilatedLattice) {
  auto in = tf.ones({1, 1, 1, 1});
  auto out = tf.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1});
  pool(in, {2}, {1}, {1}, {2}, false, out, idx);
  EXPECT_EQ(
      out.const_data_ptr<float>()[0], -std::numeric_limits<float>::infinity());
  EXPECT_EQ(idx.const_data_ptr<int64_t>()[0], 3);
}

TEST_F(OpMaxPool3DWithIndicesOutTest, EmptyBatch) {
  auto in = tf.make({0, 2, 3, 3, 3}, {});
  auto out = tf.zeros({0, 2, 1, 1, 1});
  auto idx = ti.zeros({0, 2, 1, 1, 1});
  pool(in, {2}, {}, {0}, {1}, false, out, idx);
  EXPECT_EQ(out.numel(), 0);
  EXPECT_EQ(idx.numel(), 0);
}

TEST_F(OpMaxPool3DWithIndicesOutTest, EagerReference) {
  // torch.manual_seed(11329), torch.randint(-9, 10, (1, 3, 3, 4)).float()
  auto in =
      tf.make({1, 3, 3, 4}, {-4, -1, 1, -2, 6,  -4, 8,  -9, -9, 2, 5,  3,
                             -8, -9, 5, 7,  -6, 4,  -6, 5,  5,  1, -2, -5,
                             -2, -9, 5, 1,  4,  5,  -3, -4, 4,  0, 0,  1});
  auto out = tf.zeros({1, 1, 2, 2});
  auto idx = ti.zeros({1, 1, 2, 2});
  pool(in, {2, 2, 3}, {1, 2, 2}, {0, 1, 1}, {2, 1, 1}, false, out, idx);
  EXPECT_TENSOR_EQ(out, tf.make({1, 1, 2, 2}, {-1, 5, 6, 8}));
  EXPECT_TENSOR_EQ(idx, ti.make({1, 1, 2, 2}, {1, 26, 4, 6}));

  auto out2 = tf.zeros({1, 2, 1, 2});
  auto idx2 = ti.zeros({1, 2, 1, 2});
  pool(in, {2, 3, 2}, {2, 2, 3}, {1, 0, 0}, {1, 1, 2}, true, out2, idx2);
  EXPECT_TENSOR_EQ(out2, tf.make({1, 2, 1, 2}, {8, 3, 5, 7}));
  EXPECT_TENSOR_EQ(idx2, ti.make({1, 2, 1, 2}, {6, 11, 14, 15}));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, ZeroKernel) {
  expect_invalid_params({0}, {}, {0}, {1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, ZeroStride) {
  expect_invalid_params({2}, {0}, {0}, {1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, ZeroDilation) {
  expect_invalid_params({2}, {}, {0}, {0});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, ExcessPadding) {
  expect_invalid_params({2, 1, 2}, {}, {1}, {1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, NegativePadding) {
  expect_invalid_params({2}, {}, {-1}, {1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongKernelArity) {
  expect_invalid_params({2, 2}, {}, {0}, {1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongStrideArity) {
  expect_invalid_params({2}, {1, 1}, {0}, {1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongPaddingArity) {
  expect_invalid_params({2}, {}, {0, 0}, {1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongDilationArity) {
  expect_invalid_params({2}, {}, {0}, {1, 1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, EmptyChannel) {
  auto in = tf.zeros({0, 3, 3, 3});
  auto out = tf.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongRank) {
  auto in = tf.zeros({3, 3, 3});
  auto out = tf.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, KernelTooLarge) {
  auto in = tf.zeros({1, 3, 3, 3});
  auto out = tf.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {4}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongValuesType) {
  auto in = tf.zeros({1, 3, 3, 3});
  auto out = ti.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongIndicesType) {
  auto in = tf.zeros({1, 3, 3, 3});
  auto out = tf.zeros({1, 1, 1, 1});
  auto idx = tf.zeros({1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, FloatingPointSpecialValues) {
  check_special_values<ScalarType::Half>();
  check_special_values<ScalarType::BFloat16>();
  check_special_values<ScalarType::Float>();
  check_special_values<ScalarType::Double>();
}

TEST_F(OpMaxPool3DWithIndicesOutTest, LargeIntegerComparison) {
  const int64_t base = int64_t{1} << 54;
  auto in = ti.make({1, 1, 1, 2}, {base, base + 1});
  auto out = ti.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1});
  pool(in, {1, 1, 2}, {}, {0}, {1}, false, out, idx);
  EXPECT_EQ(out.const_data_ptr<int64_t>()[0], base + 1);
  EXPECT_EQ(idx.const_data_ptr<int64_t>()[0], 1);
}

TEST_F(OpMaxPool3DWithIndicesOutTest, UnsupportedBool) {
  TensorFactory<ScalarType::Bool> tb;
  auto in = tb.zeros({1, 2, 2, 2});
  auto out = tb.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, EmptyDepth) {
  auto in = tf.make({1, 1, 0, 3, 3}, {});
  auto out = tf.zeros({1, 1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, EmptyHeight) {
  auto in = tf.make({1, 1, 3, 0, 3}, {});
  auto out = tf.zeros({1, 1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, EmptyWidth) {
  auto in = tf.make({1, 1, 3, 3, 0}, {});
  auto out = tf.zeros({1, 1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

#ifndef USE_ATEN_LIB
TEST_F(OpMaxPool3DWithIndicesOutTest, MixedDimOrder) {
  // Place distinct per-(batch, channel) maxima so layout swaps fail.
  std::vector<float> data(108, -1.0f);
  const int64_t peaks[4][2] = {{0, 1}, {9, 10}, {4, 5}, {12, 14}};
  for (int64_t nc = 0; nc < 4; ++nc) {
    data[nc * 27 + peaks[nc][0]] = static_cast<float>(10 * nc + 1);
    data[nc * 27 + peaks[nc][1]] = static_cast<float>(10 * nc + 2);
  }
  auto in = tf.channels_last_like(tf.make({2, 2, 3, 3, 3}, data));
  auto out = tf.zeros({2, 2, 1, 1, 2});
  auto idx = ti.channels_last_like(ti.zeros({2, 2, 1, 1, 2}));
  pool(in, {2}, {2, 2, 1}, {0}, {1}, false, out, idx);
  EXPECT_TENSOR_EQ(
      out, tf.make({2, 2, 1, 1, 2}, {2, 2, 12, 12, 21, 22, 31, 32}));
  EXPECT_TENSOR_EQ(
      idx,
      ti.channels_last_like(
          ti.make({2, 2, 1, 1, 2}, {1, 1, 10, 10, 4, 5, 12, 14})));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, IndependentDimOrders) {
  // Physical input order is WDNHC. Keep every output axis non-singleton
  // so reusing another tensor's strides changes the result.
  std::vector<float> data(64);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<float>((17 * i) % 64);
  }
  auto in = tf.make_with_dimorder({2, 2, 2, 2, 4}, data, {4, 2, 0, 3, 1});
  const std::vector<int32_t> shape = {2, 2, 2, 2, 2};
  const std::vector<uint8_t> values_order = {3, 1, 4, 0, 2};
  const std::vector<uint8_t> indices_order = {1, 4, 3, 2, 0};
  auto out = tf.make_with_dimorder(shape, std::vector<float>(32), values_order);
  auto idx =
      ti.make_with_dimorder(shape, std::vector<int64_t>(32), indices_order);
  pool(in, {1, 1, 2}, {}, {0}, {1}, false, out, idx);

  // PyTorch CPU reference (indices remain logical D/H/W offsets):
  // x = (torch.arange(64) * 17 % 64).float().view(4, 2, 2, 2, 2)
  // x = x.permute(2, 4, 1, 3, 0).contiguous()
  // y, i = torch.nn.functional.max_pool3d(x, (1, 1, 2), return_indices=True)
  // y.permute(3, 1, 4, 0, 2).contiguous().flatten().tolist()
  // i.permute(1, 4, 3, 2, 0).contiguous().flatten().tolist()
  EXPECT_TENSOR_EQ(
      out,
      tf.make_with_dimorder(
          shape,
          {16, 24, 20, 28, 48, 56, 52, 60, 33, 41, 37, 45, 49, 57, 53, 61,
           50, 58, 54, 62, 18, 26, 22, 30, 51, 59, 55, 63, 35, 43, 39, 47},
          values_order));
  EXPECT_TENSOR_EQ(
      idx,
      ti.make_with_dimorder(
          shape,
          {1, 1, 9, 9, 5, 5, 13, 13, 3, 3, 11, 11, 7, 7, 15, 15,
           1, 1, 9, 9, 4, 4, 12, 12, 2, 2, 10, 10, 7, 7, 15, 15},
          indices_order));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, StrideAtInt32Limit) {
  auto in = tf.ones({1, 2, 2, 2});
  auto out = tf.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 1});
  pool(in, {2}, {INT32_MAX}, {0}, {1}, false, out, idx);
  EXPECT_TENSOR_EQ(out, tf.ones({1, 1, 1, 1}));
  EXPECT_TENSOR_EQ(idx, ti.zeros({1, 1, 1, 1}));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, KernelExceedsInt32) {
  expect_invalid_params({INT32_MAX + 1LL}, {1}, {0}, {1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, StrideExceedsInt32) {
  expect_invalid_params({2}, {INT32_MAX + 1LL}, {0}, {1});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, DilationExceedsInt32) {
  expect_invalid_params({1}, {2}, {0}, {INT32_MAX + 1LL});
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongStaticOutputShape) {
  auto in = tf.ones({1, 2, 2, 2});
  auto out = tf.zeros({1, 1, 1, 2}, TensorShapeDynamism::STATIC);
  auto idx = ti.zeros({1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongStaticIndicesShape) {
  auto in = tf.ones({1, 2, 2, 2});
  auto out = tf.zeros({1, 1, 1, 1});
  auto idx = ti.zeros({1, 1, 1, 2}, TensorShapeDynamism::STATIC);
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongOutputRank) {
  auto in = tf.zeros({1, 1, 2, 2, 2});
  auto out_4d = tf.zeros({1, 1, 1, 1});
  auto idx_5d = ti.zeros({1, 1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out_4d, idx_5d));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, WrongIndicesRank) {
  auto in = tf.zeros({1, 1, 2, 2, 2});
  auto out_5d = tf.zeros({1, 1, 1, 1, 1});
  auto idx_4d = ti.zeros({1, 1, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {2}, {}, {0}, {1}, false, out_5d, idx_4d));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, DynamicOutputStrideWithinLimit) {
  // 46339 -> 46340 after padding; 46340^2 = 2147395600 fits in int32_t.
  auto in = tf.make({0, 1, 1, 46339, 46339}, {});
  auto out = tf.zeros({0, 1, 1, 1, 1}, TensorShapeDynamism::DYNAMIC_BOUND);
  auto idx = ti.zeros({0, 1, 1, 1, 1}, TensorShapeDynamism::DYNAMIC_BOUND);
  pool(in, {1, 2, 2}, {1}, {0, 1, 1}, {1}, false, out, idx);
  EXPECT_EQ(out.numel(), 0);
  EXPECT_EQ(idx.numel(), 0);
  EXPECT_EQ(out.size(3), 46340);
  EXPECT_EQ(out.size(4), 46340);
  EXPECT_EQ(idx.size(3), 46340);
  EXPECT_EQ(idx.size(4), 46340);
  EXPECT_EQ(out.strides()[3], 46340);
  EXPECT_EQ(out.strides()[2], 2147395600);
  EXPECT_EQ(idx.strides()[3], 46340);
  EXPECT_EQ(idx.strides()[2], 2147395600);
}

TEST_F(OpMaxPool3DWithIndicesOutTest, DynamicOutputStrideOverflow) {
  // 46340^2 fits in int32_t, but padded output 46341^2 overflows StridesType.
  auto in = tf.make({0, 1, 1, 46340, 46340}, {});
  auto out = tf.zeros({0, 1, 1, 1, 1}, TensorShapeDynamism::DYNAMIC_BOUND);
  auto idx = ti.zeros({0, 1, 1, 1, 1}, TensorShapeDynamism::DYNAMIC_BOUND);
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {1, 2, 2}, {1}, {0, 1, 1}, {1}, false, out, idx));
}

TEST_F(OpMaxPool3DWithIndicesOutTest, EmptyBatchNonLeadingDimOrder) {
  // Innermost dim has size 0; running stride must not reset to 0 before
  // checking 46341 * 46341 against StridesType max.
  auto in = tf.make({0, 1, 1, 46340, 46340}, {});
  auto out = tf.make_with_dimorder(
      {0, 1, 1, 1, 1}, {}, {1, 2, 3, 4, 0}, TensorShapeDynamism::DYNAMIC_BOUND);
  auto idx = ti.make_with_dimorder(
      {0, 1, 1, 1, 1}, {}, {1, 2, 3, 4, 0}, TensorShapeDynamism::DYNAMIC_BOUND);
  ET_EXPECT_KERNEL_FAILURE(
      context_, pool(in, {1, 2, 2}, {1}, {0, 1, 1}, {1}, false, out, idx));
}
#endif

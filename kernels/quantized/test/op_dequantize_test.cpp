/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/quantized/NativeFunctions.h> // Declares the operator
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/test/utils/DeathTest.h>

#include <gtest/gtest.h>
#include <limits>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using std::optional;
using torch::executor::native::dequantize_per_channel_out;
using torch::executor::native::dequantize_per_tensor_out;
using torch::executor::native::dequantize_per_tensor_tensor_args_out;
using torch::executor::native::dequantize_per_token_out;
using torch::executor::testing::TensorFactory;

/// A generic smoke test that works for any dtype that supports ones() and
/// zeros().
template <ScalarType DTYPE>
void test_dtype() {
  TensorFactory<DTYPE> tf;

  Tensor input = tf.full({3, 5}, 100);
  double scale = 0.5;
  int64_t zero_point = 30;
  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::Float> tfo;
  Tensor out = tfo.zeros({3, 5});
  // (100 - 30) * 0.5
  Tensor expected = tfo.full({3, 5}, 35);
  dequantize_per_tensor_out(
      input,
      scale,
      zero_point,
      quant_min,
      quant_max,
      DTYPE,
      optional<ScalarType>(),
      out);

  EXPECT_TENSOR_EQ(out, expected);
}

TEST(OpDequantizeOutTest, AllDtypesSupported) {
  et_pal_init();
  test_dtype<ScalarType::Byte>();
  test_dtype<ScalarType::Char>();
  test_dtype<ScalarType::Short>();
  test_dtype<ScalarType::Bits16>();
  test_dtype<ScalarType::UInt16>();
  test_dtype<ScalarType::Int>();
}

/// Test all supported output dtypes for dequantization
template <ScalarType OUT_DTYPE>
void test_output_dtype() {
  TensorFactory<ScalarType::Byte> tf;

  Tensor input = tf.full({3, 5}, 100);
  double scale = 0.5;
  int64_t zero_point = 30;
  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<OUT_DTYPE> tfo;
  Tensor out = tfo.zeros({3, 5});
  // (100 - 30) * 0.5 = 35
  Tensor expected = tfo.full({3, 5}, 35);
  dequantize_per_tensor_out(
      input,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      optional<ScalarType>(OUT_DTYPE),
      out);

  EXPECT_TENSOR_EQ(out, expected);
}

TEST(OpDequantizeOutTest, AllOutputDtypesSupported) {
  et_pal_init();
  test_output_dtype<ScalarType::Float>();
  test_output_dtype<ScalarType::Double>();
  test_output_dtype<ScalarType::Half>();
  test_output_dtype<ScalarType::BFloat16>();
}

TEST(OpDequantizeOutTest, BFloat16OutputRounding) {
  et_pal_init();
  TensorFactory<ScalarType::Short> tf;
  TensorFactory<ScalarType::BFloat16> tfo;
  Tensor out = tfo.zeros({3});
  dequantize_per_tensor_out(
      tf.make({3}, {-1, 258, 1023}),
      /*scale=*/0.501953125,
      /*zero_point=*/257,
      -32768,
      32767,
      ScalarType::Short,
      ScalarType::BFloat16,
      out);
  EXPECT_TENSOR_EQ(out, tfo.make({3}, {-128, 1, 386}));
}

TEST(OpDequantizeOutTest, HalfOutput) {
  et_pal_init();
  TensorFactory<ScalarType::Byte> tf;

  Tensor input = tf.full({3, 5}, 10);
  double scale = 0.5;
  int64_t zero_point = 100000;
  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::Half> tfo;
  Tensor out = tfo.zeros({3, 5});
  // (10 - 100000) * 0.5 = -49995
  dequantize_per_tensor_out(
      input,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      optional<ScalarType>(ScalarType::Half),
      out);

  // The expected result should be (10 - 100000) * 0.5 = -49995
  Tensor expected = tfo.full({3, 5}, -49995);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST(OpDequantizeOutTest, BFloat16Output) {
  et_pal_init();
  TensorFactory<ScalarType::Byte> tf;

  Tensor input = tf.full({3, 5}, 10);
  double scale = 0.5;
  int64_t zero_point = 100000;
  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::BFloat16> tfo;
  Tensor out = tfo.zeros({3, 5});
  dequantize_per_tensor_out(
      input,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      optional<ScalarType>(ScalarType::BFloat16),
      out);

  // (10 - 100000) * 0.5 = -49995, rounded once to bfloat16
  Tensor expected = tfo.full({3, 5}, -49995);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST(OpDequantizeOutTest, DoubleOutput) {
  et_pal_init();
  TensorFactory<ScalarType::Byte> tf;

  Tensor input = tf.full({3, 5}, 10);
  double scale = 0.5;
  int64_t zero_point = 100000;
  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::Double> tfo;
  Tensor out = tfo.zeros({3, 5});
  dequantize_per_tensor_out(
      input,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      optional<ScalarType>(ScalarType::Double),
      out);

  // The expected result should be (10 - 100000) * 0.5 = -49995
  Tensor expected = tfo.full({3, 5}, -49995);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST(OpDequantizeOutTest, NonWholeNumbers) {
  et_pal_init();
  TensorFactory<ScalarType::Byte> tf;

  Tensor input = tf.full({3, 5}, 100);
  double scale = 0.45;
  int64_t zero_point = 30;
  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::Float> tfo;
  Tensor out = tfo.zeros({3, 5});
  // (100 - 30) * 0.5
  Tensor expected = tfo.full({3, 5}, 31.5);
  dequantize_per_tensor_out(
      input,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      optional<ScalarType>(),
      out);

  EXPECT_TENSOR_EQ(out, expected);
}

TEST(OpDequantizeOutTest, TensorArgOverload) {
  et_pal_init();
  TensorFactory<ScalarType::Byte> tf_byte;
  TensorFactory<ScalarType::Double> tf_double;
  TensorFactory<ScalarType::Long> tf_long;

  Tensor input = tf_byte.full({3, 5}, 100);
  Tensor scale = tf_double.make({1}, {0.45});
  Tensor zero_point = tf_long.make({1}, {30});
  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::Float> tfo;
  Tensor out = tfo.zeros({3, 5});
  // (100 - 30) * 0.5
  Tensor expected = tfo.full({3, 5}, 31.5);
  dequantize_per_tensor_tensor_args_out(
      input,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      optional<ScalarType>(),
      out);

  EXPECT_TENSOR_EQ(out, expected);
}

template <ScalarType DTYPE>
void test_per_channel_dtype() {
  TensorFactory<DTYPE> tf;
  TensorFactory<ScalarType::Double> tf_double;
  TensorFactory<ScalarType::Long> tf_long;

  Tensor input = tf.full({3, 2}, 100);
  Tensor scale = tf_double.make({2}, {0.5, 1});
  Tensor zero_point = tf_long.make({2}, {30, 60});
  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::Float> tfo;
  Tensor out = tfo.zeros({3, 2});
  // (100 - 30) * 0.5
  // (100 - 60) * 1
  Tensor expected = tfo.make({3, 2}, {35, 40, 35, 40, 35, 40});
  dequantize_per_channel_out(
      input,
      scale,
      zero_point,
      /*axis=*/1,
      quant_min,
      quant_max,
      DTYPE,
      optional<ScalarType>(),
      out);

  EXPECT_TENSOR_EQ(out, expected);

  // Test with a different axis
  out = tfo.zeros({3, 2});
  scale = tf_double.make({3}, {0.5, 0.75, 1});
  zero_point = tf_long.make({3}, {30, 50, 60});
  // (100 - 30) * 0.5
  // (100 - 50) * 0.75
  // (100 - 60) * 1
  expected = tfo.make({3, 2}, {35, 35, 37.5, 37.5, 40, 40});
  dequantize_per_channel_out(
      input,
      scale,
      zero_point,
      /*axis=*/0,
      quant_min,
      quant_max,
      DTYPE,
      optional<ScalarType>(),
      out);

  EXPECT_TENSOR_EQ(out, expected);

  // Test with a different axis
  out = tfo.zeros({3});
  input = tf.make({3}, {100, 100, 100});
  scale = tf_double.make({3}, {0.5, 0.75, 1});
  zero_point = tf_long.make({3}, {30, 50, 60});
  // (100 - 30) * 0.5
  // (100 - 50) * 0.75
  // (100 - 60) * 1
  expected = tfo.make({3}, {35, 37.5, 40});
  dequantize_per_channel_out(
      input,
      scale,
      zero_point,
      /*axis=*/0,
      quant_min,
      quant_max,
      DTYPE,
      optional<ScalarType>(),
      out);
  EXPECT_TENSOR_EQ(out, expected);

  // Test with a different axis
  input = tf.full({3, 19}, 100);
  out = tfo.zeros({3, 19});
  scale = tf_double.make({3}, {0.5, 0.75, 1});
  zero_point = tf_long.make({3}, {30, 50, 60});
  // (100 - 30) * 0.5
  // (100 - 50) * 0.75
  // (100 - 60) * 1
  expected = tfo.make(
      {3, 19},
      {35,   35,   35,   35,   35,   35,   35,   35,   35,   35,   35,   35,
       35,   35,   35,   35,   35,   35,   35,   37.5, 37.5, 37.5, 37.5, 37.5,
       37.5, 37.5, 37.5, 37.5, 37.5, 37.5, 37.5, 37.5, 37.5, 37.5, 37.5, 37.5,
       37.5, 37.5, 40,   40,   40,   40,   40,   40,   40,   40,   40,   40,
       40,   40,   40,   40,   40,   40,   40,   40,   40});
  dequantize_per_channel_out(
      input,
      scale,
      zero_point,
      /*axis=*/0,
      quant_min,
      quant_max,
      DTYPE,
      optional<ScalarType>(),
      out);

  EXPECT_TENSOR_EQ(out, expected);
}

TEST(OpDequantizeOutTest, DequantizePerChannel) {
  et_pal_init();
  test_per_channel_dtype<ScalarType::Byte>();
  test_per_channel_dtype<ScalarType::Char>();
}

TEST(OpDequantizeOutTest, DequantizePerChannelBFloat16Output) {
  et_pal_init();
  TensorFactory<ScalarType::Short> tf;
  TensorFactory<ScalarType::Float> tf_scale;
  TensorFactory<ScalarType::BFloat16> tfo;
  Tensor out = tfo.zeros({2});
  dequantize_per_channel_out(
      tf.make({2}, {257, -257}),
      tf_scale.make({2}, {0.501f, 0.501f}),
      std::nullopt,
      /*axis=*/0,
      -32768,
      32767,
      ScalarType::Short,
      ScalarType::BFloat16,
      out);
  EXPECT_TENSOR_EQ(out, tfo.make({2}, {129, -129}));
}

TEST(OpDequantizeOutTest, DequantizePerChannelBFloat16OutputDoubleScale) {
  et_pal_init();
  TensorFactory<ScalarType::Char> tf;
  TensorFactory<ScalarType::Double> tf_double;
  TensorFactory<ScalarType::Long> tf_long;

  Tensor input = tf.full({3, 2}, 100);
  Tensor scale = tf_double.make({2}, {0.5, 1});
  Tensor zero_point = tf_long.make({2}, {30, 60});

  TensorFactory<ScalarType::BFloat16> tfo;
  Tensor out = tfo.zeros({3, 2});
  // (100 - 30) * 0.5
  // (100 - 60) * 1
  Tensor expected = tfo.make({3, 2}, {35, 40, 35, 40, 35, 40});
  dequantize_per_channel_out(
      input,
      scale,
      zero_point,
      /*axis=*/1,
      -128,
      127,
      ScalarType::Char,
      optional<ScalarType>(ScalarType::BFloat16),
      out);

  EXPECT_TENSOR_EQ(out, expected);

  // A 1-D input takes a separate path. 259 is not representable in bfloat16,
  // so the result is only right if the product is rounded once.
  TensorFactory<ScalarType::UInt16> tf_uint16;
  input = tf_uint16.make({1}, {259});
  scale = tf_double.make({1}, {0.75});
  zero_point = tf_long.make({1}, {0});
  out = tfo.zeros({1});
  // 259 * 0.75 = 194.25
  expected = tfo.make({1}, {194.25});
  dequantize_per_channel_out(
      input,
      scale,
      zero_point,
      /*axis=*/0,
      0,
      65535,
      ScalarType::UInt16,
      optional<ScalarType>(ScalarType::BFloat16),
      out);

  EXPECT_TENSOR_EQ(out, expected);
}

TEST(OpDequantizeOutTest, DequantizePerChannelWideIntermediates) {
  et_pal_init();
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Double> tf_double;
  TensorFactory<ScalarType::Long> tf_long;
  TensorFactory<ScalarType::BFloat16> tf_bf16;
  TensorFactory<ScalarType::Float> tf_float;
  constexpr int32_t kMin = std::numeric_limits<int32_t>::min();
  constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
  Tensor scale = tf_double.make({1}, {1.0});

  // 16777217 is not representable in float, so a float64 scale must keep a
  // double intermediate for a Double output.
  for (const std::vector<int32_t>& sizes :
       {std::vector<int32_t>{1}, std::vector<int32_t>{1, 1}}) {
    Tensor out = tf_double.zeros(sizes);
    dequantize_per_channel_out(
        tf.full(sizes, 16777217),
        scale,
        tf_long.make({1}, {0}),
        /*axis=*/0,
        kMin,
        kMax,
        ScalarType::Int,
        optional<ScalarType>(ScalarType::Double),
        out);
    EXPECT_TENSOR_EQ(out, tf_double.full(sizes, 16777217));

    // kMax - (-1) does not fit in int32.
    Tensor out_bf16 = tf_bf16.zeros(sizes);
    dequantize_per_channel_out(
        tf.full(sizes, kMax),
        scale,
        tf_long.make({1}, {-1}),
        /*axis=*/0,
        kMin,
        kMax,
        ScalarType::Int,
        optional<ScalarType>(ScalarType::BFloat16),
        out_bf16);
    EXPECT_TENSOR_EQ(out_bf16, tf_bf16.full(sizes, 2147483648.0));

    Tensor out_float = tf_float.zeros(sizes);
    dequantize_per_channel_out(
        tf.full(sizes, kMax),
        scale,
        tf_long.make({1}, {-1}),
        /*axis=*/0,
        kMin,
        kMax,
        ScalarType::Int,
        optional<ScalarType>(ScalarType::Float),
        out_float);
    EXPECT_TENSOR_EQ(out_float, tf_float.full(sizes, 2147483648.0));

    // Eager subtracts in the type promoted from the input and the zero point
    // tensor, so an Int zero point keeps the difference in int32, which wraps.
    dequantize_per_channel_out(
        tf.full(sizes, kMax),
        scale,
        tf.make({1}, {-1}),
        /*axis=*/0,
        kMin,
        kMax,
        ScalarType::Int,
        optional<ScalarType>(ScalarType::BFloat16),
        out_bf16);
    EXPECT_TENSOR_EQ(out_bf16, tf_bf16.full(sizes, -2147483648.0));

    dequantize_per_channel_out(
        tf.full(sizes, kMax),
        scale,
        tf.make({1}, {-1}),
        /*axis=*/0,
        kMin,
        kMax,
        ScalarType::Int,
        optional<ScalarType>(ScalarType::Float),
        out_float);
    EXPECT_TENSOR_EQ(out_float, tf_float.full(sizes, -2147483648.0));

    // With a Long zero point the difference wraps in int64.
    TensorFactory<ScalarType::Short> tf_short;
    dequantize_per_channel_out(
        tf_short.full(sizes, 1),
        scale,
        tf_long.make({1}, {std::numeric_limits<int64_t>::min()}),
        /*axis=*/0,
        -32768,
        32767,
        ScalarType::Short,
        optional<ScalarType>(ScalarType::Float),
        out_float);
    EXPECT_TENSOR_EQ(out_float, tf_float.full(sizes, -9223372036854775808.0));
  }

  // A contiguous Char input with a Float output can take an optimized path. It
  // must give the product by the float64 scale rounded once, whether float
  // represents the scale exactly (0.125) or not (0.1). Seventeen values reach
  // the vectorized loop and its scalar tail.
  TensorFactory<ScalarType::Char> tf_char;
  for (const double channel_scale : {0.1, 0.125}) {
    std::vector<int8_t> values(17);
    std::vector<float> expected(17);
    for (int i = 0; i < 17; ++i) {
      values[i] = static_cast<int8_t>(-124 + 15 * i);
      expected[i] = static_cast<float>((values[i] - 3) * channel_scale);
    }
    Tensor out_float = tf_float.zeros({1, 17});
    dequantize_per_channel_out(
        tf_char.make({1, 17}, values),
        tf_double.make({1}, {channel_scale}),
        tf_long.make({1}, {3}),
        /*axis=*/0,
        -128,
        127,
        ScalarType::Char,
        optional<ScalarType>(ScalarType::Float),
        out_float);
    EXPECT_TENSOR_EQ(out_float, tf_float.make({1, 17}, expected));

    // A zero point outside int8 cannot go through the vectorized loop.
    for (int i = 0; i < 17; ++i) {
      expected[i] = static_cast<float>((values[i] - 300) * channel_scale);
    }
    dequantize_per_channel_out(
        tf_char.make({1, 17}, values),
        tf_double.make({1}, {channel_scale}),
        tf_long.make({1}, {300}),
        /*axis=*/0,
        -1000,
        1000,
        ScalarType::Char,
        optional<ScalarType>(ScalarType::Float),
        out_float);
    EXPECT_TENSOR_EQ(out_float, tf_float.make({1, 17}, expected));
  }
}

TEST(OpDequantizeOutTest, DequantizePerTensorFollowsEagerArithmetic) {
  et_pal_init();
  constexpr int32_t kMin = std::numeric_limits<int32_t>::min();
  constexpr int32_t kMax = std::numeric_limits<int32_t>::max();

  // The eager op converts the input to bfloat16 before subtracting the zero
  // point, which is rounded to bfloat16 too: 257 becomes 256 on either side.
  TensorFactory<ScalarType::Short> tf_short;
  TensorFactory<ScalarType::BFloat16> tf_bf16;
  Tensor out_bf16 = tf_bf16.zeros({1});
  dequantize_per_tensor_out(
      tf_short.make({1}, {257}),
      1.0,
      256,
      -32768,
      32767,
      ScalarType::Short,
      optional<ScalarType>(ScalarType::BFloat16),
      out_bf16);
  EXPECT_TENSOR_EQ(out_bf16, tf_bf16.make({1}, {0}));
  dequantize_per_tensor_out(
      tf_short.make({1}, {256}),
      1.0,
      257,
      -32768,
      32767,
      ScalarType::Short,
      optional<ScalarType>(ScalarType::BFloat16),
      out_bf16);
  EXPECT_TENSOR_EQ(out_bf16, tf_bf16.make({1}, {0}));
  // bfloat16(-7815) = -7808 and bfloat16(-6290) = -6304, so eager gives -150.
  dequantize_per_tensor_out(
      tf_short.make({1}, {-7815}),
      0.1,
      -6290,
      -32768,
      32767,
      ScalarType::Short,
      optional<ScalarType>(ScalarType::BFloat16),
      out_bf16);
  EXPECT_TENSOR_EQ(out_bf16, tf_bf16.make({1}, {-150}));

  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Double> tf_double;
  Tensor out_double = tf_double.zeros({1});
  dequantize_per_tensor_out(
      tf.make({1}, {16777217}),
      1.0,
      0,
      kMin,
      kMax,
      ScalarType::Int,
      optional<ScalarType>(ScalarType::Double),
      out_double);
  EXPECT_TENSOR_EQ(out_double, tf_double.make({1}, {16777217}));

  TensorFactory<ScalarType::Float> tf_float;
  Tensor out_float = tf_float.zeros({1});
  dequantize_per_tensor_out(
      tf.make({1}, {kMax}),
      1.0,
      -1,
      kMin,
      kMax,
      ScalarType::Int,
      optional<ScalarType>(ScalarType::Float),
      out_float);
  EXPECT_TENSOR_EQ(out_float, tf_float.make({1}, {2147483648.0}));

  // With a zero point at the int64 limits the difference leaves the int64
  // range. Eager subtracts in floating point and gives 2^63 or -2^63.
  TensorFactory<ScalarType::Char> tf_char;
  TensorFactory<ScalarType::Half> tf_half;
  constexpr int64_t kLongMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kLongMax = std::numeric_limits<int64_t>::max();
  const float inf = std::numeric_limits<float>::infinity();
  Tensor out_half = tf_half.zeros({1});
  for (const auto& [value, zero_point, expected] :
       {std::tuple<int8_t, int64_t, float>{1, kLongMin, 9223372036854775808.0f},
        std::tuple<int8_t, int64_t, float>{
            -2, kLongMax, -9223372036854775808.0f}}) {
    dequantize_per_tensor_out(
        tf_char.make({1}, {value}),
        1.0,
        zero_point,
        -128,
        127,
        ScalarType::Char,
        optional<ScalarType>(ScalarType::Float),
        out_float);
    EXPECT_TENSOR_EQ(out_float, tf_float.make({1}, {expected}));
    dequantize_per_tensor_out(
        tf_char.make({1}, {value}),
        1.0,
        zero_point,
        -128,
        127,
        ScalarType::Char,
        optional<ScalarType>(ScalarType::Half),
        out_half);
    EXPECT_TENSOR_EQ(out_half, tf_half.make({1}, {expected > 0 ? inf : -inf}));
    // The Half difference is already infinite, whatever the scale.
    dequantize_per_tensor_out(
        tf_char.make({1}, {value}),
        0x1p-60,
        zero_point,
        -128,
        127,
        ScalarType::Char,
        optional<ScalarType>(ScalarType::Half),
        out_half);
    EXPECT_TENSOR_EQ(out_half, tf_half.make({1}, {expected > 0 ? inf : -inf}));
    dequantize_per_tensor_out(
        tf_char.make({1}, {value}),
        1.0,
        zero_point,
        -128,
        127,
        ScalarType::Char,
        optional<ScalarType>(ScalarType::BFloat16),
        out_bf16);
    EXPECT_TENSOR_EQ(out_bf16, tf_bf16.make({1}, {expected}));
    dequantize_per_tensor_out(
        tf_char.make({1}, {value}),
        1.0,
        zero_point,
        -128,
        127,
        ScalarType::Char,
        optional<ScalarType>(ScalarType::Double),
        out_double);
    EXPECT_TENSOR_EQ(out_double, tf_double.make({1}, {expected}));
  }
}

template <ScalarType OUT_DTYPE>
void test_dequantize_per_token_channels_last() {
  TensorFactory<ScalarType::Char> tf;
  TensorFactory<ScalarType::Double> tf_double;
  TensorFactory<ScalarType::Long> tf_long;
  TensorFactory<OUT_DTYPE> tfo;

  // A token spans the last dimension, so here each channel is one token.
  Tensor out = tfo.channels_last_like(tfo.zeros({1, 2, 1, 2}));
  dequantize_per_token_out(
      tf.channels_last_like(tf.ones({1, 2, 1, 2})),
      tf_double.make({2}, {1.0, 2.0}),
      tf_long.make({2}, {0, 0}),
      -128,
      127,
      ScalarType::Char,
      OUT_DTYPE,
      out);
  EXPECT_TENSOR_EQ(
      out, tfo.channels_last_like(tfo.make({1, 2, 1, 2}, {1, 1, 2, 2})));

  // With the token index as zero point, each output is 10 - its token. The
  // zero point tensor may be Int.
  TensorFactory<ScalarType::Int> tf_int;
  out = tfo.channels_last_like(tfo.zeros({2, 2, 2, 3}));
  dequantize_per_token_out(
      tf.channels_last_like(tf.full({2, 2, 2, 3}, 10)),
      tf_double.make({8}, {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}),
      tf_int.make({8}, {0, 1, 2, 3, 4, 5, 6, 7}),
      -128,
      127,
      ScalarType::Char,
      OUT_DTYPE,
      out);
  EXPECT_TENSOR_EQ(
      out,
      tfo.channels_last_like(
          tfo.make({2, 2, 2, 3}, {10, 10, 10, 9, 9, 9, 8, 8, 8, 7, 7, 7,
                                  6,  6,  6,  5, 5, 5, 4, 4, 4, 3, 3, 3})));
}

TEST(OpDequantizeOutTest, DequantizePerTokenChannelsLast) {
  et_pal_init();
  test_dequantize_per_token_channels_last<ScalarType::Float>();
  test_dequantize_per_token_channels_last<ScalarType::BFloat16>();
}

template <ScalarType OUT_DTYPE>
void test_per_channel_output_dtype_without_out_dtype() {
  TensorFactory<ScalarType::Char> tf;
  TensorFactory<ScalarType::Double> tf_double;
  TensorFactory<ScalarType::Long> tf_long;
  TensorFactory<OUT_DTYPE> tfo;

  // Without out_dtype, `out` gives the output dtype.
  for (const std::vector<int32_t>& sizes :
       {std::vector<int32_t>{2, 8}, std::vector<int32_t>{2}}) {
    Tensor out = tfo.zeros(sizes);
    dequantize_per_channel_out(
        tf.full(sizes, 100),
        tf_double.make({2}, {0.5, 0.5}),
        tf_long.make({2}, {30, 30}),
        /*axis=*/0,
        -128,
        127,
        ScalarType::Char,
        optional<ScalarType>(),
        out);

    // (100 - 30) * 0.5
    EXPECT_TENSOR_EQ(out, tfo.full(sizes, 35));
  }
}

TEST(OpDequantizeOutTest, DequantizePerChannelOutputDtypeFromOut) {
  et_pal_init();
  test_per_channel_output_dtype_without_out_dtype<ScalarType::Double>();
  test_per_channel_output_dtype_without_out_dtype<ScalarType::Half>();
}

// Per-channel dequantize on a channels-last input. Each element's expected
// value depends only on its channel, never on where it sits in memory, so this
// only passes if the kernel honors the tensor's dim order. Before the
// reduce_util.h carry-over fix this wrote past the end of the output. See
// issue #16429.
TEST(OpDequantizeOutTest, DequantizePerChannelChannelsLast) {
  et_pal_init();
  TensorFactory<ScalarType::Char> tf;
  TensorFactory<ScalarType::Double> tf_double;
  TensorFactory<ScalarType::Long> tf_long;
  TensorFactory<ScalarType::Float> tfo;

  std::vector<int8_t> logical = {
      -20, -59,  -22, -40, 127, -108, -57, 117, 24,  -103, 48,  -110,
      80,  15,   -10, -75, -77, -46,  -12, -66, 35,  -87,  -50, -80,
      12,  -127, 107, 91,  115, -54,  -6,  -6,  -41, 46,   42,  -83};
  const double s0 = 0.0016989057185128331;
  const double s1 = 0.001776964869350195;

  Tensor input = tf.channels_last_like(tf.make({2, 2, 3, 3}, logical));
  Tensor scale = tf_double.make({2}, {s0, s1});
  Tensor zero_point = tf_long.make({2}, {0, 0});

  std::vector<float> expected_logical(36);
  for (int n = 0; n < 2; ++n) {
    for (int c = 0; c < 2; ++c) {
      for (int hw = 0; hw < 9; ++hw) {
        size_t i = n * 18 + c * 9 + hw;
        expected_logical[i] = static_cast<float>(logical[i]) *
            static_cast<float>(c == 0 ? s0 : s1);
      }
    }
  }
  Tensor expected =
      tfo.channels_last_like(tfo.make({2, 2, 3, 3}, expected_logical));

  Tensor out = tfo.zeros_channels_last({2, 2, 3, 3});
  dequantize_per_channel_out(
      input,
      scale,
      zero_point,
      /*axis=*/1,
      /*quant_min=*/-128,
      /*quant_max=*/127,
      ScalarType::Char,
      optional<ScalarType>(),
      out);

  EXPECT_TENSOR_CLOSE(out, expected);
}

// The schema allows an Int zero_point tensor as well as a Long one. Reading an
// Int tensor as int64 reinterprets pairs of channels as a single value and runs
// off the end of the buffer, which silently corrupted every channel.
template <ScalarType DTYPE>
void test_per_channel_int_zero_point() {
  TensorFactory<DTYPE> tf;
  TensorFactory<ScalarType::Double> tf_double;
  TensorFactory<ScalarType::Int> tf_int;
  TensorFactory<ScalarType::Float> tfo;

  Tensor scale = tf_double.make({4}, {0.5, 0.75, 1, 2});
  Tensor zero_point = tf_int.make({4}, {30, 50, 60, 90});
  int64_t quant_min = 0;
  int64_t quant_max = 127;

  // Multi-dimensional input, channel axis 0.
  Tensor input = tf.full({4, 2}, 100);
  Tensor out = tfo.zeros({4, 2});
  Tensor expected = tfo.make({4, 2}, {35, 35, 37.5, 37.5, 40, 40, 20, 20});
  dequantize_per_channel_out(
      input,
      scale,
      zero_point,
      /*axis=*/0,
      quant_min,
      quant_max,
      DTYPE,
      optional<ScalarType>(),
      out);
  EXPECT_TENSOR_EQ(out, expected);

  // Single-dimensional input takes a separate branch in the kernel.
  input = tf.make({4}, {100, 100, 100, 100});
  out = tfo.zeros({4});
  expected = tfo.make({4}, {35, 37.5, 40, 20});
  dequantize_per_channel_out(
      input,
      scale,
      zero_point,
      /*axis=*/0,
      quant_min,
      quant_max,
      DTYPE,
      optional<ScalarType>(),
      out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST(OpDequantizeOutTest, DequantizePerChannelIntZeroPoint) {
  et_pal_init();
  test_per_channel_int_zero_point<ScalarType::Byte>();
  test_per_channel_int_zero_point<ScalarType::Char>();
  test_per_channel_int_zero_point<ScalarType::Short>();
  test_per_channel_int_zero_point<ScalarType::Int>();
}

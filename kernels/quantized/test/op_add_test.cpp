/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/NativeFunctions.h> // Declares the aten operator
#include <executorch/kernels/quantized/NativeFunctions.h> // Declares the quantized operator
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
using executorch::ET_RUNTIME_NAMESPACE::KernelRuntimeContext;
using std::optional;
using torch::executor::native::add_out;
using torch::executor::native::dequantize_per_tensor_out;
using torch::executor::native::quantize_per_tensor_out;
using torch::executor::native::quantized_add_out;

using torch::executor::testing::TensorFactory;

/// A generic smoke test that works for any dtype that supports ones() and
/// zeros().
template <executorch::aten::ScalarType DTYPE>
void test_dtype() {
  TensorFactory<ScalarType::Float> tf;

  Tensor input1 = tf.full({3, 5}, 3.5);
  Tensor input2 = tf.full({3, 5}, 3.5);
  double scale = 0.5;

  int64_t zero_point = 1;
  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<DTYPE> tfo;
  Tensor qinput1 = tfo.zeros({3, 5});
  Tensor qinput2 = tfo.zeros({3, 5});
  Tensor qoutput = tfo.zeros({3, 5});
  // 3.5 / 0.5 + 1 = 8
  quantize_per_tensor_out(
      input1,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput1);

  quantize_per_tensor_out(
      input2,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput2);

  quantized_add_out(
      qinput1,
      scale,
      zero_point,
      quant_min,
      quant_max,
      qinput2,
      scale,
      zero_point,
      quant_min,
      quant_max,
      scale,
      zero_point,
      quant_min,
      quant_max,
      qoutput);

  // can lossessly dq here so retrive the full 3.5 in operation
  // (3.5 + 3.5) / 0.5 + 1 = 15
  Tensor expected = tfo.full({3, 5}, 15.0);

  EXPECT_TENSOR_EQ(qoutput, expected);
}

TEST(OpQuantizeAddTest, AllDtypesSupported) {
  test_dtype<ScalarType::Byte>();
}

TEST(OpQuantizeAddTest, DifferentQParams) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input1 = tf.full({3, 5}, 3.5);
  Tensor input2 = tf.full({3, 5}, 3.5);
  double a_scale = 0.5;
  int64_t a_zero_point = 1;

  double b_scale = 0.25;
  int64_t b_zero_point = 2;

  double out_scale = 0.1;
  int64_t out_zero_point = 5;

  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::Byte> tfo;
  Tensor qinput1 = tfo.zeros({3, 5});
  Tensor qinput2 = tfo.zeros({3, 5});
  Tensor qoutput = tfo.zeros({3, 5});
  // 3.5 / 0.5 + 1 = 8
  quantize_per_tensor_out(
      input1,
      a_scale,
      a_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput1);

  // 3.5 / 0.25 + 2 = 16
  quantize_per_tensor_out(
      input2,
      b_scale,
      b_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput2);

  quantized_add_out(
      qinput1,
      a_scale,
      a_zero_point,
      quant_min,
      quant_max,
      qinput2,
      b_scale,
      b_zero_point,
      quant_min,
      quant_max,
      out_scale,
      out_zero_point,
      quant_min,
      quant_max,
      qoutput);

  // can lossessly dq here so retrive the full 3.5 in operation
  // (3.5 + 3.5) / 0.1 + 5 = 75
  Tensor expected = tfo.full({3, 5}, 75.0);

  EXPECT_TENSOR_EQ(qoutput, expected);
}

// Q -> DQ -> FP ADD -> Q -> DQ should be == to Q -> QADD -> DQ
TEST(OpQuantizeAddTest, ConsitencyWithReferencePattern) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input1 = tf.full({3, 5}, 3.5);
  Tensor input2 = tf.full({3, 5}, 3.5);
  Tensor dq_input1 = tf.zeros({3, 5});
  Tensor dq_input2 = tf.zeros({3, 5});
  Tensor reference_op_output = tf.zeros({3, 5});
  Tensor reference_pattern_output = tf.zeros({3, 5});
  Tensor fp_output = tf.zeros({3, 5});

  double a_scale = 0.5;
  int64_t a_zero_point = 1;

  double b_scale = 0.25;
  int64_t b_zero_point = 2;

  double out_scale = 0.1;
  int64_t out_zero_point = 5;

  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::Byte> tfo;
  Tensor qinput1 = tfo.zeros({3, 5});
  Tensor qinput2 = tfo.zeros({3, 5});
  Tensor qoutput = tfo.zeros({3, 5});

  optional<ScalarType> out_dtype = optional<ScalarType>();

  KernelRuntimeContext context{};
  // q -> qadd -> dq
  // 3.5 / 0.5 + 1 = 8
  quantize_per_tensor_out(
      input1,
      a_scale,
      a_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput1);

  // 3.5 / 0.25 + 2 = 16
  quantize_per_tensor_out(
      input2,
      b_scale,
      b_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput2);

  quantized_add_out(
      qinput1,
      a_scale,
      a_zero_point,
      quant_min,
      quant_max,
      qinput2,
      b_scale,
      b_zero_point,
      quant_min,
      quant_max,
      out_scale,
      out_zero_point,
      quant_min,
      quant_max,
      qoutput);
  dequantize_per_tensor_out(
      qoutput,
      out_scale,
      out_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      out_dtype,
      reference_op_output);

  // now get results for q -> dq -> fp add -> q -> dq
  dequantize_per_tensor_out(
      qinput1,
      a_scale,
      a_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      out_dtype,
      dq_input1);

  dequantize_per_tensor_out(
      qinput2,
      b_scale,
      b_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      out_dtype,
      dq_input2);

  add_out(context, dq_input1, dq_input2, 1.0, fp_output);
  // reuse 'qoutput' tensor as an intermediate
  quantize_per_tensor_out(
      fp_output,
      out_scale,
      out_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qoutput);

  dequantize_per_tensor_out(
      qoutput,
      out_scale,
      out_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      out_dtype,
      reference_pattern_output);

  Tensor expected = tf.full({3, 5}, 7.0);

  // Pattern and op results should both be equal to expected and each other,
  // check all cases explicitly instead of relying on transitivity
  EXPECT_TENSOR_EQ(reference_op_output, expected);
  EXPECT_TENSOR_EQ(reference_pattern_output, expected);
  EXPECT_TENSOR_EQ(reference_op_output, reference_pattern_output);
}

TEST(OpQuantizeAddTest, InvalidMinMaxDies) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input1 = tf.full({3, 5}, 3.5);
  Tensor input2 = tf.full({3, 5}, 3.5);
  double scale = 0.5;
  int64_t zero_point = 1;

  int64_t quant_min = 0;
  int64_t quant_max = 255;
  int64_t out_quant_min = -1;
  int64_t out_quant_max = 256;

  TensorFactory<ScalarType::Byte> tfo;
  Tensor qinput1 = tfo.zeros({3, 5});
  Tensor qinput2 = tfo.zeros({3, 5});
  Tensor qoutput = tfo.zeros({3, 5});
  // 3.5 / 0.5 + 1 = 8
  quantize_per_tensor_out(
      input1,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput1);

  // 3.5 / 0.25 + 2 = 16
  quantize_per_tensor_out(
      input2,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput2);

  ET_EXPECT_DEATH(
      quantized_add_out(
          qinput1,
          scale,
          zero_point,
          quant_min,
          quant_max,
          qinput2,
          scale,
          zero_point,
          quant_min,
          quant_max,
          scale,
          zero_point,
          out_quant_min,
          out_quant_max,
          qoutput),
      "");
}

TEST(OpQuantizeAddTest, TopOfRangeTest) {
  TensorFactory<ScalarType::Float> tf;

  Tensor input1 = tf.full({3, 5}, 255);
  Tensor input2 = tf.full({3, 5}, 255);
  double a_scale = 1;
  int64_t a_zero_point = 0;

  double b_scale = 1;
  int64_t b_zero_point = 0;

  double out_scale = 1;
  int64_t out_zero_point = 0;

  int64_t quant_min = 0;
  int64_t quant_max = 255;

  TensorFactory<ScalarType::Byte> tfo;
  Tensor qinput1 = tfo.zeros({3, 5});
  Tensor qinput2 = tfo.zeros({3, 5});
  Tensor qoutput = tfo.zeros({3, 5});

  quantize_per_tensor_out(
      input1,
      a_scale,
      a_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput1);

  // 3.5 / 0.25 + 2 = 16
  quantize_per_tensor_out(
      input2,
      b_scale,
      b_zero_point,
      quant_min,
      quant_max,
      ScalarType::Byte,
      qinput2);

  quantized_add_out(
      qinput1,
      a_scale,
      a_zero_point,
      quant_min,
      quant_max,
      qinput2,
      b_scale,
      b_zero_point,
      quant_min,
      quant_max,
      out_scale,
      out_zero_point,
      quant_min,
      quant_max,
      qoutput);

  Tensor expected = tfo.full({3, 5}, 255);

  EXPECT_TENSOR_EQ(qoutput, expected);
}

namespace {

struct QuantizedAddParams {
  double a_scale = 0.1;
  int64_t a_zero_point = 128;
  int64_t a_quant_min = 0;
  int64_t a_quant_max = 255;
  double b_scale = 0.1;
  int64_t b_zero_point = 128;
  int64_t b_quant_min = 0;
  int64_t b_quant_max = 255;
  double out_scale = 0.1;
  int64_t out_zero_point = 128;
  int64_t out_quant_min = 0;
  int64_t out_quant_max = 255;
};

template <typename CTYPE>
void fill_tensor(Tensor& t, CTYPE value) {
  CTYPE* data = t.mutable_data_ptr<CTYPE>();
  for (size_t i = 0; i < static_cast<size_t>(t.numel()); ++i) {
    data[i] = value;
  }
}

void run_quantized_add(
    const Tensor& a,
    const Tensor& b,
    const QuantizedAddParams& p,
    Tensor& out) {
  quantized_add_out(
      a,
      p.a_scale,
      p.a_zero_point,
      p.a_quant_min,
      p.a_quant_max,
      b,
      p.b_scale,
      p.b_zero_point,
      p.b_quant_min,
      p.b_quant_max,
      p.out_scale,
      p.out_zero_point,
      p.out_quant_min,
      p.out_quant_max,
      out);
}

} // namespace

TEST(OpQuantizeAddTest, ScaleOverflowSaturatesBeforeIntegerConversion) {
  TensorFactory<ScalarType::Byte> tfo;

  // With scale 0.1 and zero point 128 on both inputs, a + b dequantizes to
  // {14.4, 0, -15.6, 25.4}.
  Tensor qinput1 = tfo.make({4}, {200, 128, 50, 255});
  Tensor qinput2 = tfo.make({4}, {200, 128, 50, 255});
  Tensor qoutput = tfo.zeros({4});

  // Zero, underflowing-to-zero, and float-subnormal positive out_scale yield
  // +inf inv_scale (saturating nonzero sums and mapping 0 * inf (NaN) to
  // zero_point). Tiny finite 1e-30 yields inv_scale = 1e30 (saturating nonzero
  // sums past int64_t and rounding 0 * 1e30 = 0 to zero_point).
  for (const double out_scale : {0.0, 1e-46, 1e-39, 1e-30}) {
    SCOPED_TRACE(out_scale);
    fill_tensor<uint8_t>(qoutput, 42);
    QuantizedAddParams p;
    p.out_scale = out_scale;
    run_quantized_add(qinput1, qinput2, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfo.make({4}, {255, 128, 0, 255}));
  }

  // Negative zero (and -1e-46 which underflows to -0.0f) preserve the sign bit
  // via copysign(-inf) without divide-by-zero UB.
  for (const double out_scale : {-0.0, -1e-46}) {
    SCOPED_TRACE(out_scale);
    fill_tensor<uint8_t>(qoutput, 42);
    QuantizedAddParams p;
    p.out_scale = out_scale;
    run_quantized_add(qinput1, qinput2, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfo.make({4}, {0, 128, 255, 0}));
  }

  // NaN and infinite out_scale map every output to the zero point.
  for (const double out_scale :
       {std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()}) {
    SCOPED_TRACE(out_scale);
    fill_tensor<uint8_t>(qoutput, 42);
    QuantizedAddParams p;
    p.out_scale = out_scale;
    run_quantized_add(qinput1, qinput2, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfo.full({4}, 128));
  }

  // Large finite input scales overflow int64 even with a normal out_scale.
  {
    fill_tensor<uint8_t>(qoutput, 42);
    QuantizedAddParams p;
    p.a_scale = 1e20;
    p.b_scale = 1e20;
    p.out_scale = 1.0;
    run_quantized_add(qinput1, qinput2, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfo.make({4}, {255, 128, 0, 255}));
  }

  // Opposite infinite input scales yield NaN sums that map to the zero point.
  {
    fill_tensor<uint8_t>(qoutput, 42);
    QuantizedAddParams p;
    p.a_scale = std::numeric_limits<double>::infinity();
    p.b_scale = -std::numeric_limits<double>::infinity();
    run_quantized_add(qinput1, qinput2, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfo.full({4}, 128));
  }
}

TEST(OpQuantizeAddTest, OutZeroPointClampedOnNaN) {
  TensorFactory<ScalarType::Byte> tfo;
  Tensor qinput1 = tfo.make({4}, {200, 128, 50, 255});
  Tensor qinput2 = tfo.make({4}, {200, 128, 50, 255});
  Tensor qoutput = tfo.zeros({4});

  // Include values beyond int32 bounds to ensure int64 out_zero_point is not
  // truncated to the opposite sign before clamping.
  for (const int64_t zero_point : {-20LL, 300LL, 3000000000LL, -3000000000LL}) {
    SCOPED_TRACE(zero_point);
    fill_tensor<uint8_t>(qoutput, 42);
    QuantizedAddParams p;
    p.out_scale = std::numeric_limits<double>::quiet_NaN();
    p.out_zero_point = zero_point;
    p.out_quant_min = 10;
    p.out_quant_max = 240;
    run_quantized_add(qinput1, qinput2, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfo.full({4}, zero_point < 0 ? 10 : 240));
  }
}

TEST(OpQuantizeAddTest, InputZeroPointMatchesReferencePattern) {
  TensorFactory<ScalarType::Byte> tfo;
  TensorFactory<ScalarType::Float> tff;
  KernelRuntimeContext context{};

  Tensor qinput1 = tfo.full({4}, 200);
  Tensor qinput2 = tfo.full({4}, 200);
  Tensor qoutput = tfo.zeros({4});
  Tensor ref_output = tfo.zeros({4});
  Tensor dq_a = tff.zeros({4});
  Tensor dq_b = tff.zeros({4});
  Tensor fp_sum = tff.zeros({4});

  // In-range int32 input zero points match the Dq -> add -> Q reference
  // pattern via dequantize_per_tensor_out, add_out, and
  // quantize_per_tensor_out.
  for (const int64_t a_zp :
       {-100000LL, -20LL, 0LL, 128LL, 195LL, 205LL, 300LL, 100000LL}) {
    SCOPED_TRACE(a_zp);
    fill_tensor<uint8_t>(qoutput, 42);
    fill_tensor<uint8_t>(ref_output, 99);
    QuantizedAddParams p;
    p.a_zero_point = a_zp;
    run_quantized_add(qinput1, qinput2, p, qoutput);

    dequantize_per_tensor_out(
        qinput1,
        p.a_scale,
        p.a_zero_point,
        p.a_quant_min,
        p.a_quant_max,
        ScalarType::Byte,
        std::optional<ScalarType>(),
        dq_a);
    dequantize_per_tensor_out(
        qinput2,
        p.b_scale,
        p.b_zero_point,
        p.b_quant_min,
        p.b_quant_max,
        ScalarType::Byte,
        std::optional<ScalarType>(),
        dq_b);
    add_out(context, dq_a, dq_b, 1.0, fp_sum);
    quantize_per_tensor_out(
        fp_sum,
        p.out_scale,
        p.out_zero_point,
        p.out_quant_min,
        p.out_quant_max,
        ScalarType::Byte,
        ref_output);

    EXPECT_TENSOR_EQ(qoutput, ref_output);
  }
}

TEST(
    OpQuantizeAddTest,
    CharDtypeSupportsSignedRangeAndRejectsOutOfRangeBounds) {
  TensorFactory<ScalarType::Char> tfc;
  Tensor qinput1 = tfc.make({4}, {100, 0, -50, 127});
  Tensor qinput2 = tfc.make({4}, {20, 0, -50, 127});
  Tensor qoutput = tfc.zeros({4});

  QuantizedAddParams base;
  base.a_zero_point = 0;
  base.a_quant_min = -128;
  base.a_quant_max = 127;
  base.b_zero_point = 0;
  base.b_quant_min = -128;
  base.b_quant_max = 127;
  base.out_zero_point = 0;
  base.out_quant_min = -128;
  base.out_quant_max = 127;

  // Ordinary finite scale in signed Char range [-128, 127].
  {
    fill_tensor<int8_t>(qoutput, 42);
    QuantizedAddParams p = base;
    p.a_scale = 1.0;
    p.b_scale = 1.0;
    p.out_scale = 1.0;
    run_quantized_add(qinput1, qinput2, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfc.make({4}, {120, 0, -100, 127}));
  }

  // Non-finite and tiny scales saturate cleanly to [-127, 127] and [-128, 127].
  for (const int64_t qmin : {-128LL, -127LL}) {
    for (const double out_scale : {0.0, 1e-39, 1e-30}) {
      SCOPED_TRACE(qmin);
      SCOPED_TRACE(out_scale);
      fill_tensor<int8_t>(qoutput, 42);
      QuantizedAddParams p = base;
      p.a_quant_min = qmin;
      p.b_quant_min = qmin;
      p.out_quant_min = qmin;
      p.out_scale = out_scale;
      run_quantized_add(qinput1, qinput2, p, qoutput);
      EXPECT_TENSOR_EQ(
          qoutput, tfc.make({4}, {127, 0, static_cast<int8_t>(qmin), 127}));
    }
  }

  // NaN maps to the clamped zero point.
  {
    fill_tensor<int8_t>(qoutput, 42);
    QuantizedAddParams p = base;
    p.out_scale = std::numeric_limits<double>::quiet_NaN();
    p.out_zero_point = -10;
    run_quantized_add(qinput1, qinput2, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfc.full({4}, -10));
  }

  // Bounds outside [-128, 127] and inverted in-range bounds (quant_min >
  // quant_max) are rejected independently for a, b, and out.
  {
    QuantizedAddParams p = base;
    p.out_quant_max = 128;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p = base;
    p.out_quant_min = -129;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p = base;
    p.out_quant_min = 10;
    p.out_quant_max = 9;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p = base;
    p.a_quant_max = 128;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p = base;
    p.a_quant_min = -129;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p = base;
    p.a_quant_min = 10;
    p.a_quant_max = 9;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p = base;
    p.b_quant_max = 128;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p = base;
    p.b_quant_min = -129;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p = base;
    p.b_quant_min = 10;
    p.b_quant_max = 9;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
}

TEST(OpQuantizeAddTest, ByteDtypeRejectsOutOfRangeAndInvertedQuantBounds) {
  TensorFactory<ScalarType::Byte> tfo;
  Tensor qinput1 = tfo.make({4}, {200, 128, 50, 255});
  Tensor qinput2 = tfo.make({4}, {200, 128, 50, 255});
  Tensor qoutput = tfo.zeros({4});

  // Isolate lower-bound (< 0), upper-bound (> 255), and ordering
  // (quant_min > quant_max) conjuncts for out, a, and b.
  {
    QuantizedAddParams p;
    p.out_quant_min = -1;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p;
    p.out_quant_max = 256;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p;
    p.out_quant_min = 10;
    p.out_quant_max = 9;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p;
    p.a_quant_min = -1;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p;
    p.a_quant_max = 256;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p;
    p.a_quant_min = 10;
    p.a_quant_max = 9;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p;
    p.b_quant_min = -1;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p;
    p.b_quant_max = 256;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
  {
    QuantizedAddParams p;
    p.b_quant_min = 10;
    p.b_quant_max = 9;
    ET_EXPECT_DEATH(run_quantized_add(qinput1, qinput2, p, qoutput), "");
  }
}

TEST(OpQuantizeAddTest, LongDtypeDequantizeExtremeValuesDoNotOverflow) {
  TensorFactory<ScalarType::Long> tfl;
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  Tensor qinput1 = tfl.make({3}, {kMin, 1, kMax});
  Tensor qinput2 = tfl.make({3}, {kMin, 1, kMax});
  Tensor qoutput = tfl.zeros({3});

  {
    fill_tensor<int64_t>(qoutput, 42);
    QuantizedAddParams p;
    p.a_zero_point = 1;
    p.b_zero_point = 1;
    run_quantized_add(qinput1, qinput2, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfl.make({3}, {0, 128, 255}));
  }

  Tensor qinput3 = tfl.make({3}, {kMin, -1, kMax});
  Tensor qinput4 = tfl.make({3}, {kMin, -1, kMax});
  {
    fill_tensor<int64_t>(qoutput, 42);
    QuantizedAddParams p;
    p.a_zero_point = -1;
    p.b_zero_point = -1;
    run_quantized_add(qinput3, qinput4, p, qoutput);
    EXPECT_TENSOR_EQ(qoutput, tfl.make({3}, {0, 128, 255}));
  }
}

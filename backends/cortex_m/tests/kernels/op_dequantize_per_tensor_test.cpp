/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cortex_m/ops/NativeFunctions.h> // Declares the operator
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <gtest/gtest.h>

namespace {

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::runtime::KernelRuntimeContext;
using torch::executor::testing::TensorFactory;

// Test op
using cortex_m::native::dequantize_per_tensor_out;

void test_dtype_int8() {
  TensorFactory<ScalarType::Char> tf;

  Tensor input = tf.full({3, 5}, 4);
  double scale = 0.5;

  int64_t zero_point = 108;
  int64_t quant_min = -128;
  int64_t quant_max = 127;

  TensorFactory<ScalarType::Float> tfo;
  Tensor out = tfo.zeros({3, 5});
  // (4 - 108) * 0.5 = -52
  Tensor expected = tfo.full({3, 5}, -52.0);

  KernelRuntimeContext ctx;
  dequantize_per_tensor_out(
      ctx,
      input,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Char,
      out);

  EXPECT_TENSOR_EQ(out, expected);
}

void test_dtype_int16() {
  TensorFactory<ScalarType::Short> tf;

  // Shape sized to exercise the MVE int16 path (8-element chunks via
  // vldrhq_gather_shifted_offset_s16 + vmovlbq/vmovltq deinterleave).
  Tensor input = tf.full({4, 4}, 4);
  double scale = 0.5;

  int64_t zero_point = 1000;
  int64_t quant_min = -32768;
  int64_t quant_max = 32767;

  TensorFactory<ScalarType::Float> tfo;
  Tensor out = tfo.zeros({4, 4});
  // (4 - 1000) * 0.5 = -498
  Tensor expected = tfo.full({4, 4}, -498.0);

  KernelRuntimeContext ctx;
  dequantize_per_tensor_out(
      ctx,
      input,
      scale,
      zero_point,
      quant_min,
      quant_max,
      ScalarType::Short,
      out);

  EXPECT_TENSOR_EQ(out, expected);
}

// cppcheck-suppress syntaxError
TEST(OpDequantizeOutTest, AllDtypesSupported) {
  test_dtype_int8();
  test_dtype_int16();
}

// cppcheck-suppress syntaxError
TEST(OpDequantizeOutTest, WidensBeforeSubtractingInt16ZeroPoint) {
  TensorFactory<ScalarType::Short> ints;
  TensorFactory<ScalarType::Float> floats;
  auto input = ints.make({3}, {-32768, 0, 32767});
  auto out = floats.zeros({3});
  KernelRuntimeContext ctx;
  dequantize_per_tensor_out(
      ctx, input, 0.5, -32768, -32768, 32767, ScalarType::Short, out);
  ASSERT_EQ(ctx.failure_state(), executorch::runtime::Error::Ok);
  EXPECT_TENSOR_EQ(out, floats.make({3}, {0.0f, 16384.0f, 32767.5f}));
}

} // namespace

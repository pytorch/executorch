/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/test/FunctionHeaderWrapper.h> // Declares the operator
#include <executorch/kernels/test/TestUtil.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <executorch/runtime/platform/runtime.h>

#include <gtest/gtest.h>

using namespace ::testing;
using executorch::aten::IntArrayRef;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

Tensor& op_flip_out(const Tensor& input, IntArrayRef dims, Tensor& out) {
  executorch::ET_RUNTIME_NAMESPACE::KernelRuntimeContext context{};
  return torch::executor::aten::flip_outf(context, input, dims, out);
}

class OpFlipOutTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Since these tests cause ET_LOG to be called, the PAL must be initialized
    // first.
    torch::executor::runtime_init();
  }

  template <ScalarType DTYPE>
  void test_1d_dtype() {
    TensorFactory<DTYPE> tf;

    Tensor input = tf.make({4, 1, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    int64_t dims_data[1] = {-1};
    IntArrayRef dims = IntArrayRef(dims_data, 1);
    Tensor out = tf.zeros({4, 1, 3});
    Tensor out_expected =
        tf.make({4, 1, 3}, {3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10});
    op_flip_out(input, dims, out);
    EXPECT_TENSOR_CLOSE(out, out_expected);
  }
};

TEST_F(OpFlipOutTest, SmokeTest1Dim) {
#define TEST_ENTRY(ctype, dtype) test_1d_dtype<ScalarType::dtype>();
  ET_FORALL_REALHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpFlipOutTest, SmokeTest2Dims) {
  TensorFactory<ScalarType::Float> tfFloat;

  Tensor input =
      tfFloat.make({4, 1, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  int64_t dims_data[2] = {-1, 0};
  IntArrayRef dims = IntArrayRef(dims_data, 2);
  Tensor out = tfFloat.zeros({4, 1, 3});
  Tensor out_expected =
      tfFloat.make({4, 1, 3}, {12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1});
  op_flip_out(input, dims, out);
  EXPECT_TENSOR_CLOSE(out, out_expected);
}

// Flips a [2, 2, 2, 3] tensor in every combination of a contiguous and a
// channels-last input and output.
template <ScalarType DTYPE>
void test_flip_across_dim_orders() {
  TensorFactory<DTYPE> tf;
  Tensor input =
      tf.make({2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                             12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  Tensor expected =
      tf.make({2, 2, 2, 3}, {8,  7,  6,  11, 10, 9,  2,  1,  0,  5,  4,  3,
                             20, 19, 18, 23, 22, 21, 14, 13, 12, 17, 16, 15});
  int64_t dims_data[2] = {1, 3};
  IntArrayRef dims(dims_data, 2);

  for (const bool in_cl : {false, true}) {
    for (const bool out_cl : {false, true}) {
      Tensor out = out_cl ? tf.zeros_channels_last({2, 2, 2, 3})
                          : tf.zeros({2, 2, 2, 3});
      op_flip_out(in_cl ? tf.channels_last_like(input) : input, dims, out);
      EXPECT_TENSOR_EQ(
          out, out_cl ? tf.channels_last_like(expected) : expected);
    }
  }
}

TEST_F(OpFlipOutTest, ChannelsLastAndMixedDimOrders) {
  // An out in another dim order is written as bytes, so cover each size.
  test_flip_across_dim_orders<ScalarType::Byte>();
  test_flip_across_dim_orders<ScalarType::Short>();
  test_flip_across_dim_orders<ScalarType::Float>();
  test_flip_across_dim_orders<ScalarType::Double>();
}

#ifndef USE_ATEN_LIB
TEST_F(OpFlipOutTest, TensorsWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Float> tf;
  // A tensor without strides is read and written through its dim order:
  // here a channels-last input into a default-dim-order output, both without
  // strides, and a strided input into a channels-last output without strides.
  TensorImpl::SizesType sizes[4] = {2, 2, 2, 3};
  TensorImpl::DimOrderType channels_last[4] = {0, 2, 3, 1};
  Tensor input =
      tf.make({2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                             12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  int64_t dims_data[2] = {1, 3};
  IntArrayRef dims(dims_data, 2);
  Tensor expected =
      tf.make({2, 2, 2, 3}, {8,  7,  6,  11, 10, 9,  2,  1,  0,  5,  4,  3,
                             20, 19, 18, 23, 22, 21, 14, 13, 12, 17, 16, 15});

  Tensor cl_input = tf.channels_last_like(input);
  std::vector<float> in_data(
      cl_input.const_data_ptr<float>(), cl_input.const_data_ptr<float>() + 24);
  TensorImpl in_impl(
      ScalarType::Float, 4, sizes, in_data.data(), channels_last);
  std::vector<float> out_data(24);
  TensorImpl out_impl(ScalarType::Float, 4, sizes, out_data.data());
  Tensor in_without_strides(&in_impl);
  Tensor out_without_strides(&out_impl);
  op_flip_out(in_without_strides, dims, out_without_strides);
  EXPECT_EQ(
      out_data,
      std::vector<float>(
          expected.const_data_ptr<float>(),
          expected.const_data_ptr<float>() + 24));

  std::vector<float> cl_out_data(24);
  TensorImpl cl_out_impl(
      ScalarType::Float, 4, sizes, cl_out_data.data(), channels_last);
  Tensor cl_out_without_strides(&cl_out_impl);
  op_flip_out(input, dims, cl_out_without_strides);
  Tensor cl_expected = tf.channels_last_like(expected);
  EXPECT_EQ(
      cl_out_data,
      std::vector<float>(
          cl_expected.const_data_ptr<float>(),
          cl_expected.const_data_ptr<float>() + 24));
}
#endif

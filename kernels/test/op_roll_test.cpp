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
using executorch::aten::ArrayRef;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

Tensor& op_roll_out(
    const Tensor& input,
    ArrayRef<int64_t> shifts,
    ArrayRef<int64_t> dims,
    Tensor& out) {
  executorch::ET_RUNTIME_NAMESPACE::KernelRuntimeContext context{};
  return torch::executor::aten::roll_outf(context, input, shifts, dims, out);
}

class OpRollOutTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Since these tests cause ET_LOG to be called, the PAL must be initialized
    // first.
    torch::executor::runtime_init();
  }

  template <ScalarType DTYPE>
  void test_dtype() {
    TensorFactory<DTYPE> tf;

    Tensor input = tf.make({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
    int64_t shifts_data[2] = {2, 1};
    ArrayRef<int64_t> shifts = ArrayRef<int64_t>(shifts_data, 2);
    int64_t dims_data[2] = {0, 1};
    ArrayRef<int64_t> dims = ArrayRef<int64_t>(dims_data, 2);
    Tensor out = tf.zeros({4, 2});
    Tensor out_expected = tf.make({4, 2}, {6, 5, 8, 7, 2, 1, 4, 3});
    op_roll_out(input, shifts, dims, out);
    EXPECT_TENSOR_CLOSE(out, out_expected);
  }
};

TEST_F(OpRollOutTest, SmokeTest) {
#define TEST_ENTRY(ctype, dtype) test_dtype<ScalarType::dtype>();
  ET_FORALL_REALHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpRollOutTest, BoolTensor) {
  TensorFactory<ScalarType::Bool> tf;

  Tensor input =
      tf.make({4, 2}, {true, false, false, true, true, true, false, false});
  int64_t shifts_data[2] = {2, 1};
  ArrayRef<int64_t> shifts = ArrayRef<int64_t>(shifts_data, 2);
  int64_t dims_data[2] = {0, 1};
  ArrayRef<int64_t> dims = ArrayRef<int64_t>(dims_data, 2);
  Tensor out = tf.zeros({4, 2});
  Tensor out_expected =
      tf.make({4, 2}, {true, true, false, false, false, true, true, false});

  op_roll_out(input, shifts, dims, out);
  EXPECT_TENSOR_EQ(out, out_expected);
}

// Rolls a [2, 2, 2, 3] tensor in every combination of a contiguous and a
// channels-last input and output.
template <ScalarType DTYPE>
void test_roll_across_dim_orders() {
  TensorFactory<DTYPE> tf;
  Tensor input =
      tf.make({2, 2, 2, 3}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                             12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  Tensor expected =
      tf.make({2, 2, 2, 3}, {7,  8,  6,  10, 11, 9,  1,  2,  0,  4,  5,  3,
                             19, 20, 18, 22, 23, 21, 13, 14, 12, 16, 17, 15});
  const std::vector<int64_t> shifts = {1, 2};
  const std::vector<int64_t> dims = {1, 3};

  for (const bool in_cl : {false, true}) {
    for (const bool out_cl : {false, true}) {
      Tensor out = out_cl ? tf.zeros_channels_last({2, 2, 2, 3})
                          : tf.zeros({2, 2, 2, 3});
      op_roll_out(
          in_cl ? tf.channels_last_like(input) : input,
          ArrayRef<int64_t>(shifts.data(), shifts.size()),
          ArrayRef<int64_t>(dims.data(), dims.size()),
          out);
      EXPECT_TENSOR_EQ(
          out, out_cl ? tf.channels_last_like(expected) : expected);
    }
  }
}

TEST_F(OpRollOutTest, ChannelsLastAndMixedDimOrders) {
  // An out in another dim order is written as bytes, so cover each size.
  test_roll_across_dim_orders<ScalarType::Byte>();
  test_roll_across_dim_orders<ScalarType::Short>();
  test_roll_across_dim_orders<ScalarType::Float>();
  test_roll_across_dim_orders<ScalarType::Double>();
}

TEST_F(OpRollOutTest, ShiftsWrapAroundInEveryDimOrder) {
  TensorFactory<ScalarType::Int> tf;
  Tensor input =
      tf.make({2, 3, 1, 4}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                             12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23});
  // Negative shifts and shifts beyond the size of the dim; shifts by a
  // multiple of the size, which move nothing; a dim that is given twice, a
  // negative dim and a dim of size 1; and a single shift of the first dim.
  const std::vector<int64_t> shifts[4] = {
      {1, -1, 6}, {2, 3, 8}, {1, 1, -1, 5}, {-3}};
  const std::vector<int64_t> dims[4] = {
      {0, 1, 3}, {0, 1, 3}, {1, 1, -1, 2}, {0}};
  const Tensor expected[4] = {
      tf.make({2, 3, 1, 4}, {18, 19, 16, 17, 22, 23, 20, 21, 14, 15, 12, 13,
                             6,  7,  4,  5,  10, 11, 8,  9,  2,  3,  0,  1}),
      tf.make({2, 3, 1, 4}, {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                             12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}),
      tf.make({2, 3, 1, 4}, {5,  6,  7,  4,  9,  10, 11, 8,  1,  2,  3,  0,
                             17, 18, 19, 16, 21, 22, 23, 20, 13, 14, 15, 12}),
      tf.make({2, 3, 1, 4}, {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                             0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11})};

  for (int i = 0; i < 4; ++i) {
    for (const bool in_cl : {false, true}) {
      for (const bool out_cl : {false, true}) {
        Tensor out = out_cl ? tf.zeros_channels_last({2, 3, 1, 4})
                            : tf.zeros({2, 3, 1, 4});
        op_roll_out(
            in_cl ? tf.channels_last_like(input) : input,
            ArrayRef<int64_t>(shifts[i].data(), shifts[i].size()),
            ArrayRef<int64_t>(dims[i].data(), dims[i].size()),
            out);
        EXPECT_TENSOR_EQ(
            out, out_cl ? tf.channels_last_like(expected[i]) : expected[i]);
      }
    }
  }
}

#ifndef USE_ATEN_LIB
TEST_F(OpRollOutTest, TensorsWithoutStrides) {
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
  Tensor expected =
      tf.make({2, 2, 2, 3}, {7,  8,  6,  10, 11, 9,  1,  2,  0,  4,  5,  3,
                             19, 20, 18, 22, 23, 21, 13, 14, 12, 16, 17, 15});
  const std::vector<int64_t> shifts = {1, 2};
  const std::vector<int64_t> dims = {1, 3};

  Tensor cl_input = tf.channels_last_like(input);
  std::vector<float> in_data(
      cl_input.const_data_ptr<float>(), cl_input.const_data_ptr<float>() + 24);
  TensorImpl in_impl(
      ScalarType::Float, 4, sizes, in_data.data(), channels_last);
  std::vector<float> out_data(24);
  TensorImpl out_impl(ScalarType::Float, 4, sizes, out_data.data());
  Tensor in_without_strides(&in_impl);
  Tensor out_without_strides(&out_impl);
  op_roll_out(
      in_without_strides,
      ArrayRef<int64_t>(shifts.data(), shifts.size()),
      ArrayRef<int64_t>(dims.data(), dims.size()),
      out_without_strides);
  EXPECT_EQ(
      out_data,
      std::vector<float>(
          expected.const_data_ptr<float>(),
          expected.const_data_ptr<float>() + 24));

  std::vector<float> cl_out_data(24);
  TensorImpl cl_out_impl(
      ScalarType::Float, 4, sizes, cl_out_data.data(), channels_last);
  Tensor cl_out_without_strides(&cl_out_impl);
  op_roll_out(
      input,
      ArrayRef<int64_t>(shifts.data(), shifts.size()),
      ArrayRef<int64_t>(dims.data(), dims.size()),
      cl_out_without_strides);
  Tensor cl_expected = tf.channels_last_like(expected);
  EXPECT_EQ(
      cl_out_data,
      std::vector<float>(
          cl_expected.const_data_ptr<float>(),
          cl_expected.const_data_ptr<float>() + 24));
}
#endif

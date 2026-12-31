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

#include <gtest/gtest.h>

using namespace ::testing;
using executorch::aten::ArrayRef;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

Tensor& op_replication_pad1d_out(
    const Tensor& input,
    ArrayRef<int64_t> padding,
    Tensor& out) {
  executorch::ET_RUNTIME_NAMESPACE::KernelRuntimeContext context{};
  return torch::executor::aten::replication_pad1d_outf(
      context, input, padding, out);
}

class OpReplicationPad1DOutTest : public OperatorTest {
 protected:
  void test_empty_dim_dies(
      const std::vector<int32_t>& in_sizes,
      const std::vector<int32_t>& out_sizes) {
    TensorFactory<ScalarType::Float> tf;
    int64_t padding_data[2] = {1, 1};
    ArrayRef<int64_t> padding = ArrayRef<int64_t>(padding_data, 2);
    Tensor in = tf.zeros(in_sizes);
    Tensor out = tf.zeros(out_sizes);
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        torch::executor::aten::replication_pad1d_outf(
            context_, in, padding, out));
  }
};

TEST_F(OpReplicationPad1DOutTest, SmokeTest) {
  TensorFactory<ScalarType::Float> tfFloat;

  Tensor self = tfFloat.make({2, 3}, {0, 1, 2, 3, 4, 5});
  int64_t padding_data[2] = {1, 2};
  ArrayRef<int64_t> padding = ArrayRef<int64_t>(padding_data, 2);
  Tensor out = tfFloat.zeros({2, 6});
  Tensor out_expected =
      tfFloat.make({2, 6}, {0, 0, 1, 2, 2, 2, 3, 3, 4, 5, 5, 5});
  op_replication_pad1d_out(self, padding, out);
  EXPECT_TENSOR_CLOSE(out, out_expected);
}

TEST_F(OpReplicationPad1DOutTest, SmokeTestNegLeftPad) {
  TensorFactory<ScalarType::Float> tfFloat;

  Tensor self = tfFloat.make({2, 3}, {0, 1, 2, 3, 4, 5});
  int64_t padding_data[2] = {-1, 1};
  ArrayRef<int64_t> padding = ArrayRef<int64_t>(padding_data, 2);
  Tensor out = tfFloat.zeros({2, 3});
  Tensor out_expected = tfFloat.make({2, 3}, {1, 2, 2, 4, 5, 5});
  op_replication_pad1d_out(self, padding, out);
  EXPECT_TENSOR_CLOSE(out, out_expected);
}

TEST_F(OpReplicationPad1DOutTest, SmokeTestNegRightPad) {
  TensorFactory<ScalarType::Float> tfFloat;

  Tensor self = tfFloat.make({2, 3}, {0, 1, 2, 3, 4, 5});
  int64_t padding_data[2] = {3, -5};
  ArrayRef<int64_t> padding = ArrayRef<int64_t>(padding_data, 2);
  Tensor out = tfFloat.zeros({2, 1});
  Tensor out_expected = tfFloat.make({2, 1}, {0, 3});
  op_replication_pad1d_out(self, padding, out);
  EXPECT_TENSOR_CLOSE(out, out_expected);
}

TEST_F(OpReplicationPad1DOutTest, EmptyWidthDies) {
  test_empty_dim_dies({1, 2, 0}, {1, 2, 2});
}

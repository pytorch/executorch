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
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#include <gtest/gtest.h>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpMaskedScatterOutTest : public OperatorTest {
 protected:
  Tensor& op_masked_scatter_out(
      const Tensor& in,
      const Tensor& mask,
      const Tensor& src,
      Tensor& out) {
    return torch::executor::aten::masked_scatter_outf(
        context_, in, mask, src, out);
  }
};

TEST_F(OpMaskedScatterOutTest, SmokeTest) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.make({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor mask = tfBool.make({2, 3}, {true, false, false, true, false, true});
  Tensor src = tf.make({3}, {10, 20, 30});

  Tensor out = tf.zeros({2, 3});

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, tf.make({2, 3}, {10, 2, 3, 20, 5, 30}));
}

TEST_F(OpMaskedScatterOutTest, BroadcastInput) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.make({3}, {1, 2, 3});
  Tensor mask = tfBool.make({2, 3}, {true, false, false, true, false, true});
  Tensor src = tf.make({3}, {10, 20, 30});

  Tensor out = tf.zeros({2, 3});

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, tf.make({2, 3}, {10, 2, 3, 20, 2, 30}));
}

TEST_F(OpMaskedScatterOutTest, BroadcastMask) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.make({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor mask = tfBool.make({3}, {false, true, false});
  Tensor src = tf.make({2}, {10, 20});

  Tensor out = tf.zeros({2, 3});

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, tf.make({2, 3}, {1, 10, 3, 4, 20, 6}));
}

TEST_F(OpMaskedScatterOutTest, SrcWithMoreElements) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.make({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor mask = tfBool.make({2, 3}, {true, false, false, true, false, true});
  Tensor src = tf.make({4}, {10, 20, 30, 40});

  Tensor out = tf.zeros({2, 3});

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, tf.make({2, 3}, {10, 2, 3, 20, 5, 30}));
}

TEST_F(OpMaskedScatterOutTest, SrcWithLessElementsFails) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.make({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor mask = tfBool.make({2, 3}, {true, false, false, true, false, true});
  Tensor src = tf.make({2}, {10, 20});

  Tensor out = tf.zeros({2, 3});

  ET_EXPECT_KERNEL_FAILURE(context_, op_masked_scatter_out(in, mask, src, out));
}

TEST_F(OpMaskedScatterOutTest, EmptyMask) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.make({2, 1}, {100, 200});
  Tensor mask = tfBool.make({2, 0}, {});
  Tensor src = tf.make({4}, {10, 20, 30, 40});

  Tensor out = tf.zeros({2, 0});

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, tf.make({2, 0}, {}));
}

TEST_F(OpMaskedScatterOutTest, EmptySrc) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.make({2, 1}, {100, 200});
  Tensor mask = tfBool.make({2, 1}, {false, false});
  Tensor src = tf.make({0}, {});

  Tensor out = tf.zeros({2, 1});

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, tf.make({2, 1}, {100, 200}));
}

TEST_F(OpMaskedScatterOutTest, EmptyMaskAndSrc) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.make({2, 1}, {100, 200});
  Tensor mask = tfBool.make({0}, {});
  Tensor src = tf.make({0}, {});

  Tensor out = tf.zeros({2, 0});

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, tf.make({2, 0}, {}));
}

TEST_F(OpMaskedScatterOutTest, ChannelsLastBroadcastMask) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in =
      tf.channels_last_like(tf.make({1, 2, 2, 2}, {1, 2, 2, 4, 2, 4, 4, 8}));
  Tensor mask = tfBool.channels_last_like(
      tfBool.make({1, 1, 2, 2}, {false, true, true, false}));
  Tensor src = tf.make({4}, {2, 2, 4, 4});
  Tensor out = tf.zeros_channels_last({1, 2, 2, 2});

  Tensor expected =
      tf.channels_last_like(tf.make({1, 2, 2, 2}, {1, 2, 2, 4, 2, 4, 4, 8}));

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST_F(OpMaskedScatterOutTest, ChannelsLastBroadcastMaskDistinctValues) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in =
      tf.channels_last_like(tf.make({1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}));
  Tensor mask = tfBool.channels_last_like(
      tfBool.make({1, 1, 2, 2}, {false, true, true, false}));
  Tensor src = tf.make({4}, {10, 20, 30, 40});
  Tensor out = tf.zeros_channels_last({1, 2, 2, 2});

  Tensor expected = tf.channels_last_like(
      tf.make({1, 2, 2, 2}, {1, 10, 20, 4, 5, 30, 40, 8}));

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, expected);
}

TEST_F(OpMaskedScatterOutTest, ChannelsLastSrc) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.zeros({1, 2, 2, 2});
  Tensor mask = tfBool.make(
      {1, 2, 2, 2}, {true, true, false, true, true, false, true, true});
  Tensor src =
      tf.channels_last_like(tf.make({1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}));
  Tensor out = tf.zeros({1, 2, 2, 2});

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, tf.make({1, 2, 2, 2}, {1, 2, 0, 3, 4, 0, 5, 6}));
}

TEST_F(OpMaskedScatterOutTest, TransposedSrc) {
  TensorFactory<ScalarType::Int> tf;
  TensorFactory<ScalarType::Bool> tfBool;

  Tensor in = tf.zeros({2, 3});
  Tensor mask = tfBool.make({2, 3}, {true, true, true, true, true, true});
  // {{1, 2, 3}, {4, 5, 6}} stored column by column.
  Tensor src = tf.make_with_dimorder({2, 3}, {1, 4, 2, 5, 3, 6}, {1, 0});
  Tensor out = tf.zeros({2, 3});

  op_masked_scatter_out(in, mask, src, out);
  EXPECT_TENSOR_EQ(out, tf.make({2, 3}, {1, 2, 3, 4, 5, 6}));
}

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <executorch/kernels/test/TestUtil.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#include <executorch/backends/cadence/generic/operators/op_sdpa_bitwise_causal_mask_gen.h>

namespace impl {
namespace generic {
namespace native {
namespace {

using ::executorch::aten::ScalarType;
using ::executorch::aten::Tensor;
using ::executorch::runtime::testing::TensorFactory;

// Expected values are aot/ref_implementations.py's. Each row packs key_length
// bits LSB first, 8 keys per byte; a set bit masks a key, so position p leaves
// keys 0..p visible.
class GenericSdpaBitwiseCausalMaskGenTest : public OperatorTest {
 protected:
  TensorFactory<ScalarType::Byte> tf_byte_;
  TensorFactory<ScalarType::Int> tf_int_;
  TensorFactory<ScalarType::Long> tf_long_;
};

// Position 20 is past the 16 keys, so its row shows them all.
TEST_F(GenericSdpaBitwiseCausalMaskGenTest, Int32Positions) {
  Tensor out = tf_byte_.zeros({4, 2});

  sdpa_bitwise_causal_mask_gen_out(
      context_, tf_int_.make({4}, {0, 3, 9, 20}), 16, out);

  EXPECT_TENSOR_EQ(
      out, tf_byte_.make({4, 2}, {254, 255, 240, 255, 0, 252, 0, 0}));
}

// Positions 7 and 8 straddle the byte boundary.
TEST_F(GenericSdpaBitwiseCausalMaskGenTest, Int64Positions) {
  Tensor out = tf_byte_.zeros({2, 2});

  sdpa_bitwise_causal_mask_gen_out(
      context_, tf_long_.make({2}, {7, 8}), 16, out);

  EXPECT_TENSOR_EQ(out, tf_byte_.make({2, 2}, {0, 255, 0, 254}));
}

// 48-key rows: position 33 ends in a partial byte mid-row.
TEST_F(GenericSdpaBitwiseCausalMaskGenTest, RowsWiderThanAWord) {
  Tensor out = tf_byte_.zeros({3, 6});

  sdpa_bitwise_causal_mask_gen_out(
      context_, tf_int_.make({3}, {5, 33, 47}), 48, out);

  EXPECT_TENSOR_EQ(
      out,
      tf_byte_.make(
          {3, 6},
          {192,
           255,
           255,
           255,
           255,
           255,
           0,
           0,
           0,
           0,
           252,
           255,
           0,
           0,
           0,
           0,
           0,
           0}));
}

TEST_F(GenericSdpaBitwiseCausalMaskGenTest, RejectsKeyLengthNotAMultipleOf8) {
  Tensor out = tf_byte_.zeros({1, 2});

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      sdpa_bitwise_causal_mask_gen_out(
          context_, tf_int_.make({1}, {0}), 12, out));
}

TEST_F(GenericSdpaBitwiseCausalMaskGenTest, RejectsANegativePosition) {
  Tensor out = tf_byte_.zeros({2, 2});

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      sdpa_bitwise_causal_mask_gen_out(
          context_, tf_int_.make({2}, {1, -1}), 16, out));
}

// The largest position 9 rounds up to the 16-key block: the first two bytes
// of each row are written and the third keeps its sentinel.
TEST_F(GenericSdpaBitwiseCausalMaskGenTest, BoundedLeavesKeysPastTheBlock) {
  Tensor out = tf_byte_.full({3, 3}, 7);

  sdpa_bitwise_causal_mask_gen_bounded_out(
      context_, tf_int_.make({3}, {0, 3, 9}), 24, 16, out);

  EXPECT_TENSOR_EQ(
      out, tf_byte_.make({3, 3}, {254, 255, 7, 240, 255, 7, 0, 252, 7}));
}

// A block covering the whole key length writes every byte.
TEST_F(GenericSdpaBitwiseCausalMaskGenTest, BoundedClampsToTheKeyLength) {
  Tensor out = tf_byte_.full({2, 2}, 7);

  sdpa_bitwise_causal_mask_gen_bounded_out(
      context_, tf_long_.make({2}, {7, 8}), 16, 64, out);

  EXPECT_TENSOR_EQ(out, tf_byte_.make({2, 2}, {0, 255, 0, 254}));
}

// The largest position 16 starts the second 16-key block, which the row at
// position 16 reads: 32 keys are written and the last two bytes keep their
// sentinel.
TEST_F(GenericSdpaBitwiseCausalMaskGenTest, BoundedPositionOnABlockMultiple) {
  Tensor out = tf_byte_.full({2, 6}, 7);

  sdpa_bitwise_causal_mask_gen_bounded_out(
      context_, tf_int_.make({2}, {0, 16}), 48, 16, out);

  EXPECT_TENSOR_EQ(
      out,
      tf_byte_.make({2, 6}, {254, 255, 255, 255, 7, 7, 0, 0, 254, 255, 7, 7}));
}

// A position far past the key length writes every byte instead of overflowing
// the rounding.
TEST_F(GenericSdpaBitwiseCausalMaskGenTest, BoundedLargestInt64Position) {
  Tensor out = tf_byte_.full({1, 2}, 7);

  sdpa_bitwise_causal_mask_gen_bounded_out(
      context_, tf_long_.make({1}, {INT64_MAX}), 16, 64, out);

  EXPECT_TENSOR_EQ(out, tf_byte_.make({1, 2}, {0, 0}));
}

TEST_F(GenericSdpaBitwiseCausalMaskGenTest, BoundedRejectsANonPositiveBlock) {
  Tensor out = tf_byte_.zeros({1, 2});

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      sdpa_bitwise_causal_mask_gen_bounded_out(
          context_, tf_int_.make({1}, {0}), 16, 0, out));
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      sdpa_bitwise_causal_mask_gen_bounded_out(
          context_, tf_int_.make({1}, {0}), 16, -8, out));
}

TEST_F(
    GenericSdpaBitwiseCausalMaskGenTest,
    BoundedRejectsABlockNotAMultipleOf8) {
  Tensor out = tf_byte_.zeros({1, 2});

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      sdpa_bitwise_causal_mask_gen_bounded_out(
          context_, tf_int_.make({1}, {0}), 16, 12, out));
}

} // namespace
} // namespace native
} // namespace generic
} // namespace impl

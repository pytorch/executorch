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
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpNarrowCopyOutTest : public OperatorTest {
 protected:
  Tensor& op_narrow_copy_out(
      const Tensor& in,
      int64_t dim,
      int64_t start,
      int64_t length,
      Tensor& out) {
    return torch::executor::aten::narrow_copy_outf(
        context_, in, dim, start, length, out);
  }

  template <class CTYPE, executorch::aten::ScalarType DTYPE>
  void test_dtype() {
    TensorFactory<DTYPE> tf;

    // clang-format off
    Tensor input = tf.make(
      /*sizes=*/{3, 4},
      /*data=*/{
        1,   2,   3,   4, // [0, :]
        5,   6,   7,   8, // [1, :]
        9,  10,  11,  12, // [2, :]
      });
  
    Tensor expected = tf.make(
      /*sizes=*/{2, 4},
      /*data=*/{
        1,   2,   3,   4, // [0, :]
        5,   6,   7,   8, // [1, :]
      });
    // clang-format on

    Tensor out = tf.zeros({2, 4});
    Tensor ret =
        op_narrow_copy_out(input, /*dim=*/0, /*start=*/0, /*length=*/2, out);

    EXPECT_TENSOR_EQ(out, ret);
    EXPECT_TENSOR_EQ(out, expected);
  }
};

TEST_F(OpNarrowCopyOutTest, AllDtypesSupported) {
#define TEST_ENTRY(ctype, dtype) test_dtype<ctype, ScalarType::dtype>();
  ET_FORALL_REAL_TYPES_AND(Bool, TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpNarrowCopyOutTest, NegativeDimSupported) {
  TensorFactory<ScalarType::Int> tf;

  Tensor input = tf.make({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor out = tf.zeros({2, 2});
  Tensor expected = tf.make({2, 2}, {2, 3, 5, 6});

  Tensor ret =
      op_narrow_copy_out(input, /*dim=*/-1, /*start=*/1, /*length=*/2, out);

  EXPECT_TENSOR_EQ(ret, out);
  EXPECT_TENSOR_EQ(ret, expected);
}

TEST_F(OpNarrowCopyOutTest, EmptyInputSupported) {
  TensorFactory<ScalarType::Int> tf;

  Tensor input = tf.ones({1, 0, 1});
  Tensor out = tf.zeros({1, 0, 1});

  Tensor expect = tf.ones({1, 0, 1});

  Tensor ret =
      op_narrow_copy_out(input, /*dim=*/0, /*start=*/0, /*length=*/1, out);
  EXPECT_TENSOR_EQ(ret, out);
  EXPECT_TENSOR_EQ(ret, expect);

  ret = op_narrow_copy_out(input, /*dim=*/1, /*start=*/0, /*length=*/0, out);
  EXPECT_TENSOR_EQ(ret, out);
  EXPECT_TENSOR_EQ(ret, expect);

  ret = op_narrow_copy_out(input, /*dim=*/2, /*start=*/0, /*length=*/1, out);
  EXPECT_TENSOR_EQ(ret, out);
  EXPECT_TENSOR_EQ(ret, expect);
}

TEST_F(OpNarrowCopyOutTest, ZeroLengthSupported) {
  TensorFactory<ScalarType::Int> tf;

  Tensor input = tf.ones({2, 3});
  Tensor out = tf.ones({2, 0});

  Tensor expect = tf.ones({2, 0});

  Tensor ret =
      op_narrow_copy_out(input, /*dim=*/1, /*start=*/1, /*length=*/0, out);
  EXPECT_TENSOR_EQ(ret, out);
  EXPECT_TENSOR_EQ(ret, expect);

  ret = op_narrow_copy_out(input, /*dim=*/1, /*start=*/-1, /*length=*/0, out);
  EXPECT_TENSOR_EQ(ret, out);
  EXPECT_TENSOR_EQ(ret, expect);
}

TEST_F(OpNarrowCopyOutTest, ZeroDimInputDies) {
  TensorFactory<ScalarType::Int> tf;

  Tensor input = tf.ones({});
  Tensor out = tf.ones({});

  // The operation shall die whatever the end is.
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_narrow_copy_out(input, /*dim=*/0, /*start=*/0, /*length=*/0, out));
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_narrow_copy_out(input, /*dim=*/0, /*start=*/1, /*length=*/1, out));
}

TEST_F(OpNarrowCopyOutTest, InvalidStart) {
  TensorFactory<ScalarType::Int> tf;

  Tensor input = tf.ones({2, 3});
  Tensor out = tf.ones({2, 3});

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_narrow_copy_out(input, /*dim=*/0, /*start=*/-3, /*length=*/0, out));
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_narrow_copy_out(input, /*dim=*/1, /*start=*/4, /*length=*/0, out));
}

TEST_F(OpNarrowCopyOutTest, InvalidStartLengthCombination) {
  TensorFactory<ScalarType::Int> tf;

  Tensor input = tf.ones({2, 3});
  Tensor out = tf.ones({2, 3});

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_narrow_copy_out(input, /*dim=*/0, /*start=*/0, /*length=*/3, out));
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_narrow_copy_out(input, /*dim=*/1, /*start=*/-1, /*length=*/2, out));
}

TEST_F(OpNarrowCopyOutTest, NegativeLengthDies) {
  TensorFactory<ScalarType::Int> tf;

  Tensor input = tf.ones({1, 1, 1});
  Tensor out = tf.zeros({1, 1, 1});

  // Some invalid length values.
  const std::vector<int64_t> invalid_lengths = {-3, -2, -1};
  for (int64_t length : invalid_lengths) {
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        op_narrow_copy_out(
            input, /*dim=*/0, /*start=*/0, /*length=*/length, out));
  }
}

TEST_F(OpNarrowCopyOutTest, DimOutOfBoundDies) {
  TensorFactory<ScalarType::Int> tf;

  Tensor input = tf.ones({1, 1, 1});
  Tensor out = tf.zeros({1, 1, 1});

  // Some invalid dim values.
  const std::vector<int64_t> invalid_dims = {3, 4, 5, -4, -5, -6};
  for (int64_t dim : invalid_dims) {
    ET_EXPECT_KERNEL_FAILURE(
        context_,
        op_narrow_copy_out(input, dim, /*start=*/0, /*length=*/1, out));
  }
}

TEST_F(OpNarrowCopyOutTest, MismatchedDtypesDies) {
  TensorFactory<ScalarType::Int> tf_int;
  TensorFactory<ScalarType::Float> tf_float;
  Tensor input = tf_int.zeros({1, 2, 2});

  // Size is compatible to the output, but a mismatched dtype.
  Tensor out = tf_float.ones({1, 2, 2});

  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_narrow_copy_out(input, /*dim=*/0, /*start=*/0, /*length=*/1, out));
}

TEST_F(OpNarrowCopyOutTest, ColumnMajorInput) {
  TensorFactory<ScalarType::Long> tf;
  // input is [[0, 1], [0, 2], [1, 0]], stored column by column like the result
  // of nonzero.
  Tensor input =
      tf.make_with_dimorder({3, 2}, {0, 0, 1, 1, 2, 0}, /*dim_order=*/{1, 0});
  Tensor out = tf.zeros({3, 1});
  op_narrow_copy_out(input, /*dim=*/1, /*start=*/1, /*length=*/1, out);
  EXPECT_TENSOR_EQ(out, tf.make({3, 1}, {1, 2, 0}));
}

#ifndef USE_ATEN_LIB
// ATen's narrow_copy.out writes out as if it were contiguous.
TEST_F(OpNarrowCopyOutTest, ChannelsLastOutput) {
  TensorFactory<ScalarType::Float> tf;
  // input[n, c, 0, w] is 4 * n + 2 * c + w.
  Tensor input = tf.make({2, 2, 1, 2}, {0, 1, 2, 3, 4, 5, 6, 7});
  Tensor out = tf.zeros_channels_last({1, 2, 1, 2});
  op_narrow_copy_out(input, /*dim=*/0, /*start=*/1, /*length=*/1, out);
  EXPECT_TENSOR_EQ(out, tf.make_channels_last({1, 2, 1, 2}, {4, 6, 5, 7}));
}

TEST_F(OpNarrowCopyOutTest, ChannelsLastOutputOfInputWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Float> tf;
  TensorImpl::SizesType sizes[4] = {2, 2, 1, 2};
  float data[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  TensorImpl impl(ScalarType::Float, 4, sizes, data);
  Tensor input(&impl);
  Tensor out = tf.zeros_channels_last({1, 2, 1, 2});
  op_narrow_copy_out(input, /*dim=*/0, /*start=*/1, /*length=*/1, out);
  EXPECT_TENSOR_EQ(out, tf.make_channels_last({1, 2, 1, 2}, {4, 6, 5, 7}));
}

TEST_F(OpNarrowCopyOutTest, TensorsWithStridesButNoDimOrder) {
  using executorch::runtime::etensor::TensorImpl;
  // input is [[1, 2, 3], [4, 5, 6]], stored column by column.
  TensorImpl::SizesType in_sizes[2] = {2, 3};
  TensorImpl::StridesType in_strides[2] = {1, 2};
  float in_data[6] = {1, 4, 2, 5, 3, 6};
  TensorImpl input(
      ScalarType::Float,
      2,
      in_sizes,
      in_data,
      /*dim_order=*/nullptr,
      in_strides);
  TensorImpl::SizesType out_sizes[2] = {2, 2};
  TensorImpl::StridesType out_strides[2] = {2, 1};
  float out_data[4] = {};
  TensorImpl out_impl(
      ScalarType::Float,
      2,
      out_sizes,
      out_data,
      /*dim_order=*/nullptr,
      out_strides);
  Tensor out(&out_impl);
  op_narrow_copy_out(Tensor(&input), /*dim=*/1, /*start=*/1, /*length=*/2, out);
  EXPECT_EQ(
      std::vector<float>(out_data, out_data + 4),
      std::vector<float>({2, 3, 5, 6}));
}

TEST_F(OpNarrowCopyOutTest, ResizableOutWithStridesButNoDimOrderDies) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Float> tf;
  Tensor input = tf.ones({8, 2});
  // Resizing out to [8, 1] keeps its strides (8, 1), since it has no dim
  // order, so following them would write past its 8 elements.
  TensorImpl::SizesType out_sizes[2] = {1, 8};
  TensorImpl::StridesType out_strides[2] = {8, 1};
  std::vector<float> out_data(8);
  TensorImpl out_impl(
      ScalarType::Float,
      2,
      out_sizes,
      out_data.data(),
      /*dim_order=*/nullptr,
      out_strides,
      torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  Tensor out(&out_impl);
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_narrow_copy_out(input, /*dim=*/1, /*start=*/0, /*length=*/1, out));
}

TEST_F(OpNarrowCopyOutTest, ContiguousInputNeedingStrideAboveInt32MaxFails) {
  using executorch::runtime::etensor::TensorImpl;
  // The stride of dim 0 is 65536 * 65537, which wraps to 65536 in the 32-bit
  // strides that Method stores. The kernel must refuse the tensor before it
  // reads any data, so a small buffer stands in for the 8 GB it describes.
  TensorImpl::SizesType sizes[3] = {2, 65536, 65537};
  TensorImpl::DimOrderType dim_order[3] = {0, 1, 2};
  TensorImpl::StridesType wrapped_strides[3] = {65536, 65537, 1};
  int8_t data[16] = {};
  TensorImpl input(
      ScalarType::Char, 3, sizes, data, dim_order, wrapped_strides);
  TensorFactory<ScalarType::Char> tf;
  Tensor out = tf.zeros({2, 1, 65537});
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_narrow_copy_out(
          Tensor(&input), /*dim=*/1, /*start=*/0, /*length=*/1, out));
}
#endif

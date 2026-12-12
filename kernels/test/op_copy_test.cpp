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
#include <executorch/kernels/test/supported_features_skip.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#include <gtest/gtest.h>

using namespace ::testing;
using executorch::aten::MemoryFormat;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using torch::executor::testing::TensorFactory;

class OpCopyTest : public OperatorTest {
 protected:
  Tensor& op_copy_out(
      const Tensor& self,
      const Tensor& src,
      bool non_blocking,
      Tensor& out) {
    return torch::executor::aten::copy_outf(
        context_, self, src, non_blocking, out);
  }

  // test if copy.out works well under all kinds of legal input type.
  template <class CTYPE, executorch::aten::ScalarType DTYPE>
  void test_dtype() {
    TensorFactory<DTYPE> tf;
    Tensor self = tf.make(/*sizes=*/{2, 4}, /*data=*/{2, 3, 2, 4, 1, 5, 1, 6});
    Tensor src = tf.make(/*sizes=*/{2, 4}, /*data=*/{2, 3, 2, 4, 1, 5, 1, 6});
    bool non_blocking = false;
    Tensor out_nullopt = tf.zeros(/*sizes=*/{2, 4});
    Tensor out_contiguous = tf.zeros(/*sizes=*/{2, 4});

    // we only support contiguous memory, the memory type shall be either
    // nullopt or MemoryFormat::Contiguous.
    Tensor out_nullopt_ret = op_copy_out(
        /*self=*/self,
        /*src=*/src,
        /*non_blocking=*/non_blocking,
        /*out=*/out_nullopt);
    Tensor out_contiguous_ret = op_copy_out(
        /*self=*/self,
        /*src=*/src,
        /*non_blocking=*/non_blocking,
        /*out=*/out_contiguous);

    // The original tensor a should share same value with the out variable and
    // return variable of copy function
    EXPECT_TENSOR_EQ(src, out_nullopt);
    EXPECT_TENSOR_EQ(src, out_nullopt_ret);

    EXPECT_TENSOR_EQ(src, out_contiguous);
    EXPECT_TENSOR_EQ(src, out_contiguous_ret);
  }

  template <class CTYPE, ScalarType DTYPE>
  void test_empty_input() {
    TensorFactory<DTYPE> tf;
    Tensor self = tf.make(/*sizes=*/{3, 0, 1, 2}, /*data=*/{});
    Tensor src = tf.make(/*sizes=*/{3, 0, 1, 2}, /*data=*/{});
    bool non_blocking = false;
    Tensor out = tf.zeros({3, 0, 1, 2});
    op_copy_out(self, src, non_blocking, out);
    // check a and out share same value, but are different object
    EXPECT_TENSOR_EQ(src, out);
  }

  /* %python
  import torch
  torch.manual_seed(0)
  self = torch.randint(10, (3, 4))
  src = torch.randint(10, (3, 4))
  non_blocking = False
  expected = src
  out_args = "out_shape, dynamism"

  copy_template = f"""
    {declare_tensor_factory("ScalarType::Int", "tf")}

    {declare_tensor_make_t("self", "tf")}
    {declare_tensor_make_t("src", "tf")}
    {declare_tensor_make_t("expected", "tf")}
    {declare_tensor_zeros("out_shape, dynamism", "tf", "out")}

    op_copy_out(self, src, $non_blocking$, out);
    EXPECT_TENSOR_EQ(out, expected);""" */

  void test_dynamic_shape(
      const std::vector<int32_t>& out_shape,
      enum torch::executor::TensorShapeDynamism dynamism) {
    /* %python
    %rewrite(copy_template) */

    TensorFactory<ScalarType::Int> tf;

    Tensor self = tf.make({3, 4}, {4, 9, 3, 0, 3, 9, 7, 3, 7, 3, 1, 6});
    Tensor src = tf.make({3, 4}, {6, 9, 8, 6, 6, 8, 4, 3, 6, 9, 1, 4});
    Tensor expected = tf.make({3, 4}, {6, 9, 8, 6, 6, 8, 4, 3, 6, 9, 1, 4});
    Tensor out = tf.zeros(out_shape, dynamism);

    op_copy_out(self, src, false, out);
    EXPECT_TENSOR_EQ(out, expected);
  }
};

class OpCopyInplaceTest : public OperatorTest {
 protected:
  Tensor& op_copy_(Tensor& self, const Tensor& src, bool non_blocking) {
    return torch::executor::aten::copy_(context_, self, src, non_blocking);
  }
};

// regular test for copy.out
TEST_F(OpCopyTest, AllRealDtypesSupported) {
#define TEST_ENTRY(ctype, dtype) test_dtype<ctype, ScalarType::dtype>();
  ET_FORALL_REALHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpCopyTest, EmptyInputSupported) {
#define TEST_ENTRY(ctype, dtype) test_empty_input<ctype, ScalarType::dtype>();
  ET_FORALL_REALHBF16_TYPES(TEST_ENTRY);
#undef TEST_ENTRY
}

TEST_F(OpCopyTest, BroadCastSrcSupported) {
  TensorFactory<ScalarType::Int> tf;
  Tensor self = tf.make(/*sizes=*/{2, 2}, /*data=*/{1, 2, 3, 4});
  Tensor src = tf.make(/*sizes=*/{1, 2}, /*data=*/{3, 3});
  bool non_blocking = false;
  Tensor out = tf.zeros({2, 2});
  op_copy_out(self, src, non_blocking, out);
  Tensor out_expected = tf.make(/*sizes=*/{2, 2}, /*data=*/{3, 3, 3, 3});
  EXPECT_TENSOR_EQ(out, out_expected);
}

TEST_F(OpCopyTest, BroadCastSrcMissingDimSupported) {
  TensorFactory<ScalarType::Int> tf;
  Tensor self = tf.make(/*sizes=*/{2, 2}, /*data=*/{1, 2, 3, 4});
  Tensor src = tf.make(/*sizes=*/{1, 2}, /*data=*/{3, 3});
  bool non_blocking = false;
  Tensor out = tf.zeros({2, 2});
  op_copy_out(self, src, non_blocking, out);
  Tensor out_expected = tf.make(/*sizes=*/{2, 2}, /*data=*/{3, 3, 3, 3});
  EXPECT_TENSOR_EQ(out, out_expected);
}

TEST_F(OpCopyTest, BroadCastSelfcSupportedDie) {
  TensorFactory<ScalarType::Int> tf;
  Tensor self = tf.make(/*sizes=*/{1, 2}, /*data=*/{3, 3});
  Tensor src = tf.make(/*sizes=*/{2, 2}, /*data=*/{1, 2, 3, 4});
  bool non_blocking = false;
  Tensor out = tf.zeros({2, 2});
  ET_EXPECT_KERNEL_FAILURE(context_, op_copy_out(self, src, non_blocking, out));
}

TEST_F(OpCopyTest, MismatchSelfSrcTypeSupported) {
  TensorFactory<ScalarType::Int> tf_self;
  TensorFactory<ScalarType::Float> tf_src;
  Tensor self =
      tf_self.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  Tensor src = tf_src.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  Tensor out = tf_src.zeros({3, 0, 1, 2});
  bool non_blocking = false;
  ET_EXPECT_KERNEL_FAILURE(context_, op_copy_out(self, src, non_blocking, out));
}

#ifndef USE_ATEN_LIB
TEST_F(OpCopyTest, ResizeOutSupported) {
  TensorFactory<ScalarType::Int> tf;
  Tensor self = tf.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  Tensor src = tf.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  Tensor out = tf.zeros(
      {4, 2, 2, 2}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  bool non_blocking = false;
  op_copy_out(self, src, non_blocking, out);
  Tensor out_expected =
      tf.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  EXPECT_TENSOR_EQ(out, out_expected);
}

TEST_F(OpCopyTest, ResizeOutDie) {
  TensorFactory<ScalarType::Int> tf_self;
  TensorFactory<ScalarType::Float> tf_src;
  Tensor self =
      tf_self.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  Tensor src = tf_src.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  Tensor out = tf_src.zeros(
      {3, 2, 0}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
  bool non_blocking = false;
  ET_EXPECT_KERNEL_FAILURE(context_, op_copy_out(self, src, non_blocking, out));
}
#endif

TEST_F(OpCopyTest, MismatchedSizesDie) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle mismatched sizes");
  TensorFactory<ScalarType::Int> tf;
  Tensor self = tf.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  Tensor src = tf.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  bool non_blocking = false;
  Tensor out = tf.zeros({3, 2, 1, 1});
  ET_EXPECT_KERNEL_FAILURE(context_, op_copy_out(self, src, non_blocking, out));
}

TEST_F(OpCopyTest, MismatchedSrcOutTypesDie) {
  TensorFactory<ScalarType::Int> tf_in;
  TensorFactory<ScalarType::Float> tf_out;
  Tensor self = tf_in.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  Tensor src = tf_in.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  bool non_blocking = false;
  Tensor out = tf_out.zeros({3, 1, 1, 2});
  ET_EXPECT_KERNEL_FAILURE(context_, op_copy_out(self, src, non_blocking, out));
}

// Only contiguous memory is supported, the memory type other than nullopt or
// MemoryFormat::Contiguous should not be allowed. The function is expected
// depth if using the illegal memory format.
TEST_F(OpCopyTest, BlockingDie) {
  ET_SKIP_IF(
      torch::executor::testing::SupportedFeatures::get()->is_aten,
      "ATen kernel can handle non-contiguous memory formats");
  TensorFactory<ScalarType::Float> tf_in;
  TensorFactory<ScalarType::Float> tf_out;
  Tensor self = tf_in.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  Tensor src = tf_in.make(/*sizes=*/{3, 1, 1, 2}, /*data=*/{1, 2, 3, 4, 5, 6});
  bool non_blocking = true;
  Tensor out = tf_out.zeros({3, 1, 1, 2});
  ET_EXPECT_KERNEL_FAILURE(context_, op_copy_out(self, src, non_blocking, out));
}

TEST_F(OpCopyTest, ColumnMajorSrc) {
  TensorFactory<ScalarType::Long> tf;
  // src is [[0, 1], [0, 2], [1, 0]], stored column by column like the result
  // of nonzero.
  Tensor self = tf.zeros({3, 2});
  Tensor src =
      tf.make_with_dimorder({3, 2}, {0, 0, 1, 1, 2, 0}, /*dim_order=*/{1, 0});
  Tensor out = tf.zeros({3, 2});
  op_copy_out(self, src, /*non_blocking=*/false, out);
  EXPECT_TENSOR_EQ(out, tf.make({3, 2}, {0, 1, 0, 2, 1, 0}));
}

TEST_F(OpCopyTest, ChannelsLastOutAndContiguousSrc) {
  TensorFactory<ScalarType::Float> tf;
  // src[0, c, h, w] is 4 * c + 2 * h + w. out stores it channels last.
  Tensor self = tf.zeros_channels_last({1, 2, 2, 2});
  Tensor src = tf.make({1, 2, 2, 2}, {0, 1, 2, 3, 4, 5, 6, 7});
  Tensor out = tf.zeros_channels_last({1, 2, 2, 2});
  op_copy_out(self, src, /*non_blocking=*/false, out);
  EXPECT_TENSOR_EQ(
      out, tf.make_channels_last({1, 2, 2, 2}, {0, 4, 1, 5, 2, 6, 3, 7}));
}

TEST_F(OpCopyTest, ChannelsLastOutAndSrcInAnotherDimOrder) {
  TensorFactory<ScalarType::Float> tf;
  // src[0, c, h, w] is 4 * c + 2 * h + w, stored with dim order {3, 2, 1, 0}.
  Tensor self = tf.zeros_channels_last({1, 2, 2, 2});
  Tensor src = tf.make_with_dimorder(
      {1, 2, 2, 2}, {0, 4, 2, 6, 1, 5, 3, 7}, /*dim_order=*/{3, 2, 1, 0});
  Tensor out = tf.zeros_channels_last({1, 2, 2, 2});
  op_copy_out(self, src, /*non_blocking=*/false, out);
  EXPECT_TENSOR_EQ(
      out, tf.make_channels_last({1, 2, 2, 2}, {0, 4, 1, 5, 2, 6, 3, 7}));
}

#ifndef USE_ATEN_LIB
TEST_F(OpCopyTest, TensorsWithDimOrderButNoStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Float> tf;

  // src is [[1, 2, 3], [4, 5, 6]], stored column by column, with no strides.
  TensorImpl::SizesType sizes[2] = {2, 3};
  TensorImpl::DimOrderType column_major[2] = {1, 0};
  float src_data[6] = {1, 4, 2, 5, 3, 6};
  TensorImpl src(ScalarType::Float, 2, sizes, src_data, column_major);
  Tensor self = tf.zeros({2, 3});
  Tensor out = tf.zeros({2, 3});
  op_copy_out(self, Tensor(&src), /*non_blocking=*/false, out);
  EXPECT_TENSOR_EQ(out, tf.make({2, 3}, {1, 2, 3, 4, 5, 6}));

  // Channels-last tensors with no strides are copied as they are stored.
  TensorImpl::SizesType cl_sizes[4] = {1, 2, 2, 2};
  TensorImpl::DimOrderType channels_last[4] = {0, 2, 3, 1};
  float in_data[8] = {};
  float cl_src_data[8] = {0, 4, 1, 5, 2, 6, 3, 7};
  float out_data[8] = {};
  TensorImpl cl_in(ScalarType::Float, 4, cl_sizes, in_data, channels_last);
  TensorImpl cl_src(ScalarType::Float, 4, cl_sizes, cl_src_data, channels_last);
  TensorImpl cl_out(ScalarType::Float, 4, cl_sizes, out_data, channels_last);
  Tensor cl_out_tensor(&cl_out);
  op_copy_out(
      Tensor(&cl_in), Tensor(&cl_src), /*non_blocking=*/false, cl_out_tensor);
  EXPECT_EQ(
      std::vector<float>(out_data, out_data + 8),
      std::vector<float>(cl_src_data, cl_src_data + 8));

  // A contiguous src with no dim order and no strides into a channels-last
  // out is written through the strides of out.
  float contiguous_data[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  float cl_out_data[8] = {};
  TensorImpl contiguous_src(ScalarType::Float, 4, cl_sizes, contiguous_data);
  TensorImpl cl_out_impl(
      ScalarType::Float, 4, cl_sizes, cl_out_data, channels_last);
  Tensor cl_out_from_contiguous(&cl_out_impl);
  op_copy_out(
      Tensor(&cl_in),
      Tensor(&contiguous_src),
      /*non_blocking=*/false,
      cl_out_from_contiguous);
  EXPECT_EQ(
      std::vector<float>(cl_out_data, cl_out_data + 8),
      std::vector<float>({0, 4, 1, 5, 2, 6, 3, 7}));

  // A src of one element without strides is broadcast, since the
  // elementwise path reads no stride of a dim of size 1.
  TensorImpl::SizesType one_size[1] = {1};
  float one_data[1] = {9};
  TensorImpl one_src(ScalarType::Float, 1, one_size, one_data);
  Tensor three = tf.zeros({3});
  Tensor three_out = tf.zeros({3});
  op_copy_out(three, Tensor(&one_src), /*non_blocking=*/false, three_out);
  EXPECT_TENSOR_EQ(three_out, tf.make({3}, {9, 9, 9}));

  // A src stored in yet another order takes the elementwise path, which
  // reads strides, so a src without them fails cleanly.
  TensorImpl::DimOrderType reversed[4] = {3, 2, 1, 0};
  TensorImpl reversed_src(
      ScalarType::Float, 4, cl_sizes, cl_src_data, reversed);
  Tensor cl_self = tf.zeros_channels_last({1, 2, 2, 2});
  Tensor cl_out_with_strides = tf.zeros_channels_last({1, 2, 2, 2});
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_copy_out(
          cl_self,
          Tensor(&reversed_src),
          /*non_blocking=*/false,
          cl_out_with_strides));
}

// A src of one element broadcast into 3 takes the elementwise path, which
// reads the strides of out and of an input with more than one element.
TEST_F(OpCopyTest, InputWithoutStridesOnTheElementwisePathDies) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Float> tf;
  TensorImpl::SizesType sizes[1] = {3};
  float data[3] = {};
  TensorImpl in(ScalarType::Float, 1, sizes, data);
  Tensor out = tf.zeros({3});
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_copy_out(Tensor(&in), tf.make({1}, {9}), /*non_blocking=*/false, out));
}

TEST_F(OpCopyTest, EmptyTensorsWithoutStrides) {
  using executorch::runtime::etensor::TensorImpl;
  TensorImpl::SizesType sizes[2] = {0, 3};
  TensorImpl::DimOrderType dim_order[2] = {0, 1};
  TensorImpl in(ScalarType::Float, 2, sizes, nullptr, dim_order);
  TensorImpl src(ScalarType::Float, 2, sizes, nullptr, dim_order);
  TensorImpl out_impl(ScalarType::Float, 2, sizes, nullptr, dim_order);
  Tensor out(&out_impl);
  op_copy_out(Tensor(&in), Tensor(&src), /*non_blocking=*/false, out);
  EXPECT_EQ(out.numel(), 0);
}

TEST_F(OpCopyTest, OutWithoutStridesOnTheElementwisePathDies) {
  using executorch::runtime::etensor::TensorImpl;
  TensorFactory<ScalarType::Float> tf;
  TensorImpl::SizesType sizes[1] = {3};
  float data[3] = {};
  TensorImpl out_impl(ScalarType::Float, 1, sizes, data);
  Tensor out(&out_impl);
  ET_EXPECT_KERNEL_FAILURE(
      context_,
      op_copy_out(
          tf.zeros({3}), tf.make({1}, {9}), /*non_blocking=*/false, out));
}
#endif // USE_ATEN_LIB

TEST_F(OpCopyTest, DynamicShapeUpperBoundSameAsExpected) {
  test_dynamic_shape(
      {3, 4}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpCopyTest, DynamicShapeUpperBoundLargerThanExpected) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->output_resize,
      "Dynamic shape not supported");
  test_dynamic_shape(
      {10, 10}, torch::executor::TensorShapeDynamism::DYNAMIC_BOUND);
}

TEST_F(OpCopyTest, DynamicShapeUnbound) {
  ET_SKIP_IF(
      !torch::executor::testing::SupportedFeatures::get()->output_resize,
      "Dynamic shape not supported");
  test_dynamic_shape(
      {1, 1}, torch::executor::TensorShapeDynamism::DYNAMIC_UNBOUND);
}

TEST_F(OpCopyInplaceTest, SmokeTest) {
  TensorFactory<ScalarType::Int> tf;
  Tensor in = tf.zeros({2, 2});
  Tensor src = tf.make(/*sizes=*/{2, 2}, /*data=*/{1, 2, 3, 4});
  bool non_blocking = false;
  op_copy_(in, src, non_blocking);
  Tensor expected = tf.make(/*sizes=*/{2, 2}, /*data=*/{1, 2, 3, 4});
  EXPECT_TENSOR_EQ(in, expected);
}

TEST_F(OpCopyInplaceTest, BroadCastSrcSupported) {
  TensorFactory<ScalarType::Int> tf;
  Tensor in = tf.make(/*sizes=*/{2, 2}, /*data=*/{1, 2, 3, 4});
  Tensor src = tf.make(/*sizes=*/{1, 2}, /*data=*/{3, 3});
  bool non_blocking = false;
  op_copy_(in, src, non_blocking);
  Tensor expected = tf.make(/*sizes=*/{2, 2}, /*data=*/{3, 3, 3, 3});
  EXPECT_TENSOR_EQ(in, expected);
}

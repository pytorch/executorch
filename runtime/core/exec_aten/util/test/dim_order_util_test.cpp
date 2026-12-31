/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <c10/util/irange.h>
#include <executorch/runtime/core/exec_aten/util/dim_order_util.h>

#include <array>
#include <cstdint>
#include <numeric>

#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/platform/runtime.h>

#include <gtest/gtest.h>

using executorch::runtime::dim_order_to_stride;
using executorch::runtime::Error;
using executorch::runtime::is_channels_last_dim_order;
using executorch::runtime::is_contiguous_dim_order;
using executorch::runtime::stride_to_dim_order;

class DimOrderUtilTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // As some of these tests cause ET_LOG to be called, the PAL must be
    // initialized first by calling runtime_init();
    executorch::runtime::runtime_init();
  }
};

namespace {
void check_strides_eq(
    executorch::aten::ArrayRef<executorch::aten::StridesType> strides_a,
    executorch::aten::ArrayRef<executorch::aten::StridesType> strides_b) {
  for (const auto i : c10::irange(strides_a.size())) {
    EXPECT_EQ(strides_a[i], strides_b[i]);
  }
}

void check_dim_order_eq(
    executorch::aten::ArrayRef<executorch::aten::DimOrderType> dim_order_a,
    executorch::aten::ArrayRef<executorch::aten::DimOrderType> dim_order_b) {
  for (const auto i : c10::irange(dim_order_a.size())) {
    EXPECT_EQ(dim_order_a[i], dim_order_b[i]);
  }
}
} // namespace

TEST_F(DimOrderUtilTest, Int32StrideBoundaries) {
  const uint8_t order[] = {0, 1, 2, 3, 4};
  const int32_t sizes[] = {0, 1, 1, 46340, 46340};
  int32_t strides[5];
  ASSERT_EQ(dim_order_to_stride(sizes, order, 5, strides), Error::Ok);
  EXPECT_EQ(strides[0], 2147395600);

  const int32_t exact[] = {1, INT32_MAX};
  ASSERT_EQ(dim_order_to_stride(exact, order, 2, strides), Error::Ok);
  EXPECT_EQ(strides[0], INT32_MAX);

  // The outermost size does not contribute to any stored stride.
  const int32_t outer[] = {INT32_MAX, 2};
  ASSERT_EQ(dim_order_to_stride(outer, order, 2, strides), Error::Ok);
  EXPECT_EQ(strides[0], 2);
  EXPECT_EQ(strides[1], 1);
}

TEST_F(DimOrderUtilTest, ZeroSizePreservesStride) {
  const uint8_t order[] = {0, 1, 2};
  const int32_t sizes[] = {2, 0, 3};
  int32_t strides[3];
  ASSERT_EQ(dim_order_to_stride(sizes, order, 3, strides), Error::Ok);
  EXPECT_EQ(strides[0], 3);
  EXPECT_EQ(strides[1], 3);
  EXPECT_EQ(strides[2], 1);
}

TEST_F(DimOrderUtilTest, OverflowLeavesStridesUnchanged) {
  const int32_t sizes[] = {0, 1, 1, 46341, 46341};
  const uint8_t orders[][5] = {{0, 1, 2, 3, 4}, {1, 2, 3, 4, 0}};
  const std::array<int32_t, 5> original = {11, 12, 13, 14, 15};
  for (const auto& order : orders) {
    auto strides = original;
    EXPECT_EQ(
        dim_order_to_stride(sizes, order, 5, strides.data()),
        Error::InvalidArgument);
    EXPECT_EQ(strides, original);
  }
}

TEST_F(DimOrderUtilTest, OutermostSizeDependsOnDimOrder) {
  // Moving one of the two large dimensions outermost avoids overflow.
  const int32_t sizes[] = {0, 1, 1, 46341, 46341};
  const uint8_t order[] = {3, 0, 1, 2, 4};
  std::array<int32_t, 5> strides{};
  ASSERT_EQ(dim_order_to_stride(sizes, order, 5, strides.data()), Error::Ok);
  const std::array<int32_t, 5> expected = {46341, 46341, 46341, 46341, 1};
  EXPECT_EQ(strides, expected);
}

TEST_F(DimOrderUtilTest, StrideRangeDependsOnDestinationType) {
  const uint8_t order[] = {0, 1, 2};
  const int32_t sizes[] = {0, 46341, 46341};
  int64_t wide[3];
  ASSERT_EQ(dim_order_to_stride(sizes, order, 3, wide), Error::Ok);
  EXPECT_EQ(wide[0], 2147488281LL);

  const int64_t large[] = {1, int64_t{INT32_MAX} + 1};
  int32_t narrow[] = {5, 7};
  EXPECT_EQ(
      dim_order_to_stride(large, order, 2, narrow), Error::InvalidArgument);
  EXPECT_EQ(narrow[0], 5);
  EXPECT_EQ(narrow[1], 7);

  const int64_t overflow[] = {1, INT64_MAX, 2};
  const std::array<int64_t, 3> original = {5, 7, 9};
  auto strides = original;
  EXPECT_EQ(
      dim_order_to_stride(overflow, order, 3, strides.data()),
      Error::InvalidArgument);
  EXPECT_EQ(strides, original);
}

TEST_F(DimOrderUtilTest, UnsignedSizesAndStrides) {
  const uint8_t order[] = {0, 1};
  const uint64_t sizes[] = {1, UINT32_MAX};
  uint32_t strides[2];
  ASSERT_EQ(dim_order_to_stride(sizes, order, 2, strides), Error::Ok);
  EXPECT_EQ(strides[0], UINT32_MAX);
  int32_t signed_strides[] = {5, 7};
  EXPECT_EQ(
      dim_order_to_stride(sizes, order, 2, signed_strides),
      Error::InvalidArgument);
  EXPECT_EQ(signed_strides[0], 5);
  EXPECT_EQ(signed_strides[1], 7);
}

TEST_F(DimOrderUtilTest, NegativeSizesLeaveStridesUnchanged) {
  const uint8_t order[] = {0, 1};
  const int32_t shapes[][2] = {{-1, 3}, {3, -1}};
  for (const auto& sizes : shapes) {
    int32_t strides[] = {5, 7};
    EXPECT_EQ(
        dim_order_to_stride(sizes, order, 2, strides), Error::InvalidArgument);
    EXPECT_EQ(strides[0], 5);
    EXPECT_EQ(strides[1], 7);
  }
}

TEST_F(DimOrderUtilTest, DimOrderToStride) {
  executorch::aten::SizesType sizes_1[1] = {5};
  executorch::aten::SizesType dim_order_1[1] = {0};
  executorch::aten::SizesType strides_1[1] = {0};
  executorch::aten::SizesType expected_strides_1[1] = {1};
  auto error = dim_order_to_stride(sizes_1, dim_order_1, 1, strides_1);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_1, 1}, {expected_strides_1, 1});

  executorch::aten::SizesType sizes_2[2] = {2, 5};
  executorch::aten::SizesType dim_order_2[2] = {0, 1};
  executorch::aten::SizesType strides_2[2] = {0, 0};
  executorch::aten::SizesType expected_strides_2[2] = {5, 1};
  error = dim_order_to_stride(sizes_2, dim_order_2, 2, strides_2);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_2, 2}, {expected_strides_2, 2});

  dim_order_2[0] = 1;
  dim_order_2[1] = 0;
  expected_strides_2[0] = 1;
  expected_strides_2[1] = 2;
  error = dim_order_to_stride(sizes_2, dim_order_2, 2, strides_2);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_2, 2}, {expected_strides_2, 2});

  executorch::aten::SizesType sizes_3[3] = {2, 5, 7};
  executorch::aten::SizesType dim_order_3[3] = {0, 1, 2};
  executorch::aten::SizesType strides_3[3] = {0, 0, 0};
  executorch::aten::SizesType expected_strides_3[3] = {35, 7, 1};
  error = dim_order_to_stride(sizes_3, dim_order_3, 3, strides_3);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_3, 3}, {expected_strides_3, 3});

  // {0, 2, 1}
  dim_order_3[0] = 0, dim_order_3[1] = 2, dim_order_3[2] = 1;
  // Expected stride {35, 1, 5}
  expected_strides_3[0] = 35, expected_strides_3[1] = 1,
  expected_strides_3[2] = 5;
  error = dim_order_to_stride(sizes_3, dim_order_3, 3, strides_3);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_3, 3}, {expected_strides_3, 3});

  // {2, 5, 7}
  // {1, 2, 0}
  dim_order_3[0] = 1, dim_order_3[1] = 2, dim_order_3[2] = 0;
  // Expected stride {35, 1, 5}
  expected_strides_3[0] = 1, expected_strides_3[1] = 14,
  expected_strides_3[2] = 2;
  error = dim_order_to_stride(sizes_3, dim_order_3, 3, strides_3);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_3, 3}, {expected_strides_3, 3});

  executorch::aten::SizesType sizes_4[4] = {2, 5, 7, 8};
  executorch::aten::SizesType dim_order_4[4] = {0, 1, 2, 3};
  executorch::aten::SizesType strides_4[4] = {0, 0, 0, 0};
  executorch::aten::SizesType expected_strides_4[4] = {280, 56, 8, 1};
  error = dim_order_to_stride(sizes_4, dim_order_4, 4, strides_4);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_4, 4}, {expected_strides_4, 4});

  // {2, 5, 7, 8}
  // {0, 2, 3, 1}
  dim_order_4[0] = 0;
  dim_order_4[1] = 2;
  dim_order_4[2] = 3;
  dim_order_4[3] = 1;
  // Expected stride {280, 1, 40, 5}
  expected_strides_4[0] = 280;
  expected_strides_4[1] = 1;
  expected_strides_4[2] = 40;
  expected_strides_4[3] = 5;
  error = dim_order_to_stride(sizes_4, dim_order_4, 4, strides_4);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_4, 4}, {expected_strides_4, 4});

  // {2, 5, 7, 8}
  // {3, 1, 2, 0}
  dim_order_4[0] = 3;
  dim_order_4[1] = 1;
  dim_order_4[2] = 2;
  dim_order_4[3] = 0;
  // Expected stride {1, 14, 2, 70}
  expected_strides_4[0] = 1;
  expected_strides_4[1] = 14;
  expected_strides_4[2] = 2;
  expected_strides_4[3] = 70;
  error = dim_order_to_stride(sizes_4, dim_order_4, 4, strides_4);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_4, 4}, {expected_strides_4, 4});

  executorch::aten::SizesType sizes_5[5] = {2, 5, 7, 8, 9};
  executorch::aten::SizesType dim_order_5[5] = {0, 1, 2, 3, 4};
  executorch::aten::SizesType strides_5[5] = {0, 0, 0, 0, 0};
  executorch::aten::SizesType expected_strides_5[5] = {2520, 504, 72, 9, 1};
  error = dim_order_to_stride(sizes_5, dim_order_5, 5, strides_5);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_5, 5}, {expected_strides_5, 5});

  // {2, 5, 7, 8, 9}
  // {0, 2, 3, 4, 1}
  dim_order_5[0] = 0;
  dim_order_5[1] = 2;
  dim_order_5[2] = 3;
  dim_order_5[3] = 4;
  dim_order_5[4] = 1;
  // Expected stride {2520, 1, 360, 45, 5}
  expected_strides_5[0] = 2520;
  expected_strides_5[1] = 1;
  expected_strides_5[2] = 360;
  expected_strides_5[3] = 45;
  expected_strides_5[4] = 5;
  error = dim_order_to_stride(sizes_5, dim_order_5, 5, strides_5);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_5, 5}, {expected_strides_5, 5});

  // {2, 5, 7, 8, 9}
  // {4, 2, 0, 3, 1}
  dim_order_5[0] = 4;
  dim_order_5[1] = 2;
  dim_order_5[2] = 0;
  dim_order_5[3] = 3;
  dim_order_5[4] = 1;
  // Expected stride {40, 1, 80, 5, 560}
  expected_strides_5[0] = 40;
  expected_strides_5[1] = 1;
  expected_strides_5[2] = 80;
  expected_strides_5[3] = 5;
  expected_strides_5[4] = 560;
  error = dim_order_to_stride(sizes_5, dim_order_5, 5, strides_5);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_5, 5}, {expected_strides_5, 5});

  // Check 0 sized dims
  executorch::aten::SizesType sizes_3_zero[3] = {2, 5, 0};
  executorch::aten::SizesType dim_order_3_zero[3] = {0, 1, 2};
  executorch::aten::SizesType strides_3_zero[3] = {0, 0, 0};
  executorch::aten::SizesType expected_strides_3_zero[3] = {5, 1, 1};
  error =
      dim_order_to_stride(sizes_3_zero, dim_order_3_zero, 3, strides_3_zero);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_3_zero, 3}, {expected_strides_3_zero, 3});

  // {0, 2, 1}
  // {2, 0, 5}
  dim_order_3_zero[0] = 0, dim_order_3_zero[1] = 2, dim_order_3_zero[2] = 1;
  // Expected stride {5, 5, 1}
  expected_strides_3_zero[0] = 5, expected_strides_3_zero[1] = 1,
  expected_strides_3_zero[2] = 5;
  error =
      dim_order_to_stride(sizes_3_zero, dim_order_3_zero, 3, strides_3_zero);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_3_zero, 3}, {expected_strides_3_zero, 3});

  // {2, 0, 1}
  // {0, 2, 5}
  dim_order_3_zero[0] = 2, dim_order_3_zero[1] = 0, dim_order_3_zero[2] = 1;
  // Expected stride {10, 5, 1}
  expected_strides_3_zero[0] = 5, expected_strides_3_zero[1] = 1,
  expected_strides_3_zero[2] = 10;
  error =
      dim_order_to_stride(sizes_3_zero, dim_order_3_zero, 3, strides_3_zero);
  EXPECT_EQ(error, Error::Ok);
  check_strides_eq({strides_3_zero, 3}, {expected_strides_3_zero, 3});
}

TEST_F(DimOrderUtilTest, StrideToDimOrder) {
  executorch::aten::SizesType strides[3] = {5, 1, 15};
  executorch::aten::DimOrderType dim_order[3] = {0, 0, 0};

  auto error = stride_to_dim_order(strides, 3, dim_order);

  EXPECT_EQ(error, Error::Ok);

  executorch::aten::DimOrderType expected_dim_order[3] = {2, 0, 1};
  check_dim_order_eq(dim_order, expected_dim_order);
}

TEST_F(DimOrderUtilTest, StrideToDimOrderSameStrides) {
  executorch::aten::SizesType strides[4] = {4, 3, 1, 1};
  executorch::aten::DimOrderType dim_order[4] = {0, 0, 0, 0};

  auto error = stride_to_dim_order(strides, 4, dim_order);
  EXPECT_EQ(error, Error::Ok);

  executorch::aten::DimOrderType expected_dim_order[4] = {0, 1, 2, 3};
  check_dim_order_eq(dim_order, expected_dim_order);
}

TEST_F(DimOrderUtilTest, IsDefaultDimOrderTest) {
  for (const auto i : c10::irange(1, 7)) {
    std::vector<executorch::aten::DimOrderType> dim_order(i);
    std::iota(dim_order.begin(), dim_order.end(), 0);

    EXPECT_TRUE(is_contiguous_dim_order(dim_order.data(), dim_order.size()));

    // As a bonus, check that is_channels_last returns false
    EXPECT_FALSE(
        is_channels_last_dim_order(dim_order.data(), dim_order.size()));
  }
}

TEST_F(DimOrderUtilTest, IsDefaultDimOrderFailCasesTest) {
  // Dims is default order but have two elements swapped
  for (const auto i : c10::irange(3, 8)) {
    std::vector<executorch::aten::DimOrderType> dim_order(i);
    std::iota(dim_order.begin(), dim_order.end(), 0);
    std::swap(dim_order[0], dim_order[1]);

    EXPECT_FALSE(is_contiguous_dim_order(dim_order.data(), dim_order.size()));
  }

  // Dims is default order but shifted by 1
  for (const auto i : c10::irange(3, 8)) {
    std::vector<executorch::aten::DimOrderType> dim_order(i);
    for (const auto d : c10::irange(i)) {
      dim_order[d] = (d + 1) % i;
    }

    EXPECT_FALSE(is_contiguous_dim_order(dim_order.data(), dim_order.size()));
  }
}

TEST_F(DimOrderUtilTest, IsChannelsLastDimOrderTest) {
  executorch::aten::DimOrderType dim_order_4d[4] = {0, 2, 3, 1};
  executorch::aten::DimOrderType dim_order_5d[5] = {0, 2, 3, 4, 1};

  EXPECT_TRUE(is_channels_last_dim_order(dim_order_4d, 4));
  EXPECT_TRUE(is_channels_last_dim_order(dim_order_5d, 5));

  // As a bonus, check that is_default returns false
  EXPECT_FALSE(is_contiguous_dim_order(dim_order_4d, 4));
  EXPECT_FALSE(is_contiguous_dim_order(dim_order_5d, 5));
}

TEST_F(DimOrderUtilTest, IsChannelsLastDimOrderFailCasesTest) {
  // Non 4D and 5D dim order returns false
  executorch::aten::DimOrderType dim_order_3d[4] = {1, 2, 0};
  executorch::aten::DimOrderType dim_order_6d[6] = {0, 2, 3, 4, 5, 1};

  EXPECT_FALSE(is_channels_last_dim_order(dim_order_3d, 3));
  EXPECT_FALSE(is_channels_last_dim_order(dim_order_6d, 6));

  executorch::aten::DimOrderType dim_order_4d[4] = {0, 3, 2, 1};
  executorch::aten::DimOrderType dim_order_5d[5] = {4, 3, 2, 0, 1};

  EXPECT_FALSE(is_channels_last_dim_order(dim_order_4d, 4));
  EXPECT_FALSE(is_channels_last_dim_order(dim_order_5d, 5));
}

TEST_F(DimOrderUtilTest, DimOrderWithAllDuplicatesReturnsError) {
  executorch::aten::SizesType sizes[3] = {2, 3, 4};
  executorch::aten::SizesType dim_order[3] = {0, 0, 0};
  executorch::aten::SizesType strides[3] = {0, 0, 0};

  auto error = dim_order_to_stride(sizes, dim_order, 3, strides);
  EXPECT_EQ(error, Error::InvalidArgument);
}

TEST_F(DimOrderUtilTest, DimOrderWithPartialDuplicateReturnsError) {
  executorch::aten::SizesType sizes[3] = {2, 3, 4};
  executorch::aten::SizesType dim_order[3] = {0, 1, 1};
  executorch::aten::SizesType strides[3] = {0, 0, 0};

  auto error = dim_order_to_stride(sizes, dim_order, 3, strides);
  EXPECT_EQ(error, Error::InvalidArgument);
}

TEST_F(DimOrderUtilTest, DimOrderWithMissingValueReturnsError) {
  executorch::aten::SizesType sizes[3] = {2, 3, 4};
  executorch::aten::SizesType dim_order[3] = {1, 2, 2};
  executorch::aten::SizesType strides[3] = {0, 0, 0};

  auto error = dim_order_to_stride(sizes, dim_order, 3, strides);
  EXPECT_EQ(error, Error::InvalidArgument);
}

TEST_F(DimOrderUtilTest, DimOrderWithOutOfBoundsValueReturnsError) {
  executorch::aten::SizesType sizes[3] = {2, 3, 4};
  executorch::aten::SizesType dim_order[3] = {0, 1, 5};
  executorch::aten::SizesType strides[3] = {0, 0, 0};

  auto error = dim_order_to_stride(sizes, dim_order, 3, strides);
  EXPECT_EQ(error, Error::InvalidArgument);
}

TEST_F(DimOrderUtilTest, TooManyDimsReturnsError) {
  constexpr size_t kTooManyDims =
      executorch::runtime::kTensorDimensionLimit + 1;
  std::vector<executorch::aten::SizesType> sizes(kTooManyDims, 1);
  std::vector<executorch::aten::SizesType> dim_order(kTooManyDims);
  std::iota(dim_order.begin(), dim_order.end(), 0);
  std::vector<executorch::aten::SizesType> strides(kTooManyDims, 0);

  auto error = dim_order_to_stride(
      sizes.data(), dim_order.data(), kTooManyDims, strides.data());
  EXPECT_EQ(error, Error::InvalidArgument);
}

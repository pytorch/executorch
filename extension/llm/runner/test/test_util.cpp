/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/runner/util.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/platform/runtime.h>

#include <gtest/gtest.h>

#include <limits>
#include <vector>

namespace {

using ::executorch::aten::ScalarType;
using ::executorch::extension::make_tensor_ptr;
using ::executorch::extension::llm::cast_tensor_int32_or_int64;
using ::executorch::extension::llm::convert_to_bfloat16;
using ::executorch::extension::llm::max_token_value;
using ::executorch::extension::llm::stop_safe_prefix_len;
using ::executorch::extension::llm::utf8_complete_prefix_len;

TEST(TokenRangeTest, AppliesBothModelAndStorageLimits) {
  executorch::runtime::runtime_init();
  for (auto model : {ScalarType::Int, ScalarType::Long}) {
    for (auto storage : {ScalarType::Int, ScalarType::Long}) {
      auto limit = max_token_value(storage, model);
      ASSERT_TRUE(limit.ok());
      EXPECT_EQ(
          *limit,
          model == ScalarType::Int || storage == ScalarType::Int
              ? static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
              : static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
    }
  }
  EXPECT_EQ(
      max_token_value(ScalarType::Float, ScalarType::Long).error(),
      executorch::runtime::Error::InvalidArgument);
  EXPECT_EQ(
      max_token_value(ScalarType::Int, ScalarType::Float).error(),
      executorch::runtime::Error::InvalidArgument);
}

TEST(IntegerTensorCastTest, PreservesSignedValuesAndMatchingStorage) {
  executorch::runtime::runtime_init();
  const std::vector<int64_t> values{
      std::numeric_limits<int32_t>::min(),
      -1,
      0,
      std::numeric_limits<int32_t>::max()};
  auto source = make_tensor_ptr({2, 2}, values);
  auto same = cast_tensor_int32_or_int64(source, ScalarType::Long);
  ASSERT_TRUE(same.ok());
  EXPECT_EQ(same->get(), source.get());
  auto narrowed = cast_tensor_int32_or_int64(source, ScalarType::Int);
  ASSERT_TRUE(narrowed.ok());
  auto widened = cast_tensor_int32_or_int64(*narrowed, ScalarType::Long);
  ASSERT_TRUE(widened.ok());
  EXPECT_EQ((*widened)->size(0), 2);
  EXPECT_EQ((*widened)->size(1), 2);
  for (size_t index = 0; index < values.size(); ++index) {
    EXPECT_EQ((*narrowed)->const_data_ptr<int32_t>()[index], values[index]);
    EXPECT_EQ((*widened)->const_data_ptr<int64_t>()[index], values[index]);
  }
  auto same_int32 = cast_tensor_int32_or_int64(*narrowed, ScalarType::Int);
  ASSERT_TRUE(same_int32.ok());
  EXPECT_EQ(same_int32->get(), narrowed->get());
}

TEST(IntegerTensorCastTest, RejectsOverflowAndNonIntegerTypes) {
  executorch::runtime::runtime_init();
  for (int64_t value :
       {static_cast<int64_t>(std::numeric_limits<int32_t>::min()) - 1,
        static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1}) {
    auto source = make_tensor_ptr({1}, std::vector<int64_t>{value});
    EXPECT_EQ(
        cast_tensor_int32_or_int64(source, ScalarType::Int).error(),
        executorch::runtime::Error::InvalidArgument);
  }
  auto source = make_tensor_ptr({1}, std::vector<int64_t>{1});
  EXPECT_EQ(
      cast_tensor_int32_or_int64(source, ScalarType::Float).error(),
      executorch::runtime::Error::InvalidArgument);
  auto floating = make_tensor_ptr({1}, std::vector<float>{1});
  EXPECT_EQ(
      cast_tensor_int32_or_int64(floating, ScalarType::Int).error(),
      executorch::runtime::Error::InvalidArgument);
}

TEST(IntegerTensorCastTest, PreservesColumnMajorLayoutInBothDirections) {
  executorch::runtime::runtime_init();
  for (auto source_dtype : {ScalarType::Int, ScalarType::Long}) {
    auto source = source_dtype == ScalarType::Int
        ? make_tensor_ptr(
              {2, 3}, std::vector<int32_t>{1, 4, 2, 5, 3, 6}, {1, 0}, {1, 2})
        : make_tensor_ptr(
              {2, 3}, std::vector<int64_t>{1, 4, 2, 5, 3, 6}, {1, 0}, {1, 2});
    const auto target_dtype =
        source_dtype == ScalarType::Int ? ScalarType::Long : ScalarType::Int;
    auto result = cast_tensor_int32_or_int64(source, target_dtype);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ((*result)->scalar_type(), target_dtype);
    ASSERT_EQ((*result)->size(0), 2);
    ASSERT_EQ((*result)->size(1), 3);
    EXPECT_EQ((*result)->strides()[0], 1);
    EXPECT_EQ((*result)->strides()[1], 2);
    for (int row = 0; row < 2; ++row) {
      for (int col = 0; col < 3; ++col) {
        const auto offset =
            row * (*result)->strides()[0] + col * (*result)->strides()[1];
        const int64_t actual = target_dtype == ScalarType::Long
            ? (*result)->const_data_ptr<int64_t>()[offset]
            : (*result)->const_data_ptr<int32_t>()[offset];
        EXPECT_EQ(actual, row * 3 + col + 1);
      }
    }
  }
}

class ConvertToBFloat16Test : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(ConvertToBFloat16Test, ConvertsFloatTensorData) {
  auto source_tensor = make_tensor_ptr<float>(
      {2, 2}, std::vector<float>{0.0f, 1.5f, -2.0f, 3.25f});

  auto result = convert_to_bfloat16(source_tensor);
  ASSERT_TRUE(result.ok());
  auto bf16_tensor = *result;

  EXPECT_EQ(bf16_tensor->scalar_type(), ScalarType::BFloat16);
  EXPECT_EQ(bf16_tensor->numel(), source_tensor->numel());

  auto src_sizes = source_tensor->sizes();
  auto dst_sizes = bf16_tensor->sizes();
  ASSERT_EQ(dst_sizes.size(), src_sizes.size());
  for (size_t dim = 0; dim < dst_sizes.size(); ++dim) {
    EXPECT_EQ(dst_sizes[dim], src_sizes[dim]);
  }

  const auto* converted_data = bf16_tensor->const_data_ptr<::c10::BFloat16>();
  const auto* original_data = source_tensor->const_data_ptr<float>();
  ASSERT_NE(converted_data, nullptr);
  ASSERT_NE(original_data, nullptr);

  for (size_t i = 0; i < static_cast<size_t>(source_tensor->numel()); ++i) {
    EXPECT_NEAR(static_cast<float>(converted_data[i]), original_data[i], 1e-2f);
  }
}

TEST_F(ConvertToBFloat16Test, RejectsNonFloatTensor) {
  auto non_float_tensor =
      make_tensor_ptr<int64_t>({3}, std::vector<int64_t>{1, 2, 3});

  auto result = convert_to_bfloat16(non_float_tensor);
  EXPECT_FALSE(result.ok());
  EXPECT_EQ(result.error(), ::executorch::runtime::Error::InvalidArgument);
}

TEST(Utf8CompletePrefixLenTest, HandlesAsciiAndMultiByteBoundaries) {
  EXPECT_EQ(utf8_complete_prefix_len(""), 0u);
  EXPECT_EQ(utf8_complete_prefix_len("ascii"), 5u);

  // Complete multi-byte characters are fully consumed.
  EXPECT_EQ(utf8_complete_prefix_len("\xc3\xa9"), 2u); // é   (2-byte)
  EXPECT_EQ(utf8_complete_prefix_len("\xe2\x82\xac"), 3u); // €   (3-byte)
  EXPECT_EQ(utf8_complete_prefix_len("\xf0\x9f\x98\x80"), 4u); // 😀 (4-byte)

  // A character split across the end is held back (not counted).
  EXPECT_EQ(utf8_complete_prefix_len("\xc3"), 0u); // 1/2 of é
  EXPECT_EQ(utf8_complete_prefix_len("\xe2\x82"), 0u); // 2/3 of €
  EXPECT_EQ(utf8_complete_prefix_len("\xf0\x9f\x98"), 0u); // 3/4 of 😀

  // A complete prefix followed by a split character keeps the complete part.
  EXPECT_EQ(utf8_complete_prefix_len("hi\xe2\x82"), 2u);
  EXPECT_EQ(utf8_complete_prefix_len("\xe2\x82\xac\xf0\x9f"), 3u);

  // An invalid lead byte counts as length 1 (emitted, not stalled).
  EXPECT_EQ(utf8_complete_prefix_len("\x80"), 1u);
}

TEST(StopSafePrefixLenTest, NoStopsEmitsEverything) {
  bool hit = true;
  EXPECT_EQ(stop_safe_prefix_len("hello world", {}, hit), 11u);
  EXPECT_FALSE(hit);
}

TEST(StopSafePrefixLenTest, SingleByteStopMissEmitsEverything) {
  bool hit = true;
  const std::string text = "caf\xc3\xa9";
  EXPECT_EQ(stop_safe_prefix_len(text, {"Z"}, hit), text.size());
  EXPECT_FALSE(hit);
}

TEST(StopSafePrefixLenTest, EmptyStopsDoNotHoldBack) {
  bool hit = true;
  EXPECT_EQ(stop_safe_prefix_len("hello", {""}, hit), 5u);
  EXPECT_FALSE(hit);
}

TEST(StopSafePrefixLenTest, StopFoundReturnsEarliestOffsetAndExcludesIt) {
  bool hit = false;
  // "STOP" begins at offset 6; emit "Hello " (6 bytes), drop the stop and rest.
  EXPECT_EQ(stop_safe_prefix_len("Hello STOP there", {"STOP"}, hit), 6u);
  EXPECT_TRUE(hit);
  // Earliest of several wins.
  hit = false;
  EXPECT_EQ(stop_safe_prefix_len("aXbY", {"Y", "X"}, hit), 1u);
  EXPECT_TRUE(hit);
}

TEST(StopSafePrefixLenTest, EarliestStopWinsEvenWhenLongerStopSetsHoldBack) {
  bool hit = false;
  EXPECT_EQ(stop_safe_prefix_len("abcXtail", {"LONGSTOP", "X"}, hit), 3u);
  EXPECT_TRUE(hit);
}

TEST(StopSafePrefixLenTest, HoldsBackPossiblePartialStopTail) {
  bool hit = false;
  // Only the trailing "ST" can complete "STOP".
  EXPECT_EQ(stop_safe_prefix_len("hi ST", {"STOP"}, hit), 3u);
  EXPECT_FALSE(hit);
}

TEST(StopSafePrefixLenTest, OrdinaryUtf8IsEmittedImmediately) {
  bool hit = false;
  // An unrelated stop must not retain a complete UTF-8 character.
  const std::string text = "ab\xe2\x82\xac";
  const size_t safe = stop_safe_prefix_len(text, {"XX"}, hit);
  EXPECT_FALSE(hit);
  EXPECT_EQ(safe, text.size());
}

TEST(StopSafePrefixLenTest, OrdinaryTextDoesNotWaitForLongStops) {
  bool hit = false;
  EXPECT_EQ(stop_safe_prefix_len("Hello", {"<|im_end|>"}, hit), 5u);
  EXPECT_FALSE(hit);
  EXPECT_EQ(stop_safe_prefix_len("Hi STX", {"STOP"}, hit), 6u);
  EXPECT_FALSE(hit);
  EXPECT_EQ(
      stop_safe_prefix_len(
          std::string(4000, 'a'),
          {std::string(4000, 'c'), std::string(4000, 'a') + "b"},
          hit),
      0u);
  EXPECT_FALSE(hit);
}

TEST(StopSafePrefixLenTest, RetainsLongestOverlappingPrefix) {
  bool hit = false;
  EXPECT_EQ(stop_safe_prefix_len("Hi ababa", {"ababc", "ababab"}, hit), 3u);
  EXPECT_FALSE(hit);
  EXPECT_EQ(stop_safe_prefix_len("Hi ababaX", {"ababc", "ababab"}, hit), 9u);
  EXPECT_FALSE(hit);
}

TEST(StopSafePrefixLenTest, RetainsUtf8StopPrefixUntilResolved) {
  bool hit = false;
  const std::string prefix = "ab\xe2\x82\xac";
  const std::string stop =
      "\xe2\x82\xac"
      "END";
  EXPECT_EQ(stop_safe_prefix_len(prefix, {stop}, hit), 2u);
  EXPECT_FALSE(hit);
  EXPECT_EQ(stop_safe_prefix_len(prefix + "X", {stop}, hit), prefix.size() + 1);
  EXPECT_FALSE(hit);
  EXPECT_EQ(stop_safe_prefix_len(prefix + "ENDtail", {stop}, hit), 2u);
  EXPECT_TRUE(hit);
}

TEST(StopSafePrefixLenTest, HoldBackWithIncompleteUtf8TailSnapsToBoundary) {
  bool hit = false;
  const std::string text = "ab\xe2\x82";
  EXPECT_EQ(stop_safe_prefix_len(text, {"XX"}, hit), 2u);
  EXPECT_FALSE(hit);
}

TEST(StopSafePrefixLenTest, HoldZeroDoesNotEmitDanglingUtf8LeadByte) {
  bool hit = false;
  const std::string text = "ab\xc3";
  EXPECT_EQ(stop_safe_prefix_len(text, {"Z"}, hit), 2u);
  EXPECT_FALSE(hit);
}

::executorch::runtime::Result<int32_t> make_int_result(int32_t value, bool ok) {
  if (ok) {
    return value;
  }
  return ::executorch::runtime::Error::InvalidArgument;
}

// Uses ET_UNWRAP_TOKENIZER in expression position (on a prvalue, like real call
// sites) to pin its expression-form contract (see util.h): a change requiring a
// variable-name argument would stop this from compiling.
::executorch::runtime::Error
unwrap_tokenizer_expression(int32_t value, bool ok, int32_t& out) {
  out = ET_UNWRAP_TOKENIZER(make_int_result(value, ok));
  return ::executorch::runtime::Error::Ok;
}

TEST_F(ConvertToBFloat16Test, EtUnwrapTokenizerExpressionForm) {
  int32_t out = -1;
  auto ok_err = unwrap_tokenizer_expression(7, /*ok=*/true, out);
  EXPECT_EQ(ok_err, ::executorch::runtime::Error::Ok);
  EXPECT_EQ(out, 7);

  out = -1;
  auto bad_err = unwrap_tokenizer_expression(9, /*ok=*/false, out);
  EXPECT_EQ(bad_err, ::executorch::runtime::Error::InvalidArgument);
  EXPECT_EQ(out, -1);
}

} // namespace

TEST(StopSafePrefix, ReportsSelectedIndexIncludingTies) {
  bool hit = false;
  size_t index = 99;
  EXPECT_EQ(
      stop_safe_prefix_len("a<|eom|>", {"<|", "<|eom|>"}, hit, &index), 1u);
  EXPECT_TRUE(hit);
  EXPECT_EQ(index, 0u);
  EXPECT_EQ(
      stop_safe_prefix_len("a<|eom|>", {"<|eom|>", "<|"}, hit, &index), 1u);
  EXPECT_EQ(index, 0u);
  EXPECT_EQ(stop_safe_prefix_len("aXbY", {"Y", "X"}, hit, &index), 1u);
  EXPECT_EQ(index, 1u);
  stop_safe_prefix_len("abc", {"X"}, hit, &index);
  EXPECT_FALSE(hit);
  EXPECT_EQ(index, std::string::npos);
}

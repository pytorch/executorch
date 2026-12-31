/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/Text.h>

#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace executorch::extension::audio {
namespace {

TEST(TextTest, SplitsAndStripsWithPythonWhitespace) {
  const std::string text = "  one\ttwo  thrée\n　";

  EXPECT_EQ(
      split_words(text), (std::vector<std::string>{"one", "two", "thrée"}));
  EXPECT_EQ(strip(text), "one\ttwo  thrée");
  EXPECT_EQ(strip(" \n "), "");
}

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST(TextTest, RecognizesUnicodeWhitespace) {
  for (const std::string space : {"\u0085", "\u00a0", "\u2028", "\u3000"}) {
    EXPECT_EQ(strip(space + "a" + space), "a");
    EXPECT_EQ(join(split_words("a" + space + "b")), "a b");
  }
}

TEST(TextTest, AdvancesOneByteOnMalformedUtf8) {
  for (const std::string bytes :
       {"\xc3", "\xe2\x82", "\xc3!", "\xe2(\xa1", "\x80"}) {
    SCOPED_TRACE(bytes);
    size_t i = 0;
    EXPECT_EQ(next_code_point(bytes, i), static_cast<unsigned char>(bytes[0]));
    EXPECT_EQ(i, 1);
    EXPECT_EQ(strip(" " + bytes + " "), bytes);
    EXPECT_EQ(split_words(bytes), std::vector<std::string>{bytes});
  }
}

TEST(TextTest, GroupsSegmentsUntilTheNextOneDoesNotFit) {
  const std::vector<std::string> segments{"a", "b", "cccc", "d", "e"};
  const auto at_most_two = [](size_t begin, size_t end) {
    return end - begin <= 2 && end != 3;
  };
  EXPECT_EQ(
      group_segments(segments, at_most_two),
      (std::vector<std::string>{"a b", "cccc d", "e"}));
  EXPECT_EQ(group_segments({}, at_most_two), std::vector<std::string>{});
}

TEST(TextTest, CapitalizesAsciiAndLatin1Letters) {
  for (const auto& [text, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {"hello", "Hello"},
           {"élan", "Élan"},
           {"þorn", "Þorn"},
           {"÷", "÷"},
           {"ÿ", "ÿ"},
           {"9a", "9a"},
           {"\xe9", "\xe9"}}) {
    std::string result = text;
    capitalize(result);
    EXPECT_EQ(result, expected);
  }
  std::string quoted = "\"été";
  capitalize(quoted, 1);
  EXPECT_EQ(quoted, "\"Été");
}

TEST(TextTest, OnlyAsciiLettersAndDigitsAreAlphanumeric) {
  EXPECT_TRUE(is_ascii_alnum('A'));
  EXPECT_TRUE(is_ascii_alnum('z'));
  EXPECT_TRUE(is_ascii_alnum('0'));
  EXPECT_FALSE(is_ascii_alnum('_'));
  EXPECT_FALSE(is_ascii_alnum('\xe9'));
}

} // namespace
} // namespace executorch::extension::audio

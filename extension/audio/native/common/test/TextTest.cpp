// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/common/Text.h>

#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace executorch::extension::audio {
namespace {

TEST(TextTest, SplitsAndStripsWithPythonWhitespace) {
  const std::string text = "  one\ttwo  thrée\n　";

  EXPECT_EQ(
      split_words(text),
      (std::vector<std::string>{"one", "two", "thrée"}));
  EXPECT_EQ(strip(text), "one\ttwo  thrée");
  EXPECT_EQ(strip(" \n "), "");
}

} // namespace
} // namespace executorch::extension::audio

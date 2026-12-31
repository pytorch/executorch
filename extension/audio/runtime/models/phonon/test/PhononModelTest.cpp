/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/phonon/PhononModel.h>

#include <iterator>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace executorch::extension::audio::phonon {
namespace {

size_t count_words(const std::string& text) {
  std::istringstream words(text);
  return std::distance(
      std::istream_iterator<std::string>(words),
      std::istream_iterator<std::string>());
}

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST(PhononModelTest, PreparesText) {
  EXPECT_EQ(prepare_text("   "), std::make_pair(std::string(), 3));
  EXPECT_EQ(
      prepare_text("  hello   world "),
      std::make_pair(std::string("Hello world."), 3));
  EXPECT_EQ(
      prepare_text("one two three four five?"),
      std::make_pair(std::string("One two three four five?"), 1));
  EXPECT_EQ(prepare_text("élan"), std::make_pair(std::string("élan."), 3));
  EXPECT_EQ(prepare_text("café"), std::make_pair(std::string("Café"), 3));
}

TEST(PhononModelTest, SplitsSentencesIntoChunks) {
  const std::string text = "One two three. Four five six seven. Eight.";
  EXPECT_EQ(
      split_sentences(text, count_words, 4),
      (std::vector<std::string>{
          "One two three.", "Four five six seven.", "Eight."}));
  EXPECT_EQ(
      split_sentences(text, count_words, 100), std::vector<std::string>{text});
  EXPECT_EQ(
      split_sentences("a b c d e", count_words, 2),
      (std::vector<std::string>{"a b", "c d", "e"}));
}

TEST(PhononModelTest, KeepsOversizedWordsWhole) {
  const auto count_chars = [](const std::string& text) { return text.size(); };
  EXPECT_EQ(
      split_sentences("a bbbbbb c", count_chars, 3),
      (std::vector<std::string>{"a", "bbbbbb", "c"}));
}

} // namespace
} // namespace executorch::extension::audio::phonon

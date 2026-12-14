// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/models/phonon/PhononModel.h>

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

TEST(PhononModelTest, PreparesText) {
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

} // namespace
} // namespace executorch::extension::audio::phonon

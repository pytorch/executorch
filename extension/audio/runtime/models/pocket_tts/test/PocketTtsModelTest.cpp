/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsModel.h>

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace executorch::extension::audio::pocket_tts {
namespace {

constexpr int64_t kPeriod = 0, kBang = 1, kOne = 2, kTwo = 3, kThree = 4,
                  kFour = 5;
const std::vector<int64_t> kSentenceEnds{kPeriod, kBang};

std::string decode(std::span<const int64_t> tokens) {
  const std::vector<std::string> pieces{
      ".", "!", " One", " two", " three", " four"};
  std::string text;
  for (const int64_t token : tokens) {
    text += pieces[token];
  }
  return text.starts_with(' ') ? text.substr(1) : text;
}

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST(PocketTtsModelTest, PreparesTextLikePocketTts) {
  EXPECT_EQ(prepare_text("  hello world "), "Hello world.");
  EXPECT_EQ(prepare_text("one\ntwo\r\nthree?"), "One two three?");
  EXPECT_EQ(prepare_text("a   b    c"), "A  b  c.");
  EXPECT_EQ(prepare_text("\"Quoted\""), "\"Quoted\"");
  EXPECT_THROW(prepare_text(" \n "), std::invalid_argument);
}

TEST(PocketTtsModelTest, MergesSentencesUpToTheTokenLimit) {
  const std::vector<int64_t> tokens{
      kOne, kTwo, kPeriod, kThree, kBang, kFour, kPeriod};

  EXPECT_EQ(
      split_sentences(tokens, kSentenceEnds, decode, 3),
      (std::vector<std::string>{"One two.", "three!", "four."}));
  EXPECT_EQ(
      split_sentences(tokens, kSentenceEnds, decode, 4),
      (std::vector<std::string>{"One two.", "three! four."}));
  EXPECT_EQ(
      split_sentences(tokens, kSentenceEnds, decode, 50),
      std::vector<std::string>{"One two. three! four."});
}

TEST(PocketTtsModelTest, KeepsRunsOfSentenceEndsAndLongSentencesWhole) {
  EXPECT_EQ(
      split_sentences(
          std::vector<int64_t>{kOne, kPeriod, kPeriod, kTwo, kBang},
          kSentenceEnds,
          decode,
          2),
      (std::vector<std::string>{"One..", "two!"}));
  EXPECT_EQ(
      split_sentences(
          std::vector<int64_t>{kOne, kTwo, kThree, kFour, kPeriod},
          kSentenceEnds,
          decode,
          2),
      std::vector<std::string>{"One two three four."});
}

} // namespace
} // namespace executorch::extension::audio::pocket_tts

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsText.h>
#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsTextNormalizer.h>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace executorch::extension::audio::pocket_tts {
namespace {

constexpr int64_t kPeriod = 0, kBang = 1, kOne = 2, kTwo = 3;
const std::vector<int64_t> kSentenceEnds{kPeriod, kBang};

std::string decode(std::span<const int64_t> tokens) {
  const std::vector<std::string> pieces{".", "!", " One", " two"};
  std::string text;
  for (const int64_t token : tokens) {
    text += pieces[token];
  }
  return text.starts_with(' ') ? text.substr(1) : text;
}

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST(PocketTtsModelTest, NormalizesPunctuationByLanguage) {
  const PocketTtsTextNormalizer normalizer;
  EXPECT_EQ(
      normalizer.normalize(" one\ntwo\r\nthree ", "en"), "One two three.");
  EXPECT_EQ(normalizer.normalize("« déjà; oui »", "fr"), "Déjà, oui.");
  EXPECT_EQ(
      normalizer.normalize("« Ça va ? », dit-il.", "fr"), "Ça va ? dit-il.");
  EXPECT_EQ(normalizer.normalize("Wait —", "en"), "Wait.");
  EXPECT_EQ(normalizer.normalize("\xE9 test", "fr"), "\xE9 test.");
  EXPECT_EQ(normalizer.normalize("¿qué tal?", "es"), "Qué tal?");
  EXPECT_EQ(normalizer.normalize("“hello!”", "en"), "\"Hello!\"");
  EXPECT_EQ(normalizer.normalize(" «  » ", "fr"), "");
}

TEST(PocketTtsModelTest, KeepsPeriodsInsideNumbers) {
  const std::vector<int64_t> tokens{1, kPeriod, 2, kPeriod, 3, kPeriod};
  const auto decode_number = [](std::span<const int64_t> span) {
    const std::vector<std::string> pieces{".", "3", "14", " Next"};
    std::string text;
    for (const auto token : span) {
      text += pieces[token];
    }
    return text;
  };
  EXPECT_EQ(
      split_sentences(tokens, kSentenceEnds, decode_number),
      (std::vector<std::string>{"3.14.", "Next."}));
}

TEST(PocketTtsModelTest, KeepsClosingQuotesWithTheirSentence) {
  const std::vector<int64_t> tokens{1, kPeriod, 2, 3, kPeriod};
  const auto decode_quote = [](std::span<const int64_t> span) {
    const std::vector<std::string> pieces{".", " \"Stop", "\"", " Then"};
    std::string text;
    for (const auto token : span) {
      text += pieces[token];
    }
    return text;
  };
  EXPECT_EQ(
      split_sentences(tokens, kSentenceEnds, decode_quote),
      (std::vector<std::string>{"\"Stop.\"", "Then."}));
}

TEST(PocketTtsModelTest, KeepsRunsOfSentenceEndsTogether) {
  const std::vector<int64_t> tokens{kOne, kPeriod, kPeriod, kTwo, kBang};
  EXPECT_EQ(
      split_sentences(tokens, kSentenceEnds, decode),
      (std::vector<std::string>{"One..", "two!"}));
}

TEST(PocketTtsModelTest, SplitsThreeByteEllipsis) {
  const std::vector<int64_t> tokens{0, 1, 2, 3, 4};
  const auto decode_bytes = [](std::span<const int64_t> span) {
    const std::vector<std::string> pieces{
        " Wait", "\xE2", "\x80", "\xA6", " Next."};
    std::string text;
    for (const auto token : span) {
      text += pieces[token];
    }
    return text;
  };
  EXPECT_EQ(
      split_sentences(tokens, kSentenceEnds, decode_bytes),
      (std::vector<std::string>{"Wait…", "Next."}));
}

} // namespace
} // namespace executorch::extension::audio::pocket_tts

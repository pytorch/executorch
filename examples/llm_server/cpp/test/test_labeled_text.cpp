/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/llm_server/cpp/labeled_text.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <random>

namespace {
using Queue = executorch::examples::llm_server::LabeledText<unsigned>;

TEST(LabeledTextTest, ScalarCanSpanPiecesAndLabelsCanChangeBetweenScalars) {
  Queue q;
  ASSERT_TRUE(q.record(0, "ab\xf0"));
  ASSERT_TRUE(q.record(0, "\x9f\x8c"));
  ASSERT_TRUE(q.record(0, "\x97"));
  ASSERT_TRUE(q.record(7, "xy"));
  std::vector<Queue::Run> runs;
  ASSERT_TRUE(q.consume("a", runs));
  ASSERT_EQ(runs.size(), 1u);
  EXPECT_EQ(runs[0].bytes, 1u);
  ASSERT_TRUE(q.consume("b\xf0\x9f\x8c\x97x", runs));
  ASSERT_EQ(runs.size(), 2u);
  EXPECT_EQ(runs[0].label, 0u);
  EXPECT_EQ(runs[0].bytes, 5u);
  EXPECT_EQ(runs[1].label, 7u);
  EXPECT_EQ(runs[1].bytes, 1u);
  EXPECT_FALSE(q.complete());
  ASSERT_TRUE(q.consume("y", runs));
  EXPECT_TRUE(q.complete());
  EXPECT_EQ(q.frames(), 3u);
  EXPECT_EQ(q.records(), 4u);
}

// Cppcheck parses this file without the GoogleTest TEST macro definition.
// cppcheck-suppress syntaxError
TEST(LabeledTextTest, SplitLabelWithinScalarInvalidatesWholeFrame) {
  Queue q;
  ASSERT_TRUE(q.record(3, "prefix\xe2"));
  ASSERT_TRUE(q.record(4, "\x82\xac"));
  std::vector<Queue::Run> runs{{9, 123}};
  EXPECT_FALSE(q.consume("prefix\xe2\x82\xac", runs));
  ASSERT_EQ(runs.size(), 1u);
  EXPECT_EQ(runs[0].bytes, 123u);
  EXPECT_EQ(q.frames(), 0u);
  EXPECT_FALSE(q.consume("prefix", runs));
  EXPECT_FALSE(q.record(3, "more"));
  EXPECT_FALSE(q.complete());
}

TEST(LabeledTextTest, RejectsMalformedUtf8AndMismatchedText) {
  for (auto invalid :
       {"\x80",
        "\xc0\x80",
        "\xe0\x80\x80",
        "\xed\xa0\x80",
        "\xf0\x8f\xbf\xbf",
        "\xf4\x90\x80\x80",
        "\xf5\x80\x80\x80",
        "\xe2\x82"}) {
    Queue q;
    std::vector<Queue::Run> out;
    ASSERT_TRUE(q.record(1, invalid));
    EXPECT_FALSE(q.consume(invalid, out));
    EXPECT_TRUE(out.empty());
  }
  for (auto invalid : {"", "ac", "abc"}) {
    Queue q;
    std::vector<Queue::Run> out;
    ASSERT_TRUE(q.record(1, "ab"));
    EXPECT_FALSE(q.consume(invalid, out));
    EXPECT_FALSE(q.consume("ab", out));
  }
}

TEST(LabeledTextTest, RepairsOnlySourceMatchedPermittedRuns) {
  auto permitted = [](unsigned label) { return label != 0; };
  Queue q;
  ASSERT_TRUE(q.record(1, "ok\xe2"));
  ASSERT_TRUE(q.record(1, "\x82"));
  ASSERT_TRUE(q.record(0, "!"));
  ASSERT_TRUE(q.record(2, "\xff"));
  std::vector<Queue::Run> runs;
  std::optional<std::string> render;
  ASSERT_TRUE(
      q.consume_for_display("ok\xe2\x82!\xff", runs, permitted, render));
  ASSERT_EQ(render, "ok\xef\xbf\xbd!\xef\xbf\xbd");
  ASSERT_EQ(runs.size(), 3u);
  EXPECT_EQ(runs[0].bytes, 5u);
  EXPECT_EQ(runs[1].bytes, 1u);
  EXPECT_EQ(runs[2].bytes, 3u);
  EXPECT_TRUE(q.complete());
  for (const auto& input : {std::string("\xff"), std::string("\xfe")}) {
    Queue strict;
    ASSERT_TRUE(strict.record(0, "\xff"));
    EXPECT_FALSE(strict.consume_for_display(input, runs, permitted, render));
    EXPECT_EQ(strict.frames(), 0u);
    EXPECT_TRUE(strict.invalid());
  }
  Queue mismatch;
  ASSERT_TRUE(mismatch.record(1, "\xff"));
  EXPECT_FALSE(mismatch.consume_for_display("\xfe", runs, permitted, render));
  for (const char* tail : {"\x82", "\x82\xac"}) {
    Queue split;
    ASSERT_TRUE(split.record(1, "\xe2"));
    ASSERT_TRUE(split.record(2, tail));
    EXPECT_FALSE(split.consume_for_display(
        std::string("\xe2") + tail, runs, permitted, render));
    EXPECT_TRUE(split.invalid());
  }
}

TEST(LabeledTextTest, ReplacementProjectionMatchesOrdinaryJsonRendering) {
  using Json = nlohmann::json;
  std::mt19937 gen(42);
  for (unsigned k = 0; k < 4096; ++k) {
    std::string raw(1 + k % 11, '\0');
    for (auto& c : raw)
      c = static_cast<char>(gen() & 255);
    Queue q;
    for (size_t i = 0; i < raw.size(); ++i) {
      ASSERT_TRUE(q.record(1, std::string_view(raw).substr(i, 1)));
    }
    std::vector<Queue::Run> parts;
    std::optional<std::string> render;
    ASSERT_TRUE(q.consume_for_display(
        raw, parts, [](unsigned) { return true; }, render));
    const auto stock =
        Json(raw).dump(-1, ' ', false, Json::error_handler_t::replace);
    EXPECT_EQ(Json(render.value_or(raw)).dump(), stock);
    EXPECT_EQ(parts.at(0).bytes, render ? render->size() : raw.size());
  }
}

TEST(LabeledTextTest, BoundsUnconsumedPiecesAndBytesAndReleasesConsumedBudget) {
  Queue q(3, 2);
  std::vector<Queue::Run> out;
  ASSERT_TRUE(q.record(1, "ab"));
  ASSERT_TRUE(q.record(2, "c"));
  ASSERT_TRUE(q.consume("ab", out));
  ASSERT_TRUE(q.record(1, "de"));
  EXPECT_FALSE(q.record(1, "f"));
  Queue bytes(1, 10);
  EXPECT_FALSE(bytes.record(0, "ab"));
  Queue pieces(10, 1);
  ASSERT_TRUE(pieces.record(0, "ab"));
  ASSERT_TRUE(pieces.consume("a", out));
  EXPECT_FALSE(pieces.record(0, "c"));
}
} // namespace

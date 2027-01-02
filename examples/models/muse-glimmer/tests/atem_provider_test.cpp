/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/atem/atem_provider.h>
#include <executorch/examples/models/muse-glimmer/runtime/atem/legacy_request.h>
#include <executorch/examples/models/muse-glimmer/runtime/atem/prose_scanner.h>
#include <executorch/extension/llm/serving/detail/text_output.h>
#include <gtest/gtest.h>
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <cstdlib>
#include <map>
#include <string>

namespace executorch::extension::llm::muse_glimmer::atem {
namespace {
using Json = nlohmann::json;
using Token = batching::Token;
constexpr Token kEOS = 200001, kEOT = 200008, kEOM = 200007, kStartID = 200022,
                kMessageID = 200023;
TEST(GlimmerAtem, LegacyWorkerRejectsConstraintBeforeGeneration) {
  EXPECT_NO_THROW(validate_legacy_request(Json{{"prompt", "hi"}}));
  EXPECT_THROW(
      validate_legacy_request(
          Json{{"prompt", "hi"}, {"atem_grammar", nullptr}}),
      std::invalid_argument);
}
TEST(GlimmerAtem, ProseControlRequiresUnprotectedBoundary) {
  SelectiveScan s;
  ASSERT_TRUE(s.consume("```text\nquoted"));
  EXPECT_EQ(s.on_eom(), EomAction::Literal);
  ASSERT_TRUE(s.consume("\n```\n"));
  EXPECT_EQ(s.on_eom(), EomAction::Boundary);
  s.reset();
  ASSERT_TRUE(s.consume("Here is <atem:invoke name=\"example\">"));
  EXPECT_EQ(s.on_eom(), EomAction::Boundary);
}
class GlimmerAtemTokenizerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* path = std::getenv("MUSE_GLIMMER_HF_DIR");
    if (!path || !*path)
      GTEST_SKIP()
          << "Set MUSE_GLIMMER_HF_DIR to the Glimmer 1.5 tokenizer directory";
    ASSERT_EQ(hf.load(path), tokenizers::Error::Ok);
    provider = make_provider(path, 202048, {kEOS, kEOT});
  }
  std::vector<Token> encode(const std::string& text) {
    auto result = hf.encode(text, 0, 0);
    if (!result.ok())
      throw std::runtime_error("tokenization failed");
    return *result;
  }
  std::string spec(
      std::vector<std::string> names = {"calc"},
      std::string preamble = {}) {
    return Json{
        {"type", "atem_selective_v1"}, {"names", names}, {"preamble", preamble}}
        .dump();
  }
  tokenizers::HFTokenizer hf;
  executorch::examples::llm_server::GenerationConstraintProvider provider;
};
TEST_F(GlimmerAtemTokenizerTest, ThreeWayHeaderAndForkedMasks) {
  auto prepared = provider.compile(spec({"tool_0", "tool_1", "tool_2"}));
  auto owner = prepared.constraint->fork();
  ASSERT_TRUE(owner);
  for (auto t : encode(" to=tool_"))
    ASSERT_TRUE(owner->accept(t));
  std::vector<int32_t> bits(202048 / 32);
  ASSERT_TRUE(owner->fill_mask(bits.data(), bits.size()));
  std::vector<int> allowed;
  for (int i = 0; i < 202048; i++)
    if ((static_cast<uint32_t>(bits[i / 32]) >> (i % 32)) & 1u)
      allowed.push_back(i);
  EXPECT_EQ(allowed, (std::vector<int>{28, 29, 30}));
  for (auto digit : allowed) {
    auto trial = owner->fork();
    ASSERT_TRUE(trial->accept(digit));
    ASSERT_TRUE(trial->accept(kMessageID));
    EXPECT_FALSE(trial->accept(kEOT));
    EXPECT_FALSE(trial->on_retained({static_cast<Token>(digit)}, true));
  }
  auto rejected = owner->fork();
  EXPECT_FALSE(rejected->accept(kEOS));
  Json metadata;
  EXPECT_FALSE(prepared.proof->finish({}, metadata));
  EXPECT_THROW(provider.compile(spec({"self"})), std::invalid_argument);
  EXPECT_THROW(provider.compile(spec({"dup", "dup"})), std::invalid_argument);
  EXPECT_THROW(
      provider.compile(spec({"calc"}, " to=other")), std::invalid_argument);
}
TEST_F(GlimmerAtemTokenizerTest, MismatchDoesNotPublishRetainedBytes) {
  auto p = provider.compile(spec());
  auto owner = p.constraint->fork();
  auto t = encode(" to=self").front();
  ASSERT_TRUE(owner->accept(t));
  EXPECT_FALSE(owner->on_retained({kEOS}, false));
  Json meta;
  EXPECT_FALSE(p.proof->annotate(" to", meta));
  EXPECT_FALSE(p.proof->finish({}, meta));
}
TEST_F(GlimmerAtemTokenizerTest, PrefilledUserReceiptOutlivesItsRootAndOwner) {
  const std::string marker =
      std::string("<") + char(124) + "message" + char(124) + ">";
  auto prepared = provider.compile(spec({"calc"}, " to=user" + marker));
  auto owner = prepared.constraint->fork();
  ASSERT_TRUE(owner->unrestricted_next());
  prepared.constraint.reset();
  auto ids = encode("message");
  for (auto id : ids)
    ASSERT_TRUE(owner->accept(id));
  ASSERT_TRUE(owner->accept(kEOT));
  auto retained = ids;
  retained.push_back(kEOT);
  ASSERT_TRUE(owner->on_retained(retained, true));
  owner.reset();
  Json extra;
  ASSERT_TRUE(prepared.proof->annotate("message", extra));
  EXPECT_EQ(
      extra["atem_stream"]["parts"], Json::array({Json::array({"user", 7})}));
  ASSERT_TRUE(prepared.proof->finish(ids, extra));
  EXPECT_TRUE(extra["atem_body_spans"].empty());
  EXPECT_TRUE(extra["atem_channel_headers"].empty());
}
TEST_F(GlimmerAtemTokenizerTest, ToolArgumentScalarPrefixesAtLengthAreHidden) {
  const std::vector<Token> moon{183, 253, 234, 245}; // F0 9F 8C 97
  for (size_t n = 1; n <= moon.size(); ++n) {
    SCOPED_TRACE(n);
    auto p = provider.compile(spec());
    auto owner = p.constraint->fork();
    auto ids = encode(" to=calc");
    const auto header = ids.size();
    ids.push_back(kMessageID);
    const std::string opener =
        "<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"x\">";
    auto body = encode(opener);
    ids.insert(ids.end(), body.begin(), body.end());
    ids.insert(ids.end(), moon.begin(), moon.begin() + n);
    std::string display;
    size_t repaired = 0, frames = 0;
    serving::detail::TextOutput output(
        hf, 1, {kEOS, kEOT}, {}, [&](const std::string& raw) {
          Json extra;
          std::optional<std::string> replacement;
          ASSERT_TRUE(p.proof->annotate_for_wire(raw, extra, replacement));
          const auto& text = replacement ? *replacement : raw;
          display += text;
          repaired += replacement.has_value();
          EXPECT_EQ(extra["atem_stream"]["seq"], frames++);
          EXPECT_EQ(
              extra["atem_stream"]["parts"],
              Json::array({Json::array({"hidden", text.size()})}));
        });
    for (size_t i = 0; i < ids.size(); ++i) {
      ASSERT_TRUE(owner->accept(ids[i]));
      ASSERT_TRUE(owner->on_retained({ids[i]}, i + 1 == ids.size()));
      ASSERT_EQ(output.append({ids[i]}), runtime::Error::Ok);
    }
    output.finish();
    const auto marker = hf.decode(0, kMessageID);
    ASSERT_TRUE(marker.ok());
    EXPECT_EQ(
        display,
        " to=calc" + *marker + opener +
            (n == moon.size() ? "\xf0\x9f\x8c\x97" : "\xef\xbf\xbd"));
    EXPECT_EQ(repaired, n == moon.size() ? 0u : 1u);
    ASSERT_EQ(
        output.generated_token_ids(), std::optional<std::vector<Token>>(ids));
    Json done;
    ASSERT_TRUE(p.proof->finish(ids, done));
    EXPECT_EQ(done["atem_stream_frames"], frames);
    EXPECT_TRUE(done["atem_body_spans"].empty());
    EXPECT_EQ(
        done["atem_channel_headers"],
        Json::array({Json::array({header, "calc"})}));
  }
}

TEST_F(
    GlimmerAtemTokenizerTest,
    OnlyTheWireRenderingChangesForDamagedBodyData) {
  // FF and the literal encoding EF BF BD display identically. Neither may
  // become public text. The native terminal IDs must still distinguish them.
  for (bool damaged : {false, true}) {
    SCOPED_TRACE(damaged);
    auto p = provider.compile(spec());
    auto owner = p.constraint->fork();
    auto ids = encode(" to=calc");
    ids.push_back(kMessageID);
    const auto begin = ids.size();
    const auto append = [&](const std::vector<Token>& part) {
      ids.insert(ids.end(), part.begin(), part.end());
    };
    append(encode(
        "<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"x\">"));
    append(damaged ? std::vector<Token>{12} : encode("\xef\xbf\xbd"));
    append(encode("data</atem:parameter></atem:invoke></atem:function_calls>"));
    const auto end = ids.size();
    append({kEOM, kStartID});
    append(encode("assistant to=user"));
    ids.push_back(kMessageID);
    append(encode("OK"));
    auto retained = ids;
    retained.push_back(kEOT);
    for (auto id : retained)
      ASSERT_TRUE(owner->accept(id));
    ASSERT_TRUE(owner->on_retained(retained, true));
    std::string raw;
    serving::detail::TextOutput output(
        hf, 1, {kEOS, kEOT}, {}, [&](const std::string& piece) {
          raw += piece;
        });
    ASSERT_EQ(output.append(retained), runtime::Error::Ok);
    output.finish();
    ASSERT_EQ(
        output.generated_token_ids(), std::optional<std::vector<Token>>(ids));
    std::optional<std::string> replacement;
    Json extra;
    ASSERT_TRUE(p.proof->annotate_for_wire(raw, extra, replacement));
    EXPECT_EQ(replacement.has_value(), damaged);
    const auto& text = replacement ? *replacement : raw;
    EXPECT_EQ(
        Json(text).dump(),
        Json(raw).dump(-1, ' ', false, Json::error_handler_t::replace));
    EXPECT_EQ(
        extra["atem_stream"]["parts"],
        Json::array(
            {Json::array({"hidden", text.size() - 2}),
             Json::array({"user", 2})}));
    Json done;
    ASSERT_TRUE(p.proof->finish(ids, done));
    EXPECT_EQ(
        done["atem_body_spans"],
        Json::array({Json::array({begin, end, "calc"})}));
  }
}

TEST_F(GlimmerAtemTokenizerTest, BodyRepairNeverAcceptsChangedSourceOrControl) {
  auto root = provider.compile(spec());
  auto header = root.constraint->fork();
  EXPECT_FALSE(header->accept(12)); // FF is not a header token.
  const auto marker = hf.decode(0, kMessageID);
  ASSERT_TRUE(marker.ok());
  for (bool wrong_source : {false, true}) {
    auto p = provider.compile(spec({"calc"}, " to=calc" + *marker));
    auto owner = p.constraint->fork();
    auto prefix = encode(
        "<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"x\">");
    for (auto id : prefix)
      ASSERT_TRUE(owner->accept(id));
    ASSERT_TRUE(owner->on_retained(prefix, false));
    Json extra;
    ASSERT_TRUE(p.proof->annotate(
        "<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"x\">",
        extra));
    ASSERT_TRUE(owner->accept(12));
    ASSERT_TRUE(owner->on_retained({12}, true));
    std::optional<std::string> replacement;
    if (wrong_source) {
      // Both bytes render U+FFFD, but FE was not retained.
      EXPECT_FALSE(p.proof->annotate_for_wire("\xfe", extra, replacement));
    } else {
      EXPECT_FALSE(p.proof->annotate("\xff", extra)); // strict (not wire) mode
    }
    prefix.push_back(12);
    EXPECT_FALSE(p.proof->finish(prefix, extra));
  }
}

TEST_F(GlimmerAtemTokenizerTest, OnlyCommittedRolesAndBodyArePublished) {
  auto p = provider.compile(spec());
  auto owner = p.constraint->fork();
  std::vector<Token> ids, pending;
  std::map<std::string, std::string> visible;
  size_t frames = 0;
  serving::detail::TextOutput output(
      hf, 1, {kEOS, kEOT}, {}, [&](const std::string& text) {
        Json extra;
        ASSERT_TRUE(p.proof->annotate(text, extra));
        auto& frame = extra.at("atem_stream");
        EXPECT_EQ(frame.at("seq"), frames++);
        size_t at = 0;
        for (auto& part : frame.at("parts")) {
          auto len = part.at(1).get<size_t>();
          ASSERT_LE(at + len, text.size());
          visible[part.at(0).get<std::string>()] += text.substr(at, len);
          at += len;
        }
        EXPECT_EQ(at, text.size());
      });
  auto flush = [&](bool terminal = false) {
    if (pending.empty())
      return;
    ASSERT_TRUE(owner->on_retained(pending, terminal));
    ASSERT_EQ(output.append(pending), runtime::Error::Ok);
    pending.clear();
  };
  auto token = [&](Token t) {
    auto trial = owner->fork();
    ASSERT_TRUE(trial);
    ASSERT_TRUE(trial->accept(t));
    ASSERT_TRUE(owner->accept(t));
    pending.push_back(t);
    if (t != kEOT && t != kEOS)
      ids.push_back(t);
    if (pending.size() == 4 && t != kEOT)
      flush();
  };
  auto text = [&](const std::string& s) {
    for (auto t : encode(s))
      token(t);
  };
  text(" to=self");
  token(kMessageID);
  EXPECT_TRUE(owner->unrestricted_next());
  text("Note.\n```\n");
  token(kEOM);
  text("\n```\n");
  flush();
  ASSERT_GT(frames, 0);
  token(kEOM);
  token(kStartID);
  text("assistant to=commentary");
  token(kMessageID);
  text("Checking.");
  token(kEOM);
  token(kStartID);
  text("assistant to=calc");
  token(kMessageID);
  EXPECT_FALSE(owner->unrestricted_next());
  size_t begin = ids.size();
  text(
      "<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"x\">hi");
  token(kEOM);
  text("</atem:parameter></atem:invoke></atem:function_calls>");
  size_t end = ids.size();
  token(kEOM);
  token(kStartID);
  text("assistant to=user");
  token(kMessageID);
  // Three one-byte Glimmer pieces form a single UTF-8 scalar across bursts.
  for (Token t : {169, 224, 118}) {
    token(t);
    flush();
  }
  text("Done.");
  token(kEOT);
  flush(true);
  output.finish();
  ASSERT_TRUE(output.generated_token_ids().has_value());
  EXPECT_EQ(*output.generated_token_ids(), ids);
  EXPECT_EQ(
      visible["user"],
      "\xe2\x82\xac"
      "Done.");
  EXPECT_EQ(visible["self"], "Note.\n```\n<|eom|>\n```\n");
  EXPECT_EQ(visible["commentary"], "Checking.");
  Json terminal;
  ASSERT_TRUE(p.proof->finish(ids, terminal));
  EXPECT_EQ(terminal["atem_stream_frames"], frames);
  EXPECT_EQ(
      terminal["atem_body_spans"],
      Json::array({Json::array({begin, end, "calc"})}));
  EXPECT_EQ(terminal["atem_channel_headers"].size(), 4);
}
} // namespace
} // namespace executorch::extension::llm::muse_glimmer::atem

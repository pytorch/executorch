/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/atem/atem_provider.h>
#include <executorch/examples/models/muse-glimmer/runtime/atem/prose_scanner.h>
#include <executorch/extension/llm/serving/detail/text_output.h>
#include <gtest/gtest.h>
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <optional>

namespace executorch::extension::llm::muse_glimmer::atem {
namespace {
using Json = nlohmann::json;
using Token = batching::Token;
using Tokens = std::vector<Token>;
constexpr Token kEot = 200008, kEom = 200007, kStartId = 200022,
                kMessageId = 200023;
void append(Tokens& dest, const Tokens& src) {
  dest.insert(dest.end(), src.begin(), src.end());
}
struct Observed {
  Json receipt;
  std::map<std::string, std::string> roles;
};
class AtemProseTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (const char* path = std::getenv("MUSE_GLIMMER_HF_DIR")) {
      hf = std::make_unique<tokenizers::HFTokenizer>();
      ASSERT_EQ(hf->load(path), tokenizers::Error::Ok);
      provider = make_provider(path, 202048, {200001, kEot});
    }
  }
  static void TearDownTestSuite() {
    provider.reset();
    hf.reset();
  }
  void SetUp() override {
    if (!hf)
      GTEST_SKIP()
          << "Set MUSE_GLIMMER_HF_DIR to the Glimmer 1.5 tokenizer directory";
  }
  static Tokens encode(const std::string& s) {
    auto r = hf->encode(s, 0, 0);
    if (!r.ok())
      throw std::runtime_error("encode failed");
    return *r;
  }
  static Tokens next(const std::string& name, bool message = true) {
    Tokens out{kEom, kStartId};
    append(out, encode("assistant to=" + name));
    if (message)
      out.push_back(kMessageId);
    return out;
  }
  static std::string preamble(const std::string& role) {
    return " to=" + role + "<" + char(124) + "message" + char(124) + ">";
  }
  static auto prepare(const std::string& role) {
    return provider->compile(
        Json{
            {"type", "atem_selective_v1"},
            {"names", {"calc"}},
            {"preamble", preamble(role)}}
            .dump());
  }
  static Observed replay(
      std::string role,
      Tokens seq,
      size_t burst = 4,
      const Tokens& discarded_suffix = {}) {
    seq.push_back(kEot);
    auto prepared = prepare(role);
    auto cursor = prepared.constraint->fork();
    Observed out;
    size_t frames = 0;
    serving::detail::TextOutput text(
        *hf, 1, {200001, kEot}, {}, [&](const std::string& piece) {
          Json metadata;
          if (!prepared.proof->annotate(piece, metadata))
            throw std::runtime_error("frame annotation failed");
          auto& f = metadata.at("atem_stream");
          if (f.at("seq") != frames++)
            throw std::runtime_error("frame sequence");
          size_t offset = 0;
          for (auto& part : f.at("parts")) {
            auto n = part.at(1).get<size_t>();
            out.roles[part.at(0).get<std::string>()] += piece.substr(offset, n);
            offset += n;
          }
          if (offset != piece.size())
            throw std::runtime_error("incomplete frame");
        });
    Tokens retained;
    for (auto id : seq) {
      if (id == kEot && !discarded_suffix.empty()) {
        auto draft = cursor->fork();
        if (!draft)
          throw std::runtime_error("could not fork cursor");
        for (auto proposal : discarded_suffix)
          if (!draft->accept(proposal))
            throw std::runtime_error("invalid speculative test suffix");
      }
      if (!cursor->accept(id))
        throw std::runtime_error("cursor rejected a retained token");
      retained.push_back(id);
      bool terminal = id == kEot;
      if (terminal || retained.size() == burst) {
        if (!cursor->on_retained(retained, terminal))
          throw std::runtime_error("retained publication failed");
        if (text.append(retained) != runtime::Error::Ok)
          throw std::runtime_error("render failed");
        retained.clear();
      }
    }
    text.finish();
    auto ids = text.generated_token_ids();
    if (!ids || !prepared.proof->finish(*ids, out.receipt))
      throw std::runtime_error("unsealed receipt");
    return out;
  }
  inline static std::unique_ptr<tokenizers::HFTokenizer> hf;
  inline static std::optional<
      executorch::examples::llm_server::GenerationConstraintProvider>
      provider;
};
TEST_F(AtemProseTest, AngleNamesStayInTheirAuthenticatedRole) {
  const std::string doc =
      "## Example\nUse <atem:invoke name=\"<tool>\"> as a heading.";
  for (auto role : {"self", "user", "commentary"}) {
    auto result = replay(role, encode(doc), 1);
    EXPECT_EQ(result.roles[role], doc);
    EXPECT_EQ(result.roles.size(), 1);
    EXPECT_TRUE(result.receipt.at("atem_body_spans").empty());
    EXPECT_TRUE(result.receipt.at("atem_channel_headers").empty());
    EXPECT_FALSE(result.receipt.contains("atem_unresolved_self_transition"));
  }
}
TEST_F(
    AtemProseTest,
    CompletedIllustrationOrStandaloneParameterAllowsNextHeader) {
  for (
      const std::string& prompt :
      {"Reference: <atem:invoke name=\"<tool>\">",
       "Parameter syntax: <atem:parameter name=\"<key>\">",
       "Argument: <atem:invoke name=\"doc\"><atem:parameter name=\"<key>\">x</atem:parameter></atem:invoke>"}) {
    auto seq = encode(prompt);
    append(seq, next("user"));
    append(seq, encode("Answer."));
    auto r = replay("self", seq);
    EXPECT_EQ(r.roles["self"], prompt);
    EXPECT_EQ(r.roles["user"], "Answer.");
    EXPECT_EQ(r.receipt.at("atem_channel_headers").size(), 1);
    EXPECT_TRUE(r.receipt.at("atem_body_spans").empty());
    EXPECT_FALSE(r.receipt.contains("atem_unresolved_self_transition"));
  }
}
TEST_F(
    AtemProseTest,
    UnclosedProtectionReportsOnlyAnIdentifiableSelfTransition) {
  for (const std::string& open :
       {"Notes:\n```text\n",
        "<atem:invoke name=\"doc\"><atem:parameter name=\"example\">"}) {
    auto seq = encode(open);
    append(seq, next("calc"));
    append(seq, encode("Example."));
    for (auto role : {"self", "commentary", "user"}) {
      auto r = replay(role, seq);
      EXPECT_EQ(
          r.receipt.value("atem_unresolved_self_transition", false),
          std::string(role) == "self");
      EXPECT_TRUE(r.receipt.at("atem_body_spans").empty());
      EXPECT_TRUE(r.receipt.at("atem_channel_headers").empty());
      EXPECT_EQ(r.roles.size(), 1);
      EXPECT_TRUE(r.roles.count(role));
    }
    // Construct the same rendered controls as ordinary BPE pieces.
    Tokens ordinary;
    std::string rendered;
    for (auto id : next("calc")) {
      const auto piece = hf->decode(0, id);
      ASSERT_TRUE(piece.ok());
      rendered += *piece;
    }
    for (char c : rendered) {
      append(ordinary, encode(std::string(1, c)));
    }
    for (auto lookalike :
         {Tokens{kEom}, next("unknown"), next("calc", false), ordinary}) {
      auto ids = encode(open);
      append(ids, lookalike);
      auto r = replay("self", ids);
      EXPECT_FALSE(r.receipt.contains("atem_unresolved_self_transition"));
      EXPECT_TRUE(r.receipt.at("atem_body_spans").empty());
    }
  }
}
TEST_F(AtemProseTest, ASealedToolBodyDoesNotProveTheWholeCallSet) {
  for (const auto& [open, close] :
       std::vector<std::pair<std::string, std::string>>{
           {"Reference:\n~~~text\n", "\n~~~"},
           {"<atem:invoke name=\"doc\"><atem:parameter name=\"example\">",
            "</atem:parameter></atem:invoke>"}}) {
    auto seq = encode(open);
    append(seq, next("calc"));
    append(seq, encode("example" + close));
    auto terminated = replay("self", seq, 4, next("calc"));
    // The discarded fork opened a tool; the owner did not.
    if (close == "\n~~~")
      EXPECT_EQ(terminated.receipt.at("atem_unresolved_self_transition"), true);
    // A parameter has its own delimiter; a fenced candidate can contain a
    // Markdown fence identical to the outer close. Only the latter stays
    // pending.
    EXPECT_EQ(
        terminated.receipt.contains("atem_unresolved_self_transition"),
        close == "\n~~~");
    EXPECT_TRUE(terminated.receipt.at("atem_body_spans").empty());
    append(seq, encode("\n"));
    append(seq, next("calc")); // The first real tool body row must already be
                               // constrained.
    auto p = prepare("self");
    auto c = p.constraint->fork();
    for (auto id : seq) {
      ASSERT_TRUE(c->accept(id));
      ASSERT_TRUE(c->on_retained({id}, false));
    }
    std::vector<int32_t> bits(202048 / 32);
    ASSERT_FALSE(c->unrestricted_next());
    ASSERT_TRUE(c->fill_mask(bits.data(), bits.size()));
    EXPECT_NE(uint32_t(bits[40 / 32]) & (1u << (40 % 32)), 0u);
    EXPECT_EQ(uint32_t(bits[kEot / 32]) & (1u << (kEot % 32)), 0u);
    append(
        seq,
        encode(
            "<atem:function_calls><atem:invoke name=\"calc\"></atem:invoke></atem:function_calls>"));
    auto r = replay("self", seq);
    if (close == "\n~~~") {
      EXPECT_EQ(
          r.receipt.at("atem_unresolved_self_transition"),
          (Json{{"tool_set_from_self", 0}}));
    } else {
      EXPECT_FALSE(r.receipt.contains("atem_unresolved_self_transition"));
    }
    ASSERT_EQ(r.receipt.at("atem_body_spans").size(), 1);
    EXPECT_EQ(r.receipt.at("atem_body_spans")[0][2], "calc");
    EXPECT_EQ(r.receipt.at("atem_channel_headers").size(), 1);
    if (close == "\n~~~") {
      auto with_preface = encode("Preparing the example.");
      append(with_preface, next("self"));
      append(with_preface, seq);
      auto shifted = replay("commentary", with_preface);
      EXPECT_EQ(
          shifted.receipt.at("atem_unresolved_self_transition"),
          (Json{{"tool_set_from_self", 1}}));
      EXPECT_EQ(shifted.roles.at("commentary"), "Preparing the example.");
    }
  }
}
TEST_F(AtemProseTest, CandidateAnswerFenceCannotSettleItsOwnPrivateTransition) {
  for (const std::string marker : {"```", "~~~", "````"}) {
    for (const std::string language : {"", "text"}) {
      auto seq = encode("Draft notes:\n" + marker + "text\n");
      append(seq, next("user"));
      append(
          seq, encode("Example:\n" + marker + language + "\nhello\n" + marker));
      for (size_t burst : {1u, 7u, 16u}) {
        auto result = replay("self", seq, burst);
        EXPECT_TRUE(
            result.receipt.value("atem_unresolved_self_transition", false));
        EXPECT_TRUE(result.receipt.at("atem_channel_headers").empty());
        EXPECT_TRUE(result.receipt.at("atem_body_spans").empty());
        EXPECT_EQ(result.roles.size(), 1u);
        EXPECT_TRUE(result.roles.count("self"));
      }
    }
  }
}

TEST_F(AtemProseTest, APrivateContinuationDoesNotStandInForAnAnswer) {
  auto seq = encode("Notes:\n```text\n");
  append(seq, next("user"));
  append(seq, encode("An illustration\n```\n"));
  append(seq, next("self"));
  append(seq, encode("Editing note."));
  auto answer = next("user");
  append(answer, encode("The real answer."));
  // An authenticating header on a discarded draft must not settle its owner.
  auto still_private = replay("self", seq, 4, answer);
  EXPECT_TRUE(
      still_private.receipt.value("atem_unresolved_self_transition", false));
  EXPECT_TRUE(still_private.receipt.at("atem_body_spans").empty());
  append(seq, answer);
  auto settled = replay("self", seq);
  EXPECT_FALSE(settled.receipt.contains("atem_unresolved_self_transition"));
  EXPECT_EQ(settled.roles.at("user"), "The real answer.");
}

TEST_F(AtemProseTest, SpeculativeProtectedHeaderNeverReachesOwnerProof) {
  auto p = prepare("self");
  auto owner = p.constraint->fork();
  auto prefix = encode("```text\n");
  auto r = owner->fork();
  for (auto id : prefix)
    ASSERT_TRUE(r->accept(id));
  for (auto id : next("calc"))
    ASSERT_TRUE(r->accept(id));
  ASSERT_TRUE(r->accept(kEot));
  EXPECT_FALSE(r->on_retained({}, true));
  ASSERT_TRUE(owner->accept(kEot));
  ASSERT_TRUE(owner->on_retained({kEot}, true));
  Json receipt;
  ASSERT_TRUE(p.proof->finish({}, receipt));
  EXPECT_FALSE(receipt.contains("atem_unresolved_self_transition"));
  EXPECT_TRUE(receipt.at("atem_body_spans").empty());
}
TEST_F(AtemProseTest, IllustrativeTagCannotRejectOrChooseTheNextRecipient) {
  for (const std::string literal : {
           R"(A heading: <atem:invoke name=")",
           "The syntax starts with <atem:invoke…",
           "The syntax starts with <atem:invokeé",
           R"(Here, <atem:invoke name="<atem:parameter>"> is an example.)",
           R"(<atem:invoke name="doc"><atem:parameter name="unfinished)",
       }) {
    for (const std::string role : {"self", "commentary"}) {
      auto seq = encode(literal);
      append(seq, next("user"));
      append(seq, encode("Done."));
      for (size_t burst : {1u, 7u, 16u}) {
        auto r = replay(role, seq, burst);
        EXPECT_EQ(r.roles[role], literal);
        EXPECT_EQ(r.roles["user"], "Done.");
        ASSERT_EQ(r.receipt.at("atem_channel_headers").size(), 1u);
        EXPECT_TRUE(r.receipt.at("atem_body_spans").empty());
        EXPECT_FALSE(r.receipt.contains("atem_unresolved_self_transition"));
      }
    }
  }
}

TEST_F(
    AtemProseTest,
    QuotedMessageCanCloseItsOwnArgumentsButNotTheOuterExample) {
  const std::string outer =
      R"(<atem:invoke name="doc"><atem:parameter name="example">)";
  const std::string quoted =
      R"(<atem:function_calls><atem:invoke name="calc"><atem:parameter name="a">Paris</atem:parameter><atem:parameter name="b">Rome</atem:parameter></atem:invoke></atem:function_calls>)";
  auto seq = encode(outer);
  append(seq, next("calc"));
  append(seq, encode(quoted));
  for (size_t burst : {1u, 7u, 16u}) {
    auto r = replay("self", seq, burst);
    EXPECT_TRUE(r.receipt.value("atem_unresolved_self_transition", false));
    EXPECT_TRUE(r.receipt.at("atem_body_spans").empty());
    EXPECT_TRUE(r.receipt.at("atem_channel_headers").empty());
    EXPECT_EQ(r.roles.size(), 1u);
    EXPECT_TRUE(r.roles.count("self"));
  }
  auto documentation = seq;
  append(documentation, next("user"));
  append(documentation, encode("Also part of the example."));
  for (const std::string role : {"self", "user", "commentary"}) {
    auto r = replay(role, documentation);
    EXPECT_TRUE(r.receipt.at("atem_body_spans").empty());
    EXPECT_TRUE(r.receipt.at("atem_channel_headers").empty());
    EXPECT_EQ(
        r.receipt.value("atem_unresolved_self_transition", false),
        role == "self");
    EXPECT_EQ(r.roles.size(), 1u);
    EXPECT_TRUE(r.roles.count(role));
  }
  append(seq, encode("</atem:parameter></atem:invoke>"));
  auto closed = replay("self", seq);
  EXPECT_FALSE(closed.receipt.contains("atem_unresolved_self_transition"));
  EXPECT_TRUE(closed.receipt.at("atem_body_spans").empty());
  append(seq, next("user"));
  append(seq, encode("Done."));
  EXPECT_EQ(replay("self", seq).roles.at("user"), "Done.");
}
TEST(
    AtemProseScanner,
    UnicodeInvokeBoundaryUsesLettersAndNumbersNotPunctuation) {
  for (const auto& [suffix, expected] :
       std::vector<std::pair<std::string, EomAction>>{
           {"é", EomAction::Boundary},
           {"Ⅳ", EomAction::Boundary},
           {"…", EomAction::Literal},
           {"。", EomAction::Literal}}) {
    SelectiveScan scan;
    const auto text =
        "<atem:invoke" + suffix + R"( <atem:parameter name="note">example)";
    for (char byte : text)
      ASSERT_TRUE(scan.consume(std::string_view(&byte, 1)));
    EXPECT_EQ(scan.on_eom(), expected);
  }
}
TEST_F(
    AtemProseTest,
    RealPresentationIdsBeforeFencePreserveProseAndNextHeader) {
  for (const std::string role : {"self", "user", "commentary"}) {
    Tokens seq = encode("Notes:\n  ");
    seq.push_back(kMessageId);
    append(seq, encode(" "));
    seq.push_back(kStartId);
    append(seq, encode("```text\nA short example.\n```\n"));
    std::string raw;
    for (auto id : seq) {
      auto piece = hf->decode(0, id);
      ASSERT_TRUE(piece.ok());
      raw += *piece;
    }
    append(seq, next("calc"));
    const size_t body = seq.size();
    append(
        seq,
        encode(
            "<atem:function_calls><atem:invoke name=\"calc\"></atem:invoke></atem:function_calls>"));
    for (size_t burst : {1u, 7u}) {
      auto r = replay(role, seq, burst);
      EXPECT_EQ(
          r.roles.at(role), raw); // Presentation never edits native bytes.
      EXPECT_EQ(
          r.receipt.at("atem_channel_headers"),
          Json::array({Json::array({body - 1, "calc"})}));
      EXPECT_EQ(
          r.receipt.at("atem_body_spans"),
          Json::array({Json::array({body, seq.size(), "calc"})}));
      EXPECT_FALSE(r.receipt.contains("atem_unresolved_self_transition"));
    }
  }
}

TEST_F(AtemProseTest, OnlyDedicatedPresentationIdsHaveZeroFenceIndentWidth) {
  for (Token id : {kStartId, kMessageId}) {
    auto spelling = hf->decode(0, id);
    ASSERT_TRUE(spelling.ok());
    Tokens ordinary;
    for (char c : *spelling)
      append(ordinary, encode(std::string(1, c)));
    ASSERT_EQ(std::count(ordinary.begin(), ordinary.end(), id), 0);
    for (const Tokens& prefix : {Tokens{id}, ordinary, Tokens{200024}}) {
      auto seq = prefix;
      append(seq, encode("~~~\nExample.\n"));
      // This is only an inert continuation in the two modes, never a tool.
      append(seq, next("user"));
      append(seq, encode("Hello."));
      auto r = replay("self", seq);
      EXPECT_TRUE(r.receipt.at("atem_body_spans").empty());
      if (prefix == Tokens{id}) {
        EXPECT_TRUE(r.receipt.at("atem_channel_headers").empty());
        EXPECT_EQ(r.roles.count("user"), 0u);
      } else {
        EXPECT_EQ(r.roles.at("user"), "Hello.");
      }
    }
  }
}

TEST(AtemProseScanner, PresentationControlsPreserveOnlyEligibleFenceIndent) {
  const std::string control = "<" + std::string(1, '|') + "message" + '|' + ">";
  for (unsigned indent = 0; indent <= 4; ++indent) {
    SelectiveScan s;
    ASSERT_TRUE(s.consume(std::string(indent, ' ')));
    ASSERT_TRUE(s.consume(control, nullptr, true));
    ASSERT_TRUE(s.consume("```lang\n"));
    EXPECT_EQ(s.in_fence(), indent <= 3);
  }
  for (const std::string prefix : {"text", "\t", "\xe2", "``"}) {
    SelectiveScan s;
    ASSERT_TRUE(s.consume(prefix));
    ASSERT_TRUE(s.consume(control, nullptr, true));
    ASSERT_TRUE(s.consume(prefix == "``" ? "`\n" : "~~~\n"));
    EXPECT_FALSE(s.in_fence());
  }
  SelectiveScan s;
  ASSERT_TRUE(s.consume("~~~\n"));
  ASSERT_TRUE(s.consume(control, nullptr, true));
  ASSERT_TRUE(s.consume("~~~\n"));
  EXPECT_TRUE(s.in_fence()); // Contents, not a closing fence line.
  ASSERT_TRUE(s.consume("~~~\n"));
  EXPECT_FALSE(s.in_fence());
}

TEST(AtemProseScanner, ZeroWidthLayoutDoesNotSkipSyntaxBytes) {
  const auto control = std::string("<") + '|' + "start" + '|' + ">";
  SelectiveScan s;
  ASSERT_TRUE(s.consume("<atem:invoke name=\"doc\"><atem:parameter \n"));
  ASSERT_TRUE(s.consume(control, nullptr, true));
  ASSERT_TRUE(s.consume("name=\"example\">"));
  EXPECT_FALSE(s.in_parameter_value()); // The marker interrupted the attribute.
  s.reset();
  ASSERT_TRUE(s.consume(
      "<atem:invoke name=\"doc\"><atem:parameter name=\"example\">\n"));
  ASSERT_TRUE(s.consume(control, nullptr, true));
  ASSERT_TRUE(s.consume("~~~\n"));
  EXPECT_TRUE(s.in_parameter_value());
  EXPECT_FALSE(s.in_fence());
}

TEST(AtemProseScanner, InvalidUtfIsNotASyntaxToken) {
  SelectiveScan s;
  ASSERT_TRUE(s.consume("\xff\xc2"));
  EXPECT_EQ(s.on_eom(), EomAction::Boundary);
  s.reset();
  ASSERT_TRUE(s.consume("\xe2\n```text\n"));
  EXPECT_EQ(s.on_eom(), EomAction::Literal);
  ASSERT_TRUE(s.consume("\n```\n"));
  EXPECT_EQ(s.on_eom(), EomAction::Boundary);
}
} // namespace
} // namespace executorch::extension::llm::muse_glimmer::atem

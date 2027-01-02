/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/atem/atem_provider.h>
#include <executorch/extension/llm/serving/detail/text_output.h>
#include <gtest/gtest.h>
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <algorithm>
#include <cstdlib>

namespace executorch::extension::llm::muse_glimmer::atem {
namespace {
using Token = batching::Token;
using Json = nlohmann::json;
constexpr Token kEos = 200001, kEot = 200008, kEom = 200007, kMessage = 200023;
constexpr size_t kWords = (202048 + 31) / 32;

// Inert, self-contained documents; no external resources, executable content
// or escaping specific to the tool protocol. They are file contents, not XML
// text escaped by a second serializer.
std::string document(bool html) {
  std::string out = html
      ? "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>Coastal survey</title></head><body><main>\n"
      : "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<survey title=\"Coastal survey\">\n";
  for (size_t i = 1; i <= 64; ++i) {
    const auto id = std::to_string(i);
    const std::string notes =
        "At this station the survey team recorded water temperature, wind direction and the plants above the tide line. The notes include the date, coordinates and units so that readers can compare observations between seasons.";
    if (html) {
      out += "<section id=\"station-" + id + "\"><h2>Station " + id +
          "</h2><p>" + notes +
          "</p><dl><dt>Location</dt><dd>Baie de l'Été</dd><dt>Temperature</dt><dd>18 °C</dd></dl></section>\n";
    } else {
      out += "<station id=\"" + id +
          "\"><location>Baie de l'Été</location><reading unit=\"celsius\">18</reading><notes>" +
          notes +
          "</notes><keywords><word>survey</word><word>summer</word></keywords></station>\n";
    }
  }
  out += html ? "</main></body></html>\n" : "</survey>\n";
  return out;
}

std::vector<Token> encode(tokenizers::HFTokenizer& hf, const std::string& s) {
  auto ids = hf.encode(s, 0, 0);
  if (!ids.ok())
    throw std::runtime_error("fixture tokenization failed");
  return *ids;
}
bool bit(const std::vector<int32_t>& mask, Token id) {
  return (static_cast<uint32_t>(mask[id / 32]) >> (id % 32)) & 1u;
}

TEST(GlimmerAtemBodyGrammar, NativeDocumentValuesAndRetainedBoundaries) {
  const char* path = std::getenv("MUSE_GLIMMER_HF_DIR");
  if (!path || !*path)
    GTEST_SKIP() << "Set MUSE_GLIMMER_HF_DIR to the local Glimmer tokenizer";
  tokenizers::HFTokenizer hf;
  ASSERT_EQ(hf.load(path), tokenizers::Error::Ok);
  auto provider = make_provider(path, 202048, {kEos, kEot});
  const std::string descriptor =
      R"({"type":"atem_selective_v1","names":["save_document"],"preamble":""})";
  for (bool html : {true, false}) {
    SCOPED_TRACE(html ? "html" : "xml");
    const auto value = document(html);
    ASSERT_GT(value.size(), 10u * 1024);
    ASSERT_GT(std::count(value.begin(), value.end(), '<'), 800);
    const auto kind = html ? "text/html" : "application/xml";
    const std::string prefix =
        "<atem:function_calls>\n<atem:invoke name=\"save_document\">\n<atem:parameter name=\"content\">";
    const std::string suffix =
        "</atem:parameter>\xc2\xa0\t<atem:parameter name=\"format\">" +
        std::string(kind) +
        "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const std::string body = prefix + value + suffix;
    auto p = provider.compile(descriptor);
    auto live = p.constraint->fork();
    ASSERT_TRUE(live);
    auto head = encode(hf, " to=save_document");
    head.push_back(kMessage);
    auto body_ids = encode(hf, body);
    ASSERT_GT(encode(hf, value).size(), 2000u);
    std::vector<Token> ids = head;
    ids.insert(ids.end(), body_ids.begin(), body_ids.end());
    ids.push_back(kEot);
    std::vector<int32_t> mask(kWords);
    std::string decoded;
    std::vector<Token> burst;
    serving::detail::TextOutput text(
        hf, 1, {kEos, kEot}, {}, [&](const std::string& piece) {
          Json frame;
          ASSERT_TRUE(p.proof->annotate(piece, frame));
          for (const auto& part : frame.at("atem_stream").at("parts"))
            EXPECT_EQ(part[0], "hidden");
          decoded += piece;
        });
    for (size_t i = 0; i < ids.size(); ++i) {
      Token t = ids[i];
      ASSERT_TRUE(live->fill_mask(mask.data(), mask.size())) << i;
      ASSERT_TRUE(bit(mask, t)) << i;
      if (i == ids.size() / 2) {
        auto discarded = live->fork();
        ASSERT_TRUE(discarded);
        EXPECT_FALSE(discarded->accept(kEot));
        auto branch = live->fork();
        ASSERT_TRUE(branch->accept(t));
        std::vector<int32_t> unchanged(kWords);
        ASSERT_TRUE(live->fill_mask(unchanged.data(), unchanged.size()));
        EXPECT_EQ(mask, unchanged);
      }
      ASSERT_TRUE(live->accept(t)) << i;
      burst.push_back(t);
      bool terminal = i + 1 == ids.size();
      if (burst.size() == 16 || terminal) {
        ASSERT_TRUE(live->on_retained(burst, terminal));
        ASSERT_EQ(text.append(burst), runtime::Error::Ok);
        burst.clear();
      }
    }
    ASSERT_TRUE(live->terminated());
    text.finish();
    ASSERT_TRUE(text.generated_token_ids());
    Json done;
    ASSERT_TRUE(p.proof->finish(*text.generated_token_ids(), done));
    auto marker = hf.decode(0, kMessage);
    ASSERT_TRUE(marker.ok());
    const std::string header = " to=save_document" + *marker;
    EXPECT_EQ(decoded, header + body);
    EXPECT_EQ(
        decoded.substr(header.size() + prefix.size(), value.size()), value);
    EXPECT_EQ(
        done.at("atem_body_spans"),
        Json::array(
            {Json::array({head.size(), ids.size() - 1, "save_document"})}));
  }
}

TEST(GlimmerAtemBodyGrammar, ByteTokensAndLiteralCloseRemainData) {
  const char* path = std::getenv("MUSE_GLIMMER_HF_DIR");
  if (!path || !*path)
    GTEST_SKIP() << "Set MUSE_GLIMMER_HF_DIR";
  tokenizers::HFTokenizer hf;
  ASSERT_EQ(hf.load(path), tokenizers::Error::Ok);
  auto marker = hf.decode(0, kMessage);
  ASSERT_TRUE(marker.ok());
  auto provider = make_provider(path, 202048, {kEos, kEot});
  auto prepared = provider.compile(
      Json{
          {"type", "atem_selective_v1"},
          {"names", {"save_document"}},
          {"preamble", " to=save_document" + *marker}}
          .dump());
  // Use a disposable cursor: 0xff is a legal raw token, not a UTF-8 frame.
  auto live = prepared.constraint->fork();
  auto trial = live->fork();
  std::vector<int32_t> mask(kWords);
  auto ids = encode(
      hf,
      "<atem:function_calls><atem:invoke name=\"save_document\"><atem:parameter name=\"content\">ordinary </atem:parameter> is quoted text; <tag attr=\"x\"> ");
  ids.insert(ids.end(), {12, kEom, kMessage});
  auto end = encode(
      hf, " </tag></atem:parameter>\t</atem:invoke></atem:function_calls>");
  ids.insert(ids.end(), end.begin(), end.end());
  ids.push_back(kEot);
  for (Token id : ids) {
    ASSERT_TRUE(trial->fill_mask(mask.data(), mask.size()));
    ASSERT_TRUE(bit(mask, id));
    ASSERT_TRUE(trial->accept(id));
  }
  EXPECT_TRUE(trial->terminated());
  EXPECT_FALSE(live->terminated());
  EXPECT_FALSE(live->accept(kEot));
}
} // namespace
} // namespace executorch::extension::llm::muse_glimmer::atem

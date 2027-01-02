/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include "header_plan.h"
#include <nlohmann/json.hpp>
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <pytorch/tokenizers/pre_tokenizer.h>
#include <pytorch/tokenizers/token_decoder.h>
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include "body_grammar.h"

namespace executorch::extension::llm::muse_glimmer::atem {
namespace {
bool name_char(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
      (c >= '0' && c <= '9') || c == '-' || c == '_';
}
bool header_char(unsigned char c) {
  return name_char(c) || c == '.' || c == ' ' || c == '=';
}
void validate_name(const std::string& name) {
  bool segment = false;
  for (unsigned char c : name) {
    if (c == '.' && segment) {
      segment = false;
    } else if (name_char(c)) {
      segment = true;
    } else {
      throw std::invalid_argument("invalid ATEM tool name");
    }
  }
  if (!segment || is_reserved(name))
    throw std::invalid_argument("invalid ATEM tool name");
}
template <class Node>
size_t add_edge(std::vector<Node>& trie, size_t index, char c) {
  auto [it, inserted] = trie[index].children.emplace(c, trie.size());
  size_t destination = it->second;
  if (inserted)
    trie.emplace_back();
  return destination;
}
} // namespace
bool is_reserved(const std::string& name) {
  return name == "self" || name == "commentary" || name == "user";
}
ModelTokenizer::ModelTokenizer(const std::string& path)
    : bytes(kVocabularySize) {
  std::filesystem::path json_path(path);
  if (std::filesystem::is_directory(json_path))
    json_path /= "tokenizer.json";
  std::ifstream input(json_path, std::ios::binary);
  if (!input)
    throw std::invalid_argument("cannot open Glimmer tokenizer.json");
  llguidance::TokenizerConfig config;
  config.tokenizer_json =
      std::string(std::istreambuf_iterator<char>(input), {});
  const auto table = nlohmann::json::parse(config.tokenizer_json);
  if (table.at("model").at("type") != "BPE" ||
      table.at("decoder").at("type") != "ByteLevel")
    throw std::invalid_argument("ATEM expects Glimmer ByteLevel BPE");
  const tokenizers::ByteLevelTokenDecoder decoder;
  const tokenizers::ByteLevelPreTokenizer encoder(false, "", false);
  for (const auto& [text, token] : table.at("model").at("vocab").items()) {
    auto id = token.get<size_t>();
    auto& dest = bytes.at(id);
    if (!dest.empty())
      throw std::invalid_argument("duplicate Glimmer token ID");
    // The generic tokenizer decoder can preserve an unrecognized added token
    // literally. Glimmer ordinary BPE entries must round-trip through the
    // byte alphabet; only the added-token table below may contain literals.
    auto decoded = decoder.decode({text});
    if (decoded.size() != 1 || decoded.front().empty()) {
      throw std::invalid_argument("empty Glimmer ByteLevel vocabulary entry");
    }
    auto encoded = encoder.pre_tokenize(decoded.front());
    if (encoded.size() != 1 || encoded.front() != text) {
      throw std::invalid_argument("invalid Glimmer ByteLevel vocabulary entry");
    }
    dest = std::move(decoded.front());
    if (dest.empty() || !std::all_of(dest.begin(), dest.end(), header_char))
      continue;
    size_t node = 0;
    for (char c : dest)
      node = add_edge(pieces, node, c);
    if (pieces[node].token >= 0)
      throw std::invalid_argument("duplicate header token");
    pieces[node].token = static_cast<int>(id);
  }
  std::vector<bool> special(kVocabularySize);
  for (const auto& added : table.at("added_tokens")) {
    size_t id = added.at("id").get<size_t>();
    auto& value = bytes.at(id);
    auto content = added.at("content").get<std::string>();
    special.at(id) = added.value("special", false);
    if (value.empty())
      value = std::move(content);
    else if (special.at(id))
      throw std::invalid_argument("special token shadows ordinary BPE token");
  }
  if (std::any_of(
          bytes.begin(), bytes.end(), [](const auto& x) { return x.empty(); }))
    throw std::invalid_argument("incomplete Glimmer ByteLevel table");
  for (auto [id, marker] :
       {std::pair{kStart, "<|start|>"},
        std::pair{kMessage, "<|message|>"},
        std::pair{kEndOfMessage, "<|eom|>"},
        std::pair{kEndOfTurn, "<|eot|>"},
        std::pair{kEndOfText, "<|end_of_text|>"}}) {
    if (bytes[id] != marker || !special[id])
      throw std::invalid_argument("incompatible Glimmer control token");
  }
  auto hf = std::make_shared<tokenizers::HFTokenizer>();
  if (hf->load(path) != tokenizers::Error::Ok)
    throw std::invalid_argument("cannot load native Glimmer tokenizer");
  config.vocab_size = kVocabularySize;
  config.eos_token = kEndOfText;
  config.additional_stop_tokens = {kEndOfTurn};
  config.slices = body_tokenizer_slices();
  config.encode =
      [hf](std::string_view text, std::vector<batching::Token>& out) {
        auto encoded = hf->encode(std::string(text), 0, 0);
        if (!encoded.ok())
          return false;
        out.assign(encoded->begin(), encoded->end());
        return true;
      };
  std::string error;
  tokenizer_ = llguidance::Tokenizer::create(std::move(config), error);
  if (!tokenizer_)
    throw std::invalid_argument("Glimmer LLGuidance tokenizer: " + error);
}
std::unique_ptr<llguidance::Matcher> ModelTokenizer::open_body(
    const std::string& recipient) const {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = roots_.begin(); it != roots_.end(); ++it) {
    if (it->first == recipient) {
      roots_.splice(roots_.begin(), roots_, it);
      return roots_.front().second->clone();
    }
  }
  std::string grammar = body_grammar_template();
  constexpr std::string_view hole = "@RECIPIENT@";
  grammar.replace(grammar.find(hole), hole.size(), recipient);
  std::string error;
  auto root =
      tokenizer_->compile(llguidance::GrammarKind::Lark, grammar, error);
  if (!root)
    throw std::runtime_error("cannot compile Glimmer ATEM body: " + error);
  auto fresh = root->clone();
  roots_.emplace_front(recipient, std::move(root));
  constexpr size_t kMaxBodyRoots = 16;
  if (roots_.size() > kMaxBodyRoots)
    roots_.pop_back();
  return fresh;
}
HeaderPlan::HeaderPlan(
    std::shared_ptr<const ModelTokenizer> tokenizer,
    const std::string& spec)
    : model(std::move(tokenizer)) {
  if (spec.empty() || spec.size() > 65536)
    throw std::invalid_argument("invalid ATEM spec size");
  auto descriptor = nlohmann::json::parse(spec);
  if (descriptor.size() != 3 || descriptor.at("type") != "atem_selective_v1" ||
      !descriptor.at("names").is_array() || descriptor.at("names").empty())
    throw std::invalid_argument("invalid ATEM spec");
  auto channels = descriptor.at("names").get<std::vector<std::string>>();
  std::string previous;
  for (const auto& name : channels) {
    validate_name(name);
    if (name <= previous)
      throw std::invalid_argument("ATEM names must be unique and sorted");
    previous = name;
  }
  const auto preamble = descriptor.at("preamble").get<std::string>();
  for (auto name : {"self", "commentary", "user"})
    channels.emplace_back(name);
  for (const auto& name : channels) {
    if (preamble == " to=" + name + model->bytes[kMessage])
      prefilled_recipient = name;
    for (size_t root : {kFirst, kSubsequent}) {
      size_t index = root;
      for (char c : (root == kFirst ? " to=" : "assistant to=") + name)
        index = add_edge(nodes, index, c);
      nodes[index].recipient = name;
    }
  }
  if (!preamble.empty() && prefilled_recipient.empty())
    throw std::invalid_argument("unrecognized ATEM preamble");
  // Intersect byte-prefix tries once per request, never scan the vocabulary
  // when the executor asks for a row (or on each speculative clone).
  size_t visits = 0, edges = 0;
  std::vector<std::pair<size_t, size_t>> pending;
  for (size_t root = 0; root < nodes.size(); ++root) {
    pending.emplace_back(root, 0);
    while (!pending.empty()) {
      auto [header, vocab] = pending.back();
      pending.pop_back();
      for (auto [ch, to] : nodes[header].children) {
        if (++visits > 16000000)
          throw std::invalid_argument("ATEM header plan exceeds work budget");
        auto it = model->pieces[vocab].children.find(ch);
        if (it == model->pieces[vocab].children.end())
          continue;
        const auto& piece = model->pieces[it->second];
        if (piece.token >= 0) {
          if (++edges > 2097152)
            throw std::invalid_argument(
                "ATEM header plan exceeds storage budget");
          nodes[root].tokens.emplace_back(piece.token, to);
        }
        pending.emplace_back(to, it->second);
      }
    }
  }
}
} // namespace executorch::extension::llm::muse_glimmer::atem

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/extension/llm/llguidance/constraint.h>
#include <pytorch/tokenizers/hf_tokenizer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
namespace llg = executorch::extension::llm::llguidance;
using executorch::extension::llm::batching::Token;
using Tokens = std::vector<Token>;
constexpr uint32_t kVocab = 261, kOk = 256, kNo = 257, kEos = 259, kStop = 260;
void check(bool test, const std::string& message) {
  if (!test)
    throw std::runtime_error(message);
}
using Mask = std::array<int32_t, (kVocab + 31) / 32>;
Mask next(llg::Matcher& c) {
  Mask mask;
  mask.fill(-1);
  check(c.fill_mask(mask.data(), mask.size()), "no usable mask");
  check(
      (static_cast<uint32_t>(mask.back()) >> (kVocab % 32)) == 0,
      "unused tail bits set");
  return mask;
}
bool allowed(const Mask& m, Token id) {
  return (static_cast<uint32_t>(m[id / 32]) >> (id % 32)) & 1;
}
void consume(llg::Matcher& c, Token id) {
  check(
      allowed(next(c), id) && c.accept(id),
      "mask/consume rejected ID " + std::to_string(id));
}

void run(const char* path) {
  std::ifstream file(path);
  check(file.good(), "missing fixture");
  auto hf = std::make_shared<tokenizers::HFTokenizer>();
  check(hf->load(path) == tokenizers::Error::Ok, "cannot load HF fixture");
  auto calls = std::make_shared<std::atomic<size_t>>(0);
  auto bad = std::make_shared<std::atomic<int>>(0);
  llg::TokenizerConfig cfg;
  cfg.tokenizer_json.assign(std::istreambuf_iterator<char>(file), {});
  cfg.vocab_size = kVocab;
  cfg.eos_token = kEos;
  cfg.additional_stop_tokens = {kStop};
  cfg.slices = {"[a-z]+", "[0-9]+"};
  cfg.encode = [hf, calls, bad](std::string_view bytes, Tokens& ids) {
    ++*calls;
    if (*bad == 1)
      return false;
    if (*bad == 2)
      throw std::runtime_error("encoder failure");
    if (*bad == 3) {
      ids.push_back(kVocab);
      return true;
    }
    auto result = hf->encode(std::string(bytes), 0, 0);
    if (!result.ok())
      return false;
    ids = *result;
    return true;
  };
  std::string error;
  auto tok = llg::Tokenizer::create(cfg, error);
  check(tok && error.empty() && tok->vocab_size() == kVocab, error);
  Tokens ids;
  // 'ok' is the higher-priority merge, so a longest-prefix greedy encoder
  // would incorrectly produce [no, k]. ByteLevel also splits the UTF-8 bytes.
  auto before = calls->load();
  check(
      tok->tokenize("nok", ids) && ids == Tokens{'n', kOk} &&
          calls->load() > before,
      "exact BPE callback");
  check(
      tok->tokenize("é ok", ids) && ids == Tokens{195, 169, 32, kOk},
      "UTF-8 bytes and leading space");
  check(
      tok->tokenize(std::string("a\0b", 3), ids) && ids == Tokens{'a', 0, 'b'},
      "interior NUL in token input");

  auto root = tok->compile(
      llg::GrammarKind::Lark,
      R"G(%llguidance {"no_forcing":true}
start: "{\"answer\":\"" ("ok" | "no") "\"}"
)G",
      error);
  check(root != nullptr, error);
  auto m = next(*root);
  check(
      allowed(m, '{') && !allowed(m, '[') && !allowed(m, kEos) &&
          !root->accepting(),
      "initial JSON row");
  check(
      !root->accept(kVocab) && !root->accept(UINT64_MAX) && !root->accept(kEos),
      "ID/stop bounds");
  check(
      !root->fill_mask(nullptr, m.size()) &&
          !root->fill_mask(m.data(), m.size() - 1) &&
          !root->fill_mask(m.data(), m.size() + 1),
      "mask bounds");
  auto prefix = root->clone();
  check(prefix != nullptr, "cannot clone root");
  check(tok->tokenize("{\"answer\":\"", ids), "encode response prefix");
  for (auto id : ids)
    consume(*prefix, id);
  m = next(*prefix);
  check(
      allowed(m, kOk) && allowed(m, kNo) && !allowed(m, 'x') &&
          !allowed(m, kStop),
      "explicit options");
  check(!prefix->clone()->accept('x'), "clone accepted forbidden option");
  auto left = prefix->clone(), right = prefix->clone();
  check(left && right, "cannot clone answer prefix");
  auto finish = [](std::unique_ptr<llg::Matcher> c, Token choice, Token stop) {
    consume(*c, choice);
    consume(*c, '"');
    consume(*c, '}');
    auto m = next(*c);
    check(
        c->accepting() && !c->terminated() && allowed(m, kEos) &&
            allowed(m, kStop),
        "acceptance is not termination");
    consume(*c, stop);
    check(
        c->terminated() && !c->failed() && !c->accept(stop) &&
            !c->fill_mask(m.data(), m.size()),
        "after actual stop");
    auto copy = c->fork();
    check(copy && copy->terminated(), "fork after terminal");
  };
  auto task =
      std::async(std::launch::async, finish, std::move(left), kOk, kEos);
  finish(std::move(right), kNo, kStop);
  task.get();
  check(
      next(*prefix) == m && !prefix->terminated() && allowed(next(*root), '{'),
      "fork mutated sibling or ancestor");

  auto extendible = tok->compile(llg::GrammarKind::Regex, "ab?", error);
  check(extendible != nullptr, error);
  consume(*extendible, 'a');
  m = next(*extendible);
  check(
      extendible->accepting() && !extendible->terminated() && allowed(m, 'b') &&
          allowed(m, kStop),
      "accepting extendible prefix");
  consume(*extendible->clone(), kStop);
  consume(*extendible, 'b');
  consume(*extendible, kEos);
  auto schema = tok->compile(
      llg::GrammarKind::JsonSchema, R"({"type":"boolean"})", error);
  check(schema != nullptr, error);
  check(
      allowed(next(*schema), 't') && !allowed(next(*schema), 'x'),
      "schema mask");
  check(
      !tok->compile(llg::GrammarKind::Lark, "start: (", error) &&
          !error.empty(),
      "bad grammar");
  check(
      !tok->compile(llg::GrammarKind::Regex, std::string("a\0b", 3), error),
      "NUL-truncated grammar");
  auto invalid = cfg;
  invalid.additional_stop_tokens = {kEos};
  check(!llg::Tokenizer::create(invalid, error), "duplicate stop");
  invalid = cfg;
  invalid.additional_stop_tokens = {kVocab};
  check(!llg::Tokenizer::create(invalid, error), "stop out of bounds");
  invalid = cfg;
  invalid.encode = {};
  check(!llg::Tokenizer::create(invalid, error), "missing encoder");
  invalid = cfg;
  invalid.tokenizer_json = "not JSON";
  check(!llg::Tokenizer::create(invalid, error), "invalid tokenizer JSON");
  invalid = cfg;
  invalid.slices = {std::string("a\0b", 3)};
  check(!llg::Tokenizer::create(invalid, error), "NUL-truncated slice");
  // A tokenizer with only the primary stop must not authorize another
  // special ID just because it happens to spell a stop-like string.
  auto single_config = cfg;
  single_config.additional_stop_tokens.clear();
  single_config.slices.clear();
  auto single = llg::Tokenizer::create(std::move(single_config), error);
  check(single != nullptr, error);
  auto literal = single->compile(llg::GrammarKind::Regex, "z", error);
  check(literal != nullptr, error);
  consume(*literal, 'z');
  m = next(*literal);
  check(
      allowed(m, kEos) && !allowed(m, kStop), "only configured EOS is a stop");
  consume(*literal, kEos);
  // Destroy caller's public tokenizer handle; matchers retain its native state.
  tok.reset();
  check(allowed(next(*root), '{'), "tokenizer did not outlive public handle");
  for (int fault : {1, 2, 3}) {
    auto broken = llg::Tokenizer::create(cfg, error);
    check(broken != nullptr, error);
    auto a = broken->compile(llg::GrammarKind::Regex, "x", error);
    check(a != nullptr, error);
    *bad = fault;
    check(
        !broken->tokenize("x", ids) && ids.empty(),
        "failed callback returned tokens");
    check(
        a->failed() && !a->accepting() && !a->clone() &&
            !a->fill_mask(m.data(), m.size()) && !a->accept('x'),
        "callback failure allowed matcher output");
    check(
        !broken->compile(llg::GrammarKind::Regex, "x", error),
        "compile with failed tokenizer");
    *bad = 0;
  }
  std::cout
      << "PASS: exact 261-token HF ByteLevel BPE, JSON options, tail mask, two real stop IDs, independent forks, lifetime and fail-closed errors\n";
}
} // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 2, "expected tokenizer fixture");
    run(argv[1]);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

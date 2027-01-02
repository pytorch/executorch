/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once
#include <executorch/extension/llm/llguidance/constraint.h>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace executorch::extension::llm::muse_glimmer::atem {
constexpr uint32_t kVocabularySize = 202048, kEndOfText = 200001,
                   kEndOfMessage = 200007, kEndOfTurn = 200008, kStart = 200022,
                   kMessage = 200023;
constexpr size_t kMaskWords = (kVocabularySize + 31) / 32;
// Ordinary BPE pieces can span any part of a header except the dedicated
// message marker. Preserve their original bytes; never retokenize model output.
struct PieceTrieNode {
  std::map<char, size_t> children;
  int token = -1;
};
struct ModelTokenizer {
  explicit ModelTokenizer(const std::string& path);
  std::vector<std::string> bytes;
  std::vector<PieceTrieNode> pieces{1};
  std::unique_ptr<llguidance::Matcher> open_body(
      const std::string& recipient) const;

 private:
  std::shared_ptr<llguidance::Tokenizer> tokenizer_;
  mutable std::mutex mutex_;
  mutable std::list<
      std::pair<std::string, std::unique_ptr<llguidance::Matcher>>>
      roots_;
};
struct HeaderPlan {
  struct Node {
    std::map<char, size_t> children;
    std::vector<std::pair<uint32_t, size_t>> tokens;
    std::string recipient;
  };
  // The first header follows the prompt's assistant start. Subsequent headers
  // follow two actual controls, EOM and START, and include the assistant role.
  static constexpr size_t kFirst = 0, kSubsequent = 1;
  std::vector<Node> nodes{2};
  std::shared_ptr<const ModelTokenizer> model;
  std::string prefilled_recipient;
  HeaderPlan(
      std::shared_ptr<const ModelTokenizer> tokenizer,
      const std::string& spec);
};
bool is_reserved(const std::string& recipient);
} // namespace executorch::extension::llm::muse_glimmer::atem

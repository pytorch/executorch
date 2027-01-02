/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/extension/llm/batching/token_constraint.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace executorch::extension::llm::llguidance {

struct TokenizerConfig {
  // The *contents* of a local Hugging Face tokenizer.json, not a filename.
  std::string tokenizer_json;
  uint32_t vocab_size = 0;
  uint32_t eos_token = 0;
  std::vector<uint32_t> additional_stop_tokens;
  // Deterministic model encoder. Append IDs to the initially empty output;
  // no BOS, EOS or chat template. Return false on failure (do not throw).
  // Capture ownership of anything the callback uses.
  std::function<bool(std::string_view, std::vector<batching::Token>&)> encode;
  // True for encoders that need text; false only for arbitrary-byte encoders.
  bool tokenize_assumes_string = true;
  // Empty uses upstream default partitions, otherwise caller-supplied regexes.
  std::vector<std::string> slices;
};

enum class GrammarKind { Lark, JsonSchema, Regex };
class Matcher;

// Shared model configuration. No global tokenizer, grammar cache or registry.
// Creation/compilation return nullptr and a diagnostic on configuration or
// native errors. The adapter serializes calls to encode. A callback failure
// fails closed for every matcher sharing this tokenizer; recreate it to retry.
class Tokenizer final {
 public:
  static std::shared_ptr<Tokenizer> create(
      TokenizerConfig config,
      std::string& error);
  uint32_t vocab_size() const;
  // Encode via the native token environment, without adding BOS/EOS. This
  // can be used to check the supplied callback against known model IDs.
  bool tokenize(std::string_view bytes, std::vector<batching::Token>& ids)
      const;
  // Compile locally trusted grammar text; the cursor starts at token zero.
  std::unique_ptr<Matcher> compile(
      GrammarKind kind,
      const std::string& grammar,
      std::string& error) const;

 private:
  friend class Matcher;
  struct Impl;
  explicit Tokenizer(std::shared_ptr<Impl> impl);
  std::shared_ptr<Impl> impl_;
};

// A single-owner mutable cursor. Do not access the same cursor concurrently,
// even for const operations. A clone lives independently and may move to a
// different thread. It keeps the tokenizer and its callback alive. After a
// rejected consume, discard the cursor rather than attempting recovery.
class Matcher final : public batching::TokenConstraint {
 public:
  ~Matcher() override;
  std::unique_ptr<Matcher> clone() const;
  std::unique_ptr<batching::TokenConstraint> fork() const override;
  // True if the grammar accepts this prefix. Not equivalent to terminated():
  // a distribution may still be sampled until an actual stop ID is consumed.
  bool accepting() const;
  bool failed() const;
  bool terminated() const override;
  bool accept(batching::Token token) override;
  bool fill_mask(int32_t* words, size_t num_words) const override;
  bool supports_background_preparation() const override {
    return true;
  }

 private:
  friend class Tokenizer;
  struct Impl;
  explicit Matcher(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

} // namespace executorch::extension::llm::llguidance

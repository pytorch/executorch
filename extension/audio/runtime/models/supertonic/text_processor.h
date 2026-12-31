/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace supertonic {

struct TextBatch {
  std::vector<int64_t> ids;
  std::vector<float> mask;
  std::vector<int64_t> shape;
};

class UnicodeData {
 public:
  virtual ~UnicodeData() = default;
  virtual std::u32string normalize(std::u32string_view text) const = 0;
  virtual bool whitespace(char32_t point) const = 0;
  virtual bool word(char32_t point) const = 0;
  virtual int64_t token(char32_t point) const = 0;
  virtual void validate_vocabulary(int64_t vocabulary_size) const = 0;
};

void validate_language(const std::string& language);

// Applies NFKD and cleans up punctuation, symbols and spacing.
std::string clean_text(const std::string& text, const UnicodeData& data);

// Cleans up text and adds the language tags the model expects.
std::string preprocess_text(
    const std::string& text,
    const std::string& language,
    const UnicodeData& data);
std::vector<std::string>
chunk_text(const std::string& text, size_t max_length, const UnicodeData& data);
std::vector<std::string> chunk_text_for_language(
    const std::string& text,
    const std::string& language,
    const UnicodeData& data);

class UnicodeProcessor {
 public:
  explicit UnicodeProcessor(std::shared_ptr<const UnicodeData> data);
  static UnicodeProcessor from_token_table(const std::string& path);

  std::string clean(const std::string& text) const;
  std::string preprocess(const std::string& text, const std::string& language)
      const;
  std::vector<std::string> chunks(
      const std::string& text,
      const std::string& language) const;
  std::vector<std::string> sentences(const std::string& text) const;
  void configure_vocabulary(int64_t vocabulary_size);
  // Tokenizes one text without cleaning it up.
  TextBatch tokenize(const std::string& text, const std::string& language)
      const;
  // Cleans up and tokenizes each text.
  TextBatch process(
      const std::vector<std::string>& texts,
      const std::vector<std::string>& languages) const;

 private:
  TextBatch batch(const std::vector<std::u32string>& texts) const;

  std::shared_ptr<const UnicodeData> data_;
  int64_t vocabulary_size_ = 0;
};

} // namespace supertonic

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "text_processor.h"

#include "unicode_token_table.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace supertonic {
namespace {

const std::unordered_set<std::string> kLanguages = {
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et",
    "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl",
    "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na"};

std::u32string decode_utf8(const std::string& text) {
  std::u32string result;
  for (size_t pos = 0; pos < text.size();) {
    const auto first = static_cast<unsigned char>(text[pos++]);
    if (first < 0x80) {
      result.push_back(first);
      continue;
    }
    const size_t count = first >= 0xc2 && first <= 0xdf ? 1
        : first >= 0xe0 && first <= 0xef                ? 2
        : first >= 0xf0 && first <= 0xf4                ? 3
                                                        : 0;
    if (count == 0 || count > text.size() - pos) {
      throw std::runtime_error("text is not valid UTF-8");
    }
    char32_t point = first & (0x7f >> (count + 1));
    for (size_t i = 0; i < count; ++i) {
      const auto next = static_cast<unsigned char>(text[pos++]);
      if ((next & 0xc0) != 0x80) {
        throw std::runtime_error("text is not valid UTF-8");
      }
      point = (point << 6) | (next & 0x3f);
    }
    constexpr char32_t kMinimum[] = {0, 0x80, 0x800, 0x10000};
    if (point < kMinimum[count] || point > 0x10ffff ||
        (point >= 0xd800 && point <= 0xdfff)) {
      throw std::runtime_error("text is not valid UTF-8");
    }
    result.push_back(point);
  }
  return result;
}

std::string encode_utf8(const std::u32string& text) {
  std::string result;
  for (char32_t codepoint : text) {
    if (codepoint <= 0x7f) {
      result.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ff) {
      result.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
      result.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else if (codepoint <= 0xffff) {
      result.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
      result.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
      result.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else {
      result.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
      result.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
      result.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
      result.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    }
  }
  return result;
}

bool is_emoji(char32_t value) {
  return (value >= 0x1f300 && value <= 0x1f64f) ||
      (value >= 0x1f680 && value <= 0x1f6ff) ||
      (value >= 0x1f700 && value <= 0x1faff) ||
      (value >= 0x2600 && value <= 0x27bf) ||
      (value >= 0x1f1e6 && value <= 0x1f1ff);
}

std::string canonicalize_whitespace(
    const std::string& value,
    bool preserve_newlines,
    const UnicodeData& data) {
  auto decoded = decode_utf8(value);
  for (char32_t& codepoint : decoded) {
    if (data.whitespace(codepoint) &&
        !(preserve_newlines && codepoint == U'\n')) {
      codepoint = U' ';
    }
  }
  return encode_utf8(decoded);
}

void replace_all(
    std::string& text,
    const std::string& old_value,
    const std::string& new_value) {
  for (size_t position = 0;
       (position = text.find(old_value, position)) != std::string::npos;
       position += new_value.size()) {
    text.replace(position, old_value.size(), new_value);
  }
}

std::string trim(const std::string& value, const UnicodeData& data) {
  const auto decoded = decode_utf8(value);
  size_t first = 0;
  while (first < decoded.size() && data.whitespace(decoded[first])) {
    ++first;
  }
  size_t last = decoded.size();
  while (last > first && data.whitespace(decoded[last - 1])) {
    --last;
  }
  return encode_utf8(decoded.substr(first, last - first));
}

std::string collapse_whitespace(
    const std::string& value,
    const UnicodeData& data) {
  std::u32string result;
  bool pending_space = false;
  for (char32_t character : decode_utf8(value)) {
    if (data.whitespace(character)) {
      pending_space = !result.empty();
    } else {
      if (pending_space) {
        result.push_back(U' ');
      }
      result.push_back(character);
      pending_space = false;
    }
  }
  return encode_utf8(result);
}

bool has_terminal_punctuation(const std::u32string& text) {
  static const std::u32string terminals = U".!?！？，;:,'\"')]}…。」』】〉》›»";
  return !text.empty() && terminals.find(text.back()) != std::u32string::npos;
}

bool is_abbreviation(std::u32string_view prefix, const UnicodeData& data) {
  static constexpr std::u32string_view kSuffixes[] = {
      U"Mr.",
      U"Mrs.",
      U"Ms.",
      U"Dr.",
      U"Prof.",
      U"Sr.",
      U"Jr.",
      U"Ph.D.",
      U"etc.",
      U"e.g.",
      U"i.e.",
      U"vs.",
      U"Inc.",
      U"Ltd.",
      U"Co.",
      U"Corp.",
      U"St.",
      U"Ave.",
      U"Blvd."};
  for (const auto suffix : kSuffixes) {
    if (prefix.size() >= suffix.size() &&
        prefix.substr(prefix.size() - suffix.size()) == suffix) {
      return true;
    }
  }
  if (prefix.size() < 2 || prefix.back() != U'.') {
    return false;
  }
  const char32_t initial = prefix[prefix.size() - 2];
  if (initial < U'A' || initial > U'Z') {
    return false;
  }
  if (prefix.size() == 2) {
    return true;
  }
  const char32_t previous = prefix[prefix.size() - 3];
  return !data.word(previous);
}

bool is_cjk_sentence_terminal(char32_t character) {
  return character == U'。' || character == U'！' || character == U'？';
}

std::vector<std::string> split_sentences(
    const std::string& paragraph,
    const UnicodeData& data) {
  const std::u32string decoded = decode_utf8(paragraph);
  std::vector<std::string> result;
  size_t start = 0;
  for (size_t index = 0; index < decoded.size(); ++index) {
    const char32_t character = decoded[index];
    const bool ascii_terminal =
        character == U'.' || character == U'!' || character == U'?';
    const bool cjk_terminal = is_cjk_sentence_terminal(character);
    if (!ascii_terminal && !cjk_terminal) {
      continue;
    }
    const auto prefix =
        std::u32string_view(decoded).substr(start, index - start + 1);
    if (ascii_terminal && is_abbreviation(prefix, data)) {
      continue;
    }
    size_t next = index + 1;
    if (cjk_terminal && next < decoded.size() &&
        is_cjk_sentence_terminal(decoded[next])) {
      continue;
    }
    if (ascii_terminal &&
        (next == decoded.size() || !data.whitespace(decoded[next]))) {
      continue;
    }
    while (next < decoded.size() && data.whitespace(decoded[next])) {
      ++next;
    }
    result.push_back(trim(encode_utf8(std::u32string(prefix)), data));
    start = next;
    index = next == 0 ? 0 : next - 1;
  }
  if (start < decoded.size()) {
    result.push_back(trim(encode_utf8(decoded.substr(start)), data));
  }
  return result;
}

std::string clean_text_impl(const std::string& text, const UnicodeData& data) {
  const auto values = data.normalize(decode_utf8(text));

  std::u32string cleaned;
  for (char32_t value : values) {
    if (is_emoji(value) || value == U'♥' || value == U'☆' || value == U'♡' ||
        value == U'©' || value == U'\\') {
      continue;
    }
    switch (value) {
      case U'–':
      case U'‑':
      case U'—':
        cleaned.push_back(U'-');
        break;
      case U'_':
      case U'[':
      case U']':
      case U'|':
      case U'/':
      case U'#':
      case U'→':
      case U'←':
        cleaned.push_back(U' ');
        break;
      case U'“':
      case U'”':
        cleaned.push_back(U'"');
        break;
      case U'‘':
      case U'’':
      case U'´':
      case U'`':
        cleaned.push_back(U'\'');
        break;
      default:
        cleaned.push_back(value);
    }
  }
  std::string result = encode_utf8(cleaned);
  replace_all(result, "@", " at ");
  replace_all(result, "e.g.,", "for example, ");
  replace_all(result, "i.e.,", "that is, ");
  for (const char punctuation : std::string(",.!?;:'")) {
    replace_all(
        result, std::string(" ") + punctuation, std::string(1, punctuation));
  }
  while (result.find("\"\"") != std::string::npos) {
    replace_all(result, "\"\"", "\"");
  }
  while (result.find("''") != std::string::npos) {
    replace_all(result, "''", "'");
  }
  result = collapse_whitespace(result, data);
  if (!has_terminal_punctuation(decode_utf8(result))) {
    result.push_back('.');
  }
  return result;
}

std::string add_language_tags(
    const std::string& text,
    const std::string& language) {
  validate_language(language);
  return "<" + language + ">" + text + "</" + language + ">";
}

std::vector<std::string> chunk_text_impl(
    const std::string& text,
    size_t max_length,
    const UnicodeData& data) {
  const std::string normalized_text = canonicalize_whitespace(text, true, data);
  std::vector<std::string> paragraphs;
  size_t start = 0;
  for (size_t index = 0; index < normalized_text.size();) {
    if (normalized_text[index] != '\n') {
      ++index;
      continue;
    }
    size_t next = index;
    int newlines = 0;
    while (next < normalized_text.size() &&
           (normalized_text[next] == '\n' || normalized_text[next] == ' ')) {
      if (normalized_text[next] == '\n') {
        ++newlines;
      }
      ++next;
    }
    if (newlines >= 2) {
      const auto paragraph =
          trim(normalized_text.substr(start, index - start), data);
      if (!paragraph.empty()) {
        paragraphs.push_back(paragraph);
      }
      start = next;
    }
    index = next;
  }
  const auto final_paragraph = trim(normalized_text.substr(start), data);
  if (!final_paragraph.empty()) {
    paragraphs.push_back(final_paragraph);
  }

  std::vector<std::string> chunks;
  for (const auto& paragraph : paragraphs) {
    std::string current;
    for (const auto& sentence : split_sentences(paragraph, data)) {
      const size_t packed_length =
          decode_utf8(current).size() + decode_utf8(sentence).size() + 1;
      if (packed_length <= max_length) {
        current += (current.empty() ? "" : " ") + sentence;
      } else {
        if (!current.empty()) {
          chunks.push_back(trim(current, data));
        }
        current = sentence;
      }
    }
    if (!current.empty()) {
      chunks.push_back(trim(current, data));
    }
  }
  return chunks;
}

size_t chunk_limit(const std::string& language) {
  return language == "ko" || language == "ja" ? 120 : 300;
}

} // namespace

void validate_language(const std::string& language) {
  if (kLanguages.count(language) == 0) {
    throw std::invalid_argument("Invalid language: " + language);
  }
}

std::string clean_text(const std::string& text, const UnicodeData& data) {
  return clean_text_impl(text, data);
}

std::string preprocess_text(
    const std::string& text,
    const std::string& language,
    const UnicodeData& data) {
  return add_language_tags(clean_text_impl(text, data), language);
}

std::vector<std::string> chunk_text(
    const std::string& text,
    size_t max_length,
    const UnicodeData& data) {
  return chunk_text_impl(text, max_length, data);
}

std::vector<std::string> chunk_text_for_language(
    const std::string& text,
    const std::string& language,
    const UnicodeData& data) {
  return chunk_text_impl(text, chunk_limit(language), data);
}

UnicodeProcessor::UnicodeProcessor(std::shared_ptr<const UnicodeData> data)
    : data_(std::move(data)) {
  if (!data_) {
    throw std::invalid_argument("Unicode data must not be null");
  }
}

UnicodeProcessor UnicodeProcessor::from_token_table(const std::string& path) {
  return UnicodeProcessor(std::make_shared<UnicodeTokenTable>(path));
}

std::string UnicodeProcessor::clean(const std::string& text) const {
  return clean_text_impl(text, *data_);
}

std::string UnicodeProcessor::preprocess(
    const std::string& text,
    const std::string& language) const {
  return preprocess_text(text, language, *data_);
}

std::vector<std::string> UnicodeProcessor::chunks(
    const std::string& text,
    const std::string& language) const {
  return chunk_text_impl(text, chunk_limit(language), *data_);
}

std::vector<std::string> UnicodeProcessor::sentences(
    const std::string& text) const {
  return chunk_text_impl(text, 0, *data_);
}

void UnicodeProcessor::configure_vocabulary(int64_t vocabulary_size) {
  if (vocabulary_size <= 0) {
    throw std::invalid_argument("text vocabulary size must be positive");
  }
  data_->validate_vocabulary(vocabulary_size);
  vocabulary_size_ = vocabulary_size;
}

TextBatch UnicodeProcessor::tokenize(
    const std::string& text,
    const std::string& language) const {
  const auto normalized = canonicalize_whitespace(
      encode_utf8(data_->normalize(decode_utf8(text))), false, *data_);
  return batch({decode_utf8(add_language_tags(normalized, language))});
}

TextBatch UnicodeProcessor::process(
    const std::vector<std::string>& texts,
    const std::vector<std::string>& languages) const {
  if (texts.size() != languages.size()) {
    throw std::invalid_argument(
        "texts and languages must have the same cardinality");
  }
  if (texts.empty()) {
    throw std::invalid_argument("expected at least one text and language");
  }
  std::vector<std::u32string> processed;
  for (size_t index = 0; index < texts.size(); ++index) {
    processed.push_back(
        decode_utf8(preprocess(texts[index], languages[index])));
  }
  return batch(processed);
}

TextBatch UnicodeProcessor::batch(
    const std::vector<std::u32string>& texts) const {
  if (vocabulary_size_ <= 0) {
    throw std::runtime_error("Unicode processor vocabulary is not configured");
  }
  size_t max_length = 0;
  for (const auto& text : texts) {
    max_length = std::max(max_length, text.size());
  }
  TextBatch batch;
  batch.shape = {
      static_cast<int64_t>(texts.size()), static_cast<int64_t>(max_length)};
  batch.ids.assign(texts.size() * max_length, 0);
  batch.mask.assign(texts.size() * max_length, 0.0f);
  for (size_t row = 0; row < texts.size(); ++row) {
    for (size_t column = 0; column < texts[row].size(); ++column) {
      const char32_t codepoint = texts[row][column];
      const int64_t token_id = data_->token(codepoint);
      if (token_id < 0) {
        throw std::invalid_argument(
            "unsupported Unicode codepoint " + std::to_string(codepoint));
      }
      batch.ids[row * max_length + column] = token_id;
      batch.mask[row * max_length + column] = 1.0f;
    }
  }
  return batch;
}

} // namespace supertonic

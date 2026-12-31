/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "apple_text_processor.h"

#include <CoreFoundation/CoreFoundation.h>
#include <nlohmann/json.hpp>

#include <cctype>
#include <fstream>
#include <stdexcept>
#include <type_traits>

namespace supertonic {
namespace {

class AppleUnicodeData final : public UnicodeData {
 public:
  AppleUnicodeData() = default;

  explicit AppleUnicodeData(const std::string& indexer_path) {
    std::ifstream file(indexer_path);
    if (!file) {
      throw std::runtime_error(
          "failed to open Unicode indexer: " + indexer_path);
    }
    const auto data = nlohmann::json::parse(file);
    if (!data.is_array()) {
      throw std::runtime_error("Unicode indexer must be a JSON array");
    }
    indexer_.reserve(data.size());
    for (const auto& token : data) {
      if (!token.is_number_integer()) {
        throw std::runtime_error("Unicode indexer tokens must be integers");
      }
      indexer_.push_back(token.get<int64_t>());
    }
  }

  std::u32string normalize(std::u32string_view text) const override {
    const std::
        unique_ptr<std::remove_pointer_t<CFStringRef>, decltype(&CFRelease)>
            source(
                CFStringCreateWithBytes(
                    kCFAllocatorDefault,
                    reinterpret_cast<const UInt8*>(text.data()),
                    text.size() * sizeof(char32_t),
                    kCFStringEncodingUTF32LE,
                    false),
                &CFRelease);
    if (!source) {
      throw std::runtime_error("could not allocate text for normalization");
    }
    const std::unique_ptr<
        std::remove_pointer_t<CFMutableStringRef>,
        decltype(&CFRelease)>
        normalized(
            CFStringCreateMutableCopy(kCFAllocatorDefault, 0, source.get()),
            &CFRelease);
    if (!normalized) {
      throw std::runtime_error("could not allocate normalized text");
    }
    CFStringNormalize(normalized.get(), kCFStringNormalizationFormKD);
    const CFIndex length = CFStringGetLength(normalized.get());
    std::u32string result(length, U'\0');
    CFIndex bytes = 0;
    if (CFStringGetBytes(
            normalized.get(),
            CFRangeMake(0, length),
            kCFStringEncodingUTF32LE,
            0,
            false,
            reinterpret_cast<UInt8*>(result.data()),
            result.size() * sizeof(char32_t),
            &bytes) != length) {
      throw std::runtime_error("failed to encode normalized text");
    }
    result.resize(bytes / sizeof(char32_t));
    const auto terminator = result.find(U'\0');
    if (terminator != std::u32string::npos) {
      result.resize(terminator);
    }
    return result;
  }

  bool whitespace(char32_t point) const override {
    return CFCharacterSetIsLongCharacterMember(
        CFCharacterSetGetPredefined(kCFCharacterSetWhitespaceAndNewline),
        static_cast<UTF32Char>(point));
  }

  bool word(char32_t point) const override {
    return point < 0x80 && std::isalpha(static_cast<unsigned char>(point));
  }

  int64_t token(char32_t point) const override {
    if (point >= indexer_.size()) {
      throw std::runtime_error(
          "Unicode indexer has no entry for codepoint " +
          std::to_string(point));
    }
    return indexer_[point];
  }

  void validate_vocabulary(int64_t vocabulary_size) const override {
    for (int64_t token : indexer_) {
      if (token < -1 || token >= vocabulary_size) {
        throw std::runtime_error(
            "Unicode indexer contains a token outside the text vocabulary");
      }
    }
  }

 private:
  std::vector<int64_t> indexer_;
};

const AppleUnicodeData kAppleTextRules;

} // namespace

UnicodeProcessor load_apple_unicode_processor(const std::string& indexer_path) {
  return UnicodeProcessor(std::make_shared<AppleUnicodeData>(indexer_path));
}

std::string preprocess_text(
    const std::string& text,
    const std::string& language) {
  return preprocess_text(text, language, kAppleTextRules);
}

std::vector<std::string> chunk_text(
    const std::string& text,
    size_t max_length) {
  return chunk_text(text, max_length, kAppleTextRules);
}

std::vector<std::string> chunk_text_for_language(
    const std::string& text,
    const std::string& language) {
  return chunk_text_for_language(text, language, kAppleTextRules);
}

} // namespace supertonic

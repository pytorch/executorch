/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/Text.h>

#include <algorithm>
#include <stdexcept>

#include <executorch/extension/audio/runtime/common/ModelIo.h>

namespace executorch::extension::audio {
namespace {

bool is_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20) || c == 0x85 ||
      c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 ||
      c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

} // namespace

uint32_t next_code_point(const std::string& text, size_t& i) {
  const auto byte = [&](size_t k) {
    return static_cast<unsigned char>(text[k]);
  };
  const unsigned char lead = byte(i);
  const int length = lead < 0x80 ? 1
      : (lead >> 5) == 0x6       ? 2
      : (lead >> 4) == 0xe       ? 3
      : (lead >> 3) == 0x1e      ? 4
                                 : 1;
  if (length == 1 || i + length > text.size()) {
    ++i;
    return lead;
  }
  uint32_t c = lead & (0x7f >> length);
  for (int k = 1; k < length; ++k) {
    if ((byte(i + k) & 0xc0) != 0x80) {
      ++i;
      return lead;
    }
    c = (c << 6) | (byte(i + k) & 0x3f);
  }
  i += length;
  return c;
}

// cppcheck-suppress unusedFunction
void capitalize(std::string& text, size_t start) {
  size_t end = start;
  const auto point = next_code_point(text, end);
  if (point >= 'a' && point <= 'z') {
    text[start] -= 'a' - 'A';
  } else if (
      end - start == 2 && point >= 0xe0 && point <= 0xfe && point != 0xf7) {
    text[start + 1] -= 0x20;
  }
}

std::vector<std::string> split_words(const std::string& text) {
  std::vector<std::string> words;
  std::string word;
  for (size_t i = 0; i < text.size();) {
    const size_t start = i;
    if (is_space(next_code_point(text, i))) {
      if (!word.empty()) {
        words.push_back(std::move(word));
        word.clear();
      }
    } else {
      word.append(text, start, i - start);
    }
  }
  if (!word.empty()) {
    words.push_back(std::move(word));
  }
  return words;
}

// cppcheck-suppress unusedFunction
std::string join(std::span<const std::string> words) {
  std::string out;
  for (const auto& word : words) {
    if (!out.empty()) {
      out += ' ';
    }
    out += word;
  }
  return out;
}

// cppcheck-suppress unusedFunction
std::vector<std::string> group_segments(
    std::span<const std::string> segments,
    const std::function<bool(size_t begin, size_t end)>& fits) {
  std::vector<std::string> groups;
  size_t begin = 0;
  for (size_t end = 1; end <= segments.size(); ++end) {
    if (end == segments.size() || !fits(begin, end + 1)) {
      groups.push_back(join(segments.subspan(begin, end - begin)));
      begin = end;
    }
  }
  return groups;
}

// cppcheck-suppress unusedFunction
std::string strip(const std::string& text) {
  size_t begin = std::string::npos;
  size_t end = 0;
  for (size_t i = 0; i < text.size();) {
    const size_t start = i;
    if (!is_space(next_code_point(text, i))) {
      begin = std::min(begin, start);
      end = i;
    }
  }
  return begin == std::string::npos ? "" : text.substr(begin, end - begin);
}

// cppcheck-suppress unusedFunction
bool is_ascii_alnum(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
      (c >= 'A' && c <= 'Z');
}

// cppcheck-suppress unusedFunction
std::unique_ptr<tokenizers::SPTokenizer> load_sentencepiece(
    const AudioModelFiles& model_dir) {
  const auto path = require_asset(model_dir, "tokenizer.model");
  auto tokenizer = std::make_unique<tokenizers::SPTokenizer>();
  if (tokenizer->load(path.string()) != tokenizers::Error::Ok) {
    throw std::runtime_error("Could not load tokenizer " + path.string());
  }
  return tokenizer;
}

std::vector<int64_t> encode(
    const tokenizers::SPTokenizer& tokenizer,
    const std::string& text) {
  auto tokens = tokenizer.encode(text, /*bos=*/0, /*eos=*/0);
  if (!tokens.ok()) {
    throw std::runtime_error("Could not tokenize: " + text);
  }
  return {tokens->begin(), tokens->end()};
}

} // namespace executorch::extension::audio

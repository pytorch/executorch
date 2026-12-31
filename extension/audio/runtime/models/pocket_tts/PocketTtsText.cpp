/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsText.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace executorch::extension::audio::pocket_tts {
namespace {

constexpr size_t kMaxChunkTokens = 50;
constexpr int64_t kMinFramesBeforeEos = 6;
constexpr std::string_view kClosers = "\"')]";
constexpr std::string_view kEllipsis = "\u2026";

std::string decode(
    const tokenizers::SPTokenizer& tokenizer,
    std::span<const int64_t> tokens) {
  std::string text;
  uint64_t previous = tokenizer.bos_tok();
  for (const int64_t token : tokens) {
    const auto piece = tokenizer.decode(previous, token);
    if (!piece.ok()) {
      throw std::runtime_error(
          "Could not decode token " + std::to_string(token));
    }
    previous = token;
    if (piece->size() == 6 && piece->starts_with("<0x") &&
        piece->back() == '>') {
      unsigned char byte;
      const char* hex = piece->data() + 3;
      const auto [end, error] = std::from_chars(hex, hex + 2, byte, 16);
      if (error == std::errc{} && end == hex + 2) {
        text += static_cast<char>(byte);
        continue;
      }
    }
    text += *piece;
  }
  return text;
}

bool is_end_piece(
    std::string_view piece,
    std::string_view marks,
    bool include_ellipsis) {
  bool has_mark = false;
  for (size_t i = 0; i < piece.size();) {
    if (marks.find(piece[i]) != std::string_view::npos) {
      has_mark = true;
      ++i;
    } else if (include_ellipsis && piece.substr(i).starts_with(kEllipsis)) {
      has_mark = true;
      i += kEllipsis.size();
    } else if (kClosers.find(piece[i]) != std::string_view::npos) {
      ++i;
    } else {
      return false;
    }
  }
  return has_mark;
}

std::vector<int64_t> tokens_for(
    const tokenizers::SPTokenizer& tokenizer,
    std::string_view marks,
    bool include_ellipsis = false) {
  std::vector<int64_t> result;
  for (int64_t token = 0; token < tokenizer.vocab_size(); ++token) {
    const auto decoded = tokenizer.decode(tokenizer.bos_tok(), token);
    if (!decoded.ok()) {
      continue;
    }
    if (is_end_piece(strip(*decoded), marks, include_ellipsis)) {
      result.push_back(token);
    }
  }
  return result;
}

} // namespace

PocketTtsText::PocketTtsText(
    const AudioModelFiles& files,
    double frame_rate,
    std::string language)
    : tokenizer_(load_sentencepiece(files)),
      frame_rate_(frame_rate),
      language_(std::move(language)),
      sentence_ends_(tokens_for(*tokenizer_, ".!?", true)),
      clause_ends_(tokens_for(*tokenizer_, ",;:")) {
  constexpr std::string_view supported[] = {"en", "fr", "de", "it", "pt", "es"};
  if (std::ranges::find(supported, language_) == std::end(supported)) {
    throw std::runtime_error("Unsupported Pocket TTS language: " + language_);
  }
}

std::vector<TextChunk> PocketTtsText::chunks(
    const std::string& text,
    const TextNormalizer* normalizer) const {
  std::vector<TextChunk> chunks;
  for (const auto& piece : split(text, normalizer)) {
    auto tokens = encode(*tokenizer_, piece);
    const flow_lm::Limits limits{
        .frames_after_eos = split_words(piece).size() <= 4 ? 4 : 2,
        .max_frames = static_cast<int64_t>(
            std::ceil((tokens.size() / 3.0 + 2.0) * frame_rate_)),
        .min_frames_before_eos = kMinFramesBeforeEos};
    chunks.push_back({std::move(tokens), limits});
  }
  return chunks;
}

std::vector<std::string> PocketTtsText::split(
    const std::string& text,
    const TextNormalizer* normalizer) const {
  const auto cleaned = normalize(normalizer, text, language_);
  if (strip(cleaned).empty()) {
    throw std::invalid_argument("Text is empty");
  }
  const auto tokens = encode(*tokenizer_, cleaned);
  const auto decode_tokens = [this](std::span<const int64_t> span) {
    return decode(*tokenizer_, span);
  };

  std::vector<std::string> segments;
  std::vector<size_t> sizes;
  const auto add = [&](std::string segment, size_t size) {
    segments.push_back(std::move(segment));
    sizes.push_back(size);
  };
  for (auto& sentence :
       split_sentences(tokens, sentence_ends_, decode_tokens)) {
    const auto encoded = encode(*tokenizer_, sentence);
    if (encoded.size() <= kMaxChunkTokens) {
      add(std::move(sentence), encoded.size());
      continue;
    }
    for (auto& clause : split_sentences(encoded, clause_ends_, decode_tokens)) {
      const auto size = encode(*tokenizer_, clause).size();
      add(std::move(clause), size);
    }
  }
  auto pieces = group_segments(segments, [&](size_t begin, size_t end) {
    return std::accumulate(
               sizes.begin() + begin, sizes.begin() + end, size_t{0}) <=
        kMaxChunkTokens;
  });
  for (auto& piece : pieces) {
    piece = normalize(normalizer, piece, language_);
  }
  return pieces;
}

std::vector<std::string> split_sentences(
    std::span<const int64_t> tokens,
    std::span<const int64_t> sentence_ends,
    const std::function<std::string(std::span<const int64_t>)>& decode) {
  std::vector<size_t> starts{0};
  bool after_end = false;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const bool is_end =
        std::ranges::find(sentence_ends, tokens[i]) != sentence_ends.end() ||
        (i >= 2 && decode(tokens.subspan(i - 2, 3)) == kEllipsis);
    if (after_end && !is_end) {
      const auto prev = decode(tokens.subspan(i - 1, 1));
      const auto transition = decode(tokens.subspan(i - 1, 2));
      const char next =
          transition.size() <= prev.size() ? ' ' : transition[prev.size()];
      if (kClosers.find(next) != std::string_view::npos) {
        continue;
      }
      if (std::isspace(static_cast<unsigned char>(next))) {
        starts.push_back(i);
      }
    }
    after_end = is_end;
  }
  starts.push_back(tokens.size());

  std::vector<std::string> sentences;
  for (size_t i = 1; i < starts.size(); ++i) {
    auto sentence =
        strip(decode(tokens.subspan(starts[i - 1], starts[i] - starts[i - 1])));
    if (!sentence.empty()) {
      sentences.push_back(std::move(sentence));
    }
  }
  return sentences;
}

} // namespace executorch::extension::audio::pocket_tts

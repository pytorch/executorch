/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsTextNormalizer.h>

#include <algorithm>
#include <string_view>

#include <executorch/extension/audio/runtime/common/Text.h>

namespace executorch::extension::audio::pocket_tts {

std::string PocketTtsTextNormalizer::normalize(
    const std::string& text,
    const std::string& language) const {
  std::string normalized;
  for (size_t end = 0; end < text.size();) {
    const size_t begin = end;
    const auto point = next_code_point(text, end);
    if (point == U'’' || point == U'‘') {
      normalized += '\'';
    } else if (language == "en" && (point == U'“' || point == U'”')) {
      normalized += '"';
    } else if (
        language != "en" &&
        (point == U'"' || point == U'“' || point == U'”' || point == U'„' ||
         point == U'«' || point == U'»' || point == U'(' || point == U')' ||
         point == U'[' || point == U']' ||
         (language == "es" && (point == U'¡' || point == U'¿')))) {
      continue;
    } else if (
        (language != "en" && point == U'–') ||
        (language == "de" && point == U'—') ||
        (language == "fr" && point == U':') ||
        ((language == "fr" || language == "de") && point == U';')) {
      normalized += ',';
    } else {
      normalized.append(text, begin, end - begin);
    }
  }
  normalized = join(split_words(normalized));
  for (size_t end = 0; end < normalized.size();) {
    const auto point = next_code_point(normalized, end);
    if (point != U'.' && point != U'!' && point != U'?' && point != U'\u2026') {
      continue;
    }
    const auto next = normalized.find_first_not_of(' ', end);
    if (next != std::string::npos &&
        std::string_view(",;:").find(normalized[next]) !=
            std::string_view::npos) {
      normalized.erase(end, next + 1 - end);
    }
  }
  if (normalized.empty()) {
    return normalized;
  }
  const auto start = normalized.find_first_not_of("\"'([");
  if (start != std::string::npos) {
    size_t end = start;
    const auto point = next_code_point(normalized, end);
    if (point == U'œ') {
      normalized.replace(start, end - start, "Œ");
    } else if (point == U'ß') {
      normalized.replace(start, end - start, "SS");
    } else {
      capitalize(normalized, start);
    }
  }
  const auto terminal = normalized.find_last_not_of("\"') ]");
  if (terminal == std::string::npos ||
      std::string_view(".!?").find(normalized[terminal]) !=
          std::string_view::npos ||
      std::string_view(normalized).substr(0, terminal + 1).ends_with("…")) {
    return normalized;
  }
  size_t last_content = terminal;
  while (last_content != std::string::npos) {
    const auto core = std::string_view(normalized).substr(0, last_content + 1);
    if (core.ends_with("\u2013") || core.ends_with("\u2014")) {
      last_content -= 3;
    } else if (
        std::string_view(",;:- ").find(normalized[last_content]) !=
        std::string_view::npos) {
      --last_content;
    } else {
      break;
    }
  }
  if (last_content != terminal) {
    normalized.replace(last_content + 1, terminal - last_content, ".");
  } else {
    normalized += '.';
  }
  return normalized;
}

} // namespace executorch::extension::audio::pocket_tts

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsTextNormalizer.h>

#include <algorithm>

#include <executorch/extension/audio/runtime/common/Text.h>

namespace executorch::extension::audio::pocket_tts {

// The rules follow pocket-tts 1.0.3.
std::string PocketTtsTextNormalizer::normalize(
    const std::string& text,
    const std::string&) const {
  std::string spaced = strip(text);
  if (spaced.empty()) {
    return spaced;
  }
  std::replace_if(
      spaced.begin(),
      spaced.end(),
      [](char c) { return c == '\n' || c == '\r'; },
      ' ');
  // Match Python's single pass of str.replace("  ", " ").
  std::string out;
  for (size_t i = 0; i < spaced.size(); ++i) {
    out += spaced[i];
    if (spaced[i] == ' ' && i + 1 < spaced.size() && spaced[i + 1] == ' ') {
      ++i;
    }
  }
  if (out[0] >= 'a' && out[0] <= 'z') {
    out[0] = static_cast<char>(out[0] - 'a' + 'A');
  }
  if (is_ascii_alnum(out.back())) {
    out += '.';
  }
  return out;
}

} // namespace executorch::extension::audio::pocket_tts

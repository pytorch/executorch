/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/phonon/PhononTextNormalizer.h>

#include <executorch/extension/audio/runtime/common/Text.h>

namespace executorch::extension::audio::phonon {

std::string PhononTextNormalizer::normalize(
    const std::string& text,
    const std::string&) const {
  std::string out = join(split_words(text));
  if (out.empty()) {
    return out;
  }
  capitalize(out);
  uint32_t last = 0;
  for (size_t end = 0; end < out.size();) {
    last = next_code_point(out, end);
  }
  if (is_ascii_alnum(out.back()) || last == U'ª' || last == U'º' ||
      (last >= 0xc0 && last <= 0xff && last != 0xd7 && last != 0xf7)) {
    out += '.';
  }
  return out;
}

} // namespace executorch::extension::audio::phonon

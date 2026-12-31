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
  if (out[0] >= 'a' && out[0] <= 'z') {
    out[0] = static_cast<char>(out[0] - 'a' + 'A');
  }
  if (is_ascii_alnum(out.back())) {
    out += '.';
  }
  return out;
}

} // namespace executorch::extension::audio::phonon

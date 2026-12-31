/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <string>

namespace executorch::extension::audio {

class TextNormalizer {
 public:
  virtual ~TextNormalizer() = default;

  // A model may pass the whole text, its pieces, or both, so text that's
  // already clean should come back unchanged. language is empty if the model
  // doesn't report one.
  virtual std::string normalize(
      const std::string& text,
      const std::string& language) const = 0;
};

inline std::string normalize(
    const TextNormalizer* normalizer,
    const std::string& text,
    const std::string& language) {
  return normalizer ? normalizer->normalize(text, language) : text;
}

} // namespace executorch::extension::audio

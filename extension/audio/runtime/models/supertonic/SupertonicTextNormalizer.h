/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <utility>

#include <executorch/extension/audio/runtime/models/supertonic/text_processor.h>
#include <executorch/extension/audio/runtime/tts/TextNormalizer.h>

namespace executorch::extension::audio::supertonic {

// The same rules apply to every language.
class SupertonicTextNormalizer final : public TextNormalizer {
 public:
  explicit SupertonicTextNormalizer(::supertonic::UnicodeProcessor processor)
      : processor_(std::move(processor)) {}

  std::string normalize(const std::string& text, const std::string&)
      const override {
    return processor_.clean(text);
  }

 private:
  ::supertonic::UnicodeProcessor processor_;
};

} // namespace executorch::extension::audio::supertonic

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/audio/runtime/tts/TextNormalizer.h>

namespace executorch::extension::audio::pocket_tts {

class PocketTtsTextNormalizer final : public TextNormalizer {
 public:
  std::string normalize(const std::string& text, const std::string& language)
      const override;
};

} // namespace executorch::extension::audio::pocket_tts

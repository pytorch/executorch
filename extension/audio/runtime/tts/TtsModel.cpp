/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/tts/TtsModel.h>

#include <cmath>
#include <stdexcept>

namespace executorch::extension::audio {

// cppcheck-suppress unusedFunction
void check_input(const TtsInput& input, const TtsCapabilities& capabilities) {
  const bool text = std::holds_alternative<std::string>(input.text);
  if (text != (capabilities.input == TtsCapabilities::Input::kText)) {
    throw std::invalid_argument(
        text ? "This model takes pronunciation chunks, not raw text"
             : "This model takes raw text, not pronunciation chunks");
  }
  if (input.temperature && !capabilities.temperature) {
    throw std::invalid_argument("This model has no temperature control");
  }
  if (input.temperature &&
      (!std::isfinite(*input.temperature) || *input.temperature < 0)) {
    throw std::invalid_argument("Temperature must be finite and nonnegative");
  }
}

} // namespace executorch::extension::audio

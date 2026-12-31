/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/Choices.h>

#include <algorithm>
#include <stdexcept>

namespace executorch::extension::audio {

void check_choice(
    std::string_view name,
    const std::optional<std::string>& value,
    const std::vector<std::string>& choices) {
  if (!value || std::ranges::find(choices, *value) != choices.end()) {
    return;
  }
  if (choices.empty()) {
    throw std::invalid_argument(
        "This model has no " + std::string(name) + " choice, got \"" + *value +
        "\"");
  }
  std::string message =
      "Unknown " + std::string(name) + " \"" + *value + "\"; choose from ";
  for (size_t i = 0; i < choices.size(); ++i) {
    message += (i ? ", " : "") + choices[i];
  }
  throw std::invalid_argument(message);
}

} // namespace executorch::extension::audio

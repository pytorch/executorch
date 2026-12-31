/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/tts/testing/PcmComparison.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace executorch::extension::audio::testing {

PcmComparison compare_pcm(
    std::span<const float> reference,
    std::span<const float> actual) {
  if (reference.empty()) {
    throw std::invalid_argument("Reference PCM is empty");
  }
  if (reference.size() != actual.size()) {
    throw std::invalid_argument(
        "Expected " + std::to_string(reference.size()) + " PCM samples, got " +
        std::to_string(actual.size()));
  }
  double signal = 0, noise = 0, max_error = 0;
  for (size_t i = 0; i < reference.size(); ++i) {
    if (!std::isfinite(reference[i]) || !std::isfinite(actual[i])) {
      throw std::invalid_argument(
          std::string(std::isfinite(reference[i]) ? "Output" : "Reference") +
          " contains a non-finite sample at index " + std::to_string(i));
    }
    const double expected = reference[i];
    const double error = actual[i] - expected;
    signal += expected * expected;
    noise += error * error;
    max_error = std::max(max_error, std::abs(error));
  }
  constexpr double infinity = std::numeric_limits<double>::infinity();
  double snr_db = infinity;
  if (noise > 0) {
    snr_db = signal == 0 ? -infinity : 10 * std::log10(signal / noise);
  }
  return {
      snr_db,
      max_error,
      std::memcmp(reference.data(), actual.data(), actual.size_bytes()) == 0};
}

} // namespace executorch::extension::audio::testing

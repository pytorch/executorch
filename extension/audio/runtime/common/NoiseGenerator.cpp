/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/NoiseGenerator.h>

#include <cmath>

namespace executorch::extension::audio {

double NoiseGenerator::uniform() {
  state_ += 0x9e3779b97f4a7c15ull;
  uint64_t z = state_;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return static_cast<double>(z >> 11) * 0x1.0p-53;
}

void NoiseGenerator::fill(float* out, size_t count, double stddev) {
  constexpr double kTwoPi = 6.283185307179586;
  for (size_t i = 0; i < count; i += 2) {
    const double radius = std::sqrt(-2.0 * std::log(1.0 - uniform()));
    const double angle = kTwoPi * uniform();
    out[i] = static_cast<float>(radius * std::cos(angle) * stddev);
    if (i + 1 < count) {
      out[i + 1] = static_cast<float>(radius * std::sin(angle) * stddev);
    }
  }
}

} // namespace executorch::extension::audio

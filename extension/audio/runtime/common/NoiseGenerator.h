/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace executorch::extension::audio {

// Generates zero-mean Gaussian samples.
class NoiseGenerator {
 public:
  explicit NoiseGenerator(uint64_t seed) : state_(seed) {}
  void fill(float* out, size_t count, double stddev);

 private:
  double uniform();
  uint64_t state_;
};

} // namespace executorch::extension::audio

// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstddef>
#include <cstdint>

namespace executorch::extension::audio {

// Seeded Gaussian noise, such as a flow head's: SplitMix64 uniforms and the
// Box-Muller transform.
class NoiseGenerator {
 public:
  explicit NoiseGenerator(uint64_t seed) : state_(seed) {}
  void fill(float* out, size_t count, double stddev);

 private:
  double uniform();
  uint64_t state_;
};

} // namespace executorch::extension::audio

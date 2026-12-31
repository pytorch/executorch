/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <executorch/extension/audio/runtime/common/Program.h>

namespace executorch::extension::audio::mimi {

struct Config {
  int64_t latent_dim, frame_samples;
  double frame_rate;

  static Config load(ProgramRef model);
};

// The session or program and the config must outlive the decoder.
class Decoder {
 public:
  Decoder(RunnerRef session, const Config& config);

  void reset() {
    reset_ = 1.0f;
  }

  // The returned mono PCM frame is valid until the next decode.
  std::span<const float> decode(std::span<const float> latent);

 private:
  RunnerRef session_;
  const Config& config_;
  std::vector<float> pcm_;
  float reset_ = 1.0f;
};

} // namespace executorch::extension::audio::mimi

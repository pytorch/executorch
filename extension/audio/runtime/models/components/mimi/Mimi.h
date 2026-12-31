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
#include <executorch/extension/audio/runtime/tts/TtsProfile.h>

namespace executorch::extension::audio::mimi {

struct Config {
  int64_t latent_dim, frame_samples;
  double frame_rate;
  // State tensors follow the latent input and PCM output in matching order.
  std::vector<std::vector<int64_t>> state_sizes = {};

  static Config load(ProgramRef model);
};

// The session or program and the config must outlive the decoder.
class Decoder {
 public:
  Decoder(RunnerRef session, const Config& config);

  void reset();

  // The returned mono PCM frame is valid until the next decode.
  std::span<const float> decode(
      std::span<const float> latent,
      TtsProfile* profile = nullptr);

 private:
  RunnerRef session_;
  const Config& config_;
  std::vector<float> pcm_;
  float reset_ = 1.0f;
  std::vector<std::vector<float>> state_, next_state_;
};

} // namespace executorch::extension::audio::mimi

// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <executorch/backends/native/runtime/api/Model.h>
#include <executorch/backends/native/runtime/api/Session.h>

// Kyutai's Mimi codec: mimi_decode, keeping its streaming state in the
// program, as Phonon's --backend native export writes it.
namespace executorch::extension::audio::mimi {

struct Config {
  int64_t latent_dim, frame_samples;
  double frame_rate;

  // Throws std::runtime_error if the model's methods or metadata differ.
  static Config load(const ptn::Model& model);
};

// Decodes latents to PCM on a session, which must outlive it.
class Decoder {
 public:
  Decoder(ptn::Session& session, const Config& config);

  // Makes the next decode start a new stream.
  void reset() {
    reset_ = 1.0f;
  }

  // One frame of mono PCM, valid until the next call.
  std::span<const float> decode(std::span<const float> latent);

 private:
  ptn::Session& session_;
  const Config& config_;
  std::vector<float> pcm_;
  float reset_ = 1.0f;
};

} // namespace executorch::extension::audio::mimi

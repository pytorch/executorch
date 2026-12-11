// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <executorch/extension/audio/native/common/Program.h>

// Kyutai's Mimi codec: mimi_decode, as Phonon's exports write it. The program
// keeps the streaming state, as the native export does, or takes it and
// returns it, as the .pte export does for most backends.
namespace executorch::extension::audio::mimi {

struct Config {
  int64_t latent_dim, frame_samples;
  double frame_rate;
  // The sizes of the state tensors mimi_decode takes after the latent and
  // returns after the PCM; empty when the program keeps its state.
  std::vector<std::vector<int64_t>> state_sizes = {};

  // Throws std::runtime_error if the model's methods or metadata differ.
  static Config load(ProgramRef model);
};

// Decodes latents to PCM on a session or program, which must outlive it.
class Decoder {
 public:
  Decoder(RunnerRef session, const Config& config);

  // Makes the next decode start a new stream.
  void reset();

  // One frame of mono PCM, valid until the next call.
  std::span<const float> decode(std::span<const float> latent);

 private:
  RunnerRef session_;
  const Config& config_;
  std::vector<float> pcm_;
  float reset_ = 1.0f;
  // The state to pass in, and where the next is returned; swapped per frame.
  std::vector<std::vector<float>> state_, next_state_;
};

} // namespace executorch::extension::audio::mimi

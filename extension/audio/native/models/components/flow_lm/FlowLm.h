// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include <executorch/extension/audio/native/common/NoiseGenerator.h>
#include <executorch/extension/audio/native/common/Program.h>

// The flow language model of Phonon and models built like it: text_embed and
// flow_lm. Phonon's --backend native export and its .pte export write them
// alike but for the audio BOS and the positions flow_lm takes.
namespace executorch::extension::audio::flow_lm {

struct Config {
  int64_t dim, latent_dim, max_context, max_prefill;
  double eos_threshold, temperature;
  // The token whose embedding starts each latent. nullopt in a .pte, whose
  // bos_embeds method returns the embedding.
  std::optional<int64_t> audio_bos_id;
  // Whether flow_lm takes the cache position of every row, as the native
  // export does, or the position of the first, as the .pte export does.
  bool position_per_row;

  // Throws std::runtime_error if the model's methods or metadata differ.
  static Config load(ProgramRef model);
};

// When generation stops.
struct Limits {
  // Latents generated after the one where the end-of-speech logit fires.
  int frames_after_eos = 0;
  int64_t max_frames = 0;
};

// Why generation ended.
enum class Stop {
  kEndOfSpeech,
  // The latent callback returned false.
  kCallback,
  // The frame budget or the cache ended it before end of speech.
  kLimit,
};

// Receives each generated latent; the span is valid only during the call.
// Return false to stop.
using LatentCallback = std::function<bool(std::span<const float> latent)>;

// Runs the flow LM's methods on a session or program, which must outlive it.
class FlowLm {
 public:
  FlowLm(RunnerRef session, const Config& config);

  // Write [seq, dim] embeds to the KV cache from pos, max_prefill at a time.
  // Return the next position.
  int64_t prefill(std::span<const float> embeds, int64_t pos);
  int64_t prefill_text(std::span<const int64_t> tokens, int64_t pos);

  // Generates latents from bos_embeds at pos, until limits or the end of the
  // cache.
  Stop generate(
      int64_t pos,
      const Limits& limits,
      NoiseGenerator& noise,
      double stddev,
      const LatentCallback& on_latent);

 private:
  std::vector<float> embed_tokens(std::span<const int64_t> tokens) const;
  std::vector<float> bos_embeds() const;
  float step(const float* embeds, int64_t seq, int64_t pos);

  RunnerRef session_;
  const Config& config_;
  std::vector<float> bos_embeds_, noise_, latent_, next_embeds_;
};

} // namespace executorch::extension::audio::flow_lm

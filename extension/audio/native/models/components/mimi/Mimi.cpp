// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/models/components/mimi/Mimi.h>

#include <stdexcept>

#include <executorch/extension/audio/native/common/ModelIo.h>

namespace executorch::extension::audio::mimi {

Config Config::load(const ptn::Model& model) {
  require(
      model.metadata_int("mimi_state_in_program") == 1,
      "mimi_decode must keep its state, as --backend native exports it");
  const Config config{
      require_int(model, "latent_dim", 1, 1 << 12),
      require_int(model, "frame_samples", 1, 1 << 20),
      require_double(model, "frame_rate", 1e-3, 1e3),
  };
  require_signature(
      model,
      "mimi_decode",
      {{ptn::kFloat, {1, 1, config.latent_dim}}, {ptn::kFloat, {1}}},
      {{ptn::kFloat, {1, 1, config.frame_samples}}});
  return config;
}

Decoder::Decoder(ptn::Session& session, const Config& config)
    : session_(session), config_(config), pcm_(config.frame_samples) {}

std::span<const float> Decoder::decode(std::span<const float> latent) {
  if (static_cast<int64_t>(latent.size()) != config_.latent_dim) {
    throw std::invalid_argument("mimi_decode takes latent_dim values");
  }
  run(session_,
      "mimi_decode",
      {{ptn::kFloat,
        {1, 1, config_.latent_dim},
        const_cast<float*>(latent.data())},
       {ptn::kFloat, {1}, &reset_}},
      {{ptn::kFloat, {1, 1, config_.frame_samples}, pcm_.data()}});
  reset_ = 0.0f;
  return pcm_;
}

} // namespace executorch::extension::audio::mimi

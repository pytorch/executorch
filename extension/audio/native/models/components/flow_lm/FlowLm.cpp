// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/models/components/flow_lm/FlowLm.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include <executorch/extension/audio/native/common/ModelIo.h>

namespace executorch::extension::audio::flow_lm {
namespace {

using ptn::kFloat;
using ptn::kLong;

constexpr int64_t kFormatVersion = 2;

} // namespace

Config Config::load(ProgramRef model) {
  require(
      model.metadata_int("format_version") == kFormatVersion,
      "Unsupported format_version; re-export the model");
  const bool has_bos_method = model.signature("bos_embeds").has_value();
  const int64_t max_context = require_int(model, "max_context", 1, 1 << 20);
  Config config{
      require_int(model, "dim", 1, 1 << 16),
      require_int(model, "latent_dim", 1, 1 << 12),
      max_context,
      require_int(model, "max_prefill", 1, max_context),
      require_double(
          model,
          "eos_threshold",
          std::numeric_limits<double>::lowest(),
          std::numeric_limits<double>::max()),
      require_double(model, "temperature", 0.0, 100.0),
      has_bos_method
          ? std::nullopt
          : std::optional(require_int(
                model, "audio_bos_id", 0, std::numeric_limits<int64_t>::max())),
      !has_bos_method,
  };
  const int64_t d = config.dim, p = config.max_prefill;
  // A dynamic sequence of up to max_prefill rows, and the cache positions as
  // the export writes them.
  require_signature(
      model,
      "text_embed",
      {{kLong, {1, p}, {1, 1}}},
      {{kFloat, {1, p, d}, {1, 1, d}}});
  if (has_bos_method) {
    require_signature(model, "bos_embeds", {}, {{kFloat, {1, 1, d}}});
  }
  const TensorSpec positions = config.position_per_row
      ? TensorSpec{kLong, {p}, {1}}
      : TensorSpec{kLong, {1}};
  require_signature(
      model,
      "flow_lm",
      {{kFloat, {1, p, d}, {1, 1, d}},
       positions,
       {kFloat, {1, config.latent_dim}}},
      {{kFloat, {1, config.latent_dim}},
       {kFloat, {1, 1}},
       {kFloat, {1, 1, d}}});
  return config;
}

FlowLm::FlowLm(RunnerRef session, const Config& config)
    : session_(session),
      config_(config),
      bos_embeds_(bos_embeds()),
      noise_(config.latent_dim),
      latent_(config.latent_dim),
      next_embeds_(config.dim) {}

int64_t FlowLm::prefill(std::span<const float> embeds, int64_t pos) {
  const auto seq = static_cast<int64_t>(embeds.size()) / config_.dim;
  if (pos + seq > config_.max_context) {
    throw std::runtime_error("Voice and text exceed the model's context");
  }
  std::fill(noise_.begin(), noise_.end(), 0.0f);
  for (int64_t start = 0; start < seq; start += config_.max_prefill) {
    const int64_t count = std::min(config_.max_prefill, seq - start);
    step(embeds.data() + start * config_.dim, count, pos);
    pos += count;
  }
  return pos;
}

std::vector<float> FlowLm::embed_tokens(std::span<const int64_t> tokens) const {
  const auto seq = static_cast<int64_t>(tokens.size());
  std::vector<float> embeds(seq * config_.dim);
  run(session_,
      "text_embed",
      {{kLong, {1, seq}, const_cast<int64_t*>(tokens.data())}},
      {{kFloat, {1, seq, config_.dim}, embeds.data()}});
  return embeds;
}

std::vector<float> FlowLm::bos_embeds() const {
  if (config_.audio_bos_id) {
    return embed_tokens({&*config_.audio_bos_id, 1});
  }
  std::vector<float> embeds(config_.dim);
  run(session_,
      "bos_embeds",
      {},
      {{kFloat, {1, 1, config_.dim}, embeds.data()}});
  return embeds;
}

int64_t FlowLm::prefill_text(std::span<const int64_t> tokens, int64_t pos) {
  if (tokens.empty()) {
    throw std::runtime_error("Text has no tokens");
  }
  for (size_t start = 0; start < tokens.size();
       start += static_cast<size_t>(config_.max_prefill)) {
    const auto count = std::min(
        tokens.size() - start, static_cast<size_t>(config_.max_prefill));
    pos = prefill(embed_tokens(tokens.subspan(start, count)), pos);
  }
  return pos;
}

Stop FlowLm::generate(
    int64_t pos,
    const Limits& limits,
    NoiseGenerator& noise,
    double stddev,
    const LatentCallback& on_latent) {
  const int64_t frames = std::min(limits.max_frames, config_.max_context - pos);
  std::vector<float> embeds = bos_embeds_;
  int countdown = -1;
  for (int64_t k = 0; k < frames; ++k) {
    noise.fill(noise_.data(), noise_.size(), stddev);
    const float eos_logit = step(embeds.data(), 1, pos++);
    embeds = next_embeds_;
    if (!on_latent(latent_)) {
      return Stop::kCallback;
    }
    if (eos_logit > config_.eos_threshold && countdown < 0) {
      countdown = limits.frames_after_eos;
    }
    if (countdown >= 0) {
      if (countdown == 0) {
        break;
      }
      --countdown;
    }
  }
  return countdown >= 0 ? Stop::kEndOfSpeech : Stop::kLimit;
}

// Writes the cache at positions [pos, pos + seq) and runs the head on the last
// of the [seq, dim] embeds, into latent_ and next_embeds_. Returns the
// end-of-speech logit.
float FlowLm::step(const float* embeds, int64_t seq, int64_t pos) {
  std::vector<int64_t> positions(config_.position_per_row ? seq : 1);
  std::iota(positions.begin(), positions.end(), pos);
  float eos_logit = 0.0f;
  run(session_,
      "flow_lm",
      {{kFloat, {1, seq, config_.dim}, const_cast<float*>(embeds)},
       {kLong, {static_cast<int64_t>(positions.size())}, positions.data()},
       {kFloat, {1, config_.latent_dim}, noise_.data()}},
      {{kFloat, {1, config_.latent_dim}, latent_.data()},
       {kFloat, {1, 1}, &eos_logit},
       {kFloat, {1, 1, config_.dim}, next_embeds_.data()}});
  return eos_logit;
}

} // namespace executorch::extension::audio::flow_lm

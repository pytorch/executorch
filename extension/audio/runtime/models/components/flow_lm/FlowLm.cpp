/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/components/flow_lm/FlowLm.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include <executorch/extension/audio/runtime/common/ModelIo.h>

namespace executorch::extension::audio::flow_lm {
namespace {

using ptn::kFloat;
using ptn::kLong;

} // namespace

Config Config::load(ProgramRef model) {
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
  };
  if (model.metadata_int("flow_lm_layers")) {
    config.kv_rows = 2 * require_int(model, "flow_lm_layers", 1, 128);
  }
  const int64_t d = config.dim, p = config.max_prefill;
  require_signature(
      model,
      "text_embed",
      {{kLong, {1, p}, {1, 1}}},
      {{kFloat, {1, p, d}, {1, 1, d}}});
  if (has_bos_method) {
    require_signature(model, "bos_embeds", {}, {{kFloat, {1, 1, d}}});
  }
  std::vector<TensorSpec> inputs{
      {kFloat, {1, p, d}, {1, 1, d}},
      {kLong, {p}, {1}},
      {kFloat, {1, config.latent_dim}}};
  if (config.kv_rows > 0) {
    inputs.push_back({kFloat, {config.kv_rows, p, d}, {config.kv_rows, 1, d}});
    inputs.push_back({kFloat, {1}});
  }
  require_signature(
      model,
      "flow_lm",
      inputs,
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

int64_t FlowLm::load_kv(std::span<const float> kv) {
  const int64_t rows = config_.kv_rows, dim = config_.dim;
  const auto seq = static_cast<int64_t>(kv.size()) / (rows * dim);
  const std::vector<float> embeds(std::min(seq, config_.max_prefill) * dim);
  std::fill(noise_.begin(), noise_.end(), 0.0f);
  for (int64_t start = 0; start < seq; start += config_.max_prefill) {
    const int64_t count = std::min(config_.max_prefill, seq - start);
    std::vector<float> chunk;
    chunk.reserve(rows * count * dim);
    for (int64_t row = 0; row < rows; ++row) {
      const auto values = kv.subspan((row * seq + start) * dim, count * dim);
      chunk.insert(chunk.end(), values.begin(), values.end());
    }
    step(embeds.data(), count, start, chunk.data());
  }
  return seq;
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
    if (k >= limits.min_frames_before_eos &&
        eos_logit > config_.eos_threshold && countdown < 0) {
      countdown = limits.frames_after_eos;
    }
    if (countdown == 0) {
      return Stop::kEndOfSpeech;
    }
    if (countdown > 0) {
      --countdown;
    }
  }
  return Stop::kLimit;
}

float FlowLm::step(
    const float* embeds,
    int64_t seq,
    int64_t pos,
    const float* kv) {
  std::vector<int64_t> positions(seq);
  std::iota(positions.begin(), positions.end(), pos);
  std::vector<TensorArg> inputs{
      {kFloat, {1, seq, config_.dim}, const_cast<float*>(embeds)},
      {kLong, {seq}, positions.data()},
      {kFloat, {1, config_.latent_dim}, noise_.data()}};
  float compute_kv = kv == nullptr ? 1.0f : 0.0f;
  if (config_.kv_rows > 0) {
    if (kv == nullptr) {
      const size_t size = config_.kv_rows * seq * config_.dim;
      zero_kv_.resize(std::max(zero_kv_.size(), size));
      kv = zero_kv_.data();
    }
    inputs.push_back(
        {kFloat, {config_.kv_rows, seq, config_.dim}, const_cast<float*>(kv)});
    inputs.push_back({kFloat, {1}, &compute_kv});
  }
  float eos_logit = 0.0f;
  run(session_,
      "flow_lm",
      inputs,
      {{kFloat, {1, config_.latent_dim}, latent_.data()},
       {kFloat, {1, 1}, &eos_logit},
       {kFloat, {1, 1, config_.dim}, next_embeds_.data()}});
  return eos_logit;
}

} // namespace executorch::extension::audio::flow_lm

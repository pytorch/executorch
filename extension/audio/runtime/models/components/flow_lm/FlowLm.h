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
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include <executorch/extension/audio/runtime/common/NoiseGenerator.h>
#include <executorch/extension/audio/runtime/common/Program.h>

namespace executorch::extension::audio::flow_lm {

struct Config {
  int64_t dim, latent_dim, max_context, max_prefill;
  double eos_threshold, temperature;
  std::optional<int64_t> audio_bos_id;
  // Each layer's keys, then its values. 0 if flow_lm has no kv input.
  int64_t kv_rows = 0;

  static Config load(ProgramRef model);
};

struct Limits {
  int frames_after_eos = 0;
  int64_t max_frames = 0;
  int64_t min_frames_before_eos = 0;
};

enum class Stop {
  kEndOfSpeech,
  kCallback,
  kLimit,
};

// The span is valid only during the callback. Return false to stop.
using LatentCallback = std::function<bool(std::span<const float> latent)>;

// The session or program and the config must outlive FlowLm.
class FlowLm {
 public:
  FlowLm(RunnerRef session, const Config& config);

  // Writes [seq, dim] embeddings at pos and returns the next cache position.
  int64_t prefill(std::span<const float> embeds, int64_t pos);
  int64_t prefill_text(std::span<const int64_t> tokens, int64_t pos);
  // Writes [kv_rows, seq, dim] from position 0 and returns the next cache
  // position. Keys are half-split and not yet rotated.
  int64_t load_kv(std::span<const float> kv);

  Stop generate(
      int64_t pos,
      const Limits& limits,
      NoiseGenerator& noise,
      double stddev,
      const LatentCallback& on_latent);

 private:
  std::vector<float> embed_tokens(std::span<const int64_t> tokens) const;
  std::vector<float> bos_embeds() const;
  float step(
      const float* embeds,
      int64_t seq,
      int64_t pos,
      const float* kv = nullptr);

  RunnerRef session_;
  const Config& config_;
  std::vector<float> bos_embeds_, noise_, latent_, next_embeds_, zero_kv_;
};

} // namespace executorch::extension::audio::flow_lm

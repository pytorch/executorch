/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/components/mimi/Mimi.h>

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>

#include <executorch/extension/audio/runtime/common/ModelIo.h>

namespace executorch::extension::audio::mimi {
namespace {

using ptn::kFloat;

std::vector<std::vector<float>> zero_state(const Config& config) {
  std::vector<std::vector<float>> state;
  state.reserve(config.state_sizes.size());
  for (const std::vector<int64_t>& sizes : config.state_sizes) {
    // cppcheck-suppress useStlAlgorithm ; construct the state vector in place
    state.emplace_back(
        std::accumulate(
            sizes.begin(), sizes.end(), size_t{1}, std::multiplies<>()),
        0.0f);
  }
  return state;
}

std::vector<std::vector<int64_t>> read_state_sizes(ProgramRef model) {
  const auto signature = model.signature("mimi_decode");
  require(signature.has_value(), "Package lacks the method mimi_decode");
  require(
      signature->inputs.size() > 1,
      "mimi_decode requires at least one state input after the latent");
  std::vector<std::vector<int64_t>> sizes;
  for (size_t i = 1; i < signature->inputs.size(); ++i) {
    sizes.push_back(signature->inputs[i].sizes);
  }
  return sizes;
}

} // namespace

Config Config::load(ProgramRef model) {
  const bool state_in_program =
      require_int(model, "mimi_state_in_program", 0, 1) == 1;
  Config config{
      require_int(model, "latent_dim", 1, 1 << 12),
      require_int(model, "frame_samples", 1, 1 << 20),
      require_double(model, "frame_rate", 1e-3, 1e3),
      state_in_program ? std::vector<std::vector<int64_t>>{}
                       : read_state_sizes(model),
  };
  std::vector<TensorSpec> inputs{{kFloat, {1, 1, config.latent_dim}}};
  std::vector<TensorSpec> outputs{{kFloat, {1, 1, config.frame_samples}}};
  if (state_in_program) {
    inputs.push_back({kFloat, {1}});
  }
  for (const std::vector<int64_t>& sizes : config.state_sizes) {
    inputs.push_back({kFloat, sizes});
    outputs.push_back({kFloat, sizes});
  }
  require_signature(model, "mimi_decode", inputs, outputs);
  return config;
}

Decoder::Decoder(RunnerRef session, const Config& config)
    : session_(session),
      config_(config),
      pcm_(config.frame_samples),
      state_(zero_state(config)),
      next_state_(zero_state(config)) {}

void Decoder::reset() {
  reset_ = 1.0f;
  for (std::vector<float>& state : state_) {
    std::fill(state.begin(), state.end(), 0.0f);
  }
}

std::span<const float> Decoder::decode(
    std::span<const float> latent,
    TtsProfile* profile) {
  TtsProfile::Scope scope(profile, "mimi.decode");
  if (static_cast<int64_t>(latent.size()) != config_.latent_dim) {
    throw std::invalid_argument("mimi_decode takes latent_dim values");
  }
  std::vector<TensorArg> inputs{
      {kFloat, {1, 1, config_.latent_dim}, const_cast<float*>(latent.data())}};
  std::vector<TensorArg> outputs{
      {kFloat, {1, 1, config_.frame_samples}, pcm_.data()}};
  if (config_.state_sizes.empty()) {
    inputs.push_back({kFloat, {1}, &reset_});
  }
  for (size_t i = 0; i < state_.size(); ++i) {
    inputs.push_back({kFloat, config_.state_sizes[i], state_[i].data()});
    outputs.push_back({kFloat, config_.state_sizes[i], next_state_[i].data()});
  }
  run(session_, "mimi_decode", inputs, outputs);
  state_.swap(next_state_);
  reset_ = 0.0f;
  return pcm_;
}

} // namespace executorch::extension::audio::mimi

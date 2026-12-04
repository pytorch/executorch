/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

// Muse Glimmer on ExecuTorch's native ggml engine, with images and DFlash.
// The packages come from export/export_native.py; a text-only package from
// backends/native's export_hf_llm.py also serves, without either.
//
// - Images: vision.ptn's vision_encoder rows and the model's embed_text rows
//   make embeddings, which the model's forward_from_embeddings decodes.
// - DFlash: draft.ptn proposes a block from the target's tapped hidden states;
//   the target verifies it in one forward, and rejected cells are rewound.
//   Draft proposals are greedy; each verified row draws from the session's
//   sampler, and the first draw that differs from the proposal ends the block.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include <executorch/examples/models/muse-glimmer/runtime/prompt_preparation.h>
#include <executorch/extension/llm/batching/executor.h>
#include <executorch/runtime/core/result.h>

namespace executorch::extension::llm {

struct MuseGlimmerNativeConfig {
  std::string model_path;
  // DFlash's draft package; empty without DFlash.
  std::string draft_path;
  // The vision encoder's package; empty serves text only.
  std::string vision_path;
  // Defaults to pos_embed.bin beside the vision package.
  std::string pos_embed_path;
  bool gpu = false;
  bool fp16_kv = false;
  int max_sessions = 1;
  // Zero uses the package's context length.
  int max_session_tokens = 0;
  // Draft proposals per step; zero uses the draft's block size minus one.
  int dflash_n_draft = 0;
  int max_vision_patches = 4096;
  MuseGlimmerImageLimits image_limits;
  batching::Token bos_id = 200000;
};

class MuseGlimmerNativeExecutor final : public batching::Executor {
 public:
  static runtime::Result<std::unique_ptr<MuseGlimmerNativeExecutor>> create(
      const MuseGlimmerNativeConfig& config);
  ~MuseGlimmerNativeExecutor() override;

  std::shared_ptr<const MuseGlimmerPreparationSpec> preparation() const;
  int32_t vocab_size() const;
  int max_session_tokens() const;

  bool initialize() override;
  size_t preferred_batch_tokens() const override;
  std::optional<batching::SessionId> open_session() override;
  void close_session(batching::SessionId session) override;
  std::optional<batching::SessionId> clone(
      batching::SessionId source,
      batching::Position upto) override;
  void set_sampling(
      batching::SessionId session,
      const batching::SamplingParams& params,
      std::optional<uint64_t> seed) override;
  bool accepts(const batching::PreparedInput& input) const override;
  bool execute(const batching::BatchInput& batch, batching::BatchOutput& out)
      override;

 private:
  struct State;
  explicit MuseGlimmerNativeExecutor(std::unique_ptr<State> state);

  std::unique_ptr<State> state_;
};

} // namespace executorch::extension::llm

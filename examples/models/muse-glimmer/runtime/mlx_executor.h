/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/examples/models/muse-glimmer/runtime/backend_factory.h>
#include <executorch/examples/models/muse-glimmer/runtime/dflash2_pairtree.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/module/module.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace executorch::extension::llm {

class MuseGlimmerModelEmbeddings;

// DFlash round counters since creation.
struct MuseGlimmerMLXDFlashStats {
  // Every decoder forward call: prefill chunks, decode and verification.
  uint64_t target_forwards = 0;
  // Greedy per-owner cycles verified as a tree, and greedy cycles of rounds
  // in which the tree builder refused a candidate table, which run Serial
  // DFlash2 instead. Sampled sessions count in neither.
  uint64_t tree_cycles = 0, tree_fallback_cycles = 0;
};

class MuseGlimmerMLXExecutor final : public batching::Executor {
  friend struct MuseGlimmerMLXTestPeer;

 public:
  // `note`, if given, receives the DFlash mode and why, or the refusal.
  static runtime::Result<MuseGlimmerBackend> create(
      const MuseGlimmerBackendConfig& config,
      std::string* note = nullptr);
  ~MuseGlimmerMLXExecutor() override;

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
  MuseGlimmerMLXDFlashStats stats() const {
    return stats_;
  }

 private:
  struct DFlash;
  struct SessionState {
    int32_t seq_id;
    std::optional<batching::SamplingParams> sampling;
    uint64_t seed = 0;
    int32_t draft_id = -1;
    std::vector<uint8_t> hidden;
  };
  using Rewinds = std::vector<std::pair<batching::SessionId, int>>;
  // One PairTree DFlash2 round: each owner's node budget, then its tree, a
  // chain of its Serial DFlash2 proposals for a sampled owner. No trees: the
  // builder refused a table and the round runs Serial DFlash2.
  struct TreeRound {
    std::vector<int> budgets;
    std::vector<std::vector<pairtree::Node>> trees;
  };

  MuseGlimmerMLXExecutor(
      std::unique_ptr<Module> module,
      std::shared_ptr<cache::Cache> cache,
      std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
      std::string pos_embed_path,
      int max_sessions);
  runtime::Result<Rewinds> validate_batch(
      const batching::BatchInput& batch) const;
  std::optional<batching::SessionId> publish_session(
      int32_t seq_id,
      batching::Position position,
      const SessionState* source = nullptr);
  bool rewind(SessionState& state, int position);
  bool drain(batching::SessionId session);
  bool draft(
      const std::vector<batching::SessionId>& owners,
      const std::vector<batching::Token>& anchors,
      int context_limit,
      batching::BatchInput* verification,
      TreeRound* tree = nullptr);
  bool speculate_tree(
      const std::vector<batching::SessionId>& owners,
      const std::vector<batching::Token>& anchors,
      const std::vector<size_t>& indices,
      const std::vector<std::vector<pairtree::Node>>& trees,
      batching::BatchOutput& out);
  bool speculate(
      const batching::BatchInput& batch,
      batching::BatchOutput& out,
      bool input_anchors = false);
  bool execute_impl(
      const batching::BatchInput& batch,
      batching::BatchOutput& out,
      bool verification);
  std::optional<batching::Token> sample_row(
      aten::Tensor& logits,
      int row,
      batching::SessionId session,
      batching::Position prediction_position,
      bool draft = false);

  // Reverse destruction: vision before its module/mutex, then the module before
  // the registry entry whose cache its delegate resolved.
  cache::InstallGuard install_guard_;
  std::unique_ptr<DFlash> dflash_;
  std::unique_ptr<Module> module_;
  cache::BatchControl* const ctl_;
  const std::shared_ptr<const MuseGlimmerPreparationSpec> spec_;
  std::unique_ptr<MuseGlimmerModelEmbeddings> embeddings_;
  const int max_sessions_;
  bool initialization_attempted_ = false;
  bool initialized_ = false;
  bool target_taps_ = false;
  batching::SessionId next_session_ = 1;
  std::unordered_map<batching::SessionId, SessionState> sessions_;
  MuseGlimmerMLXDFlashStats stats_;
};

} // namespace executorch::extension::llm

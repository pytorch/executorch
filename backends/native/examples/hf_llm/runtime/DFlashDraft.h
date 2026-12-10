// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <executorch/backends/native/runtime/Imports.h>
#include <executorch/backends/native/runtime/engine/Engine.h>

namespace ptn {

// A DFlash or DFlash2 draft package (examples/hf_llm/export_dflash.py) on one
// engine, over the off-graph cell cache its draft_forward attends: per
// sequence, the draft's K/V of the target's hidden states, which each call
// extends.
class DFlashDraft {
 public:
  // One owner of a call: the new context rows it adds to its sequence, then
  // the block [anchor, mask, ...] that proposes.
  struct Owner {
    int32_t seq = 0;
    // [context_count, context_width()] target hidden states, row-major.
    const float* context = nullptr;
    int64_t context_count = 0;
    uint64_t anchor = 0;
  };

  // An owner's candidates for `proposals` rows: [proposals, top_k] token ids
  // and the selector's [proposals, top_k, top_k] scores, row p's [i][j] the
  // score of candidate j after candidate i of row p - 1 (or the anchor).
  struct Proposal {
    std::vector<int64_t> candidate_ids;
    std::vector<float> scores;
  };

  // Loads `path` into a context of `host` whose cache, of `capacity` cells,
  // the CacheFactory backend `cache_backend_id` builds, in F16 when `half`,
  // binding the constants the draft imports to `base`, its target
  // (bind_imports).
  static std::unique_ptr<DFlashDraft> load(
      EngineHost& host,
      const std::string& path,
      const char* cache_backend_id,
      int capacity,
      bool half,
      const ImportBase& base = {});

  ~DFlashDraft();
  DFlashDraft(const DFlashDraft&) = delete;
  DFlashDraft& operator=(const DFlashDraft&) = delete;
  DFlashDraft(DFlashDraft&&) = delete;
  DFlashDraft& operator=(DFlashDraft&&) = delete;

  int64_t block_size() const;
  // Candidates a proposal row: the selector's top-k, or 1 without one.
  int64_t top_k() const;
  uint64_t mask_token() const;
  // taps * hidden size: a context row's width.
  int64_t context_width() const;
  // The most new context rows one call takes.
  int64_t max_context() const;
  // The base values, by llm name (blk.N.inp), whose rows a context row
  // concatenates in order.
  const std::vector<std::string>& target_taps() const;

  int32_t seq_new();
  bool seq_rm(int32_t seq);
  // Keep the sequence's first `position` context rows.
  bool rewind(int32_t seq, int position);
  // The context rows the sequence holds.
  int pos(int32_t seq) const;

  // One draft_forward over `owners`, each extending its sequence by its
  // context rows and proposing `proposals` rows from its block, which is then
  // rewound so that only context stays in the cache.
  std::vector<Proposal> step(const std::vector<Owner>& owners, int proposals);

  // Replays the package's sample set `set`, each call from an empty cache,
  // and reports to `report` each call whose candidates differ or whose scores
  // of matching candidates leave the sample's tolerance. Returns the number
  // of such calls.
  size_t verify_samples(const std::string& set, std::FILE* report);

 private:
  struct State;
  explicit DFlashDraft(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

} // namespace ptn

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

// An owner's candidates for `length` positions: [length, top_k] token ids
// and the selector's [length, top_k, top_k] scores, position p's [i][j] the
// score of candidate j after candidate i of position p - 1 (or the anchor).
struct DFlashProposal {
  int64_t length = 0;
  int64_t top_k = 0;
  std::vector<int64_t> candidate_ids;
  std::vector<float> scores;

  // The best candidate of each position after the one chosen before it.
  std::vector<int64_t> greedy_path() const;
};

// How many tokens of `path` a greedy target accepts, given `choices[i]`, the
// target's token after the anchor and path[0, i): it keeps path[i] while
// that is choices[i].
size_t greedy_accepts(
    const std::vector<int64_t>& path,
    const std::vector<int64_t>& choices);

// What a draft needs from its target's context: the values it taps, by name,
// in the order its context rows concatenate them.
struct DFlashTargetRequirements {
  std::vector<std::string> taps;
};

// A DFlash or DFlash2 draft package (examples/hf_llm/export_dflash.py) on one
// engine, over the off-graph cell cache its draft_forward attends: per
// sequence, the draft's K/V of the target's hidden states, which each call
// extends.
class DFlashDraft {
 public:
  // One owner of a call: the new context rows it adds to its sequence, then
  // the block [anchor, mask, ...] that proposes. The rows are [context_count,
  // context_width()] target hidden states at `context` in host memory.
  struct Owner {
    int32_t seq = 0;
    const float* context = nullptr;
    int64_t context_count = 0;
    uint64_t anchor = 0;
  };

  using Proposal = DFlashProposal;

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

  // The tap names of the draft package at `path`, by role: `blk.{i}.inp` for
  // each target layer i. Reads the package's metadata only.
  static DFlashTargetRequirements target_requirements(const std::string& path);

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

  // How many sequences may be live at once.
  int max_seqs() const;
  // Whether step(owners, proposals) fits: owners within max_seqs() and the
  // owners draft_forward was compiled for, 1 to max_context() new rows, 1 to
  // block_size() - 1 proposals, and cells for every owner's rows and block
  // beside what the sequences hold.
  bool can_draft(const std::vector<Owner>& owners, int proposals) const;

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

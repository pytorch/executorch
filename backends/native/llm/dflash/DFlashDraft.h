// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <executorch/backends/native/runtime/Imports.h>
#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/extension/llm/cache/cache.h>

namespace ptn {

// A draft package's metadata, by name (examples/hf_llm/export_dflash.py);
// the block size is OffGraphCache.h's kDFlashBlockSizeKey.
inline constexpr const char* kDFlashSelectorTopKKey = "dflash.selector_top_k";
inline constexpr const char* kDFlashMaskTokenIdKey =
    "tokenizer.ggml.mask_token_id";
inline constexpr const char* kDFlashTargetTapsKey = "dflash.target_taps";
inline constexpr const char* kDFlashMaxContextKey = "dflash.max_context_rows";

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

class Package;

// A draft package's DFlash metadata (examples/hf_llm/export_dflash.py). The
// block size, mask token, target taps and most context rows a call are
// required; a draft without a candidate selector (DFlash, not DFlash2)
// proposes one candidate a row.
struct DFlashMetadata {
  int64_t block_size = 0;
  bool selector = false;
  int64_t top_k = 1;
  uint64_t mask_token = 0;
  int64_t max_context = 0;
  std::vector<std::string> target_taps;
};

// Throws std::runtime_error naming the key that is missing or out of range:
// blocks of 2 to 1024 rows, 1 to 256 candidates a row.
DFlashMetadata read_dflash_metadata(const Package& package);

// What a draft needs from its target's context: the values it taps, by name,
// in the order its context rows concatenate them, and the constants it
// imports from the target, as imported candidates whose source keys are the
// target's keys that own their bytes.
struct DFlashTargetRequirements {
  std::vector<std::string> taps;
  std::vector<ShareCandidate> shared;
};

// A DFlash or DFlash2 draft package (examples/hf_llm/export_dflash.py) on one
// engine, over the off-graph cell cache its draft_forward attends: per
// sequence, the draft's K/V of the target's hidden states, which each call
// extends.
class DFlashDraft {
 public:
  // One owner of a call: the new context rows it adds to its sequence, then
  // the block [anchor, mask, ...] that proposes. The rows are [context_count,
  // context_width()] target hidden states: at `context` in host memory, or
  // from row `context_row` of the rows buffer the call reads. A step given
  // `context_rows` reads only `context_row`, any other only `context`.
  struct Owner {
    int32_t seq = 0;
    const float* context = nullptr;
    int64_t context_count = 0;
    uint64_t anchor = 0;
    int64_t context_row = 0;
  };

  using Proposal = DFlashProposal;

  // Loads `path` into a context of `host` whose cache, of `capacity` cells,
  // the CacheFactory backend `cache_backend_id` builds, in F16 when `half`,
  // binding the constants the draft imports to `base`, its target
  // (bind_imports), and sharing the target's storage for `candidates`, the
  // imported ones on their binding alone and the others when the engine
  // proves them identical to the draft's own copies, and running under
  // `policy`, which the engine checks against that cache.
  static std::unique_ptr<DFlashDraft> load(
      EngineHost& host,
      const std::string& path,
      const char* cache_backend_id,
      int capacity,
      bool half,
      const ImportBase& base = {},
      SharedConstantCandidates candidates = {},
      const EngineExecutionPolicy& policy = {},
      std::optional<int> max_seqs = std::nullopt,
      std::optional<executorch::extension::llm::cache::KVStorage> kv_storage =
          std::nullopt,
      std::optional<int> initial_capacity = std::nullopt);

  // The tap names and share candidates of the draft package at `path`, from
  // its metadata: `blk.{i}.inp` for each target layer i and, with a `base`,
  // each constant it imports, such as the target's `token_embd.weight` and
  // `output.weight`, once bound to it (bind_imports throws for one that does
  // not bind).
  static DFlashTargetRequirements target_requirements(
      const std::string& path,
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

  // How many sequences may be live at once.
  int max_seqs() const;
  int max_owners() const;
  // The draft's constants that use the target's storage.
  std::vector<std::string> shared_constant_keys() const;
  // The engine context the draft runs in.
  const EngineContext& context() const;
  // Whether step(owners, proposals) fits: owners within max_seqs() and the
  // owners draft_forward was compiled for, 1 to max_context() new rows, 1 to
  // block_size() - 1 proposals, and cells for every owner's rows and block
  // beside what the sequences hold.
  bool can_draft(const std::vector<Owner>& owners, int proposals) const;

  int32_t seq_new();
  // A new sequence holding the first `upto` context rows of `seq`; nullopt
  // when the cache cannot take it.
  std::optional<int32_t> seq_clone(int32_t seq, int upto);
  bool seq_rm(int32_t seq);
  void clear();
  // Keep the sequence's first `position` context rows.
  bool rewind(int32_t seq, int position);
  // The context rows the sequence holds.
  int pos(int32_t seq) const;

  // One draft_forward over `owners`, each extending its sequence by its
  // context rows and proposing `proposals` rows from its block, which is then
  // rewound so that only context stays in the cache. With `context_rows`,
  // owners' rows come from it in place; otherwise from host memory.
  std::vector<Proposal> step(
      const std::vector<Owner>& owners,
      int proposals,
      std::shared_ptr<const RowsBuffer> context_rows = nullptr);

  // Replays the package's sample set `set`, each call from an empty cache,
  // and reports to `report` how each call's candidates and scores compare
  // with the sample's. Returns the number of calls whose candidates differ
  // or whose scores of matching candidates leave the sample's tolerance.
  size_t verify_samples(const std::string& set, std::FILE* report);

 private:
  struct State;
  explicit DFlashDraft(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

} // namespace ptn

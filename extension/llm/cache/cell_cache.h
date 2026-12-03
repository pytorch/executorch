/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// The cell layout: many sequences over one pool of per-token cells. A cell
// holds one token's position and the sequences owning it, so a sequence needs
// no contiguous range and a fork sets a second owner bit. The step's tokens sit
// on one flat axis, sequence identity supplied out-of-band by declare_step.
// Tensor-free; the byte layer holds the pools and applies what it is given.

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include <executorch/extension/llm/cache/cache.h>

namespace executorch {
namespace extension {
namespace llm {
namespace cache {

// Integer-only handoff to the byte layer, covering the whole forward: a cell
// means the same token in every layer's pool.
struct ET_EXPERIMENTAL CellStep {
  int length;
  int read_len; // the window is cells [0, read_len)
  std::vector<int32_t> cells; // cell per written K/V token
  std::vector<uint8_t> mask_bits; // [length, read_len], 1 = attend
  // Full-mask rows to use as queries, in first-owner-appearance block order.
  // Empty for ordinary attention, which uses every row.
  std::vector<int32_t> query_rows;
};

// Backend face of the cell layout. The step's first layer places its tokens and
// every later layer reuses that placement. `layer` selects the window, which
// decides the kind and mask, so a step is per policy and memoized for the
// forward. The returned step is owned by the cache and valid until the next
// verb. A layer may be served more than once per forward -- a KV-shared layer
// re-serves its donor's id -- provided the repeat passes the same positions; it
// returns the same step and claims no new cells. nullptr = no declaration, a
// token count disagreeing with it, a position a sequence already holds, a layer
// out of range, or a re-serve whose positions differ (a step that never
// declared).
class ET_EXPERIMENTAL CellStepper {
 public:
  static constexpr const char* kFaceName = "et.cache.CellStepper";

  virtual ~CellStepper() = default;
  virtual const CellStep*
  place_step(int layer, const int32_t* positions, int length) = 0;
};

class ET_EXPERIMENTAL CellCache : public Cache,
                                  public BatchControl,
                                  public CellStepper {
 public:
  // One bit per sequence in the owner bitset.
  static constexpr int kMaxSeqs = 64;

  // Precondition: valid(geometry, cfg). CacheFactory::build enforces it for
  // registry-created caches; direct construction must check first.
  CellCache(const CacheGeometry& geometry, const CacheConfig& cfg);

  // -- CacheControl ------------------------------------------------------

  int capacity() const override;
  void clear() override;

  // -- BatchControl ------------------------------------------------------

  bool declare_step(const std::vector<int32_t>& seq_ids) override;
  // Not on a DFlash draft layout, whose steps are owner blocks.
  bool supports_tree_steps() const override;
  bool declare_tree_step(
      const std::vector<int32_t>& seq_ids,
      const std::vector<int32_t>& parents) override;
  bool retain_tree(const std::vector<int32_t>& keep) override;
  // kMaxSeqs: one bit each in the owner bitset.
  std::optional<int> max_seqs() const override;
  std::optional<int32_t> seq_new() override;
  std::optional<int32_t> seq_clone(int32_t src, std::optional<int> upto)
      override;
  bool seq_rm(int32_t seq_id) override;
  // Always succeeds for a live sequence: a windowed layer here narrows the
  // mask over cells that are still present, so no position is unrecoverable.
  bool rewind(int32_t seq_id, int position) override;
  int pos(int32_t seq_id) const override;

  int free_cells() const;
  int used_end() const;

  // -- CellStepper -------------------------------------------------------

  const CellStep* place_step(int layer, const int32_t* positions, int length)
      override;

  // -- Forward outcome (the byte layer) -----------------------------------

  // Ends the placed step once its forward has run, so a later forward
  // declares again instead of re-serving it.
  void end_step();
  // Ends the placed step after its forward failed: each of its sequences
  // drops back to its first position in the step, giving back the cells the
  // step claimed. Without a placed step it only resolves a pending tree.
  //
  // A step's cells are shared by every layer, so a step counts as placed, and
  // a tree step as pending, once any layer has placed it: until abandon_step
  // undoes it, pos() and every other verb treat it as if its forward ran, a
  // linear step and a tree alike. A forward that stops before its last layer
  // therefore needs abandon_step, which drops only that step, or clear, which
  // drops every sequence, before any other verb.
  void abandon_step();

 protected:
  void* face(FaceId id) override {
    return expose<BatchControl, CellStepper>(this, id);
  }

 private:
  struct SeqInfo {
    int count = 0;
    int max_pos = -1;
  };

  static uint64_t bit(int32_t seq_id);
  // Live from the moment seq_new hands the id out until its last slot goes.
  // The bit alone answers this because a sequence can only take slots under an
  // id declare_step accepted, and only a live id is accepted.
  bool live(int32_t seq_id) const;
  static bool valid_seq(int32_t seq_id);

  // Whether every position is the next one for its sequence.
  bool continues(const int32_t* positions, int length) const;
  // Tree steps: a root continues its sequence; a child sits one past its
  // parent.
  bool tree_continues(const int32_t* positions, int length) const;
  // Settles an unretained tree before another verb: each tree keeps its root
  // and the single path below it, up to the first branch.
  void resolve_tree();

  // Placement policy: the lowest free cell, so freed cells refill before the
  // extent grows. The choice moves only the read window's width and how often a
  // step fuses; the mask keys off pos/owners, never the index.
  int lowest_free(int from) const;

  // Drop the step's placement and the per-window steps built from it, after
  // the table moves underneath them.
  void invalidate_steps();

  // Recompute a sequence's summary after the verbs move cells under it.
  void rescan(int32_t seq_id);

  void claim(int cell, int32_t pos, int32_t seq_id);

  // Release the sequence's claim on every position from `from` on, freeing the
  // cells no other sequence still owns.
  void drop_from(int32_t seq_id, int from);

  // Free cells for n more tokens, whoever they belong to.
  bool has_room(int n) const;

  // Claim a cell per token, shared by every layer of the forward. False = the
  // pool cannot supply them; no cell is claimed until every one is found, so a
  // refusal leaves the table unchanged.
  bool place();

  // One window's step, built the first time a layer with this window asks and
  // kept for the rest of the step.
  const CellStep& step_for(int window);

  // Query i attends cell j iff j is occupied, shares a sequence with i, is no
  // newer than i, and on a windowed layer no older than its window. The step's
  // cells are already placed, so a query sees itself and its earlier tokens.
  // In a tree step a query sees, of the step's own cells, only its ancestors.
  std::vector<uint8_t> build_mask(int window) const;

  friend struct CellCacheTestPeer;

  int capacity_;
  const std::optional<int> dflash_block_size_;
  std::vector<int32_t> pos_; // per cell; -1 = free
  std::vector<uint64_t> owners_; // per cell; owning-sequence bitset
  int used_count_ = 0; // occupied cells, so admission stays O(1)
  int used_end_ = 0; // every occupied cell is in [0, used_end)
  std::array<SeqInfo, kMaxSeqs> info_{};
  uint64_t reserved_ = 0; // ids handed out by seq_new

  std::vector<int32_t> step_seq_ids_; // set by declare_step
  // Parent step index per token of a declared tree step; empty otherwise.
  std::vector<int32_t> step_parents_;
  // The last placed tree step, until retain_tree or another verb resolves it.
  struct PlacedTree {
    std::vector<int32_t> cells, seq_ids, parents;
  };
  std::optional<PlacedTree> tree_;
  // Test-only (CellCacheTestPeer): tree masks fall back to the position rule,
  // so siblings see one another. Verification against it must fail.
  bool tree_siblings_visible_ = false;
  std::vector<int32_t> step_pos_; // set when the step is placed
  std::vector<int32_t> cells_; // the step's placement, shared by every layer
  std::vector<int> windows_; // per layer; 0 = keeps all history
  // window -> step, memoized per forward. Node-based is required: a step
  // handed to one layer must survive another layer's insert.
  std::map<int, CellStep> steps_;
  bool declared_ = false;
  bool placed_ = false;
};

} // namespace cache
} // namespace llm
} // namespace extension
} // namespace executorch

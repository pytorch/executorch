/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// The paged layout: many sequences, each a list of fixed-size pages drawn from
// a shared pool, so memory follows live tokens rather than slots x longest
// sequence. Pages are plain refcounted ids. A clone copies a source's ids and
// bumps their refcounts; a shared page is copied only when a second writer
// writes inside the part of it already filled (lazy, fill-aware copy-on-write).
//
// Layers form up to two window groups, each with its own page pool: `global`
// (every flat layer) and `ring` (every sliding-window layer, one window for
// all). A page id names the same page in every layer of its group. A ring
// sequence holds only the pages its window, plus a rollback margin, still
// reaches; older ones go back to the pool once nothing references them.
//
// The byte layer reads two page tables, one per group, at fixed addresses:
//
//   global [max_seqs + 1, Pg]  entry l = page of logical page l
//   ring   [max_seqs + 1, Pr]  logical page l at entry l % Pr
//
// Row s belongs to sequence id s, and the last row is padding: every entry 0,
// the scratch page no sequence owns. A token at position p of row s lives at
// slot page * kPageTokens + p % kPageTokens of its group's storage.
//
// Tensor-free and ExecuTorch-independent like cell_cache.h. Not thread-safe;
// the byte layer serializes every call.

#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include <executorch/extension/llm/cache/cache.h>

namespace executorch {
namespace extension {
namespace llm {
namespace cache {

// Tokens per page. A whole number of pages fills any key tile the kernels
// load: a 64-row tile is one page, a decode kernel's 128-row tile two whole
// pages, so a tile never covers part of a page.
inline constexpr int kPageTokens = 64;

enum class PageGroup : int { Global = 0, Ring = 1 };
inline constexpr int kPageGroups = 2;

// Ring positions a sequence keeps below its window when nothing says
// otherwise (CacheConfig::rollback_margin unset and the program states none):
// one page. A prompt snapshot taken right after its prefill needs none; a
// margin of max_write would keep every ring sequence about W + max_write
// positions resident and give back most of what paging the ring saves.
inline constexpr int kDefaultRollbackMargin = kPageTokens;

// Ring pages one sequence can hold at once: the Pr pages a full-width step
// spans (window + max_write - 1 positions, one page boundary spare) plus the
// pages of its rollback margin.
inline int64_t paged_ring_pages_per_seq(int ring_table_width, int rollback) {
  return int64_t{ring_table_width} +
      (int64_t{rollback} + kPageTokens - 1) / kPageTokens;
}

// The smallest ring pool, scratch page included, in which every one of
// max_seqs sequences can take a full-width step at once:
// max_seqs * (Pr + ceil(rollback / 64)) + 1. It is also the default extent.
// A ring pool at least this large never refuses a step for lack of pages
// unless PagedCache::set_page_limit() lowers its limit.
// The lowering mirrors it (paged_geometry in lower_offgraph_kv.py).
inline int64_t
paged_ring_pool_pages(int max_seqs, int ring_table_width, int rollback) {
  return int64_t{max_seqs} *
      paged_ring_pages_per_seq(ring_table_width, rollback) +
      1;
}

// The shape facts the runtime and the lowering must agree on. Every formula
// here is mirrored by the lowering (backends/cuda/runtime/paged_kv.md).
struct ET_EXPERIMENTAL PagedShape {
  int max_seqs = 0;
  int max_write = 0;
  // Positions one sequence may hold.
  int capacity = 0;
  // The ring group's window; 0 when the model has no sliding-window layer.
  int window = 0;
  bool has_global = false;
  bool has_ring = false;
  // Ring positions a sequence keeps below its window when a step ends, so a
  // rewind or clone that far behind the length the step ended at still finds
  // its whole window, unless an earlier step had already released them (see
  // PagedCache::retained_from). Nonnegative; the ring pool must hold it
  // (paged_ring_pool_pages).
  int rollback = 0;
  // DFlash draft: tokens of the temporary block that ends each owner's run
  // in a step (CacheGeometry::dflash_block_size); 0 for ordinary attention.
  // The byte layer queries only those rows and drops them once the forward
  // ran, so a ring group's margin must hold one block.
  int dflash_block = 0;

  bool has(PageGroup group) const {
    return group == PageGroup::Global ? has_global : has_ring;
  }
  // Rows of either page table: one per sequence id and the padding row.
  int table_rows() const {
    return max_seqs + 1;
  }
  // Pg = ceil(capacity / 64); Pr = ceil((window + max_write - 1) / 64) + 1.
  int table_width(PageGroup group) const;
  // Pages the group's storage declares, scratch page 0 included: the
  // program's own extent (CacheConfig::max_pages_*). By default
  // max_seqs * Pg + 1 global pages and paged_ring_pool_pages() ring pages.
  // A sequence holds at most Pg global pages and at most
  // paged_ring_pages_per_seq() ring pages. A global pool may declare fewer
  // (it refuses steps at its extent rather than fail them); a ring pool must
  // hold every sequence's window and rollback margin at once.
  int max_pages(PageGroup group) const {
    return pages[group == PageGroup::Global ? 0 : 1];
  }
  std::array<int, 2> pages{};
};

// The paged shape of a model and config, or nullopt when the layout cannot
// serve it: invalid geometry or config, missing max_seqs or max_write, a
// DFlash block outside [1, max_write] (or, with a ring group, above the
// rollback margin), ring layers that disagree on their window, a negative
// rollback margin, a declared ring extent below paged_ring_pool_pages() for
// that margin, or a pool extent below two pages or past int32 rows.
// cfg.rollback_margin unset = kDefaultRollbackMargin.
ET_EXPERIMENTAL std::optional<PagedShape> paged_shape(
    const CacheGeometry& geometry,
    const CacheConfig& cfg);

// One run of one sequence's query rows in a step, in step order.
struct ET_EXPERIMENTAL PagedSegment {
  int32_t q_start;
  int32_t q_len;
  int32_t row; // the sequence's page-table row
  int32_t end; // one past the run's last position
};

// A copy-on-write the byte layer performs before the forward, in order: rows
// [0, rows) of page `src` to page `dst`, in every layer of the group.
struct ET_EXPERIMENTAL PagedCopy {
  PageGroup group;
  int32_t src;
  int32_t dst;
  int rows;
};

// Integer-only handoff for one forward.
struct ET_EXPERIMENTAL PagedStep {
  int length = 0; // declared tokens
  std::vector<int32_t> rows; // page-table row per declared token
  std::vector<int32_t> positions; // position per declared token
  std::vector<PagedSegment> segments;
  std::vector<PagedCopy> copies;
};

// Pages a step would take from each group's pool.
struct ET_EXPERIMENTAL PagedNeed {
  std::array<int, kPageGroups> pages{};
};

// Backend face of the paged layout. place_step() turns the declared step into
// pages: it claims the tokens' positions, allocates their pages, decides the
// copies, and updates the page tables. The step is owned by the cache and
// valid until the next verb. nullptr = no declaration (none made, or one a
// later verb dropped; see declare_step), a step already placed and not yet
// ended, or a page limit lowered below what the declaration needs since
// declare_step admitted it. A declaration nothing dropped and no lowered limit
// constrains always places.
class ET_EXPERIMENTAL PagedStepper {
 public:
  static constexpr const char* kFaceName = "et.cache.PagedStepper";

  virtual ~PagedStepper() = default;
  virtual const PagedStep* place_step() = 0;
};

class ET_EXPERIMENTAL PagedCache : public Cache,
                                   public BatchControl,
                                   public PagedStepper {
 public:
  // Precondition: paged_shape(geometry, cfg) has a value.
  PagedCache(const CacheGeometry& geometry, const CacheConfig& cfg);

  // -- CacheControl ------------------------------------------------------

  // Every sequence's capacity, summed.
  int capacity() const override;
  // Drops every sequence and page.
  void clear() override;

  // -- BatchControl ------------------------------------------------------

  // Refuses an unknown id, more than max_write tokens or 2 * max_seqs runs, a
  // sequence past its capacity, a step needing more free pages than either
  // pool has, or any declaration while a step is placed. A later seq_clone
  // drops the declaration (the step may then share more and need copies it
  // did not count), and so do seq_rm of a sequence it names and a rewind
  // that moves a sequence it names, as a new declare_step replaces it. A
  // removal or rewind of another sequence only frees pages, and a rewind to
  // the current length changes nothing; neither drops it.
  bool declare_step(const std::vector<int32_t>& seq_ids) override;
  std::optional<int> max_seqs() const override;
  // The lowest free page-table row.
  std::optional<int32_t> seq_new() override;
  // Shares the source's pages below `upto`; no bytes move. `upto` 0 (or
  // below) makes an empty sequence, as CellCache does. Refused for a source of
  // length 0, when the ring group no longer holds the window `upto` needs
  // (below the source's retained_from()), and while a step is placed (the
  // clone would share tokens the forward has not written yet). The clone
  // inherits the source's retained boundary.
  std::optional<int32_t> seq_clone(int32_t src, std::optional<int> upto)
      override;
  // Allowed while a step is placed: that step then neither ends nor abandons
  // the removed id (or a later holder of it).
  bool seq_rm(int32_t seq_id) override;
  // Refused past the sequence's end, below retained_from() (other than to 0),
  // and while a step is placed. A rewind to 0 otherwise always succeeds and
  // keeps the sequence. A rewind keeps the retained boundary where it was
  // (it does not bring released pages back), except that a rewind to 0
  // resets it.
  bool rewind(int32_t seq_id, int position) override;
  int pos(int32_t seq_id) const override;

  // -- PagedStepper ------------------------------------------------------

  const PagedStep* place_step() override;

  // -- Forward outcome (the byte layer) -----------------------------------

  // Ends the placed step once its forward ran: each of its sequences releases
  // the ring pages that fell below its window and rollback margin.
  void end_step();
  // Ends the placed step after its forward failed: each of its sequences drops
  // back to where it stood before the step, giving back the pages the step
  // allocated. A shared page the step replaced by copy-on-write is not given
  // back: the sequence keeps the replacement, whose rows [0, copy.rows) must
  // hold the copied history. So the byte layer must have issued every copy of
  // the step before abandoning it, and must poison the cache (clear() it
  // before reuse) when it cannot tell whether they ran. Does nothing without
  // a placed step.
  void abandon_step();

  // -- Byte-layer queries -------------------------------------------------

  const PagedShape& shape() const {
    return shape_;
  }
  // What a step of these ids would take from each pool now; nullopt = a step
  // declare_step() refuses regardless of free pages.
  std::optional<PagedNeed> need(const std::vector<int32_t>& seq_ids) const;
  std::optional<PagedNeed> declared_need() const;
  // Page ids handed out so far lie in [0, extent). After `more` allocations
  // they lie in [0, extent_after(more)), since the lowest free id goes first.
  // `more` past available() is clamped to it: the extent never passes the
  // limit (or stays put when it already has).
  int32_t extent(PageGroup group) const;
  int32_t extent_after(PageGroup group, int more) const;
  // Pages the group can still hand out within its limit: free ids below it,
  // plus the ids from the extent up to it.
  int available(PageGroup group) const;
  // The group never hands out an id at or past `pages` (scratch included),
  // so a byte layer can keep its pools within what it has mapped. Clamped to
  // [1, max_pages]; ids already beyond it stay valid while held, and free ids
  // beyond it wait until the limit rises again. This is the one way a ring
  // pool sized by paged_ring_pool_pages() can refuse a step.
  void set_page_limit(PageGroup group, int32_t pages);
  int32_t page_limit(PageGroup group) const;
  // Drops trailing free ids from the extent; returns the new extent.
  int32_t trim(PageGroup group);

  // The host mirror of a page table, row-major [table_rows, table_width].
  const int32_t* table(PageGroup group) const {
    return groups_[index(group)].table.data();
  }
  // Flat indices of entries changed since the last clear_dirty(), each once.
  const std::vector<int32_t>& dirty(PageGroup group) const {
    return groups_[index(group)].dirty;
  }
  void clear_dirty(PageGroup group);

  int live_pages(PageGroup group) const {
    return groups_[index(group)].live;
  }
  int refcount(PageGroup group, int32_t page) const;
  // Rows written in a page, the high-water mark over every writer.
  int fill(PageGroup group, int32_t page) const;
  // Sum of fill over live pages: rows of live pages holding a token.
  int64_t filled_rows(PageGroup group) const;
  // Logical tokens over live sequences, a shared prefix once per sharer.
  int64_t live_tokens() const;
  int live_sequences() const;
  // Shared pages copied by a write, since construction.
  int64_t cow_copies() const {
    return cow_copies_;
  }
  // A live sequence's page list for a group; 0 = not held.
  const std::vector<int32_t>& pages_of(int32_t seq_id, PageGroup group) const;
  // The oldest nonzero position a rewind or clone of the sequence may still
  // target (0 when every position is retained); a rewind may also target 0.
  // Positions from it on keep their whole window in the ring group. It only
  // rises, at end_step(): to at most `rollback` behind the length the step
  // ended at, so after a step every position from
  // max(boundary before the step, length - rollback) is retained. A rewind
  // leaves it in place (a later step must carry the length `rollback` past it
  // before it rises again), a rewind to 0 resets it, and a clone starts from
  // its source's, raised as if a step had ended at the clone's length.
  int retained_from(int32_t seq_id) const override;
  // While set, the ring group keeps max(rollback, max_write - 1) positions
  // below the sequence's window when a step ends, instead of `rollback`: a
  // clone may then target up to max_write - 1 positions behind the length,
  // as far back as the column layout's ring of window + max_write - 1 rows
  // reaches. A clone taken while it is set keeps every page it shares until
  // the clone's own first step ends, so a prefix snapshot can be cloned at
  // any shorter match within that reach; the clone itself does not inherit
  // the setting. Clearing it releases, at once (or when a placed step ends),
  // the ring pages only it kept. Retention is best effort: a step the pool
  // could not otherwise admit (or, in a byte layer, whose memory cannot be
  // mapped) first drops every sequence's retention, so a
  // retaining sequence never needs more than the per-sequence bound the ring
  // pool is sized for, and a later clone that needed it is refused (a safe
  // cache miss).
  void retain_history(int32_t seq_id, bool retain) override;

 protected:
  void* face(FaceId id) override {
    return expose<BatchControl, PagedStepper>(this, id);
  }
  // Clears every sequence's retention and releases what only it kept, so a
  // byte layer that cannot map a step's memory can retry with less; whether
  // any was set. Not while a step is placed.
  bool drop_retention();

 private:
  struct Group {
    int width = 0; // table entries per row
    int32_t max_pages = 0;
    int32_t limit = 0;
    int32_t extent = 1; // page 0 is scratch and never handed out
    int live = 0;
    std::vector<int32_t> refs;
    std::vector<uint8_t> fills;
    std::set<int32_t> free; // ids below extent no sequence holds
    std::vector<int32_t> table;
    std::vector<uint8_t> dirty_bits;
    std::vector<int32_t> dirty;
  };

  struct Seq {
    bool live = false;
    int len = 0;
    // First logical ring page still held; every one below is released.
    int ring_lo = 0;
    // retain_history(): keep max(rollback, max_write - 1) below the window.
    bool retain = false;
    std::array<std::vector<int32_t>, kPageGroups> pages;
  };

  enum class Kind : uint8_t { InPlace, New, Copy };
  struct Action {
    PageGroup group;
    Kind kind;
    int32_t seq;
    int32_t page; // logical page
    int32_t offset; // first row written in the page
    int32_t rows; // rows written
  };

  static int index(PageGroup group) {
    return static_cast<int>(group);
  }
  bool live(int32_t seq_id) const;
  // Validates the ids and computes the step's page actions without changing
  // anything. false = malformed (see declare_step).
  bool plan(
      const std::vector<int32_t>& seq_ids,
      std::vector<Action>* actions,
      PagedNeed* need) const;
  bool fits(const PagedNeed& need) const;
  // Free ids below the group's limit.
  static int free_below_limit(const Group& g);
  // Drops the declaration: the verbs that change sharing or lengths call it.
  void drop_declaration();
  // Whether the pending declaration names the sequence.
  bool declares(int32_t seq_id) const;
  int32_t allocate(PageGroup group);
  void retain(PageGroup group, int32_t page);
  void release(PageGroup group, int32_t page);
  void set_entry(PageGroup group, int row, int column, int32_t page);
  int32_t& entry(PageGroup group, int row, int column);
  // Points the sequence's ring row at every held page its next step reads.
  void sync_ring_window(int32_t seq_id);
  // Drops the sequence's positions from `position` on.
  void truncate(int32_t seq_id, int position);
  // Releases the ring pages wholly below the window and rollback margin.
  void release_ring(int32_t seq_id);
  bool retains(const Seq& seq, int position) const;

  PagedShape shape_;
  std::array<Group, kPageGroups> groups_;
  std::vector<Seq> seqs_;
  std::vector<int32_t> step_seq_ids_;
  bool declared_ = false;
  bool placed_ = false;
  PagedStep step_;
  // The step's sequences and where each stood before it.
  std::vector<std::pair<int32_t, int>> step_starts_;
  int64_t cow_copies_ = 0;
};

} // namespace cache
} // namespace llm
} // namespace extension
} // namespace executorch

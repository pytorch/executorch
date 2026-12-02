/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/cache/paged_cache.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace executorch {
namespace extension {
namespace llm {
namespace cache {

namespace {

int ceil_div(int64_t a, int64_t b) {
  return static_cast<int>((a + b - 1) / b);
}

constexpr PageGroup kGroups[] = {PageGroup::Global, PageGroup::Ring};

} // namespace

int PagedShape::table_width(PageGroup group) const {
  if (group == PageGroup::Global) {
    return ceil_div(capacity, kPageTokens);
  }
  return ceil_div(int64_t{window} + max_write - 1, kPageTokens) + 1;
}

std::optional<PagedShape> paged_shape(
    const CacheGeometry& geometry,
    const CacheConfig& cfg) {
  if (!valid(geometry, cfg) || !cfg.max_seqs || !cfg.max_write ||
      *cfg.max_write > cfg.capacity ||
      (geometry.dflash_block_size &&
       (*geometry.dflash_block_size < 1 ||
        *geometry.dflash_block_size > *cfg.max_write))) {
    return std::nullopt;
  }
  PagedShape shape;
  shape.max_seqs = *cfg.max_seqs;
  shape.max_write = *cfg.max_write;
  shape.capacity = cfg.capacity;
  shape.rollback = cfg.rollback_margin.value_or(kDefaultRollbackMargin);
  shape.dflash_block = geometry.dflash_block_size.value_or(0);
  if (shape.rollback < 0) {
    return std::nullopt;
  }
  for (const LayerGeometry& layer : geometry.layers) {
    if (layer.policy.kind == LayerPolicy::Kind::Ring) {
      if (shape.has_ring && layer.policy.window != shape.window) {
        return std::nullopt; // one ring group serves one window
      }
      shape.has_ring = true;
      shape.window = layer.policy.window;
    } else {
      shape.has_global = true;
    }
  }
  // A DFlash step ends with a block it drops again: the rewind past it must
  // stay above the boundary the step raised (see retained_from).
  if (shape.has_ring && shape.rollback < shape.dflash_block) {
    return std::nullopt;
  }
  // Every table and pool index must fit int32 with room to spare.
  for (const PageGroup group : kGroups) {
    if (!shape.has(group)) {
      continue;
    }
    const std::optional<int>& declared =
        group == PageGroup::Global ? cfg.max_pages_global : cfg.max_pages_ring;
    // Every ring sequence may take a full-width step at once while keeping
    // its rollback margin, so the ring pool must hold all of them; a global
    // pool may be overcommitted and refuses steps at its extent instead.
    const int64_t needed = group == PageGroup::Global
        ? int64_t{shape.max_seqs} * shape.table_width(group) + 1
        : paged_ring_pool_pages(
              shape.max_seqs, shape.table_width(group), shape.rollback);
    const int64_t pages = declared ? *declared : needed;
    const int64_t entries =
        int64_t{shape.table_rows()} * shape.table_width(group);
    if (pages < 2 ||
        pages * kPageTokens > std::numeric_limits<int32_t>::max() ||
        entries > std::numeric_limits<int32_t>::max() ||
        (group == PageGroup::Ring && pages < needed)) {
      return std::nullopt;
    }
    shape.pages[group == PageGroup::Global ? 0 : 1] = static_cast<int>(pages);
  }
  return shape;
}

PagedCache::PagedCache(const CacheGeometry& geometry, const CacheConfig& cfg) {
  const auto shape = paged_shape(geometry, cfg);
  assert(shape.has_value());
  shape_ = *shape;
  for (const PageGroup group : kGroups) {
    if (!shape_.has(group)) {
      continue;
    }
    Group& g = groups_[index(group)];
    g.width = shape_.table_width(group);
    g.max_pages = shape_.max_pages(group);
    g.limit = g.max_pages;
    g.refs.assign(g.max_pages, 0);
    g.fills.assign(g.max_pages, 0);
    const size_t entries = static_cast<size_t>(shape_.table_rows()) * g.width;
    g.table.assign(entries, 0);
    g.dirty_bits.assign(entries, 0);
  }
  seqs_.resize(shape_.max_seqs);
}

int PagedCache::capacity() const {
  const int64_t total = int64_t{shape_.capacity} * shape_.max_seqs;
  return static_cast<int>(
      std::min<int64_t>(total, std::numeric_limits<int>::max()));
}

void PagedCache::clear() {
  for (Seq& seq : seqs_) {
    seq = Seq{};
  }
  for (const PageGroup group : kGroups) {
    if (!shape_.has(group)) {
      continue;
    }
    Group& g = groups_[index(group)];
    std::fill(g.refs.begin(), g.refs.end(), 0);
    std::fill(g.fills.begin(), g.fills.end(), 0);
    g.free.clear();
    g.extent = 1;
    g.live = 0;
    for (int row = 0; row < shape_.table_rows(); ++row) {
      for (int column = 0; column < g.width; ++column) {
        set_entry(group, row, column, 0);
      }
    }
  }
  step_seq_ids_.clear();
  step_starts_.clear();
  step_ = PagedStep{};
  declared_ = false;
  placed_ = false;
}

bool PagedCache::live(int32_t seq_id) const {
  return seq_id >= 0 && seq_id < shape_.max_seqs && seqs_[seq_id].live;
}

std::optional<int> PagedCache::max_seqs() const {
  return shape_.max_seqs;
}

int PagedCache::pos(int32_t seq_id) const {
  return live(seq_id) ? seqs_[seq_id].len : 0;
}

int PagedCache::live_sequences() const {
  return static_cast<int>(std::count_if(
      seqs_.begin(), seqs_.end(), [](const Seq& seq) { return seq.live; }));
}

int64_t PagedCache::live_tokens() const {
  int64_t tokens = 0;
  for (const Seq& seq : seqs_) {
    tokens += seq.live ? seq.len : 0;
  }
  return tokens;
}

int PagedCache::refcount(PageGroup group, int32_t page) const {
  const Group& g = groups_[index(group)];
  return page >= 0 && page < g.max_pages ? g.refs[page] : 0;
}

int PagedCache::fill(PageGroup group, int32_t page) const {
  const Group& g = groups_[index(group)];
  return page >= 0 && page < g.max_pages ? g.fills[page] : 0;
}

int64_t PagedCache::filled_rows(PageGroup group) const {
  const Group& g = groups_[index(group)];
  int64_t rows = 0;
  for (int32_t page = 1; page < g.extent; ++page) {
    rows += g.refs[page] > 0 ? g.fills[page] : 0;
  }
  return rows;
}

const std::vector<int32_t>& PagedCache::pages_of(
    int32_t seq_id,
    PageGroup group) const {
  static const std::vector<int32_t> kNone;
  return live(seq_id) ? seqs_[seq_id].pages[index(group)] : kNone;
}

// -- Page pools ---------------------------------------------------------------

int32_t PagedCache::extent(PageGroup group) const {
  return groups_[index(group)].extent;
}

// Linear in the free ids at or past the limit, and only while the limit sits
// below the extent; otherwise every free id counts.
int PagedCache::free_below_limit(const Group& g) {
  if (g.limit >= g.extent) {
    return static_cast<int>(g.free.size());
  }
  return static_cast<int>(
      std::distance(g.free.begin(), g.free.lower_bound(g.limit)));
}

int32_t PagedCache::extent_after(PageGroup group, int more) const {
  const Group& g = groups_[index(group)];
  // Allocations past available() fail rather than pass the limit.
  const int fresh = std::min(
      std::max(0, more - free_below_limit(g)), std::max(0, g.limit - g.extent));
  return g.extent + fresh;
}

int PagedCache::available(PageGroup group) const {
  const Group& g = groups_[index(group)];
  return free_below_limit(g) + std::max(0, g.limit - g.extent);
}

void PagedCache::set_page_limit(PageGroup group, int32_t pages) {
  Group& g = groups_[index(group)];
  g.limit = std::max<int32_t>(1, std::min(pages, g.max_pages));
}

int32_t PagedCache::page_limit(PageGroup group) const {
  return groups_[index(group)].limit;
}

int32_t PagedCache::trim(PageGroup group) {
  Group& g = groups_[index(group)];
  while (g.extent > 1) {
    const auto last = g.free.find(g.extent - 1);
    if (last == g.free.end()) {
      break;
    }
    g.free.erase(last);
    --g.extent;
  }
  return g.extent;
}

// The lowest free id first, so freed pages refill before the extent grows and
// the byte layer maps as little as it can; never an id at or past the limit.
// -1 = the group is at its limit.
int32_t PagedCache::allocate(PageGroup group) {
  Group& g = groups_[index(group)];
  int32_t page = -1;
  if (!g.free.empty() && *g.free.begin() < g.limit) {
    page = *g.free.begin();
    g.free.erase(g.free.begin());
  } else if (g.extent < g.limit) {
    page = g.extent++;
  } else {
    return -1;
  }
  g.refs[page] = 1;
  g.fills[page] = 0;
  ++g.live;
  return page;
}

void PagedCache::retain(PageGroup group, int32_t page) {
  if (page > 0) {
    ++groups_[index(group)].refs[page];
  }
}

void PagedCache::release(PageGroup group, int32_t page) {
  if (page <= 0) {
    return;
  }
  Group& g = groups_[index(group)];
  assert(g.refs[page] > 0);
  if (--g.refs[page] == 0) {
    g.fills[page] = 0;
    g.free.insert(page);
    --g.live;
  }
}

// -- Page tables --------------------------------------------------------------

int32_t& PagedCache::entry(PageGroup group, int row, int column) {
  Group& g = groups_[index(group)];
  return g.table[static_cast<size_t>(row) * g.width + column];
}

void PagedCache::set_entry(PageGroup group, int row, int column, int32_t page) {
  Group& g = groups_[index(group)];
  const size_t flat = static_cast<size_t>(row) * g.width + column;
  if (g.table[flat] == page) {
    return;
  }
  g.table[flat] = page;
  if (!g.dirty_bits[flat]) {
    g.dirty_bits[flat] = 1;
    g.dirty.push_back(static_cast<int32_t>(flat));
  }
}

void PagedCache::clear_dirty(PageGroup group) {
  Group& g = groups_[index(group)];
  for (const int32_t flat : g.dirty) {
    g.dirty_bits[flat] = 0;
  }
  g.dirty.clear();
}

// The pages the sequence's next query reads, [len - window + 1, len), each at
// its ring entry. Entries outside that span may name pages the sequence no
// longer holds: no query reads them, and the next page to need the entry
// overwrites it.
void PagedCache::sync_ring_window(int32_t seq_id) {
  if (!shape_.has_ring) {
    return;
  }
  const Seq& seq = seqs_[seq_id];
  const std::vector<int32_t>& pages = seq.pages[index(PageGroup::Ring)];
  const int width = groups_[index(PageGroup::Ring)].width;
  const int first = std::max(0, seq.len - shape_.window + 1) / kPageTokens;
  const int end = std::min<int>(
      ceil_div(seq.len, kPageTokens), static_cast<int>(pages.size()));
  for (int l = first; l < end; ++l) {
    if (pages[l] > 0) {
      set_entry(PageGroup::Ring, seq_id, l % width, pages[l]);
    }
  }
}

// -- Sequences ----------------------------------------------------------------

bool PagedCache::retains(const Seq& seq, int position) const {
  if (!shape_.has_ring || position == 0) {
    return true;
  }
  return std::max(0, position - shape_.window + 1) / kPageTokens >= seq.ring_lo;
}

int PagedCache::retained_from(int32_t seq_id) const {
  if (!live(seq_id)) {
    return 0;
  }
  const Seq& seq = seqs_[seq_id];
  if (!shape_.has_ring || seq.ring_lo == 0) {
    return 0;
  }
  return seq.ring_lo * kPageTokens + shape_.window - 1;
}

void PagedCache::truncate(int32_t seq_id, int position) {
  Seq& seq = seqs_[seq_id];
  const int keep = ceil_div(position, kPageTokens);
  for (const PageGroup group : kGroups) {
    if (!shape_.has(group)) {
      continue;
    }
    std::vector<int32_t>& pages = seq.pages[index(group)];
    const int width = groups_[index(group)].width;
    for (int l = keep; l < static_cast<int>(pages.size()); ++l) {
      if (pages[l] <= 0) {
        continue;
      }
      const int column = group == PageGroup::Ring ? l % width : l;
      if (entry(group, seq_id, column) == pages[l]) {
        set_entry(group, seq_id, column, 0);
      }
      release(group, pages[l]);
    }
    if (static_cast<int>(pages.size()) > keep) {
      pages.resize(keep);
    }
  }
  seq.len = position;
  seq.ring_lo = std::min(seq.ring_lo, keep);
  sync_ring_window(seq_id);
}

void PagedCache::release_ring(int32_t seq_id) {
  if (!shape_.has_ring) {
    return;
  }
  Seq& seq = seqs_[seq_id];
  const int keep = seq.retain ? std::max(shape_.rollback, shape_.max_write - 1)
                              : shape_.rollback;
  const int floor = seq.len - shape_.window + 1 - keep;
  if (floor <= 0) {
    return;
  }
  std::vector<int32_t>& pages = seq.pages[index(PageGroup::Ring)];
  const int below = std::min<int>(floor / kPageTokens, pages.size());
  for (int l = seq.ring_lo; l < below; ++l) {
    release(PageGroup::Ring, pages[l]);
    pages[l] = 0;
  }
  seq.ring_lo = std::max(seq.ring_lo, below);
}

std::optional<int32_t> PagedCache::seq_new() {
  for (int32_t id = 0; id < shape_.max_seqs; ++id) {
    if (!seqs_[id].live) {
      seqs_[id] = Seq{};
      seqs_[id].live = true;
      return id;
    }
  }
  return std::nullopt;
}

void PagedCache::drop_declaration() {
  step_seq_ids_.clear();
  declared_ = false;
}

bool PagedCache::declares(int32_t seq_id) const {
  return declared_ &&
      std::find(step_seq_ids_.begin(), step_seq_ids_.end(), seq_id) !=
      step_seq_ids_.end();
}

std::optional<int32_t> PagedCache::seq_clone(
    int32_t src,
    std::optional<int> upto) {
  if (!live(src) || placed_) {
    return std::nullopt;
  }
  const Seq& source = seqs_[src];
  const int keep = std::max(0, std::min(upto.value_or(source.len), source.len));
  if (source.len == 0 || !retains(source, keep)) {
    return std::nullopt;
  }
  const auto id = seq_new();
  if (!id) {
    return std::nullopt;
  }
  // A step declared before the clone may now need copies it did not count.
  drop_declaration();
  Seq& clone = seqs_[*id];
  const int pages = ceil_div(keep, kPageTokens);
  for (const PageGroup group : kGroups) {
    if (!shape_.has(group)) {
      continue;
    }
    const std::vector<int32_t>& from = source.pages[index(group)];
    std::vector<int32_t>& to = clone.pages[index(group)];
    to.assign(from.begin(), from.begin() + pages);
    for (const int32_t page : to) {
      retain(group, page);
    }
  }
  clone.len = keep;
  clone.ring_lo = std::min(source.ring_lo, pages);
  for (int l = 0; l < pages && shape_.has_global; ++l) {
    set_entry(
        PageGroup::Global, *id, l, clone.pages[index(PageGroup::Global)][l]);
  }
  // A clone of a retaining source (a prefix snapshot) keeps what it shares
  // until its first step ends, when end_step() releases with its own margin.
  if (!source.retain) {
    release_ring(*id);
  }
  sync_ring_window(*id);
  return id;
}

void PagedCache::retain_history(int32_t seq_id, bool retain) {
  if (!live(seq_id) || seqs_[seq_id].retain == retain) {
    return;
  }
  seqs_[seq_id].retain = retain;
  // A placed step releases when it ends.
  if (!retain && !placed_) {
    release_ring(seq_id);
  }
}

bool PagedCache::seq_rm(int32_t seq_id) {
  if (!live(seq_id)) {
    return false;
  }
  // Removing another sequence only frees pages, which a declaration can use.
  if (declares(seq_id)) {
    drop_declaration();
  }
  // A placed step must not end or abandon a later holder of this id.
  step_starts_.erase(
      std::remove_if(
          step_starts_.begin(),
          step_starts_.end(),
          [&](const auto& start) { return start.first == seq_id; }),
      step_starts_.end());
  Seq& seq = seqs_[seq_id];
  for (const PageGroup group : kGroups) {
    if (!shape_.has(group)) {
      continue;
    }
    for (const int32_t page : seq.pages[index(group)]) {
      release(group, page);
    }
    for (int column = 0; column < groups_[index(group)].width; ++column) {
      set_entry(group, seq_id, column, 0);
    }
  }
  seq = Seq{};
  return true;
}

bool PagedCache::rewind(int32_t seq_id, int position) {
  if (!live(seq_id) || placed_ || position < 0 ||
      position > seqs_[seq_id].len || !retains(seqs_[seq_id], position)) {
    return false;
  }
  if (position == seqs_[seq_id].len) {
    return true;
  }
  // Rewinding another sequence only frees pages, which a declaration can use.
  if (declares(seq_id)) {
    drop_declaration();
  }
  truncate(seq_id, position);
  return true;
}

// -- Steps --------------------------------------------------------------------

// Each run writes its positions' pages in both groups. A page the sequence
// lacks is new. A page it shares with another holder is copied when the write
// lands inside the part already filled, since a sharer may read those rows;
// a write past the fill touches rows no sharer can read, so it stays in place
// and raises the fill, and the next sharer to write there copies instead. A
// page the sequence owns alone, or one it already replaced this step, is
// written in place.
bool PagedCache::plan(
    const std::vector<int32_t>& seq_ids,
    std::vector<Action>* actions,
    PagedNeed* need) const {
  if (seq_ids.empty() ||
      seq_ids.size() > static_cast<size_t>(shape_.max_write)) {
    return false;
  }
  std::map<int32_t, int> counts;
  int runs = 0;
  for (size_t i = 0; i < seq_ids.size(); ++i) {
    if (!live(seq_ids[i])) {
      return false;
    }
    ++counts[seq_ids[i]];
    runs += (i == 0 || seq_ids[i] != seq_ids[i - 1]) ? 1 : 0;
  }
  if (runs > 2 * shape_.max_seqs) {
    return false;
  }
  for (const auto& [seq_id, count] : counts) {
    if (int64_t{seqs_[seq_id].len} + count > shape_.capacity) {
      return false;
    }
  }
  // State this step has already changed, keyed by group and page or by group,
  // sequence and logical page.
  const auto page_key = [](PageGroup group, int32_t page) {
    return (int64_t{static_cast<int>(group)} << 32) | uint32_t(page);
  };
  const auto owned_key = [](PageGroup group, int32_t seq, int32_t l) {
    return (int64_t{static_cast<int>(group)} << 62) | (int64_t{seq} << 32) |
        uint32_t(l);
  };
  std::unordered_map<int64_t, int> refs;
  std::unordered_map<int64_t, int> fills;
  std::unordered_set<int64_t> owned;
  std::unordered_map<int32_t, int> next;
  PagedNeed total;
  size_t start = 0;
  while (start < seq_ids.size()) {
    size_t end = start;
    while (end < seq_ids.size() && seq_ids[end] == seq_ids[start]) {
      ++end;
    }
    const int32_t seq_id = seq_ids[start];
    const Seq& seq = seqs_[seq_id];
    const int first = next.emplace(seq_id, seq.len).first->second;
    const int last = first + static_cast<int>(end - start);
    next[seq_id] = last;
    for (const PageGroup group : kGroups) {
      if (!shape_.has(group)) {
        continue;
      }
      const Group& g = groups_[index(group)];
      const std::vector<int32_t>& pages = seq.pages[index(group)];
      for (int l = first / kPageTokens; l <= (last - 1) / kPageTokens; ++l) {
        const int lo = std::max(first, l * kPageTokens);
        const int hi = std::min(last, (l + 1) * kPageTokens);
        Action action{
            group, Kind::InPlace, seq_id, l, lo - l * kPageTokens, hi - lo};
        const int32_t page = l < static_cast<int>(pages.size()) ? pages[l] : 0;
        if (owned.count(owned_key(group, seq_id, l)) != 0) {
          // Allocated or copied earlier in this step: the sequence's own.
        } else if (page <= 0) {
          action.kind = Kind::New;
          owned.insert(owned_key(group, seq_id, l));
          ++total.pages[index(group)];
        } else {
          const int64_t key = page_key(group, page);
          const auto r = refs.find(key);
          const int ref = r != refs.end() ? r->second : g.refs[page];
          const auto f = fills.find(key);
          const int filled = f != fills.end() ? f->second : g.fills[page];
          if (ref > 1 && action.offset < filled) {
            action.kind = Kind::Copy;
            refs[key] = ref - 1;
            owned.insert(owned_key(group, seq_id, l));
            ++total.pages[index(group)];
          } else {
            fills[key] = std::max(filled, action.offset + action.rows);
          }
        }
        if (actions != nullptr) {
          actions->push_back(action);
        }
      }
    }
    start = end;
  }
  if (need != nullptr) {
    *need = total;
  }
  return true;
}

bool PagedCache::fits(const PagedNeed& need) const {
  for (const PageGroup group : kGroups) {
    if (shape_.has(group) && need.pages[index(group)] > available(group)) {
      return false;
    }
  }
  return true;
}

std::optional<PagedNeed> PagedCache::need(
    const std::vector<int32_t>& seq_ids) const {
  PagedNeed need;
  if (!plan(seq_ids, nullptr, &need)) {
    return std::nullopt;
  }
  return need;
}

std::optional<PagedNeed> PagedCache::declared_need() const {
  if (!declared_) {
    return std::nullopt;
  }
  return need(step_seq_ids_);
}

bool PagedCache::drop_retention() {
  bool dropped = false;
  for (int32_t id = 0; id < static_cast<int32_t>(seqs_.size()); ++id) {
    if (seqs_[id].live && seqs_[id].retain) {
      seqs_[id].retain = false;
      release_ring(id);
      dropped = true;
    }
  }
  return dropped;
}

bool PagedCache::declare_step(const std::vector<int32_t>& seq_ids) {
  if (placed_) {
    return false;
  }
  PagedNeed need;
  if (!plan(seq_ids, nullptr, &need)) {
    return false;
  }
  // Retained history gives way before a step is refused for pages.
  if (!fits(need) && drop_retention() && !plan(seq_ids, nullptr, &need)) {
    return false;
  }
  if (!fits(need)) {
    return false;
  }
  step_seq_ids_ = seq_ids;
  declared_ = true;
  return true;
}

const PagedStep* PagedCache::place_step() {
  if (!declared_ || placed_) {
    return nullptr;
  }
  std::vector<Action> actions;
  PagedNeed need;
  // Verbs since the declaration may have shared more pages, so the copies
  // are decided, and admitted, again.
  if (!plan(step_seq_ids_, &actions, &need) || !fits(need)) {
    return nullptr;
  }
  step_ = PagedStep{};
  step_.length = static_cast<int>(step_seq_ids_.size());
  step_.rows = step_seq_ids_;
  step_.positions.resize(step_seq_ids_.size());
  step_starts_.clear();
  std::unordered_map<int32_t, int> next;
  for (size_t start = 0; start < step_seq_ids_.size();) {
    size_t end = start;
    while (end < step_seq_ids_.size() &&
           step_seq_ids_[end] == step_seq_ids_[start]) {
      ++end;
    }
    const int32_t seq_id = step_seq_ids_[start];
    const auto [it, inserted] = next.emplace(seq_id, seqs_[seq_id].len);
    if (inserted) {
      step_starts_.emplace_back(seq_id, seqs_[seq_id].len);
    }
    for (size_t i = start; i < end; ++i) {
      step_.positions[i] = it->second + static_cast<int>(i - start);
    }
    it->second += static_cast<int>(end - start);
    step_.segments.push_back(PagedSegment{
        static_cast<int32_t>(start),
        static_cast<int32_t>(end - start),
        seq_id,
        it->second});
    start = end;
  }
  for (const Action& action : actions) {
    Seq& seq = seqs_[action.seq];
    std::vector<int32_t>& pages = seq.pages[index(action.group)];
    Group& g = groups_[index(action.group)];
    if (static_cast<int>(pages.size()) <= action.page) {
      pages.resize(action.page + 1, 0);
    }
    int32_t& page = pages[action.page];
    if (action.kind != Kind::InPlace) {
      const int32_t fresh = allocate(action.group);
      if (fresh <= 0) {
        // fits() admitted every allocation this step makes; the bookkeeping
        // is already half-changed, so stop rather than corrupt it.
        std::fprintf(
            stderr, "PagedCache: an admitted page allocation failed\n");
        std::abort();
      }
      if (action.kind == Kind::Copy) {
        if (action.offset > 0) {
          step_.copies.push_back(
              PagedCopy{action.group, page, fresh, action.offset});
        }
        release(action.group, page);
        ++cow_copies_;
      }
      page = fresh;
      const int column =
          action.group == PageGroup::Ring ? action.page % g.width : action.page;
      set_entry(action.group, action.seq, column, page);
    }
    g.fills[page] = static_cast<uint8_t>(
        std::max<int>(g.fills[page], action.offset + action.rows));
  }
  for (const auto& [seq_id, end] : next) {
    seqs_[seq_id].len = end;
  }
  step_seq_ids_.clear();
  declared_ = false;
  placed_ = true;
  return &step_;
}

void PagedCache::end_step() {
  if (!placed_) {
    return;
  }
  for (const auto& [seq_id, start] : step_starts_) {
    if (live(seq_id)) {
      release_ring(seq_id);
    }
  }
  step_starts_.clear();
  placed_ = false;
}

void PagedCache::abandon_step() {
  if (!placed_) {
    return;
  }
  for (const auto& [seq_id, start] : step_starts_) {
    if (live(seq_id) && seqs_[seq_id].len > start) {
      truncate(seq_id, start);
    }
  }
  step_starts_.clear();
  placed_ = false;
}

} // namespace cache
} // namespace llm
} // namespace extension
} // namespace executorch

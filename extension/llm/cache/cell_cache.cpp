/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/cache/cell_cache.h>

#include <algorithm>
#include <cassert>
#include <utility>

namespace executorch {
namespace extension {
namespace llm {
namespace cache {

CellCache::CellCache(const CacheGeometry& geometry, const CacheConfig& cfg)
    : capacity_(cfg.capacity),
      dflash_block_size_(geometry.dflash_block_size),
      pos_(cfg.capacity, -1),
      owners_(cfg.capacity, 0) {
  assert(valid(geometry, cfg));
  // One window per layer. Layers agreeing on a window share a step.
  windows_.reserve(geometry.layers.size());
  for (const LayerGeometry& layer : geometry.layers) {
    windows_.push_back(
        layer.policy.kind == LayerPolicy::Kind::Ring ? layer.policy.window : 0);
  }
}

// -- CacheControl ------------------------------------------------------------

int CellCache::capacity() const {
  return capacity_;
}

void CellCache::clear() {
  std::fill(pos_.begin(), pos_.end(), -1);
  std::fill(owners_.begin(), owners_.end(), 0);
  info_.fill(SeqInfo{});
  used_end_ = 0;
  used_count_ = 0;
  reserved_ = 0;
  declared_ = false;
  step_seq_ids_.clear();
  step_parents_.clear();
  step_pos_.clear();
  tree_.reset();
  invalidate_steps();
}

// -- BatchControl ------------------------------------------------------------

bool CellCache::declare_step(const std::vector<int32_t>& seq_ids) {
  resolve_tree();
  if (seq_ids.empty() || !has_room(static_cast<int>(seq_ids.size()))) {
    return false;
  }
  for (int32_t seq_id : seq_ids) {
    if (!valid_seq(seq_id) || !live(seq_id)) {
      return false;
    }
  }
  if (dflash_block_size_) {
    uint64_t seen = 0;
    for (size_t begin = 0; begin < seq_ids.size();) {
      const int32_t owner = seq_ids[begin];
      size_t end = begin + 1;
      while (end < seq_ids.size() && seq_ids[end] == owner) {
        ++end;
      }
      if ((seen & bit(owner)) ||
          end - begin < static_cast<size_t>(*dflash_block_size_)) {
        return false;
      }
      seen |= bit(owner);
      begin = end;
    }
  }
  step_seq_ids_ = seq_ids;
  step_parents_.clear();
  declared_ = true;
  invalidate_steps();
  return true;
}

bool CellCache::supports_tree_steps() const {
  return !dflash_block_size_;
}

bool CellCache::declare_tree_step(
    const std::vector<int32_t>& seq_ids,
    const std::vector<int32_t>& parents) {
  if (dflash_block_size_ || parents.size() != seq_ids.size()) {
    return false;
  }
  uint64_t rooted = 0;
  for (size_t i = 0; i < parents.size(); ++i) {
    const int32_t parent = parents[i];
    if (parent < -1 || parent >= static_cast<int32_t>(i) ||
        (parent >= 0 && seq_ids[parent] != seq_ids[i])) {
      return false;
    }
    if (parent < 0) {
      // One root per sequence, so each sequence's tokens form one tree.
      if (!valid_seq(seq_ids[i]) || (rooted & bit(seq_ids[i]))) {
        return false;
      }
      rooted |= bit(seq_ids[i]);
    }
  }
  if (!CellCache::declare_step(seq_ids)) {
    return false;
  }
  step_parents_ = parents;
  return true;
}

bool CellCache::retain_tree(const std::vector<int32_t>& keep) {
  if (!tree_) {
    return false;
  }
  const PlacedTree& tree = *tree_;
  const int length = static_cast<int>(tree.cells.size());
  std::vector<uint8_t> kept(length, 0);
  for (const int32_t index : keep) {
    if (index < 0 || index >= length || kept[index]) {
      return false;
    }
    kept[index] = 1;
  }
  // Root-to-node paths: a kept node's parent is kept, and keeps no other
  // child.
  std::vector<uint8_t> kept_child(length, 0);
  for (int i = 0; i < length; ++i) {
    const int32_t parent = tree.parents[i];
    if (kept[i] && parent >= 0 &&
        (!kept[parent] || std::exchange(kept_child[parent], 1))) {
      return false;
    }
  }
  uint64_t touched = 0;
  for (int i = 0; i < length; ++i) {
    if (kept[i]) {
      continue;
    }
    const int cell = tree.cells[i];
    const uint64_t b = bit(tree.seq_ids[i]);
    touched |= b;
    owners_[cell] &= ~b;
    if (owners_[cell] == 0) {
      pos_[cell] = -1;
      --used_count_;
    }
  }
  while (used_end_ > 0 && pos_[used_end_ - 1] < 0) {
    --used_end_;
  }
  for (int32_t seq_id = 0; seq_id < kMaxSeqs; ++seq_id) {
    if (touched & bit(seq_id)) {
      rescan(seq_id);
    }
  }
  tree_.reset();
  invalidate_steps();
  return true;
}

void CellCache::resolve_tree() {
  if (!tree_) {
    return;
  }
  // Each tree keeps its root and the chain below it, up to the first node
  // with several children: the longest part that is one path.
  const std::vector<int32_t>& parents = tree_->parents;
  const int length = static_cast<int>(parents.size());
  std::vector<int> children(length, 0), child(length, -1);
  for (int i = 0; i < length; ++i) {
    if (parents[i] >= 0) {
      ++children[parents[i]];
      child[parents[i]] = i;
    }
  }
  std::vector<int32_t> keep;
  for (int i = 0; i < length; ++i) {
    for (int node = parents[i] < 0 ? i : -1; node >= 0;
         node = children[node] == 1 ? child[node] : -1) {
      keep.push_back(node);
    }
  }
  const bool retained = CellCache::retain_tree(keep);
  assert(retained);
  (void)retained;
}

bool CellCache::live(int32_t seq_id) const {
  return (reserved_ & bit(seq_id)) != 0;
}

std::optional<int> CellCache::max_seqs() const {
  return kMaxSeqs;
}

std::optional<int32_t> CellCache::seq_new() {
  for (int32_t seq_id = 0; seq_id < kMaxSeqs; ++seq_id) {
    if (!live(seq_id)) {
      reserved_ |= bit(seq_id);
      return seq_id;
    }
  }
  return std::nullopt;
}

std::optional<int32_t> CellCache::seq_clone(
    int32_t src,
    std::optional<int> upto) {
  resolve_tree();
  if (!valid_seq(src) || info_[src].count == 0) {
    return std::nullopt;
  }
  const std::optional<int32_t> dst = seq_new();
  if (!dst) {
    return std::nullopt;
  }
  const uint64_t src_bit = bit(src), dst_bit = bit(*dst);
  for (int i = 0; i < used_end_; ++i) {
    if ((owners_[i] & src_bit) && (!upto || pos_[i] < *upto)) {
      owners_[i] |= dst_bit;
    }
  }
  rescan(*dst);
  invalidate_steps();
  return dst;
}

bool CellCache::seq_rm(int32_t seq_id) {
  resolve_tree();
  if (!valid_seq(seq_id) || !live(seq_id)) {
    return false;
  }
  drop_from(seq_id, 0);
  reserved_ &= ~bit(seq_id); // the last slot went, so the id is free again
  invalidate_steps();
  return true;
}

bool CellCache::rewind(int32_t seq_id, int position) {
  resolve_tree();
  if (!valid_seq(seq_id) || !live(seq_id) || position < 0 ||
      position > pos(seq_id)) {
    return false;
  }
  drop_from(seq_id, position);
  invalidate_steps();
  return true;
}

void CellCache::drop_from(int32_t seq_id, int from) {
  const uint64_t b = bit(seq_id);
  for (int i = 0; i < used_end_; ++i) {
    if ((owners_[i] & b) && pos_[i] >= from) {
      owners_[i] &= ~b;
      if (owners_[i] == 0) {
        pos_[i] = -1;
        --used_count_;
      }
    }
  }
  while (used_end_ > 0 && pos_[used_end_ - 1] < 0) {
    --used_end_;
  }
  rescan(seq_id);
}

int CellCache::pos(int32_t seq_id) const {
  return valid_seq(seq_id) ? info_[seq_id].max_pos + 1 : 0;
}

int CellCache::free_cells() const {
  return capacity_ - used_count_;
}

bool CellCache::has_room(int n) const {
  return capacity_ - used_count_ >= n;
}

int CellCache::used_end() const {
  return used_end_;
}

// -- CellStepper -------------------------------------------------------------

const CellStep*
CellCache::place_step(int layer, const int32_t* positions, int length) {
  if (positions == nullptr || length <= 0 || layer < 0 ||
      layer >= static_cast<int>(windows_.size())) {
    return nullptr; // layer out of range
  }
  if (placed_) {
    // Re-serve within the placed forward. Every layer of a forward places the
    // same tokens, and a KV-shared layer re-serves its donor's id, so a repeat
    // with the same positions returns the same step and claims no new cells.
    // Different positions mean a new step that never declared, still refused.
    if (length != static_cast<int>(step_pos_.size()) ||
        !std::equal(positions, positions + length, step_pos_.begin())) {
      return nullptr;
    }
    return &step_for(windows_[layer]);
  }
  if (!declared_ || length != static_cast<int>(step_seq_ids_.size())) {
    return nullptr; // no declaration, or a token count disagreeing with it
  }
  if (step_parents_.empty() ? !continues(positions, length)
                            : !tree_continues(positions, length)) {
    return nullptr; // a position a sequence already holds
  }
  step_pos_.assign(positions, positions + length);
  if (!place()) {
    return nullptr; // out of cells
  }
  if (!step_parents_.empty()) {
    tree_ = PlacedTree{cells_, step_seq_ids_, step_parents_};
  }
  declared_ = false; // one declaration, one placement
  placed_ = true;
  return &step_for(windows_[layer]);
}

void CellCache::end_step() {
  invalidate_steps();
}

void CellCache::abandon_step() {
  if (!placed_) {
    resolve_tree();
    return;
  }
  // The failed step's cells all go, a tree's included.
  tree_.reset();
  // Each sequence's first position in the step.
  std::map<int32_t, int32_t> starts;
  for (size_t i = 0; i < step_seq_ids_.size(); ++i) {
    const auto [it, inserted] =
        starts.try_emplace(step_seq_ids_[i], step_pos_[i]);
    it->second = std::min(it->second, step_pos_[i]);
  }
  for (const auto& [seq_id, start] : starts) {
    drop_from(seq_id, start);
  }
  invalidate_steps();
}

// -- internals ---------------------------------------------------------------

uint64_t CellCache::bit(int32_t seq_id) {
  return uint64_t{1} << seq_id;
}

bool CellCache::valid_seq(int32_t seq_id) {
  return seq_id >= 0 && seq_id < kMaxSeqs;
}

bool CellCache::continues(const int32_t* positions, int length) const {
  std::array<int32_t, kMaxSeqs> next{};
  for (int s = 0; s < kMaxSeqs; ++s) {
    next[s] = info_[s].max_pos + 1;
  }
  for (int i = 0; i < length; ++i) {
    const int32_t seq_id = step_seq_ids_[i];
    if (positions[i] != next[seq_id]) {
      return false;
    }
    ++next[seq_id];
  }
  return true;
}

bool CellCache::tree_continues(const int32_t* positions, int length) const {
  for (int i = 0; i < length; ++i) {
    const int32_t parent = step_parents_[i];
    const int32_t expected = parent < 0 ? info_[step_seq_ids_[i]].max_pos + 1
                                        : positions[parent] + 1;
    if (positions[i] != expected) {
      return false;
    }
  }
  return true;
}

int CellCache::lowest_free(int from) const {
  for (int i = from; i < capacity_; ++i) {
    if (pos_[i] < 0) {
      return i;
    }
  }
  return -1;
}

void CellCache::invalidate_steps() {
  placed_ = false;
  steps_.clear();
}

void CellCache::rescan(int32_t seq_id) {
  const uint64_t b = bit(seq_id);
  SeqInfo info;
  for (int i = 0; i < used_end_; ++i) {
    if (owners_[i] & b) {
      info.max_pos = std::max(info.max_pos, pos_[i]);
      ++info.count;
    }
  }
  info_[seq_id] = info;
}

void CellCache::claim(int cell, int32_t pos, int32_t seq_id) {
  pos_[cell] = pos;
  owners_[cell] = bit(seq_id);
  used_end_ = std::max(used_end_, cell + 1);
  ++used_count_;
  SeqInfo& info = info_[seq_id];
  info.max_pos = std::max(info.max_pos, pos);
  ++info.count;
}

bool CellCache::place() {
  const int length = static_cast<int>(step_pos_.size());
  cells_.resize(length);
  // A free cell leaves every cell below it occupied, so the next scan resumes
  // past it.
  int from = 0;
  for (int i = 0; i < length; ++i) {
    const int cell = lowest_free(from);
    if (cell < 0) {
      return false;
    }
    cells_[i] = cell;
    from = cell + 1;
  }
  for (int i = 0; i < length; ++i) {
    claim(cells_[i], step_pos_[i], step_seq_ids_[i]);
  }
  return true;
}

const CellStep& CellCache::step_for(int window) {
  auto it = steps_.find(window);
  if (it != steps_.end()) {
    return it->second;
  }
  CellStep step;
  step.length = static_cast<int>(cells_.size());
  step.read_len = used_end_;
  step.cells = cells_;
  step.mask_bits = build_mask(window);
  if (dflash_block_size_) {
    const int queries = std::max(1, *dflash_block_size_);
    for (int begin = 0; begin < step.length;) {
      int end = begin + 1;
      while (end < step.length && step_seq_ids_[end] == step_seq_ids_[begin]) {
        ++end;
      }
      for (int row = end - queries; row < end; ++row) {
        step.query_rows.push_back(row);
      }
      begin = end;
    }
  }
  return steps_.emplace(window, std::move(step)).first->second;
}

std::vector<uint8_t> CellCache::build_mask(int window) const {
  const int length = static_cast<int>(cells_.size());
  std::vector<uint8_t> bits(
      static_cast<size_t>(length) * static_cast<size_t>(used_end_), 0);
  const bool tree = !step_parents_.empty();
  // Step index per cell of this step, -1 for history.
  std::vector<int32_t> step_of_cell;
  std::vector<uint8_t> ancestor;
  if (tree) {
    step_of_cell.assign(used_end_, -1);
    for (int k = 0; k < length; ++k) {
      step_of_cell[cells_[k]] = k;
    }
    ancestor.resize(length);
  }
  for (int i = 0; i < length; ++i) {
    const uint64_t tok_bit = bit(step_seq_ids_[i]);
    const int32_t tok_pos = step_pos_[i];
    const int32_t oldest = window > 0 ? tok_pos - window + 1 : 0;
    uint8_t* row = bits.data() + static_cast<size_t>(i) * used_end_;
    if (tree) {
      std::fill(ancestor.begin(), ancestor.end(), 0);
      for (int32_t a = i; a >= 0; a = step_parents_[a]) {
        ancestor[a] = 1;
      }
    }
    for (int j = 0; j < used_end_; ++j) {
      if (tree && step_of_cell[j] >= 0) {
        const int32_t k = step_of_cell[j];
        const bool visible = tree_siblings_visible_
            ? step_seq_ids_[k] == step_seq_ids_[i] && pos_[j] <= tok_pos &&
                k <= i
            : ancestor[k] != 0;
        row[j] = static_cast<uint8_t>(visible && pos_[j] >= oldest);
        continue;
      }
      row[j] = static_cast<uint8_t>(
          pos_[j] >= 0 && // occupied: a freed cell holds nothing
          (owners_[j] & tok_bit) && // one of this query's sequences
          (dflash_block_size_ || pos_[j] <= tok_pos) && pos_[j] >= oldest &&
          (!dflash_block_size_ || window <= 0 ||
           static_cast<int64_t>(pos_[j]) - tok_pos < window));
    }
  }
  return bits;
}

} // namespace cache
} // namespace llm
} // namespace extension
} // namespace executorch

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
  ring_rows_.assign(geometry.layers.size(), 0);
  const bool allow_ring = cfg.max_seqs.value_or(0) == 1;
  int min_slack = cfg.capacity;
  bool any_ring = false;
  for (size_t i = 0; i < geometry.layers.size(); ++i) {
    const LayerGeometry& layer = geometry.layers[i];
    const int window =
        layer.policy.kind == LayerPolicy::Kind::Ring ? layer.policy.window : 0;
    windows_.push_back(window);
    if (allow_ring && window > 0) {
      const int slack_req = std::max(window, cfg.max_write.value_or(window));
      const int ring_size = static_cast<int>(std::min<int64_t>(
          static_cast<int64_t>(window) + slack_req, cfg.capacity));
      if (ring_size < cfg.capacity) {
        ring_rows_[i] = ring_size;
        window_ring_size_[window] = ring_size;
        min_slack = std::min(min_slack, ring_size - window);
        any_ring = true;
      }
    }
  }
  if (any_ring) {
    single_seq_ring_ = true;
    min_ring_slack_ = min_slack;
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
  step_pos_.clear();
  invalidate_steps();
}

// -- BatchControl ------------------------------------------------------------

bool CellCache::declare_step(const std::vector<int32_t>& seq_ids) {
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
  declared_ = true;
  invalidate_steps();
  return true;
}

bool CellCache::live(int32_t seq_id) const {
  return (reserved_ & bit(seq_id)) != 0;
}

std::optional<int> CellCache::max_seqs() const {
  return single_seq_ring_ ? 1 : kMaxSeqs;
}

std::optional<int32_t> CellCache::seq_new() {
  if (single_seq_ring_ && reserved_ != 0) {
    return std::nullopt;
  }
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
  if (single_seq_ring_ || !valid_seq(src) || info_[src].count == 0) {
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
  if (!valid_seq(seq_id) || !live(seq_id)) {
    return false;
  }
  drop_from(seq_id, 0);
  reserved_ &= ~bit(seq_id); // the last slot went, so the id is free again
  invalidate_steps();
  return true;
}

bool CellCache::rewind(int32_t seq_id, int position) {
  if (!valid_seq(seq_id) || !live(seq_id) || position < 0 ||
      position > pos(seq_id)) {
    return false;
  }
  if (single_seq_ring_ && pos(seq_id) - position > min_ring_slack_) {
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
  if (single_seq_ring_ && length > min_ring_slack_ + 1) {
    return nullptr; // step would overwrite its own sliding window
  }
  if (!continues(positions, length)) {
    return nullptr; // a position a sequence already holds
  }
  step_pos_.assign(positions, positions + length);
  if (!place()) {
    return nullptr; // out of cells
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
    return;
  }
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
  if (window > 0) {
    auto ring_it = window_ring_size_.find(window);
    if (ring_it != window_ring_size_.end()) {
      const int ring_size = ring_it->second;
      CellStep step;
      step.length = static_cast<int>(cells_.size());
      step.read_len = ring_size;
      step.cells.resize(step.length);
      for (int i = 0; i < step.length; ++i) {
        step.cells[i] = step_pos_[i] % ring_size;
      }
      if (dflash_block_size_) {
        const int queries = std::max(1, *dflash_block_size_);
        for (int row = step.length - queries; row < step.length; ++row) {
          step.query_rows.push_back(row);
        }
      }
      const int32_t max_pos = step_pos_.back();
      const auto fill_ring_row = [&](int i, uint8_t* row) {
        const int32_t tok_pos = step_pos_[i];
        const int32_t oldest = std::max<int32_t>(0, tok_pos - window + 1);
        const int32_t newest = dflash_block_size_
            ? static_cast<int32_t>(std::min<int64_t>(
                  max_pos, static_cast<int64_t>(tok_pos) + window - 1))
            : tok_pos;
        for (int32_t kp = oldest; kp <= newest; ++kp) {
          row[kp % ring_size] = 1;
        }
      };
      if (dflash_block_size_ && query_rows_only_) {
        step.query_rows_only = true;
        step.mask_bits.assign(
            step.query_rows.size() * static_cast<size_t>(ring_size), 0);
        for (size_t q = 0; q < step.query_rows.size(); ++q) {
          fill_ring_row(
              step.query_rows[q],
              step.mask_bits.data() + q * static_cast<size_t>(ring_size));
        }
      } else {
        step.mask_bits.assign(
            static_cast<size_t>(step.length) * static_cast<size_t>(ring_size),
            0);
        for (int i = 0; i < step.length; ++i) {
          fill_ring_row(
              i, step.mask_bits.data() +
                  static_cast<size_t>(i) * static_cast<size_t>(ring_size));
        }
      }
      return steps_.emplace(window, std::move(step)).first->second;
    }
  }
  CellStep step;
  step.length = static_cast<int>(cells_.size());
  step.read_len = used_end_;
  step.cells = cells_;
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
  if (dflash_block_size_ && query_rows_only_) {
    step.query_rows_only = true;
    step.mask_bits.resize(step.query_rows.size() * used_end_);
    for (size_t i = 0; i < step.query_rows.size(); ++i) {
      build_mask_row(
          window,
          step.query_rows[i],
          step.mask_bits.data() + i * static_cast<size_t>(used_end_));
    }
  } else {
    step.mask_bits = build_mask(window);
  }
  return steps_.emplace(window, std::move(step)).first->second;
}

std::vector<uint8_t> CellCache::build_mask(int window) const {
  const int length = static_cast<int>(cells_.size());
  std::vector<uint8_t> bits(
      static_cast<size_t>(length) * static_cast<size_t>(used_end_), 0);
  for (int i = 0; i < length; ++i) {
    build_mask_row(window, i, bits.data() + static_cast<size_t>(i) * used_end_);
  }
  return bits;
}

void CellCache::build_mask_row(int window, int i, uint8_t* row) const {
  const uint64_t tok_bit = bit(step_seq_ids_[i]);
  const int32_t tok_pos = step_pos_[i];
  const int32_t oldest = window > 0 ? tok_pos - window + 1 : 0;
  for (int j = 0; j < used_end_; ++j) {
    row[j] = static_cast<uint8_t>(
        pos_[j] >= 0 && // occupied: a freed cell holds nothing
        (owners_[j] & tok_bit) && // one of this query's sequences
        (dflash_block_size_ || pos_[j] <= tok_pos) && pos_[j] >= oldest &&
        (!dflash_block_size_ || window <= 0 ||
         static_cast<int64_t>(pos_[j]) - tok_pos < window));
  }
}

} // namespace cache
} // namespace llm
} // namespace extension
} // namespace executorch

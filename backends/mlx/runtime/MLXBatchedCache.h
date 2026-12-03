/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "MLXCache.h"
#include "MLXSequenceCache.h"

#include <executorch/extension/llm/cache/cache.h>
#include <executorch/extension/llm/cache/tree_step.h>

namespace executorch {
namespace backends {
namespace mlx {

namespace cache = ::executorch::extension::llm::cache;

// A private MLXSequenceCache per sequence, sharing one logical token budget.
// Packed spans attend over their sequence's history and rejoin in token order.
// Interleaved spans of one owner are grouped into a single V2 call per layer.
// IDs and positions cover K/V. Q follows the global packed order of the query
// ranges reported by each sequence. V2 owns admission and input interpretation.
// Inputs must be MLX-managed; execution remains entirely caller-owned. Controls
// run between forwards. A failing later row may leave earlier rows updated;
// clear() recovers from failed execution. Historical updates are
// layer-specific.
class MLXBatchedCache : public cache::Cache,
                        public cache::BatchControl,
                        public MLXCache {
 public:
  MLXBatchedCache(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg)
      : geometry_(geometry), cfg_(cfg) {
    // Validate creation parameters at the sequence boundary.
    (void)MLXSequenceCache(geometry_, cfg_);
  }

  // Total persistent logical tokens across all sequences, including forks.
  int capacity() const override {
    return cfg_.capacity;
  }

  void clear() override {
    rows_.clear();
    invalidate_step();
  }

  bool declare_step(const std::vector<int32_t>& seq_ids) override {
    resolve_tree();
    if (seq_ids.empty() ||
        seq_ids.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
      return false;
    }
    for (int32_t id : seq_ids) {
      if (rows_.find(id) == rows_.end()) {
        return false;
      }
    }

    std::vector<Span> spans;
    std::vector<std::vector<size_t>> groups;
    std::map<int32_t, size_t> group_ids;
    for (size_t i = 0; i < seq_ids.size();) {
      size_t j = i + 1;
      while (j < seq_ids.size() && seq_ids[j] == seq_ids[i]) {
        ++j;
      }
      const auto entry = group_ids.emplace(seq_ids[i], groups.size());
      if (entry.second) {
        groups.emplace_back();
      }
      auto& group = groups[entry.first->second];
      const int offset = group.empty()
          ? 0
          : spans[group.back()].group_at + spans[group.back()].q_len;
      group.push_back(spans.size());
      spans.push_back(
          {seq_ids[i],
           static_cast<int>(j - i),
           static_cast<int>(i),
           entry.first->second,
           offset});
      i = j;
    }
    int64_t required = reserved_tokens();
    for (const auto& group : groups) {
      const Span& last = spans[group.back()];
      const auto growth =
          rows_.at(last.seq_id).admission_growth(last.group_at + last.q_len);
      if (!growth || (required += *growth) > cfg_.capacity) {
        return false;
      }
    }
    invalidate_step();
    spans_ = std::move(spans);
    groups_ = std::move(groups);
    declared_ = true;
    return true;
  }

  bool supports_tree_steps() const override {
    return !geometry_.dflash_block_size.has_value();
  }

  // Each sequence's tokens form one tree rooted at the first of them; the
  // sequences may interleave. A tree step takes one attend per cache layer,
  // so a model with KV-shared layers, which re-serve their donor's layer, must
  // verify linearly.
  bool declare_tree_step(
      const std::vector<int32_t>& seq_ids,
      const std::vector<int32_t>& parents) override {
    if (!supports_tree_steps() || parents.size() != seq_ids.size()) {
      return false;
    }
    // A malformed tree shape leaves a pending tree pending.
    std::set<int32_t> seen;
    for (size_t i = 0; i < parents.size(); ++i) {
      const bool first = seen.insert(seq_ids[i]).second;
      if (parents[i] < -1 || parents[i] >= static_cast<int32_t>(i) ||
          (parents[i] >= 0 && seq_ids[parents[i]] != seq_ids[i]) ||
          (parents[i] < 0) != first) {
        return false;
      }
    }
    if (!declare_step(seq_ids)) {
      return false;
    }
    step_parents_ = parents;
    return true;
  }

  bool retain_tree(const std::vector<int32_t>& keep) override {
    if (!tree_) {
      return false;
    }
    const auto kept = cache::kept_paths(tree_->parents, keep);
    if (!kept) {
      return false;
    }
    std::vector<std::vector<int>> local;
    for (const TreeRow& row : tree_->rows) {
      local.push_back(row.local(*kept));
      // The step's forward must be complete before any row changes.
      if (!complete(row) ||
          !rows_.at(row.seq_id).can_retain_tree(row.base, local.back())) {
        return false;
      }
    }
    for (size_t i = 0; i < tree_->rows.size(); ++i) {
      const TreeRow& row = tree_->rows[i];
      rows_.at(row.seq_id).retain_tree(row.base, local[i]);
    }
    invalidate_step();
    return true;
  }

  std::optional<int> max_seqs() const override {
    return std::nullopt;
  }

  std::optional<int32_t> seq_new() override {
    const auto id = free_id();
    if (id) {
      rows_.try_emplace(*id, geometry_, cfg_);
    }
    return id;
  }

  std::optional<int32_t> seq_clone(int32_t src, std::optional<int> upto)
      override {
    resolve_tree();
    auto it = rows_.find(src);
    if (it == rows_.end() || it->second.length() == 0) {
      return std::nullopt;
    }

    const int keep =
        upto ? std::min(*upto, it->second.length()) : it->second.length();
    // Checked here so the constructor is only given a position it can honour.
    if (keep <= 0 || !it->second.can_fork(keep) ||
        reserved_tokens() + keep > cfg_.capacity) {
      return std::nullopt;
    }

    const auto dst = free_id();
    if (!dst) {
      return std::nullopt;
    }
    rows_.try_emplace(*dst, it->second, keep);
    invalidate_step();
    return dst;
  }

  bool seq_rm(int32_t seq_id) override {
    resolve_tree();
    if (rows_.erase(seq_id) == 0) {
      return false;
    }
    invalidate_step();
    return true;
  }

  bool can_rewind(int32_t seq_id, int position) const {
    auto it = rows_.find(seq_id);
    return it != rows_.end() && position >= 0 &&
        it->second.can_rewind(position);
  }

  bool rewind(int32_t seq_id, int position) override {
    resolve_tree();
    if (!can_rewind(seq_id, position) || !rows_.at(seq_id).rewind(position)) {
      return false;
    }
    invalidate_step();
    return true;
  }

  int pos(int32_t seq_id) const override {
    auto it = rows_.find(seq_id);
    if (it == rows_.end()) {
      return 0;
    }
    if (tree_) {
      // As the next verb will leave it. A tree is pending once its forward
      // has run on every layer; a tree step whose forward stopped before its
      // last layer is dropped, so it reports the history alone.
      for (const TreeRow& row : tree_->rows) {
        if (row.seq_id == seq_id && complete(row)) {
          const auto kept = cache::kept_paths(
              tree_->parents, cache::unbranched_paths(tree_->parents));
          return row.base + static_cast<int>(row.local(*kept).size());
        }
      }
    }
    return it->second.length();
  }

  Tensor attend(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v,
      float scale,
      StreamOrDevice s) override {
    validate_step(positions, q, k, v);
    if (!step_parents_.empty()) {
      return attend_tree(layer, positions, q, k, v, scale, s);
    }
    const auto query_spans = make_query_spans(layer, q.shape(2));
    const auto& queries = query_spans.empty() ? spans_ : query_spans;

    if (!placed_) {
      step_pos_ = positions;
      declared_ = false;
      placed_ = true;
    }

    std::vector<Tensor> outs;
    outs.reserve(groups_.size());
    for (const auto& group : groups_) {
      const Span& first = spans_[group.front()];
      std::vector<int32_t> span_positions;
      const Span& last = spans_[group.back()];
      span_positions.reserve(static_cast<size_t>(last.group_at + last.q_len));
      for (size_t index : group) {
        const Span& span = spans_[index];
        span_positions.insert(
            span_positions.end(),
            positions.begin() + span.at,
            positions.begin() + span.at + span.q_len);
      }
      outs.push_back(rows_.at(first.seq_id)
                         .attend(
                             layer,
                             span_positions,
                             gather(q, group, queries, s),
                             gather(k, group, spans_, s),
                             gather(v, group, spans_, s),
                             scale,
                             s));
    }
    if (groups_.size() != spans_.size()) {
      std::vector<Tensor> ordered;
      ordered.reserve(spans_.size());
      for (const Span& span : queries) {
        if (span.q_len > 0) {
          ordered.push_back(
              tokens(outs[span.group], span.group_at, span.q_len, s));
        }
      }
      return ordered.size() == 1 ? std::move(ordered.front())
                                 : ::mlx::core::concatenate(ordered, 2, s);
    }
    return outs.size() == 1 ? std::move(outs.front())
                            : ::mlx::core::concatenate(outs, 2, s);
  }

 protected:
  void* face(cache::FaceId id) override {
    return cache::expose<cache::BatchControl, MLXCache>(this, id);
  }

 private:
  struct Span {
    int32_t seq_id;
    int q_len, at;
    size_t group;
    int group_at;
  };

  // One sequence of a placed tree step: its length before the step and its
  // step indices, in step order.
  struct TreeRow {
    int32_t seq_id;
    int base;
    std::vector<int32_t> steps;
    // The positions within `steps` of the kept step indices.
    std::vector<int> local(const std::vector<uint8_t>& kept) const {
      std::vector<int> result;
      for (size_t j = 0; j < steps.size(); ++j) {
        if (kept[steps[j]]) {
          result.push_back(static_cast<int>(j));
        }
      }
      return result;
    }
  };
  // A placed tree step, until retain_tree resolves it.
  struct Tree {
    std::vector<TreeRow> rows;
    std::vector<int32_t> parents;
  };

  bool complete(const TreeRow& row) const {
    return rows_.at(row.seq_id).length() ==
        row.base + static_cast<int>(row.steps.size());
  }

  // Settles a pending tree before another verb, row by row: each tree keeps
  // its root and the single path below it, up to the first branch, and a row
  // that cannot keep it drops its tree. A tree step whose forward stopped
  // before its last layer is dropped: each sequence continues from its
  // history. This cache tracks the layers a step reached, so it drops such a
  // step itself on the next resolving verb.
  void resolve_tree() {
    if (!tree_) {
      return;
    }
    const auto kept = cache::kept_paths(
        tree_->parents, cache::unbranched_paths(tree_->parents));
    using sequence::detail::require;
    for (const TreeRow& row : tree_->rows) {
      auto& sequence = rows_.at(row.seq_id);
      if (!complete(row)) {
        require(sequence.abandon_forward(), "tree: cannot drop the forward");
      } else if (!sequence.retain_tree(row.base, row.local(*kept))) {
        require(
            sequence.retain_tree(row.base, {}), "tree: cannot drop the tree");
      }
    }
    invalidate_step();
  }

  Tensor attend_tree(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v,
      float scale,
      StreamOrDevice s) {
    if (q.shape(2) != step_length()) {
      throw std::invalid_argument("attend: a tree step queries every token");
    }
    const bool first_layer = !placed_;
    if (first_layer) {
      Tree tree{{}, step_parents_};
      for (const auto& group : groups_) {
        const int32_t seq_id = spans_[group.front()].seq_id;
        TreeRow row{seq_id, rows_.at(seq_id).length(), {}};
        for (size_t index : group) {
          const Span& span = spans_[index];
          for (int j = 0; j < span.q_len; ++j) {
            row.steps.push_back(span.at + j);
          }
        }
        tree.rows.push_back(std::move(row));
      }
      tree_ = std::move(tree);
      step_pos_ = positions;
      declared_ = false;
      placed_ = true;
    }
    std::vector<Tensor> outs;
    outs.reserve(groups_.size());
    std::vector<int32_t> local(step_parents_.size(), -1);
    for (size_t g = 0; g < groups_.size(); ++g) {
      const TreeRow& row = tree_->rows[g];
      if (!first_layer && complete(row)) {
        throw std::runtime_error("attend: the tree step's forward already ran");
      }
      std::vector<int32_t> parents;
      parents.reserve(row.steps.size());
      for (size_t j = 0; j < row.steps.size(); ++j) {
        local[row.steps[j]] = static_cast<int32_t>(j);
        const int32_t parent = step_parents_[row.steps[j]];
        parents.push_back(parent < 0 ? -1 : local[parent]);
      }
      outs.push_back(rows_.at(row.seq_id)
                         .attend_tree(
                             layer,
                             parents,
                             gather(q, groups_[g], spans_, s),
                             gather(k, groups_[g], spans_, s),
                             gather(v, groups_[g], spans_, s),
                             scale,
                             s));
    }
    if (groups_.size() != spans_.size()) {
      std::vector<Tensor> ordered;
      ordered.reserve(spans_.size());
      for (const Span& span : spans_) {
        ordered.push_back(
            tokens(outs[span.group], span.group_at, span.q_len, s));
      }
      return ::mlx::core::concatenate(ordered, 2, s);
    }
    return outs.size() == 1 ? std::move(outs.front())
                            : ::mlx::core::concatenate(outs, 2, s);
  }

  static Tensor tokens(const Tensor& t, int off, int len, StreamOrDevice s) {
    if (off == 0 && len == t.shape(2)) {
      return t;
    }
    return ::mlx::core::slice(
        t,
        ::mlx::core::Shape{0, 0, off, 0},
        ::mlx::core::Shape{t.shape(0), t.shape(1), off + len, t.shape(3)},
        s);
  }

  Tensor gather(
      const Tensor& t,
      const std::vector<size_t>& group,
      const std::vector<Span>& layout,
      StreamOrDevice s) const {
    const Span* first = nullptr;
    size_t count = 0;
    for (size_t index : group) {
      if (layout[index].q_len > 0) {
        first = &layout[index];
        ++count;
      }
    }
    if (count == 0) {
      throw std::invalid_argument("attend: empty owner span");
    }
    if (count == 1) {
      return tokens(t, first->at, first->q_len, s);
    }
    std::vector<Tensor> parts;
    parts.reserve(count);
    for (size_t index : group) {
      const Span& span = layout[index];
      if (span.q_len > 0) {
        parts.push_back(tokens(t, span.at, span.q_len, s));
      }
    }
    return ::mlx::core::concatenate(parts, 2, s);
  }

  std::vector<Span> make_query_spans(int layer, int query_tokens) const {
    std::vector<Span> queries;
    int64_t expected = 0;
    for (const auto& group : groups_) {
      const Span& last = spans_[group.back()];
      const int n = last.group_at + last.q_len;
      const auto range = rows_.at(last.seq_id).query_span(layer, n);
      expected += range.count;
      // Reuse the K/V layout when all query ranges cover their entire owner.
      if (queries.empty() && (range.begin != 0 || range.count != n)) {
        queries = spans_;
      }
      if (!queries.empty()) {
        for (size_t index : group) {
          auto& span = queries[index];
          const int begin = std::max(span.group_at, range.begin);
          const int end =
              std::min(span.group_at + span.q_len, range.begin + range.count);
          span.q_len = std::max(0, end - begin);
          span.group_at = span.q_len > 0 ? begin - range.begin : 0;
        }
      }
    }
    if (query_tokens != expected) {
      throw std::invalid_argument(
          "attend: packed query count differs from sequence layout");
    }
    // Pack Q in original K/V span order, not first-owner appearance order.
    int at = 0;
    for (auto& span : queries) {
      span.at = at;
      at += span.q_len;
    }
    return queries;
  }

  void validate_step(
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v) const {
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
      throw std::runtime_error("attend: Q/K/V must be BHSD tensors");
    }
    if (positions.size() >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error("attend: too many positions");
    }
    const int length = static_cast<int>(positions.size());
    if (k.shape(2) != length || v.shape(2) != length) {
      throw std::runtime_error(
          "attend: one position per key/value token expected");
    }
    if (placed_) {
      if (positions != step_pos_) {
        throw std::runtime_error("attend: positions differ from placed step");
      }
    } else if (
        !declared_ || length != step_length() || !check_positions(positions)) {
      throw std::runtime_error(
          "attend: step undeclared, out of room, or out of order");
    }
  }

  bool check_positions(const std::vector<int32_t>& positions) const {
    if (!step_parents_.empty()) {
      for (const Span& span : spans_) {
        const int base = rows_.at(span.seq_id).length();
        for (int i = span.at; i < span.at + span.q_len; ++i) {
          const int32_t parent = step_parents_[i];
          if (positions[i] != (parent < 0 ? base : positions[parent] + 1)) {
            return false;
          }
        }
      }
      return true;
    }
    std::map<int32_t, int64_t> ends;
    size_t at = 0;
    for (const Span& span : spans_) {
      auto end = ends.find(span.seq_id);
      int64_t want =
          end == ends.end() ? rows_.at(span.seq_id).length() : end->second;
      for (int i = 0; i < span.q_len; ++i, ++want) {
        if (positions[at++] != want) {
          return false;
        }
      }
      ends[span.seq_id] = want;
    }
    return true;
  }

  int step_length() const {
    int length = 0;
    for (const Span& span : spans_) {
      length += span.q_len;
    }
    return length;
  }

  int64_t reserved_tokens() const {
    int64_t total = 0;
    for (const auto& row : rows_) {
      total += row.second.reserved_length();
    }
    return total;
  }

  std::optional<int32_t> free_id() const {
    int32_t id = 0;
    while (rows_.find(id) != rows_.end()) {
      if (id == std::numeric_limits<int32_t>::max()) {
        return std::nullopt;
      }
      ++id;
    }
    return id;
  }

  void invalidate_step() {
    spans_.clear();
    groups_.clear();
    step_pos_.clear();
    step_parents_.clear();
    tree_.reset();
    declared_ = false;
    placed_ = false;
  }

  cache::CacheGeometry geometry_;
  cache::CacheConfig cfg_;
  std::map<int32_t, MLXSequenceCache> rows_;
  std::vector<Span> spans_;
  std::vector<std::vector<size_t>> groups_;
  std::vector<int32_t> step_pos_;
  std::vector<int32_t> step_parents_;
  std::optional<Tree> tree_;
  bool declared_ = false;
  bool placed_ = false;
};

} // namespace mlx
} // namespace backends
} // namespace executorch

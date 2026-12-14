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
#include <stdexcept>
#include <utility>
#include <vector>

#include "MLXCache.h"
#include "MLXSequenceCache.h"

#include <executorch/extension/llm/cache/cache.h>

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
                        public MLXCache,
                        public MLXCacheStaging {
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
    if (!can_rewind(seq_id, position) || !rows_.at(seq_id).rewind(position)) {
      return false;
    }
    invalidate_step();
    return true;
  }

  int pos(int32_t seq_id) const override {
    auto it = rows_.find(seq_id);
    return it == rows_.end() ? 0 : it->second.length();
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
    const auto query_spans = make_query_spans(layer, q.shape(2));
    const auto& queries = query_spans.empty() ? spans_ : query_spans;
    const Tensor split_q = splittable_queries(q, s);

    place_step(positions);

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
                             gather(split_q, group, queries, s),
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

  // Staging (MLXCacheStaging): a step whose owners each have one span, whose
  // queries are its K/V rows, stages each owner's write. Every owner's
  // attention, the step's output and its placement come before any write is
  // published, and publishing cannot throw, so a throw leaves the step as
  // declared. Any other step is not staged.
  std::optional<Tensor> attend_staged(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v,
      float scale,
      StreamOrDevice s,
      const StagedAttention& attention) override {
    if (groups_.size() != spans_.size()) {
      return std::nullopt;
    }
    validate_step(positions, q, k, v);
    if (q.shape(2) != k.shape(2) ||
        !make_query_spans(layer, q.shape(2)).empty()) {
      return std::nullopt;
    }
    const Tensor split_q = splittable_queries(q, s);
    std::vector<MLXSequenceCache::Staged> staged;
    staged.reserve(groups_.size());
    for (const auto& group : groups_) {
      const Span& span = spans_[group.front()];
      // Every row stages a layer alike, so only the first can decline.
      auto write = rows_.at(span.seq_id)
                       .stage(
                           layer,
                           std::vector<int32_t>(
                               positions.begin() + span.at,
                               positions.begin() + span.at + span.q_len),
                           gather(split_q, group, spans_, s),
                           gather(k, group, spans_, s),
                           gather(v, group, spans_, s),
                           scale,
                           s,
                           attention);
      if (!write) {
        return std::nullopt;
      }
      staged.push_back(std::move(*write));
    }
    std::vector<Tensor> outs;
    outs.reserve(staged.size());
    for (auto& write : staged) {
      outs.push_back(std::move(write.output));
    }
    Tensor out = outs.size() == 1 ? std::move(outs.front())
                                  : ::mlx::core::concatenate(outs, 2, s);
    place_step(positions);
    for (auto& write : staged) {
      write.keep();
    }
    return out;
  }

 protected:
  void* face(cache::FaceId id) override {
    return cache::expose<cache::BatchControl, MLXCache, MLXCacheStaging>(
        this, id);
  }

 private:
  struct Span {
    int32_t seq_id;
    int q_len, at;
    size_t group;
    int group_at;
  };

  // MLX attention and cache-kernel chains copy single-token [1, heads, 1,
  // head_dim] slices that are not row-contiguous. Evaluated queries check
  // strides directly and stay copy-free whenever each slice is already
  // row-contiguous; unscheduled queries flatten (heads, head_dim) via reshape
  // on the token-major transpose so padded token-major views stay zero-copy
  // without forcing evaluation while head-major queries make one shared copy.
  // Lazy exceptions: head_dim == 1 always uses contiguous() (so padded
  // head_dim == 1 views still copy when lazy), and a lazy non-unit feature
  // stride stays a view and relies on downstream per-sequence copies.
  Tensor splittable_queries(const Tensor& q, StreamOrDevice s) const {
    if (groups_.size() < 2 || q.shape(0) != 1 ||
        q.shape(2) != static_cast<int>(groups_.size())) {
      return q;
    }
    const int heads = q.shape(1);
    const int head_dim = q.shape(3);
    if (heads <= 0 || head_dim <= 0 || (heads == 1 && head_dim == 1)) {
      return q;
    }
    const std::vector<int> swap{0, 2, 1, 3};
    if (q.status() != ::mlx::core::array::Status::unscheduled) {
      const auto& st = q.strides();
      if ((head_dim == 1 || st[3] == 1) && (heads == 1 || st[1] == head_dim)) {
        return q;
      }
      return ::mlx::core::transpose(
          ::mlx::core::contiguous(::mlx::core::transpose(q, swap, s), false, s),
          swap,
          s);
    }
    const Tensor t = ::mlx::core::transpose(q, swap, s);
    if (head_dim == 1 || heads > std::numeric_limits<int>::max() / head_dim) {
      return ::mlx::core::transpose(
          ::mlx::core::contiguous(t, false, s), swap, s);
    }
    const Tensor packed = ::mlx::core::reshape(
        ::mlx::core::reshape(t, {1, q.shape(2), heads * head_dim}, s),
        t.shape(),
        s);
    return ::mlx::core::transpose(packed, swap, s);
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

  // The step's first call places it at its positions.
  void place_step(const std::vector<int32_t>& positions) {
    if (!placed_) {
      step_pos_ = positions;
      declared_ = false;
      placed_ = true;
    }
  }

  void invalidate_step() {
    spans_.clear();
    groups_.clear();
    step_pos_.clear();
    declared_ = false;
    placed_ = false;
  }

  cache::CacheGeometry geometry_;
  cache::CacheConfig cfg_;
  std::map<int32_t, MLXSequenceCache> rows_;
  std::vector<Span> spans_;
  std::vector<std::vector<size_t>> groups_;
  std::vector<int32_t> step_pos_;
  bool declared_ = false;
  bool placed_ = false;
};

} // namespace mlx
} // namespace backends
} // namespace executorch

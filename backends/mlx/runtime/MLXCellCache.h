/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

#include "MLXCache.h" // AttendSpec, MLXCache
#include "MLXExecutor.h" // resolve_dtype
#include "MLXPool.h" // Pool

#include <executorch/extension/llm/cache/cache.h>
#include <executorch/extension/llm/cache/cell_cache.h>

namespace executorch {
namespace backends {
namespace mlx {

namespace cache = ::executorch::extension::llm::cache;

// The MLX byte layer behind the neutral CellCache: one Pool per layer for K and
// one for V, every pool addressed by the same cell index. update_and_fetch
// places the step, scatters the new K/V into their cells, reads the occupied
// prefix and hands over the mask the step already built.
//
// The mask is never implicit here. A cell's neighbours may belong to another
// sequence or have been freed, so a single decode token needs one as much as a
// prefill does, and neither is what MLX's fused "causal" describes.
class MLXCellCache : public cache::CellCache, public MLXCache {
 public:
  MLXCellCache(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg)
      : cache::CellCache(checked(geometry, cfg), cfg) {
    const ::mlx::core::Dtype dt =
        resolve_dtype(static_cast<int8_t>(cfg.kv_dtype));
    kpool_.reserve(geometry.layers.size());
    vpool_.reserve(geometry.layers.size());
    for (const cache::LayerGeometry& lc : geometry.layers) {
      // A window bounds what a query attends, not where its token lives, so
      // every layer spans the whole cell table whatever its policy.
      kpool_.emplace_back(
          cfg.initial_capacity, cfg.capacity, lc.n_kv_heads, lc.head_dim, dt);
      vpool_.emplace_back(
          cfg.initial_capacity, cfg.capacity, lc.n_kv_heads, lc.head_dim, dt);
    }
  }

  AttendSpec update_and_fetch(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& k,
      const Tensor& v,
      StreamOrDevice s) {
    if (layer < 0 || layer >= static_cast<int>(kpool_.size())) {
      throw std::out_of_range("update_and_fetch: layer out of range");
    }
    // Checked before the step is placed, so a miscounted call claims no cell.
    if (static_cast<int>(positions.size()) !=
        static_cast<int>(k.shape(2))) { // BHSD: seq axis is 2
      throw std::runtime_error(
          "update_and_fetch: one position per key/value token expected");
    }
    if (tree_step_ && tree_layers_.count(layer)) {
      throw std::runtime_error(
          "update_and_fetch: the tree step's forward already ran this layer");
    }
    const cache::CellStep* step = this->place_step(
        layer, positions.data(), static_cast<int>(positions.size()));
    if (!step) {
      throw std::runtime_error(
          "update_and_fetch: step undeclared, out of cells, or already served");
    }
    if (tree_step_) {
      if (tree_layers_.empty()) {
        tree_starts_.clear();
        for (size_t i = 0; i < positions.size(); ++i) {
          const auto [it, inserted] =
              tree_starts_.try_emplace(tree_seq_ids_[i], positions[i]);
          it->second = std::min(it->second, positions[i]);
        }
      }
      tree_layers_.insert(layer);
    }
    const size_t l = static_cast<size_t>(layer);
    kpool_[l].write_cells(step->cells, k, s);
    vpool_[l].write_cells(step->cells, v, s);
    return AttendSpec{
        kpool_[l].read(0, step->read_len, s),
        vpool_[l].read(0, step->read_len, s),
        AttendSpec::Mask::Explicit,
        mask(*step)};
  }

  // A tree step whose forward stopped before its last layer is dropped: each
  // of its sequences continues from its history, and pos() reports it as
  // before the step. CellCache counts a tree as pending from its first placed
  // layer; this cache tracks the layers a step reached and drops an
  // unfinished one itself on the next resolving verb. A tree step takes one
  // attend per cache layer, so a model with KV-shared layers, which re-serve
  // their donor's layer, must verify linearly.
  bool declare_step(const std::vector<int32_t>& seq_ids) override {
    drop_unfinished_tree();
    if (!cache::CellCache::declare_step(seq_ids)) {
      return false;
    }
    reset_tree();
    return true;
  }
  bool declare_tree_step(
      const std::vector<int32_t>& seq_ids,
      const std::vector<int32_t>& parents) override {
    // An unfinished tree is dropped either way; a malformed tree shape leaves
    // a pending tree, and its tracking, as they were.
    if (unfinished_tree()) {
      drop_unfinished_tree();
    }
    if (!cache::CellCache::declare_tree_step(seq_ids, parents)) {
      return false;
    }
    reset_tree();
    tree_step_ = true;
    tree_seq_ids_ = seq_ids;
    return true;
  }
  void clear() override {
    reset_tree();
    cache::CellCache::clear();
  }
  bool retain_tree(const std::vector<int32_t>& keep) override {
    if (unfinished_tree()) {
      drop_unfinished_tree();
      return false;
    }
    if (!cache::CellCache::retain_tree(keep)) {
      return false;
    }
    reset_tree();
    return true;
  }
  std::optional<int32_t> seq_clone(int32_t src, std::optional<int> upto)
      override {
    drop_unfinished_tree();
    return cache::CellCache::seq_clone(src, upto);
  }
  bool seq_rm(int32_t seq_id) override {
    drop_unfinished_tree();
    return cache::CellCache::seq_rm(seq_id);
  }
  bool rewind(int32_t seq_id, int position) override {
    drop_unfinished_tree();
    return cache::CellCache::rewind(seq_id, position);
  }
  int pos(int32_t seq_id) const override {
    if (unfinished_tree()) {
      const auto it = tree_starts_.find(seq_id);
      if (it != tree_starts_.end()) {
        return it->second;
      }
    }
    return cache::CellCache::pos(seq_id);
  }

  Tensor attend(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v,
      float scale,
      StreamOrDevice s) override {
    if (q.ndim() != 4 || q.shape(2) != static_cast<int>(positions.size())) {
      throw std::runtime_error("attend: one query per position expected");
    }
    return ::executorch::backends::mlx::attend(
        update_and_fetch(layer, positions, k, v, s), q, scale, s);
  }

 protected:
  void* face(cache::FaceId id) override {
    if (void* p = cache::CellCache::face(id)) {
      return p;
    }
    return cache::expose<MLXCache>(this, id);
  }

 private:
  // The step's bits as SDPA wants them: [1, 1, length, read_len], one row per
  // query token.
  static Tensor mask(const cache::CellStep& step) {
    return ::mlx::core::array(
        step.mask_bits.data(),
        ::mlx::core::Shape{1, 1, step.length, step.read_len},
        ::mlx::core::bool_);
  }

  // Enforce the neutral contract as an exception, the failure mode this layer
  // already uses. Runs as the base initializer's argument because CellCache's
  // own constructor reads the geometry before this body runs.
  static const cache::CacheGeometry& checked(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg) {
    if (!cache::valid(geometry, cfg)) {
      throw std::runtime_error("MLXCellCache: invalid geometry or config");
    }
    if (geometry.dflash_block_size.has_value()) {
      throw std::runtime_error("MLXCellCache: DFlash is unsupported");
    }
    return geometry;
  }

  // A placed tree step that some layer has not run yet.
  bool unfinished_tree() const {
    return tree_step_ && !tree_layers_.empty() &&
        tree_layers_.size() < kpool_.size();
  }
  // Drops an unfinished tree step. A declared tree no layer placed yet stays
  // declared, as in CellCache, so its tracking stays too.
  void drop_unfinished_tree() {
    if (tree_layers_.empty()) {
      return;
    }
    if (unfinished_tree()) {
      abandon_step();
    }
    reset_tree();
  }
  void reset_tree() {
    tree_step_ = false;
    tree_layers_.clear();
    tree_starts_.clear();
  }

  std::vector<Pool> kpool_;
  std::vector<Pool> vpool_;
  // The current tree step: its sequences, the layers that placed it, and
  // each sequence's first position in it.
  bool tree_step_ = false;
  std::vector<int32_t> tree_seq_ids_;
  std::set<int> tree_layers_;
  std::map<int32_t, int32_t> tree_starts_;
};

} // namespace mlx
} // namespace backends
} // namespace executorch

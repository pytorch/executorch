/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <stdexcept>
#include <vector>

#include "MLXCache.h" // AttendSpec, MLXCache
#include "MLXExecutor.h" // resolve_dtype
#include "MLXKVCodec.h" // emulate_kv_storage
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
    storage_.reserve(geometry.layers.size());
    note_kv_storage(cfg, /*compresses_full_attention=*/false);
    for (size_t l = 0; l < geometry.layers.size(); ++l) {
      const cache::LayerGeometry& lc = geometry.layers[l];
      storage_.push_back(cfg.storage_for(l));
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
    // Shape errors in the storage rounding also surface before the step is
    // placed.
    const size_t l = static_cast<size_t>(layer);
    const Tensor stored_k = emulate_kv_storage(k, storage_[l], s);
    const Tensor stored_v = emulate_kv_storage(v, storage_[l], s);
    const cache::CellStep* step = this->place_step(
        layer, positions.data(), static_cast<int>(positions.size()));
    if (!step) {
      throw std::runtime_error(
          "update_and_fetch: step undeclared, out of cells, or already served");
    }
    kpool_[l].write_cells(step->cells, stored_k, s);
    vpool_[l].write_cells(step->cells, stored_v, s);
    return AttendSpec{
        kpool_[l].read(0, step->read_len, s),
        vpool_[l].read(0, step->read_len, s),
        AttendSpec::Mask::Explicit,
        mask(*step)};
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

  std::vector<Pool> kpool_;
  std::vector<Pool> vpool_;
  std::vector<cache::KVStorage> storage_;
};

} // namespace mlx
} // namespace backends
} // namespace executorch

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/extension/llm/cache/cell_cache.h>

#include <string>

namespace executorch::extension::llm::cache {

// Test access to CellCache internals, shared by the cache and executor tests.
struct CellCacheTestPeer {
  // Lets in-step tree nodes attend their siblings, for negative controls.
  static void set_tree_siblings_visible(CellCache& cache, bool visible) {
    cache.tree_siblings_visible_ = visible;
  }
  // A cell's position (-1 = free) and owning-sequence bitset.
  static int32_t position(const CellCache& cache, int cell) {
    return cache.pos_[cell];
  }
  static uint64_t owners(const CellCache& cache, int cell) {
    return cache.owners_[cell];
  }
  // Every cell's position and owners, appended to `bytes`.
  static void append_table(const CellCache& cache, std::string& bytes) {
    bytes.append(
        reinterpret_cast<const char*>(cache.pos_.data()),
        cache.pos_.size() * sizeof(cache.pos_[0]));
    bytes.append(
        reinterpret_cast<const char*>(cache.owners_.data()),
        cache.owners_.size() * sizeof(cache.owners_[0]));
  }
};

} // namespace executorch::extension::llm::cache

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

// The tree-step rules every BatchControl layout shares (see retain_tree in
// cache.h). A step's forest is its parents: parents[i] is the step index of
// node i's parent, earlier in the step, or -1 for a root.

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace executorch::extension::llm::cache {

// One flag per node for the nodes `keep` lists, or nullopt unless `keep` is a
// set of root-to-node paths: every index in range and listed once, every kept
// node's parent kept, and no node with two kept children.
inline std::optional<std::vector<uint8_t>> kept_paths(
    const std::vector<int32_t>& parents,
    const std::vector<int32_t>& keep) {
  const int length = static_cast<int>(parents.size());
  std::vector<uint8_t> kept(length, 0);
  for (const int32_t index : keep) {
    if (index < 0 || index >= length || kept[index]) {
      return std::nullopt;
    }
    kept[index] = 1;
  }
  std::vector<uint8_t> kept_child(length, 0);
  for (int i = 0; i < length; ++i) {
    const int32_t parent = parents[i];
    if (kept[i] && parent >= 0 &&
        (!kept[parent] || std::exchange(kept_child[parent], 1))) {
      return std::nullopt;
    }
  }
  return kept;
}

// What an unretained tree resolves to: each tree's root and the chain below
// it, up to the first node with several children, in step order per tree.
inline std::vector<int32_t> unbranched_paths(
    const std::vector<int32_t>& parents) {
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
  return keep;
}

} // namespace executorch::extension::llm::cache

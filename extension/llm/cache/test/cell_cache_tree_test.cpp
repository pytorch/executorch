/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/extension/llm/cache/test/cell_cache_test_peer.h>

#include <algorithm>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using executorch::extension::llm::cache::CacheConfig;
using executorch::extension::llm::cache::CacheGeometry;
using executorch::extension::llm::cache::CellCache;
using executorch::extension::llm::cache::CellCacheTestPeer;
using executorch::extension::llm::cache::CellStep;
using executorch::extension::llm::cache::LayerPolicy;

namespace {
using Ints = std::vector<int32_t>;

// Layer 0 keeps all history; layer 1 is a ring of `window`.
struct TreeCache {
  TreeCache(int capacity, int window)
      : cache(geometry(window), {capacity, 0}) {}
  static CacheGeometry geometry(int window) {
    CacheGeometry geometry;
    geometry.layers.push_back({{LayerPolicy::Kind::Flat, 0}, 1, 8});
    geometry.layers.push_back({{LayerPolicy::Kind::Ring, window}, 1, 8});
    return geometry;
  }
  bool append(int32_t seq, int n) {
    Ints ids(n, seq), positions(n);
    for (int i = 0; i < n; ++i) {
      positions[i] = cache.pos(seq) + i;
    }
    return cache.declare_step(ids) &&
        cache.place_step(0, positions.data(), n) &&
        cache.place_step(1, positions.data(), n);
  }
  // The flat and ring steps of a placed tree, or nulls.
  std::pair<const CellStep*, const CellStep*>
  tree(const Ints& ids, const Ints& parents, const Ints& positions) {
    if (!cache.declare_tree_step(ids, parents)) {
      return {nullptr, nullptr};
    }
    const int n = static_cast<int>(ids.size());
    const CellStep* flat = cache.place_step(0, positions.data(), n);
    return {flat, cache.place_step(1, positions.data(), n)};
  }
  CellCache cache;
};

bool sees(const CellStep* step, int row, int cell) {
  return step->mask_bits[static_cast<size_t>(row) * step->read_len + cell];
}

int visible(const CellStep* step, int row) {
  int count = 0;
  for (int cell = 0; cell < step->read_len; ++cell) {
    count += sees(step, row, cell);
  }
  return count;
}
} // namespace

TEST(CellCacheTreeTest, SiblingsNeverSeeEachOther) {
  TreeCache t(64, 1000);
  const int32_t a = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 5));
  EXPECT_TRUE(t.cache.supports_tree_steps());
  // Root r(5); siblings x(6) and y(6); z(7) under y and w(7) under x.
  const Ints ids(5, a), parents{-1, 0, 0, 2, 1}, positions{5, 6, 6, 7, 7};
  const auto [s, ring] = t.tree(ids, parents, positions);
  ASSERT_TRUE(s && ring);
  const auto cell = [&](int k) { return s->cells[k]; };
  for (int row = 0; row < 5; ++row) {
    for (int history = 0; history < 5; ++history) {
      EXPECT_TRUE(sees(s, row, history));
    }
    EXPECT_TRUE(sees(s, row, cell(row)));
  }
  for (int k = 1; k < 5; ++k) {
    EXPECT_FALSE(sees(s, 0, cell(k)));
  }
  EXPECT_TRUE(sees(s, 3, cell(0)) && sees(s, 3, cell(2)));
  // The position rule would let y see its earlier sibling x.
  EXPECT_FALSE(sees(s, 2, cell(1)));
  EXPECT_FALSE(sees(s, 1, cell(2)));
  EXPECT_FALSE(sees(s, 3, cell(1)) || sees(s, 3, cell(4)));
  EXPECT_FALSE(sees(s, 4, cell(2)) || sees(s, 4, cell(3)));

  // Without the tree, the repeated positions are refused at placement.
  TreeCache flat(64, 1000);
  const int32_t b = *flat.cache.seq_new();
  ASSERT_TRUE(flat.append(b, 5));
  ASSERT_TRUE(flat.cache.declare_step(ids));
  EXPECT_EQ(flat.cache.place_step(0, positions.data(), 5), nullptr);
}

TEST(CellCacheTreeTest, RetainedPathBecomesHistory) {
  TreeCache t(64, 1000);
  const int32_t a = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 5));
  ASSERT_TRUE(t.tree(Ints(5, a), {-1, 0, 0, 2, 1}, {5, 6, 6, 7, 7}).first);
  // Pending, the tree counts as it would resolve: the root branches.
  EXPECT_EQ(t.cache.pos(a), 6);
  ASSERT_TRUE(t.cache.retain_tree({0, 2, 3}));
  EXPECT_EQ(t.cache.pos(a), 8);
  EXPECT_EQ(t.cache.free_cells(), 64 - 8);
  EXPECT_FALSE(t.cache.retain_tree({0}));
  const auto [next, ring] = t.tree({a}, {-1}, {8});
  ASSERT_TRUE(next);
  EXPECT_EQ(visible(next, 0), 9);
  ASSERT_TRUE(t.cache.retain_tree({0}));
  EXPECT_EQ(t.cache.pos(a), 9);
}

TEST(CellCacheTreeTest, OwnersStayIsolatedAndRetainDifferentDepths) {
  TreeCache t(128, 1000);
  const int32_t a = *t.cache.seq_new();
  const int32_t b = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 3));
  ASSERT_TRUE(t.append(b, 10));
  const auto [s, ring] =
      t.tree({b, b, b, a, a, a}, {-1, 0, 0, -1, 3, 3}, {10, 11, 11, 3, 4, 4});
  ASSERT_TRUE(s);
  for (int row = 0; row < 3; ++row) {
    for (int k = 3; k < 6; ++k) {
      EXPECT_FALSE(sees(s, row, s->cells[k]));
      EXPECT_FALSE(sees(s, k, s->cells[row]));
    }
  }
  EXPECT_EQ(visible(s, 4), 3 + 2);
  EXPECT_EQ(visible(s, 1), 10 + 2);
  ASSERT_TRUE(t.cache.retain_tree({0, 2, 3}));
  EXPECT_EQ(t.cache.pos(b), 12);
  EXPECT_EQ(t.cache.pos(a), 4);
  // A sequence with no history roots a tree at position 0.
  const int32_t c = *t.cache.seq_new();
  const auto [fresh, fresh_ring] = t.tree({c, c, c}, {-1, 0, 0}, {0, 1, 1});
  ASSERT_TRUE(fresh);
  EXPECT_FALSE(sees(fresh, 1, fresh->cells[2]));
  ASSERT_TRUE(t.cache.retain_tree({0, 1}));
  EXPECT_EQ(t.cache.pos(c), 2);
}

TEST(CellCacheTreeTest, WindowStillBoundsTreeQueries) {
  constexpr int kWindow = 4;
  TreeCache t(64, kWindow);
  const int32_t a = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 6));
  // Chain root(6) -> child(7) -> grandchild(8), plus a second child(7).
  const auto [flat, ring] = t.tree(Ints(4, a), {-1, 0, 1, 0}, {6, 7, 8, 7});
  ASSERT_TRUE(flat && ring);
  // History 5, root, child and itself; never the sibling.
  EXPECT_EQ(visible(ring, 2), kWindow);
  EXPECT_FALSE(sees(ring, 2, ring->cells[3]));
  for (int history = 0; history < 5; ++history) {
    EXPECT_FALSE(sees(ring, 2, history));
    EXPECT_TRUE(sees(flat, 2, history));
  }
  ASSERT_TRUE(t.cache.retain_tree({0, 3}));
  EXPECT_EQ(t.cache.pos(a), 8);
}

TEST(CellCacheTreeTest, DroppedBranchesFreeTheirCells) {
  TreeCache t(16, 1000);
  const int32_t a = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 4));
  // Eight cells a round: without reclaiming branches the pool runs out on the
  // second round.
  for (int round = 0; round < 5; ++round) {
    const int p = t.cache.pos(a);
    ASSERT_TRUE(t.tree(
                     Ints(8, a),
                     {-1, 0, 0, 1, 1, 2, 2, 3},
                     {p, p + 1, p + 1, p + 2, p + 2, p + 2, p + 2, p + 3})
                    .first);
    ASSERT_TRUE(t.cache.retain_tree({0}));
    EXPECT_EQ(t.cache.pos(a), p + 1);
  }
  EXPECT_EQ(t.cache.free_cells(), 16 - t.cache.pos(a));
}

TEST(CellCacheTreeTest, MalformedTreesAreRefused) {
  TreeCache t(16, 1000);
  const int32_t a = *t.cache.seq_new();
  const int32_t b = *t.cache.seq_new();
  EXPECT_FALSE(t.cache.declare_tree_step({a, a}, {-1, 1})); // not earlier
  EXPECT_FALSE(t.cache.declare_tree_step({a, b}, {-1, 0})); // other sequence
  EXPECT_FALSE(t.cache.declare_tree_step({a, a}, {-1})); // size mismatch
  EXPECT_FALSE(t.cache.declare_tree_step({a, a}, {-1, -1})); // two roots
  EXPECT_FALSE(t.cache.declare_tree_step({a, a}, {-2, 0}));
  EXPECT_FALSE(t.cache.retain_tree({}));
  ASSERT_TRUE(t.cache.declare_tree_step({a, a}, {-1, 0}));
  const Ints skipped{0, 2};
  EXPECT_EQ(t.cache.place_step(0, skipped.data(), 2), nullptr);
}

TEST(CellCacheTreeTest, KeptNodesMustBeRootToNodePaths) {
  TreeCache t(32, 1000);
  const int32_t a = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 3));
  ASSERT_TRUE(t.tree(Ints(4, a), {-1, 0, 0, 1}, {3, 4, 4, 5}).first);
  const int free = t.cache.free_cells();
  // Pending, the tree counts as it would resolve: the root alone.
  EXPECT_EQ(t.cache.pos(a), 4);
  EXPECT_FALSE(t.cache.retain_tree({0, 3})); // a node without its parent
  EXPECT_FALSE(t.cache.retain_tree({0, 1, 2})); // two siblings
  EXPECT_FALSE(t.cache.retain_tree({0, 4})); // out of range
  EXPECT_FALSE(t.cache.retain_tree({0, 0})); // repeated
  EXPECT_FALSE(t.cache.retain_tree({0, 1, 3, 1}));
  // Refusals change nothing: the tree is still pending, its cells all held.
  EXPECT_EQ(t.cache.free_cells(), free);
  EXPECT_EQ(t.cache.pos(a), 4);
  ASSERT_TRUE(t.cache.retain_tree({0, 1, 3}));
  EXPECT_EQ(t.cache.pos(a), 6);
  EXPECT_EQ(t.cache.free_cells(), free + 1);
  const Ints next{6};
  ASSERT_TRUE(t.cache.declare_step({a}));
  const CellStep* step = t.cache.place_step(0, next.data(), 1);
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(visible(step, 0), 7);
}

TEST(CellCacheTreeTest, EveryOtherVerbResolvesTheTree) {
  TreeCache t(64, 1000);
  const int32_t a = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 4));
  ASSERT_TRUE(t.tree({a, a, a}, {-1, 0, 0}, {4, 5, 5}).first);
  t.cache.abandon_step();
  EXPECT_EQ(t.cache.pos(a), 4);
  EXPECT_FALSE(t.cache.retain_tree({0}));
  ASSERT_TRUE(t.append(a, 3));
  EXPECT_FALSE(t.cache.retain_tree({0}));

  // A chain is kept whole.
  ASSERT_TRUE(t.tree({a, a}, {-1, 0}, {7, 8}).first);
  ASSERT_TRUE(t.cache.declare_step({a}));
  EXPECT_FALSE(t.cache.retain_tree({0}));
  EXPECT_EQ(t.cache.pos(a), 9);
  ASSERT_TRUE(t.cache.rewind(a, 7));

  ASSERT_TRUE(t.tree({a, a}, {-1, 0}, {7, 8}).first);
  ASSERT_TRUE(t.cache.rewind(a, 9));
  EXPECT_FALSE(t.cache.retain_tree({0}));
  ASSERT_TRUE(t.cache.rewind(a, 7));

  ASSERT_TRUE(t.tree({a, a}, {-1, 0}, {7, 8}).first);
  const auto clone = t.cache.seq_clone(a, std::nullopt);
  ASSERT_TRUE(clone);
  EXPECT_FALSE(t.cache.retain_tree({0}));
  EXPECT_EQ(t.cache.pos(*clone), 9);
  ASSERT_TRUE(t.cache.seq_rm(*clone));
  ASSERT_TRUE(t.cache.rewind(a, 7));

  ASSERT_TRUE(t.tree({a, a}, {-1, 0}, {7, 8}).first);
  const int32_t other = *t.cache.seq_new();
  ASSERT_TRUE(t.cache.seq_rm(other));
  EXPECT_FALSE(t.cache.retain_tree({0}));

  // An ended step is resolved by abandon_step, not dropped.
  ASSERT_TRUE(t.cache.rewind(a, 7));
  ASSERT_TRUE(t.tree({a, a}, {-1, 0}, {7, 8}).first);
  t.cache.end_step();
  t.cache.abandon_step();
  EXPECT_EQ(t.cache.pos(a), 9);
  EXPECT_FALSE(t.cache.retain_tree({0}));

  t.cache.clear();
  EXPECT_FALSE(t.cache.retain_tree({0}));
}

// A tree no one retained keeps only its unbranched part: the next step attends
// history, the root and the single path below it, never a sibling.
TEST(CellCacheTreeTest, ImplicitResolutionDropsBranches) {
  TreeCache t(64, 1000);
  const int32_t a = *t.cache.seq_new();
  const int32_t b = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 3));
  ASSERT_TRUE(t.append(b, 3));
  // a: root(3) with siblings (4, 4). b: root(3) -> child(4) -> two
  // grandchildren (5, 5).
  ASSERT_TRUE(t.tree(
                   {a, a, a, b, b, b, b},
                   {-1, 0, 0, -1, 3, 4, 4},
                   {3, 4, 4, 3, 4, 5, 5})
                  .first);
  const int free = t.cache.free_cells();
  // pos() reports where the resolution leaves each sequence before it runs.
  EXPECT_EQ(t.cache.pos(a), 4);
  EXPECT_EQ(t.cache.pos(b), 5);
  ASSERT_TRUE(t.cache.declare_step({a, b}));
  EXPECT_EQ(t.cache.pos(a), 4);
  EXPECT_EQ(t.cache.pos(b), 5);
  EXPECT_EQ(t.cache.free_cells(), free + 4);
  const Ints next{4, 5};
  const CellStep* step = t.cache.place_step(0, next.data(), 2);
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(visible(step, 0), 3 + 1 + 1);
  EXPECT_EQ(visible(step, 1), 3 + 2 + 1);

  // Retaining no node of a tree drops all of it.
  ASSERT_TRUE(t.tree({a, a, b}, {-1, 0, -1}, {5, 6, 6}).first);
  ASSERT_TRUE(t.cache.retain_tree({2}));
  EXPECT_EQ(t.cache.pos(a), 5);
  EXPECT_EQ(t.cache.pos(b), 7);
}

// A tree placed on one layer only is already pending: pos() reports its
// resolution, which the next verb performs; abandon_step drops it whole.
TEST(CellCacheTreeTest, PartlyPlacedTreesResolveOrAbandonWhole) {
  TreeCache t(64, 1000);
  const int32_t a = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 3));
  const int free = t.cache.free_cells();
  const Ints branched{3, 4, 4, 5};
  ASSERT_TRUE(t.cache.declare_tree_step(Ints(4, a), {-1, 0, 0, 1}));
  ASSERT_NE(t.cache.place_step(0, branched.data(), 4), nullptr);
  EXPECT_EQ(t.cache.pos(a), 4);
  t.cache.abandon_step();
  EXPECT_EQ(t.cache.pos(a), 3);
  EXPECT_EQ(t.cache.free_cells(), free);
  EXPECT_FALSE(t.cache.retain_tree({0}));

  const Ints chain{3, 4};
  ASSERT_TRUE(t.cache.declare_tree_step(Ints(2, a), {-1, 0}));
  ASSERT_NE(t.cache.place_step(0, chain.data(), 2), nullptr);
  EXPECT_EQ(t.cache.pos(a), 5);
  ASSERT_TRUE(t.cache.declare_step({a}));
  EXPECT_EQ(t.cache.pos(a), 5);
  EXPECT_EQ(t.cache.free_cells(), free - 2);
  const Ints next{5};
  const CellStep* step = t.cache.place_step(0, next.data(), 1);
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(visible(step, 0), 6);
}

// A malformed declare_tree_step is refused before it resolves anything: the
// pending tree, its cells and pos() stay as they were.
TEST(CellCacheTreeTest, MalformedDeclarationsLeaveThePendingTree) {
  TreeCache t(64, 1000);
  const int32_t a = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 3));
  ASSERT_TRUE(t.tree({a, a, a}, {-1, 0, 0}, {3, 4, 4}).first);
  const int free = t.cache.free_cells();
  EXPECT_EQ(t.cache.pos(a), 4);
  EXPECT_FALSE(t.cache.declare_tree_step({a, a}, {-1, 1})); // not earlier
  EXPECT_FALSE(t.cache.declare_tree_step({a, a}, {-1, -1})); // two roots
  EXPECT_FALSE(t.cache.declare_tree_step({a, a}, {-1})); // sizes differ
  EXPECT_EQ(t.cache.pos(a), 4);
  EXPECT_EQ(t.cache.free_cells(), free);
  ASSERT_TRUE(t.cache.retain_tree({0, 2}));
  EXPECT_EQ(t.cache.pos(a), 5);
}

TEST(CellCacheTreeTest, DFlashLayoutRefusesTrees) {
  CacheGeometry geometry = TreeCache::geometry(4);
  geometry.dflash_block_size = 2;
  CellCache cache(geometry, CacheConfig{64, 0});
  const int32_t a = *cache.seq_new();
  EXPECT_FALSE(cache.supports_tree_steps());
  EXPECT_FALSE(cache.declare_tree_step({a, a}, {-1, 0}));
}

TEST(CellCacheTreeTest, VisibleSiblingsTestHookLeaks) {
  TreeCache t(64, 1000);
  const int32_t a = *t.cache.seq_new();
  ASSERT_TRUE(t.append(a, 2));
  CellCacheTestPeer::set_tree_siblings_visible(t.cache, true);
  const auto [s, ring] = t.tree({a, a, a}, {-1, 0, 0}, {2, 3, 3});
  ASSERT_TRUE(s);
  EXPECT_TRUE(sees(s, 2, s->cells[1]));
  EXPECT_FALSE(sees(s, 1, s->cells[2]));
}

// Several rounds of random forests per cache, against the rule computed
// directly: a query sees, cell by cell, the history its sequence owns inside
// its window and, of the step, its own ancestors inside its window. Each round
// retains a random path per tree, so later rounds place nodes in the cells
// dropped branches freed, between kept history; a sequence may also fork.
static void run_mask_fuzz(bool leaky) {
  unsigned seed = 12345;
  const auto random = [&](int n) {
    seed = seed * 1103515245u + 12345u;
    return static_cast<int>((seed >> 16) % static_cast<unsigned>(n));
  };
  int rounds = 0, leaking = 0, refills = 0, forks = 0;
  for (int trial = 0; trial < 1500; ++trial) {
    const int window = 1 + random(6);
    TreeCache t(512, window);
    CellCacheTestPeer::set_tree_siblings_visible(t.cache, leaky);
    std::vector<int32_t> seqs;
    for (int q = 1 + random(3); q > 0; --q) {
      seqs.push_back(*t.cache.seq_new());
      const int history = random(9);
      ASSERT_TRUE(history == 0 || t.append(seqs.back(), history));
    }
    for (int round = 0, n = 1 + random(4); round < n; ++round) {
      const int32_t source = seqs[random(static_cast<int>(seqs.size()))];
      if (random(4) == 0 && seqs.size() < 5 && t.cache.pos(source) > 0) {
        // A fork shares its source's cells; only its own bit leaves them.
        const auto clone = t.cache.seq_clone(source, std::nullopt);
        ASSERT_TRUE(clone);
        seqs.push_back(*clone);
        ++forks;
      }
      std::vector<int> history_len;
      for (const int32_t seq : seqs) {
        history_len.push_back(t.cache.pos(seq));
      }
      const int used_before = t.cache.used_end();
      Ints ids, parents, positions;
      for (const int32_t seq : seqs) {
        if (random(4) == 0) {
          continue;
        }
        const int base = static_cast<int>(ids.size());
        for (int k = 0, nodes = 1 + random(12); k < nodes; ++k) {
          const int parent = k == 0 ? -1 : base + random(k);
          ids.push_back(seq);
          parents.push_back(parent);
          positions.push_back(
              parent < 0 ? t.cache.pos(seq) : positions[parent] + 1);
        }
      }
      if (ids.empty()) {
        continue;
      }
      const auto [flat, ring] = t.tree(ids, parents, positions);
      ASSERT_TRUE(flat && ring);
      ++rounds;
      int mismatches = 0;
      const int length = static_cast<int>(ids.size());
      std::vector<int> step_of(flat->read_len, -1);
      for (int k = 0; k < length; ++k) {
        step_of[flat->cells[k]] = k;
        refills += flat->cells[k] < used_before;
      }
      for (const CellStep* step : {flat, ring}) {
        const int w = step == flat ? 0 : window;
        for (int i = 0; i < length; ++i) {
          std::vector<char> ancestor(length, 0);
          for (int a = i; a >= 0; a = parents[a]) {
            ancestor[a] = 1;
          }
          const int oldest = w == 0 ? 0 : std::max(0, positions[i] - w + 1);
          const auto q =
              std::find(seqs.begin(), seqs.end(), ids[i]) - seqs.begin();
          const uint64_t owner = uint64_t{1} << ids[i];
          int history_seen = 0;
          for (int j = 0; j < step->read_len; ++j) {
            const int k = step_of[j];
            bool expected;
            if (k >= 0) {
              expected = ancestor[k] && positions[k] >= oldest;
            } else {
              const int position = CellCacheTestPeer::position(t.cache, j);
              expected = (CellCacheTestPeer::owners(t.cache, j) & owner) &&
                  position >= oldest && position < history_len[q];
              history_seen += expected;
            }
            if (leaky && k >= 0) {
              mismatches += sees(step, i, j) != expected;
            } else {
              ASSERT_EQ(sees(step, i, j), expected)
                  << "trial " << trial << " round " << round << " row " << i
                  << " cell " << j;
            }
          }
          ASSERT_EQ(history_seen, std::max(0, history_len[q] - oldest))
              << "trial " << trial << " row " << i;
        }
      }
      leaking += mismatches > 0;
      Ints keep;
      std::vector<int> expected = history_len;
      for (int k = 0; k < length; ++k) {
        if (parents[k] >= 0) {
          continue;
        }
        int node = k;
        keep.push_back(node);
        while (true) {
          std::vector<int> children;
          for (int c = node + 1; c < length; ++c) {
            if (parents[c] == node) {
              children.push_back(c);
            }
          }
          if (children.empty() || random(3) == 0) {
            break;
          }
          node = children[random(static_cast<int>(children.size()))];
          keep.push_back(node);
        }
        const auto q =
            std::find(seqs.begin(), seqs.end(), ids[k]) - seqs.begin();
        expected[q] = positions[node] + 1;
      }
      ASSERT_TRUE(t.cache.retain_tree(keep));
      for (size_t q = 0; q < seqs.size(); ++q) {
        ASSERT_EQ(t.cache.pos(seqs[q]), expected[q]) << "trial " << trial;
      }
    }
  }
  EXPECT_GT(rounds, 2500);
  EXPECT_GT(refills, 1000);
  EXPECT_GT(forks, 200);
  if (leaky) {
    EXPECT_GT(leaking, rounds / 4);
  } else {
    EXPECT_EQ(leaking, 0);
  }
}

// With the sibling-leak test hook on, the rule must catch the leak.
TEST(CellCacheTreeTest, MaskFuzzMatchesBruteForce) {
  for (const bool leaky : {false, true}) {
    run_mask_fuzz(leaky);
  }
}

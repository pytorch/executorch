/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/cache/tree_step.h>

#include <gtest/gtest.h>

namespace {
using executorch::extension::llm::cache::kept_paths;
using executorch::extension::llm::cache::unbranched_paths;
using Ints = std::vector<int32_t>;

// Two trees: 0 -> {1, 2}, 1 -> 3; and 4 -> 5 -> 6.
const Ints kForest{-1, 0, 0, 1, -1, 4, 5};

TEST(TreeStepTest, KeptPathsAcceptRootToNodePaths) {
  for (const Ints& keep :
       {Ints{},
        Ints{0},
        Ints{0, 1, 3},
        Ints{3, 1, 0},
        Ints{0, 2, 4, 5},
        Ints{4, 5, 6}}) {
    const auto kept = kept_paths(kForest, keep);
    ASSERT_TRUE(kept);
    for (const int32_t node : keep) {
      EXPECT_TRUE((*kept)[node]);
    }
    EXPECT_EQ(
        std::count(kept->begin(), kept->end(), 1),
        static_cast<long>(keep.size()));
  }
}

TEST(TreeStepTest, KeptPathsRefuseOtherSets) {
  EXPECT_FALSE(kept_paths(kForest, {7})); // out of range
  EXPECT_FALSE(kept_paths(kForest, {-1}));
  EXPECT_FALSE(kept_paths(kForest, {0, 0})); // repeated
  EXPECT_FALSE(kept_paths(kForest, {3})); // without its parents
  EXPECT_FALSE(kept_paths(kForest, {0, 3}));
  EXPECT_FALSE(kept_paths(kForest, {0, 1, 2})); // two kept siblings
  EXPECT_FALSE(kept_paths(kForest, {5, 6}));
}

TEST(TreeStepTest, UnbranchedPathsStopAtTheFirstBranch) {
  EXPECT_EQ(unbranched_paths(kForest), (Ints{0, 4, 5, 6}));
  EXPECT_EQ(unbranched_paths({-1, 0, 1, 2}), (Ints{0, 1, 2, 3}));
  EXPECT_EQ(unbranched_paths({-1, 0, 1, 1}), (Ints{0, 1}));
  EXPECT_TRUE(unbranched_paths({}).empty());
  for (const Ints& forest :
       {kForest, Ints{-1, 0, 1, 1}, Ints{-1, -1, 0, 1, 2, 2}}) {
    EXPECT_TRUE(kept_paths(forest, unbranched_paths(forest)));
  }
}

} // namespace

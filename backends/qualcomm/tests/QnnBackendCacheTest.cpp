/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/backends/QnnBackendCache.h>
#include <gtest/gtest.h>

namespace executorch::backends::qnn {

class QnnBackendCacheTest : public ::testing::Test {
 protected:
  void SetState(QnnBackendCache::CacheState state) {
    cache_.state_ = state;
  }

  QnnBackendCache cache_{QnnExecuTorchContextBinary{nullptr, 0}, nullptr};
};

TEST_F(QnnBackendCacheTest, OnlinePrepareFallsBackToLoadingEveryGraph) {
  SetState(QnnBackendCache::ONLINE_PREPARE);
  cache_.SetGraphNames("graph_a");
  cache_.SetGraphNames("graph_b");
  cache_.EnableGraphs({"graph_a"});
  EXPECT_TRUE(cache_.GetEnabledGraphNames().empty());
  EXPECT_EQ(
      cache_.GetGraphNames(), (std::vector<std::string>{"graph_a", "graph_b"}));
}

TEST_F(QnnBackendCacheTest, SingleGraphBinaryFallsBackToLoadingEveryGraph) {
  SetState(QnnBackendCache::DESERIALIZE);
  cache_.SetGraphNames("only_graph");
  cache_.EnableGraphs({"only_graph"});
  EXPECT_TRUE(cache_.GetEnabledGraphNames().empty());
  EXPECT_EQ(cache_.GetGraphNames(), (std::vector<std::string>{"only_graph"}));
}

TEST_F(QnnBackendCacheTest, MissingRequestedGraphFallsBackToLoadingEveryGraph) {
  SetState(QnnBackendCache::DESERIALIZE);
  cache_.SetGraphNames("graph_a");
  cache_.SetGraphNames("graph_b");
  cache_.EnableGraphs({"graph_c"});
  EXPECT_TRUE(cache_.GetEnabledGraphNames().empty());
  EXPECT_EQ(
      cache_.GetGraphNames(), (std::vector<std::string>{"graph_a", "graph_b"}));
}

TEST_F(QnnBackendCacheTest, RestrictsToRequestedGraphs) {
  SetState(QnnBackendCache::DESERIALIZE);
  cache_.SetGraphNames("graph_a");
  cache_.SetGraphNames("graph_b");
  cache_.EnableGraphs({"graph_a"});
  EXPECT_EQ(
      cache_.GetEnabledGraphNames(), (std::vector<std::string>{"graph_a"}));
  EXPECT_EQ(cache_.GetGraphNames(), (std::vector<std::string>{"graph_a"}));
}

} // namespace executorch::backends::qnn

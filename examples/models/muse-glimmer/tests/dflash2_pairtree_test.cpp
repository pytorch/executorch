/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/dflash2_pairtree.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace pairtree = executorch::extension::llm::pairtree;

namespace {

// tests/data/pairtree_reference.bin; see tests/README.md for its provenance.
std::string fixture_path() {
  if (const char* path = std::getenv("MUSE_GLIMMER_PAIRTREE_FIXTURE")) {
    return path;
  }
  const std::string here = __FILE__;
  return here.substr(0, here.find_last_of('/')) +
      "/data/pairtree_reference.bin";
}

class Reader {
 public:
  explicit Reader(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    bytes_.assign(
        std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  }
  bool empty() const {
    return bytes_.empty();
  }
  bool done() const {
    return offset_ == bytes_.size();
  }
  template <typename T>
  T read() {
    T value{};
    if (offset_ + sizeof(T) > bytes_.size()) {
      ADD_FAILURE() << "truncated fixture";
      offset_ = bytes_.size();
      return value;
    }
    std::memcpy(&value, bytes_.data() + offset_, sizeof(T));
    offset_ += sizeof(T);
    return value;
  }
  template <typename T>
  std::vector<T> read(std::size_t count) {
    std::vector<T> values(count);
    for (auto& value : values) {
      value = read<T>();
    }
    return values;
  }

 private:
  std::vector<char> bytes_;
  std::size_t offset_ = 0;
};

using NodeKey = std::tuple<std::int64_t, int, int>;

std::vector<NodeKey> keys(const std::vector<pairtree::Node>& nodes) {
  std::vector<NodeKey> result;
  for (const auto& node : nodes) {
    result.emplace_back(node.token, node.parent, node.depth);
  }
  return result;
}

// The target's greedy token after the anchor and after every node on its own
// path; -1 elsewhere, which no child matches.
std::vector<std::int64_t> predictions(
    const std::vector<pairtree::Node>& nodes,
    const std::vector<std::int64_t>& continuation) {
  std::vector<std::int64_t> result(nodes.size() + 1, -1);
  std::vector<char> on_path(nodes.size(), 0);
  result[0] = continuation[0];
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const auto& node = nodes[i];
    on_path[i] = (node.parent < 0 || on_path[node.parent]) &&
        node.depth - 1 < static_cast<int>(continuation.size()) &&
        node.token == continuation[node.depth - 1];
    if (on_path[i] && node.depth < static_cast<int>(continuation.size())) {
      result[i + 1] = continuation[node.depth];
    }
  }
  return result;
}

// Trees and greedy walks of the original PairTree code on synthetic tables
// and on tables recorded from the Muse Glimmer DFlash2 draft.
TEST(DFlash2PairTree, MatchesReferenceImplementation) {
  Reader in(fixture_path());
  ASSERT_FALSE(in.empty()) << "missing " << fixture_path();
  const auto magic = in.read<char>(8);
  ASSERT_EQ(std::string(magic.begin(), magic.end()), "PTREE001");
  const int rounds = in.read<std::int32_t>();
  int checked = 0, refused = 0;
  for (int round = 0; round < rounds && !in.done(); ++round) {
    const int steps = in.read<std::int32_t>();
    const int k = in.read<std::int32_t>();
    const auto ids = in.read<std::int64_t>(steps * k);
    const auto scores = in.read<float>(steps * k * k);
    const auto extras = in.read<float>(steps * (k + 1));
    const auto continuation = in.read<std::int64_t>(in.read<std::int32_t>());
    const pairtree::Candidates table{
        ids.data(), scores.data(), extras.data(), steps, k};
    for (int b = in.read<std::int32_t>(); b > 0; --b) {
      const int budget = in.read<std::int32_t>();
      const bool built = in.read<std::int32_t>() != 0;
      std::vector<NodeKey> expected;
      for (int n = in.read<std::int32_t>(); n > 0; --n) {
        const auto token = in.read<std::int64_t>();
        const auto parent = in.read<std::int32_t>();
        expected.emplace_back(token, parent, in.read<std::int32_t>());
      }
      SCOPED_TRACE(
          ::testing::Message() << "round " << round << " budget " << budget);
      const auto tree = pairtree::build(table, budget);
      if (!built) {
        EXPECT_FALSE(tree);
        ++refused;
        continue;
      }
      ASSERT_TRUE(tree);
      EXPECT_EQ(keys(*tree), expected);
      const int accepted = in.read<std::int32_t>();
      if (accepted < 0) {
        continue;
      }
      const auto path = in.read<std::int32_t>(accepted);
      const auto bonus = in.read<std::int64_t>();
      const auto walk = pairtree::walk(*tree, predictions(*tree, continuation));
      EXPECT_EQ(walk.path, std::vector<int>(path.begin(), path.end()));
      EXPECT_EQ(walk.token, bonus);
      ++checked;
    }
  }
  EXPECT_TRUE(in.done());
  EXPECT_GT(checked, 0);
  EXPECT_GT(refused, 0);
}

struct Table {
  Table(int steps, int k) : steps(steps), k(k) {
    for (int i = 0; i < steps * k; ++i) {
      ids.push_back(100 + i % k + 1000 * (i / k));
    }
    scores.resize(steps * k * k);
    for (int i = 0; i < steps * k * k; ++i) {
      scores[i] = std::sin(0.37f * i);
    }
    // Unary logits whose top-k keeps about 90% of the full mass.
    for (int t = 0; t < steps; ++t) {
      for (int c = 0; c < k; ++c) {
        extras.push_back(-0.25f * c);
      }
      extras.push_back(
          pairtree::detail::logsumexp(&*(extras.end() - k), k) + 0.1f);
    }
  }
  pairtree::Candidates view() const {
    return {ids.data(), scores.data(), extras.data(), steps, k};
  }
  int steps, k;
  std::vector<std::int64_t> ids;
  std::vector<float> scores, extras;
};

TEST(DFlash2PairTree, TreesAreBoundedAndTopological) {
  const Table table(5, 4);
  for (const int budget : {0, 1, 3, 17, 200}) {
    SCOPED_TRACE(budget);
    const auto tree = pairtree::build(table.view(), budget);
    ASSERT_TRUE(tree);
    // Four roots plus their subtrees five deep hold 4 + 16 + ... + 4^5 nodes.
    EXPECT_EQ(tree->size(), static_cast<std::size_t>(std::min(budget, 1364)));
    for (std::size_t i = 0; i < tree->size(); ++i) {
      const auto& node = (*tree)[i];
      EXPECT_LT(node.parent, static_cast<int>(i));
      EXPECT_EQ(
          node.depth, node.parent < 0 ? 1 : (*tree)[node.parent].depth + 1);
      EXPECT_LE(node.depth, table.steps);
      EXPECT_EQ(node.token / 1000, node.depth - 1);
      if (node.parent >= 0) {
        EXPECT_LE(node.score, (*tree)[node.parent].score);
      }
    }
  }
}

TEST(DFlash2PairTree, UnusableTablesAreRefused) {
  for (const float bad :
       {std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()}) {
    Table scores(3, 4);
    scores.scores[7] = bad;
    EXPECT_FALSE(pairtree::build(scores.view(), 8));
    Table extras(3, 4);
    extras.extras[6] = bad;
    EXPECT_FALSE(pairtree::build(extras.view(), 8));
  }
  // The candidates cannot hold more than the whole distribution.
  Table mass(3, 4);
  mass.extras[4] -= 1.0f;
  EXPECT_FALSE(pairtree::build(mass.view(), 8));
  // A node cannot have two children of one token.
  Table repeated(3, 4);
  repeated.ids[5] = repeated.ids[4];
  EXPECT_FALSE(pairtree::build(repeated.view(), 32));
  EXPECT_TRUE(pairtree::build(repeated.view(), 0));
}

TEST(DFlash2PairTree, RoundBudgetSharesOneForwardAndTheContext) {
  EXPECT_EQ(pairtree::round_budget(63, 256, 4, 1000), 63);
  EXPECT_EQ(pairtree::round_budget(63, 64, 4, 1000), 15);
  EXPECT_EQ(pairtree::round_budget(63, 32, 1, 1000), 31);
  EXPECT_EQ(pairtree::round_budget(63, 256, 2, 20), 20);
}

TEST(DFlash2PairTree, GreedyWalkFollowsTheTargetsOwnPredictions) {
  // anchor -> A(10), B(20); A -> C(30), D(40); B -> C(30); C under A -> E(50).
  const std::vector<pairtree::Node> nodes{
      {10, -1, 1, 0},
      {20, -1, 1, 0},
      {30, 0, 2, 0},
      {40, 0, 2, 0},
      {30, 1, 2, 0},
      {50, 2, 3, 0}};
  auto walk = pairtree::walk(nodes, {10, 30, 30, 50, 0, 0, 99});
  EXPECT_EQ(walk.path, (std::vector<int>{0, 2, 5}));
  EXPECT_EQ(walk.token, 99);
  walk = pairtree::walk(nodes, {77, 30, 30, 50, 0, 0, 99});
  EXPECT_TRUE(walk.path.empty());
  EXPECT_EQ(walk.token, 77);
  walk = pairtree::walk(nodes, {10, 41, 30, 50, 0, 0, 99});
  EXPECT_EQ(walk.path, (std::vector<int>{0}));
  EXPECT_EQ(walk.token, 41);
  // C under B: its own prediction, not that of C under A, decides.
  walk = pairtree::walk(nodes, {20, 30, 30, 50, 0, 66, 99});
  EXPECT_EQ(walk.path, (std::vector<int>{1, 4}));
  EXPECT_EQ(walk.token, 66);
}

} // namespace

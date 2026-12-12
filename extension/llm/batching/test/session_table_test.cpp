/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The batching API is ET_EXPERIMENTAL (deprecated-as-experimental); this
// file tests it.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/extension/llm/batching/util/session_table.h>

#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/platform/runtime.h>

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace batching = ::executorch::extension::llm::batching;
namespace cache = ::executorch::extension::llm::cache;
namespace util = ::executorch::extension::llm::batching::util;
using ::executorch::extension::make_tensor_ptr;
using ::executorch::runtime::Error;

namespace {

constexpr int kVocab = 8;

// The neutral cell cache is a complete BatchControl without any bytes, so the
// table runs against the real sequence semantics on the CPU.
class SessionTableTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ::executorch::runtime::runtime_init();
    cells_ = make_cells();
    table_ = std::make_unique<util::SessionTable>(
        *cells_, /*max_sessions=*/3, /*max_session_tokens=*/16, kVocab);
  }

  static std::unique_ptr<cache::CellCache> make_cells() {
    cache::CacheGeometry geometry;
    geometry.layers = {{{cache::LayerPolicy::Kind::Flat, 0}, 1, 1}};
    cache::CacheConfig cfg{/*capacity=*/64, /*kv_dtype=*/6};
    return std::make_unique<cache::CellCache>(geometry, cfg);
  }

  // A uniform row: with top_p 1, the token drawn is floor(coin * kVocab),
  // exactly, so it shows the coin.
  static std::optional<batching::Token> draw_uniform(
      util::SessionTable& table,
      batching::SessionId sid,
      std::optional<batching::Position> position) {
    auto logits =
        make_tensor_ptr({1, kVocab}, std::vector<float>(kVocab, 0.0f));
    return table.sample(sid, *logits, 0, position);
  }

  // Declares and places a step, as a forward would.
  void run(const util::PackedStep& step) {
    ASSERT_TRUE(cells_->declare_step(step.seq_ids));
    std::vector<int32_t> positions(
        step.positions.begin(), step.positions.end());
    ASSERT_NE(
        cells_->place_step(
            0, positions.data(), static_cast<int>(positions.size())),
        nullptr);
  }

  static batching::Input input(
      batching::SessionId sid,
      std::vector<batching::Token> tokens,
      batching::Position position,
      bool produce_output = true,
      std::size_t offset = 0,
      std::size_t size = 0) {
    auto shared =
        std::make_shared<std::vector<batching::Token>>(std::move(tokens));
    batching::Input in;
    in.sid = sid;
    in.payload = batching::TokenInputPtr(shared);
    in.offset = offset;
    in.size = size == 0 ? shared->size() - offset : size;
    in.position = position;
    in.produce_output = produce_output;
    return in;
  }

  std::unique_ptr<cache::CellCache> cells_;
  std::unique_ptr<util::SessionTable> table_;
};

} // namespace

TEST_F(SessionTableTest, PacksInputsInOrderWithTheirRows) {
  const auto a = *table_->open();
  const auto b = *table_->open();
  batching::BatchInput batch;
  batch.inputs = {input(a, {1, 2, 3}, 0), input(b, {7}, 0, false)};
  const auto step = table_->pack(batch);
  ASSERT_EQ(step.error(), Error::Ok);
  EXPECT_EQ(step->tokens, std::vector<std::int64_t>({1, 2, 3, 7}));
  EXPECT_EQ(step->positions, std::vector<std::int64_t>({0, 1, 2, 0}));
  EXPECT_EQ(step->seq_ids[0], step->seq_ids[2]);
  EXPECT_NE(step->seq_ids[0], step->seq_ids[3]);
  EXPECT_EQ(step->logit_indices, std::vector<int>({2, -1}));
}

// A prompt whose rows only its executor can embed.
class OpaquePrompt final : public batching::PreparedInput {
 public:
  explicit OpaquePrompt(std::size_t rows) : rows_(rows) {}
  const void* kind() const override {
    static char kind;
    return &kind;
  }
  std::size_t size() const override {
    return rows_;
  }
  batching::PreparedInputPtr suffix(std::size_t) const override {
    return nullptr;
  }

 private:
  std::size_t rows_;
};

TEST_F(SessionTableTest, PreparedRowsPackAsPlaceholders) {
  const auto a = *table_->open();
  const auto b = *table_->open();
  batching::Input prompt;
  prompt.sid = a;
  prompt.payload =
      batching::PreparedInputPtr(std::make_shared<OpaquePrompt>(4));
  prompt.offset = 1;
  prompt.size = 3;
  prompt.position = 0;
  prompt.produce_output = true;
  batching::BatchInput batch;
  batch.inputs = {input(b, {5, 6}, 0), prompt};
  ASSERT_EQ(table_->pack(batch).error(), Error::InvalidArgument);
  prompt.offset = 0;
  batch.inputs = {input(b, {5, 6}, 0), prompt};
  const auto step = table_->pack(batch);
  ASSERT_EQ(step.error(), Error::Ok);
  EXPECT_TRUE(step->prepared);
  EXPECT_EQ(step->tokens, std::vector<std::int64_t>({5, 6, 0, 0, 0}));
  EXPECT_EQ(step->positions, std::vector<std::int64_t>({0, 1, 0, 1, 2}));
  EXPECT_EQ(step->logit_indices, std::vector<int>({1, 4}));
  prompt.size = 5;
  batch.inputs = {prompt};
  EXPECT_EQ(table_->pack(batch).error(), Error::InvalidArgument);
  batch.inputs = {input(b, {5, 6}, 0)};
  EXPECT_FALSE(table_->pack(batch)->prepared);
}

TEST_F(SessionTableTest, ConsecutiveChunksOfOnePromptAbut) {
  const auto a = *table_->open();
  batching::BatchInput batch;
  const std::vector<batching::Token> prompt{1, 2, 3, 4, 5};
  batch.inputs = {
      input(a, prompt, 0, false, 0, 2), input(a, prompt, 0, true, 2, 3)};
  const auto step = table_->pack(batch);
  ASSERT_EQ(step.error(), Error::Ok);
  EXPECT_EQ(step->positions, std::vector<std::int64_t>({0, 1, 2, 3, 4}));
  EXPECT_EQ(step->logit_indices, std::vector<int>({-1, 4}));
}

TEST_F(SessionTableTest, RewindsOnlyAfterEveryInputChecks) {
  const auto a = *table_->open();
  const auto b = *table_->open();
  batching::BatchInput first;
  first.inputs = {input(a, {1, 2, 3, 4}, 0), input(b, {5, 6}, 0)};
  const auto step = table_->pack(first);
  ASSERT_EQ(step.error(), Error::Ok);
  run(*step);

  // a reopens at 2; b skips ahead, which refuses the batch before a rewinds.
  batching::BatchInput bad;
  bad.inputs = {input(a, {9}, 2), input(b, {9}, 5)};
  EXPECT_EQ(table_->pack(bad).error(), Error::InvalidArgument);
  EXPECT_EQ(cells_->pos(step->seq_ids[0]), 4);

  batching::BatchInput good;
  good.inputs = {input(a, {9}, 2)};
  const auto rewound = table_->pack(good);
  ASSERT_EQ(rewound.error(), Error::Ok);
  EXPECT_EQ(cells_->pos(rewound->seq_ids[0]), 2);
  EXPECT_EQ(rewound->positions, std::vector<std::int64_t>({2}));
}

// The test names the experimental plan types, as cache_test.cpp does.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
TEST_F(SessionTableTest, CheckIsReadOnlyAndStampsEveryInputSession) {
  const auto a = *table_->open();
  const auto b = *table_->open();
  const auto initial =
      table_->pack({{input(a, {1, 2, 3}, 0), input(b, {4}, 0)}});
  ASSERT_TRUE(initial.ok());
  run(*initial);
  util::SessionPlan plan;
  const batching::BatchInput batch{{input(a, {5}, 1), input(b, {6}, 1)}};
  const auto checked = table_->check(batch, plan);
  ASSERT_TRUE(checked.ok());
  EXPECT_EQ(
      plan.rewinds,
      (std::vector<std::pair<batching::SessionId, batching::Position>>{
          {a, 1}}));
  EXPECT_EQ(plan.expected_positions.size(), 2);
  EXPECT_EQ(table_->frontier(a), 3);
  const auto intervening = table_->pack({{input(b, {6}, 1)}});
  ASSERT_TRUE(intervening.ok());
  run(*intervening);
  EXPECT_FALSE(table_->apply(plan));
  EXPECT_EQ(table_->frontier(a), 3);
  EXPECT_EQ(table_->frontier(b), 2);
  ASSERT_TRUE(table_->check({{input(a, {5}, 1), input(b, {6}, 2)}}, plan).ok());
  ASSERT_TRUE(table_->apply(plan));
  EXPECT_EQ(table_->frontier(a), 1);
  EXPECT_EQ(table_->frontier(b), 2);
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

TEST_F(SessionTableTest, VerifyFinishesThenCommitsOnlyAChainPrefix) {
  const auto a = *table_->open();
  const auto b = *table_->open();
  const auto initial = table_->pack({{input(a, {1, 2}, 0), input(b, {3}, 0)}});
  ASSERT_TRUE(initial.ok());
  run(*initial);
  const auto verify = table_->pack_verify({{b, {4, 5}}, {a, {6, 7, 1}}});
  ASSERT_TRUE(verify.ok());
  EXPECT_EQ(verify->packed.positions, (std::vector<int64_t>{1, 2, 2, 3, 4}));
  EXPECT_EQ(verify->packed.logit_indices, (std::vector<int>{0, 1, 2, 3, 4}));
  ASSERT_TRUE(table_->begin_verify(*verify));
  EXPECT_FALSE(table_->finish_verify(*verify));
  EXPECT_FALSE(table_->commit_verify(a, {0}));
  run(verify->packed);
  EXPECT_EQ(table_->frontier(a), 2);
  ASSERT_TRUE(table_->finish_verify(*verify));
  EXPECT_FALSE(table_->commit_verify(a, {0, 2}));
  EXPECT_EQ(table_->frontier(a), 2);
  ASSERT_TRUE(table_->commit_verify(a, {0, 1}));
  EXPECT_EQ(table_->frontier(a), 4);
  ASSERT_TRUE(table_->abandon_verify(b));
  EXPECT_EQ(table_->frontier(b), 1);
  const auto next = table_->pack_verify({{b, {4}}});
  ASSERT_TRUE(next.ok());
  EXPECT_EQ(next->packed.positions, (std::vector<int64_t>{1}));
}

TEST_F(SessionTableTest, PackVerifyRefusesMalformedOwners) {
  const auto a = *table_->open();
  const auto b = *table_->open();
  ASSERT_TRUE(table_->pack_verify({{a, {1}}, {b, {2, 3}}}).ok());
  const std::vector<batching::Token> too_many(17, 1);
  for (const auto& [owners, error] :
       std::vector<std::pair<std::vector<util::VerifySequence>, Error>>{
           {{{99, {1}}}, Error::InvalidArgument},
           {{{a, {1}}, {a, {2}}}, Error::InvalidArgument},
           {{{a, {}}}, Error::InvalidArgument},
           {{{a, too_many}}, Error::OutOfResources},
           {{{b, {1, kVocab}}}, Error::InvalidArgument},
           {{{b, {kVocab + 3}}}, Error::InvalidArgument},
       }) {
    const auto packed = table_->pack_verify(owners);
    ASSERT_FALSE(packed.ok());
    EXPECT_EQ(packed.error(), error);
  }
}

TEST_F(SessionTableTest, AbandonVerifyRestoresAnEmptyLiveSequence) {
  const auto sid = *table_->open();
  const auto verify = table_->pack_verify({{sid, {1, 2}}});
  ASSERT_TRUE(verify.ok());
  ASSERT_TRUE(table_->begin_verify(*verify));
  run(verify->packed);
  EXPECT_EQ(table_->frontier(sid), 0);
  ASSERT_TRUE(table_->abandon_verify(sid));
  EXPECT_EQ(table_->frontier(sid), 0);
  const auto retried = table_->pack_verify({{sid, {3}}});
  ASSERT_TRUE(retried.ok());
  EXPECT_EQ(retried->packed.seq_ids.front(), verify->packed.seq_ids.front());
  ASSERT_TRUE(table_->begin_verify(*retried));
  run(retried->packed);
  ASSERT_TRUE(table_->finish_verify(*retried));
  ASSERT_TRUE(table_->commit_verify(sid, {0}));
  EXPECT_EQ(table_->frontier(sid), 1);
}

// A session whose verify is pending is refused for packing and cloning until
// the verify ends.
TEST_F(SessionTableTest, RefusesPackAndCloneWhileAVerifyIsPending) {
  const auto sid = *table_->open();
  const auto initial = table_->pack({{input(sid, {1, 2}, 0)}});
  ASSERT_TRUE(initial.ok());
  run(*initial);
  const auto verify = table_->pack_verify({{sid, {3, 4}}});
  ASSERT_TRUE(verify.ok());
  ASSERT_TRUE(table_->begin_verify(*verify));
  EXPECT_FALSE(table_->pack({{input(sid, {3}, 2)}}).ok());
  EXPECT_FALSE(table_->clone(sid, 2).has_value());
  ASSERT_TRUE(table_->abandon_verify(sid));
  EXPECT_TRUE(table_->clone(sid, 2).has_value());
  EXPECT_TRUE(table_->pack({{input(sid, {3}, 2)}}).ok());
}

TEST_F(SessionTableTest, RefusesOverlapsRestartsAndOverruns) {
  const auto a = *table_->open();
  batching::BatchInput first;
  first.inputs = {input(a, {1, 2, 3}, 0)};
  const auto step = table_->pack(first);
  ASSERT_EQ(step.error(), Error::Ok);
  run(*step);

  batching::BatchInput overlap;
  overlap.inputs = {input(a, {4}, 3), input(a, {5}, 2)};
  EXPECT_EQ(table_->pack(overlap).error(), Error::InvalidArgument);
  batching::BatchInput restart;
  restart.inputs = {input(a, {4}, 0)};
  EXPECT_EQ(table_->pack(restart).error(), Error::InvalidArgument);
  batching::BatchInput overrun;
  overrun.inputs = {input(a, std::vector<batching::Token>(14, 1), 3)};
  EXPECT_EQ(table_->pack(overrun).error(), Error::OutOfResources);
  batching::BatchInput unknown;
  unknown.inputs = {input(a + 100, {4}, 0)};
  EXPECT_EQ(table_->pack(unknown).error(), Error::InvalidArgument);
}

TEST_F(SessionTableTest, SessionsAreBoundedAndIdsNeverReused) {
  const auto a = *table_->open();
  const auto b = *table_->open();
  const auto c = *table_->open();
  EXPECT_FALSE(table_->open().has_value());
  table_->close(b);
  const auto d = *table_->open();
  EXPECT_NE(d, b);
  EXPECT_EQ(table_->size(), 3u);
  (void)a;
  (void)c;
}

TEST_F(SessionTableTest, CloneSharesTheSourcePrefix) {
  const auto a = *table_->open();
  batching::BatchInput batch;
  batch.inputs = {input(a, {1, 2, 3, 4}, 0)};
  const auto step = table_->pack(batch);
  ASSERT_EQ(step.error(), Error::Ok);
  run(*step);

  const auto c = table_->clone(a, 3);
  ASSERT_TRUE(c.has_value());
  EXPECT_FALSE(table_->clone(a, 5).has_value()); // past the source
  batching::BatchInput next;
  next.inputs = {input(*c, {8}, 3)};
  const auto cloned = table_->pack(next);
  ASSERT_EQ(cloned.error(), Error::Ok);
  EXPECT_EQ(cloned->positions, std::vector<std::int64_t>({3}));
}

TEST_F(SessionTableTest, SamplesEachSessionsRowWithItsOwnPolicy) {
  const auto a = *table_->open();
  const auto b = *table_->open();
  batching::SamplingParams greedy;
  greedy.temperature = 0.0f;
  table_->set_sampling(a, greedy, 0);
  std::vector<float> values(2 * kVocab, 0.0f);
  values[3] = 5.0f; // row 0 peaks at 3
  values[kVocab + 6] = 5.0f; // row 1 peaks at 6
  auto logits = make_tensor_ptr({2, kVocab}, values);
  EXPECT_EQ(table_->sample(a, *logits, 1), 6u);
  EXPECT_EQ(table_->sample(a, *logits, 0), 3u);
  // No policy yet, and no such row.
  EXPECT_FALSE(table_->sample(b, *logits, 0).has_value());
  EXPECT_FALSE(table_->sample(a, *logits, 2).has_value());
}

TEST_F(SessionTableTest, DeviceRowsCarryThePolicyAndTheHostsCoins) {
  const auto a = *table_->open();
  const auto b = *table_->open();
  const auto c = *table_->open();
  EXPECT_FALSE(table_->device_sampling(a).has_value());
  batching::SamplingParams stochastic;
  stochastic.temperature = 0.7f;
  stochastic.top_p = 0.9f;
  stochastic.top_k = 5;
  table_->set_sampling(a, stochastic, 42);
  table_->set_sampling(b, stochastic, 42);
  batching::SamplingParams greedy;
  table_->set_sampling(c, greedy, 42);
  EXPECT_FALSE(table_->greedy(a));
  EXPECT_TRUE(table_->greedy(c));

  // Sampler's xorshift from the same seed: the host draws these coins.
  std::uint64_t state = 42;
  auto coin = [&state]() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    const auto bits =
        static_cast<std::uint32_t>((state * 0x2545F4914F6CDD1Dull) >> 32);
    return static_cast<float>(bits >> 8) / 16777216.0f;
  };
  for (int step = 0; step < 4; ++step) {
    const auto row = table_->device_sampling(a);
    ASSERT_TRUE(row.has_value());
    EXPECT_FLOAT_EQ(row->temperature, 0.7f);
    EXPECT_FLOAT_EQ(row->top_p, 0.9f);
    EXPECT_FLOAT_EQ(row->top_k, 5.0f);
    EXPECT_EQ(row->coin, coin()) << step;
    // One seed, one sequence of coins, whatever else runs.
    EXPECT_EQ(table_->device_sampling(b)->coin, row->coin) << step;
    // A greedy row draws none.
    EXPECT_EQ(table_->device_sampling(c)->coin, 0.0f);
    EXPECT_EQ(table_->device_sampling(c)->temperature, 0.0f);
  }
}

TEST_F(SessionTableTest, PositionalDrawsDependOnlyOnSeedAndPosition) {
  auto cells = make_cells();
  util::SessionTable positional(
      *cells, 3, 16, kVocab, util::SamplingDraws::kPositional);
  batching::SamplingParams stochastic;
  stochastic.temperature = 1.0f;
  std::vector<batching::SessionId> sids;
  for (const std::uint64_t seed : {7, 7, 8}) {
    sids.push_back(*positional.open());
    positional.set_sampling(sids.back(), stochastic, seed);
  }
  constexpr int kPositions = 32;
  std::vector<batching::Token> forward(kPositions), backward(kPositions),
      other(kPositions);
  for (int p = 0; p < kPositions; ++p) {
    forward[p] = *draw_uniform(positional, sids[0], p);
  }
  // Another order, interleaved with another seed's draws.
  for (int p = kPositions - 1; p >= 0; --p) {
    other[p] = *draw_uniform(positional, sids[2], p);
    backward[p] = *draw_uniform(positional, sids[1], p);
  }
  EXPECT_EQ(backward, forward);
  EXPECT_NE(other, forward);
  EXPECT_FALSE(draw_uniform(positional, sids[0], std::nullopt).has_value());

  // Control: sequential draws follow the order of the calls.
  const auto a = *table_->open();
  const auto b = *table_->open();
  table_->set_sampling(a, stochastic, 7);
  table_->set_sampling(b, stochastic, 7);
  std::vector<batching::Token> in_order(kPositions), reversed(kPositions);
  for (int p = 0; p < kPositions; ++p) {
    in_order[p] = *draw_uniform(*table_, a, p);
  }
  for (int p = kPositions - 1; p >= 0; --p) {
    reversed[p] = *draw_uniform(*table_, b, p);
  }
  EXPECT_NE(reversed, in_order);
}

TEST_F(SessionTableTest, PositionalDeviceCoinsMatchTheHostsDraws) {
  auto cells = make_cells();
  util::SessionTable positional(
      *cells, 3, 16, kVocab, util::SamplingDraws::kPositional);
  batching::SamplingParams stochastic;
  stochastic.temperature = 1.0f;
  const auto host = *positional.open();
  const auto device = *positional.open();
  const auto greedy = *positional.open();
  positional.set_sampling(host, stochastic, 42);
  positional.set_sampling(device, stochastic, 42);
  positional.set_sampling(greedy, batching::SamplingParams{}, 42);
  for (int p = 63; p >= 0; --p) {
    const auto row = positional.device_sampling(device, p);
    ASSERT_TRUE(row.has_value());
    EXPECT_EQ(
        *draw_uniform(positional, host, p),
        static_cast<batching::Token>(row->coin * kVocab))
        << p;
    EXPECT_EQ(positional.device_sampling(device, p)->coin, row->coin);
    EXPECT_EQ(positional.device_sampling(greedy, p)->coin, 0.0f);
  }
  EXPECT_FALSE(positional.device_sampling(device).has_value());
}

TEST(SelectRowsTest, KeepsOnlyTheSlicesWantedRows) {
  util::PackedStep step;
  step.logit_indices = {2, -1, 5, 9};
  auto rows = util::select_rows(step, 0, 6);
  EXPECT_EQ(rows.selector, std::vector<std::int64_t>({2, 5}));
  EXPECT_EQ(rows.inputs, std::vector<std::size_t>({0, 2}));
  rows = util::select_rows(step, 6, 4);
  EXPECT_EQ(rows.selector, std::vector<std::int64_t>({3}));
  EXPECT_EQ(rows.inputs, std::vector<std::size_t>({3}));
  // Nothing wanted: the last token still runs, and nothing reads it.
  rows = util::select_rows(step, 10, 3);
  EXPECT_EQ(rows.selector, std::vector<std::int64_t>({2}));
  EXPECT_TRUE(rows.inputs.empty());
}

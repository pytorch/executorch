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

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <tuple>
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

// Top-k on the logits (0: all), then the shortest head of their
// renormalized distribution whose mass reaches top_p, then the temperature
// over it.
std::vector<double> top_k_then_top_p_reference(
    const std::vector<float>& logits,
    float temperature,
    int top_k,
    double top_p) {
  std::vector<int> order(logits.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return logits[a] > logits[b];
  });
  if (top_k > 0) {
    order.resize(top_k);
  }
  double total = 0.0;
  for (const int v : order) {
    total += std::exp(logits[v]);
  }
  std::vector<int> kept;
  double mass = 0.0;
  for (const int v : order) {
    if (mass >= top_p * total) {
      break;
    }
    mass += std::exp(logits[v]);
    kept.push_back(v);
  }
  std::vector<double> p(logits.size(), 0.0);
  double norm = 0.0;
  for (const int v : kept) {
    p[v] = std::exp(logits[v] / temperature);
    norm += p[v];
  }
  for (double& v : p) {
    v /= norm;
  }
  return p;
}

// Over many positions, kTopKThenTopP draws follow the reference chain at
// temperature 1.0 and 0.8 within five binomial standard deviations per
// token, with no cuts too. With top_k 5 and top_p 0.8 both cuts bind, and
// Sampler's cuts, top-k alone, fall outside.
TEST_F(SessionTableTest, TopKThenTopPDrawsFollowTheReferenceChain) {
  const std::vector<float> logits{
      3.0f, -1.0f, 4.0f, 2.0f, 0.0f, 3.2f, 1.0f, 2.5f};
  constexpr int kDraws = 20000;
  for (const auto& [temperature, top_k, top_p] :
       std::vector<std::tuple<float, int, float>>{
           {1.0f, 5, 0.8f},
           {0.8f, 5, 0.8f},
           {0.8f, 0, 0.8f},
           {1.0f, 0, 1.0f},
           {0.8f, 0, 1.0f}}) {
    SCOPED_TRACE(
        ::testing::Message() << "temperature " << temperature << " top_k "
                             << top_k << " top_p " << top_p);
    const std::vector<double> want =
        top_k_then_top_p_reference(logits, temperature, top_k, top_p);
    for (const auto cuts :
         {util::SamplingCuts::kTopKThenTopP, util::SamplingCuts::kSampler}) {
      if (top_k == 0 && cuts == util::SamplingCuts::kSampler) {
        continue;
      }
      auto cells = make_cells();
      util::SessionTable table(
          *cells, 1, 16, kVocab, util::SamplingDraws::kPositional, cuts);
      const auto sid = *table.open();
      batching::SamplingParams params;
      params.temperature = temperature;
      params.top_k = top_k;
      params.top_p = top_p;
      table.set_sampling(sid, params, 3);
      std::vector<double> counts(kVocab, 0.0);
      for (int p = 0; p < kDraws; ++p) {
        auto row = make_tensor_ptr({1, kVocab}, logits);
        ++counts[*table.sample(sid, *row, 0, p)];
      }
      bool within = true;
      for (int v = 0; v < kVocab; ++v) {
        const double mean = kDraws * want[v];
        within = within &&
            std::abs(counts[v] - mean) <= 5 * std::sqrt(mean * (1 - want[v]));
      }
      EXPECT_EQ(within, cuts == util::SamplingCuts::kTopKThenTopP);
      if (cuts == util::SamplingCuts::kTopKThenTopP) {
        EXPECT_FALSE(table.device_sampling(sid, 0).has_value());
      }
    }
  }
}

// The kTopKThenTopP draw at `coin` with top_p alone and no pruning: every
// token sorted by logit, ties toward the lower index as the table breaks
// them, then the shortest head whose temperature-1 mass reaches top_p.
batching::Token exact_top_p_draw(
    const std::vector<float>& logits,
    const batching::SamplingParams& params,
    float coin) {
  const float max = *std::max_element(logits.begin(), logits.end());
  double total = 0.0;
  for (const float logit : logits) {
    total += std::exp(static_cast<double>(logit - max));
  }
  std::vector<std::pair<float, batching::Token>> sorted;
  // A reference draw over a test-sized row.
  // @lint-ignore CLANGTIDY performance-inefficient-vector-operation
  for (size_t v = 0; v < logits.size(); ++v) {
    sorted.emplace_back(logits[v], static_cast<batching::Token>(v));
  }
  std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  });
  double mass = 0.0;
  size_t keep = 0;
  while (keep < sorted.size() && mass < params.top_p * total) {
    mass += std::exp(static_cast<double>(sorted[keep++].first - max));
  }
  sorted.resize(std::max<size_t>(keep, 1));
  std::vector<float> weights;
  double sum = 0.0;
  for (const auto& [logit, token] : sorted) {
    weights.push_back(static_cast<float>(
        std::exp(static_cast<double>(logit - max) / params.temperature)));
    sum += weights.back();
  }
  double cdf = 0.0;
  for (size_t i = 0; i < sorted.size(); ++i) {
    cdf += weights[i];
    if (static_cast<double>(coin) * sum < cdf) {
      return sorted[i].second;
    }
  }
  return sorted.back().second;
}

// Top-p alone draws, for the same seed and coin, the token an unpruned exact
// draw does: near-flat, tied and peaked rows, top_p from far below 1 / vocab
// to nearly 1. Ties break toward the lower index on both sides, so they
// agree there too; float weights could flip only a coin within rounding of
// a boundary, which none of these is. The coins come from the device rows
// of a Sampler-cut table on the same seed, which draw the same coins.
TEST_F(SessionTableTest, TopPAloneDrawsMatchAnUnprunedExactDraw) {
  constexpr int kRowVocab = 64;
  constexpr std::uint64_t kSeed = 11;
  auto cells = make_cells();
  util::SessionTable table(
      *cells,
      1,
      16,
      kRowVocab,
      util::SamplingDraws::kPositional,
      util::SamplingCuts::kTopKThenTopP);
  auto coin_cells = make_cells();
  util::SessionTable coins(
      *coin_cells, 1, 16, kRowVocab, util::SamplingDraws::kPositional);
  const auto sid = *table.open();
  const auto coin_sid = *coins.open();
  // Fixed rows, seed and positions, so fixed coins: every run draws the same
  // tokens, and no boundary case can make the test flaky.
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_int_distribution<int> level(0, 2);
  std::vector<std::vector<float>> rows{std::vector<float>(kRowVocab, 0.0f)};
  for (int r = 0; r < 3; ++r) {
    std::vector<float> flat(kRowVocab), tied(kRowVocab), peaked(kRowVocab);
    for (int v = 0; v < kRowVocab; ++v) {
      flat[v] = 1e-4f * normal(rng);
      tied[v] = 0.5f * static_cast<float>(level(rng));
      peaked[v] = 3.0f * normal(rng);
    }
    rows.push_back(flat);
    rows.push_back(tied);
    rows.push_back(peaked);
  }
  int draws = 0;
  for (const float top_p :
       {1e-6f,
        0.5f / kRowVocab,
        1.0f / kRowVocab,
        0.01f,
        0.3f,
        0.9f,
        0.99f,
        0.999999f}) {
    for (const float temperature : {0.8f, 1.0f}) {
      batching::SamplingParams params;
      params.temperature = temperature;
      params.top_p = top_p;
      table.set_sampling(sid, params, kSeed);
      coins.set_sampling(coin_sid, params, kSeed);
      for (size_t r = 0; r < rows.size(); ++r) {
        for (int p = 0; p < 50; ++p) {
          const float coin = coins.device_sampling(coin_sid, p)->coin;
          const auto want = exact_top_p_draw(rows[r], params, coin);
          for (int again = 0; again < 2; ++again) {
            auto row = make_tensor_ptr({1, kRowVocab}, rows[r]);
            ASSERT_EQ(table.sample(sid, *row, 0, p), want)
                << "row " << r << " top_p " << top_p << " temperature "
                << temperature << " position " << p;
          }
          ++draws;
        }
      }
    }
  }
  EXPECT_EQ(draws, 8000);
}

// A near-flat row with top_p below 1 / vocab draws one of its most likely
// tokens, never the least likely one.
TEST_F(SessionTableTest, TopPBelowOneOverVocabKeepsTheMostLikelyToken) {
  auto cells = make_cells();
  util::SessionTable table(
      *cells,
      1,
      16,
      3,
      util::SamplingDraws::kPositional,
      util::SamplingCuts::kTopKThenTopP);
  const auto sid = *table.open();
  batching::SamplingParams params;
  params.temperature = 1.0f;
  params.top_p = 0.1f;
  table.set_sampling(sid, params, 3);
  for (int p = 0; p < 1000; ++p) {
    auto row = make_tensor_ptr({1, 3}, std::vector<float>{0.0f, 0.1f, 0.1f});
    const auto token = table.sample(sid, *row, 0, p);
    ASSERT_TRUE(token == 1 || token == 2) << p;
  }
}

// Token 7 alone holds about 13% of this row, past top_p 0.05, so every draw
// is token 7.
TEST_F(SessionTableTest, ANarrowNucleusDrawsItsOneToken) {
  auto cells = make_cells();
  util::SessionTable table(
      *cells,
      1,
      16,
      kVocab,
      util::SamplingDraws::kPositional,
      util::SamplingCuts::kTopKThenTopP);
  const auto sid = *table.open();
  batching::SamplingParams params;
  params.temperature = 0.01f;
  params.top_p = 0.05f;
  table.set_sampling(sid, params, 3);
  for (int p = 0; p < 200; ++p) {
    auto row = make_tensor_ptr(
        {1, kVocab},
        std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.01f});
    ASSERT_EQ(table.sample(sid, *row, 0, p), 7) << p;
  }
}

// A full sort's top-p draw, as kTopKThenTopP first drew it; `early` cuts one
// token before the one that reaches top_p, for a control.
batching::Token full_sort_draw(
    const std::vector<float>& logits,
    const batching::SamplingParams& params,
    float coin,
    bool early = false) {
  const int vocab = static_cast<int>(logits.size());
  const float max = *std::max_element(logits.begin(), logits.end());
  if (!(params.top_p > 0.0f && params.top_p < 1.0f)) {
    double total = 0.0;
    for (const float logit : logits) {
      total += std::exp((logit - max) / params.temperature);
    }
    double cdf = 0.0;
    for (int v = 0; v < vocab; ++v) {
      cdf += std::exp((logits[v] - max) / params.temperature);
      if (static_cast<double>(coin) * total < cdf) {
        return v;
      }
    }
    return vocab - 1;
  }
  double total = 0.0;
  for (const float logit : logits) {
    total += std::exp(static_cast<double>(logit - max));
  }
  const double floor = std::min(
      static_cast<double>(max),
      max + std::log(total * (1.0 - params.top_p) / (vocab - 1)));
  std::vector<std::pair<float, batching::Token>> kept;
  for (int v = 0; v < vocab; ++v) {
    if (logits[v] >= floor) {
      kept.emplace_back(logits[v], v);
    }
  }
  std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  });
  double mass = 0.0;
  size_t keep = 0;
  while (keep < kept.size() && mass < params.top_p * total) {
    mass += std::exp(static_cast<double>(kept[keep++].first - max));
  }
  kept.resize(std::max<size_t>(early && keep > 1 ? keep - 1 : keep, 1));
  double weights = 0.0;
  for (auto& [logit, token] : kept) {
    logit = static_cast<float>(
        std::exp(static_cast<double>(logit - max) / params.temperature));
    weights += logit;
  }
  double cdf = 0.0;
  for (const auto& [weight, token] : kept) {
    cdf += weight;
    if (static_cast<double>(coin) * weights < cdf) {
      return token;
    }
  }
  return kept.back().second;
}

// Top-p alone, and no cuts, draw the tokens an exact full sort draws, over
// rows of several spreads, temperatures, top_p values and coins, except at
// near-ties of the float weights: at most 1 in 200. The control, a cut one
// token early, differs more often.
TEST(SamplingCutsTest, TopPAloneDrawsMatchAFullSortButForNearTies) {
  constexpr int kRowVocab = 8000;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  util::SamplingScratch scratch;
  int draws = 0, differs = 0, early_differs = 0;
  for (const float spread : {1.0f, 2.0f, 4.0f}) {
    for (int row = 0; row < 4; ++row) {
      std::normal_distribution<float> normal(0.0f, spread);
      std::vector<float> logits(kRowVocab);
      for (float& logit : logits) {
        logit = normal(rng);
      }
      logits[row * 97] += 4.0f * row;
      for (const float temperature : {0.8f, 1.0f}) {
        for (const float top_p : {0.5f, 0.9f, 0.95f, 0.99f, 1.0f}) {
          batching::SamplingParams params;
          params.temperature = temperature;
          params.top_p = top_p;
          for (int c = 0; c < 8; ++c) {
            const float coin = uniform(rng);
            const auto want = full_sort_draw(logits, params, coin);
            differs +=
                util::draw_top_k_then_top_p(
                    logits.data(), kRowVocab, params, coin, scratch) != want;
            ++draws;
            early_differs += full_sort_draw(logits, params, coin, true) != want;
          }
        }
      }
    }
  }
  EXPECT_EQ(draws, 960);
  EXPECT_LE(differs, draws / 200);
  EXPECT_GT(early_differs, differs);
}

// Rows the exact path handles a particular way draw the same here: -inf
// logits are never drawn, a NaN or a fully masked row draws what the exact
// path draws, and tiny temperatures draw the most likely token.
TEST(SamplingCutsTest, EdgeRowsDrawAsTheExactPath) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::vector<float> base{
      1.0f, 3.0f, -2.0f, 0.5f, 2.0f, -1.0f, 2.5f, 0.0f};
  util::SamplingScratch scratch;
  std::vector<batching::SamplingParams> policies;
  for (const auto& [top_k, top_p] :
       std::vector<std::pair<int, float>>{{0, 1.0f}, {0, 0.9f}, {4, 0.9f}}) {
    batching::SamplingParams params;
    params.temperature = 1.0f;
    params.top_k = top_k;
    params.top_p = top_p;
    policies.push_back(params);
  }
  for (const auto& params : policies) {
    SCOPED_TRACE(
        ::testing::Message()
        << "top_k " << params.top_k << " top_p " << params.top_p);
    for (int c = 0; c < 64; ++c) {
      const float coin = (c + 0.5f) / 64;
      std::vector<float> masked = base;
      masked[1] = masked[4] = -kInf;
      const auto token = util::draw_top_k_then_top_p(
          masked.data(), kVocab, params, coin, scratch);
      EXPECT_TRUE(token != 1 && token != 4) << coin;
      if (params.top_k > 0) {
        continue;
      }
      std::vector<float> nan = base;
      nan[5] = std::numeric_limits<float>::quiet_NaN();
      EXPECT_EQ(
          util::draw_top_k_then_top_p(
              nan.data(), kVocab, params, coin, scratch),
          full_sort_draw(nan, params, coin));
      std::vector<float> all_masked(kVocab, -kInf);
      EXPECT_EQ(
          util::draw_top_k_then_top_p(
              all_masked.data(), kVocab, params, coin, scratch),
          full_sort_draw(all_masked, params, coin));
    }
  }
  for (const float temperature : {1e-3f, 1e-6f}) {
    for (auto params : policies) {
      params.temperature = temperature;
      for (const float coin : {0.0f, 0.5f, 0.999f}) {
        EXPECT_EQ(
            util::draw_top_k_then_top_p(
                base.data(), kVocab, params, coin, scratch),
            1)
            << temperature;
      }
    }
  }
}

// At temperature 0 a draw is the greedy path's token, whatever the cuts and
// the coin, the first of tied highest logits included.
TEST_F(SessionTableTest, ZeroTemperatureDrawsTheGreedyToken) {
  constexpr int kRowVocab = 16;
  auto cells = make_cells();
  util::SessionTable greedy(*cells, 1, 16, kRowVocab);
  const auto sid = *greedy.open();
  greedy.set_sampling(sid, batching::SamplingParams{}, 1);
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> level(0, 3);
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  util::SamplingScratch scratch;
  int ties = 0;
  for (int row = 0; row < 200; ++row) {
    std::vector<float> logits(kRowVocab);
    for (float& logit : logits) {
      logit = static_cast<float>(level(rng));
    }
    ties += std::count(logits.begin(), logits.end(), 3.0f) > 1;
    auto tensor = make_tensor_ptr({1, kRowVocab}, logits);
    const auto want = *greedy.sample(sid, *tensor, 0);
    for (const auto& [top_k, top_p] :
         std::vector<std::pair<int, float>>{{0, 1.0f}, {4, 0.9f}, {0, 0.5f}}) {
      batching::SamplingParams params;
      params.top_k = top_k;
      params.top_p = top_p;
      EXPECT_EQ(
          util::draw_top_k_then_top_p(
              logits.data(), kRowVocab, params, uniform(rng), scratch),
          want)
          << "row " << row << " top_k " << top_k << " top_p " << top_p;
    }
  }
  EXPECT_GT(ties, 100);
}

// The first token holds exactly top_p's share of this row, so the nucleus
// is that token alone, as the exact path cuts it, whatever the coin.
TEST(SamplingCutsTest, ACutAtExactlyTopPKeepsTheExactNucleus) {
  const std::vector<float> logits{0.0f, -0.510825634f, -100.0f};
  batching::SamplingParams params;
  params.temperature = 1.0f;
  params.top_p = 0.625f;
  util::SamplingScratch scratch;
  EXPECT_EQ(
      util::draw_top_k_then_top_p(logits.data(), 3, params, 0.8f, scratch), 0);
  for (int c = 0; c < 1000; ++c) {
    const float coin = static_cast<float>(c) / 1000.0f;
    ASSERT_EQ(
        util::draw_top_k_then_top_p(logits.data(), 3, params, coin, scratch), 0)
        << coin;
  }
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

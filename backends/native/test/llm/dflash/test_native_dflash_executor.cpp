// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// The batching API is ET_EXPERIMENTAL (deprecated-as-experimental); this
// file tests it.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/backends/native/llm/dflash/NativeDFlashExecutor.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <executorch/backends/native/llm/batching/native_embedding_prefill.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/extension/llm/batching/test/script_constraint.h>
#include <executorch/runtime/platform/log.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

// The tests use the experimental API they test, as cache_test.cpp does.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

// cppcheck-suppress-begin syntaxError
namespace {

namespace batching = executorch::extension::llm::batching;
using batching::Token;

bool on_gpu() {
  const char* device = std::getenv("ET_NATIVE_DFLASH_DEVICE");
  return device != nullptr && std::string(device) == "gpu";
}

std::unique_ptr<ptn::EngineHost> make_host() {
  return ptn::GgmlEngineHost::create(ptn::GgmlEngineOptions{
      .device = on_gpu() ? ptn::GgmlDevice::Gpu : ptn::GgmlDevice::Cpu});
}

// The test engine host, refusing its first `refusals` rows buffers.
class RowsBufferRefusingHost final : public ptn::EngineHost {
 public:
  explicit RowsBufferRefusingHost(int refusals)
      : inner_(make_host()), refusals_(refusals) {}

  const std::string& name() const override {
    return inner_->name();
  }
  const std::string& device_name() const override {
    return inner_->device_name();
  }
  ptn::ScalarType default_kv_dtype() const override {
    return inner_->default_kv_dtype();
  }
  std::unique_ptr<ptn::EngineContext> create_context(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package) override {
    return inner_->create_context(std::move(program), std::move(package));
  }
  std::unique_ptr<ptn::EngineContext> create_context_with_options(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& options) override {
    return inner_->create_context_with_options(
        std::move(program), std::move(package), options);
  }
  void validate_execution_policy(
      const ptn::EngineExecutionPolicy& policy,
      std::optional<ptn::ScalarType> kv_dtype) const override {
    inner_->validate_execution_policy(policy, kv_dtype);
  }
  std::unique_ptr<ptn::EngineContext> create_context_with_policy(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& bindings,
      const ptn::EngineExecutionPolicy& policy) override {
    return inner_->create_context_with_policy(
        std::move(program), std::move(package), bindings, policy);
  }
  std::shared_ptr<ptn::RowsBuffer> create_rows_buffer(
      ptn::ScalarType dtype,
      int64_t rows,
      int64_t row_elements) override {
    if (refusals_-- > 0) {
      throw std::runtime_error("this rows buffer is refused");
    }
    return inner_->create_rows_buffer(dtype, rows, row_elements);
  }
  void copy_rows(
      const ptn::RowsBuffer& from,
      ptn::RowRange rows,
      ptn::RowsBuffer& to,
      int64_t first_row) override {
    inner_->copy_rows(from, rows, to, first_row);
  }
  std::unique_ptr<ptn::EngineContext> create_context_sharing_constants(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& options,
      ptn::SharedConstantCandidates candidates) override {
    return inner_->create_context_sharing_constants(
        std::move(program), std::move(package), options, std::move(candidates));
  }
  std::unique_ptr<ptn::EngineContext>
  create_context_sharing_constants_with_policy(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& options,
      ptn::SharedConstantCandidates candidates,
      const ptn::EngineExecutionPolicy& policy) override {
    return inner_->create_context_sharing_constants_with_policy(
        std::move(program),
        std::move(package),
        options,
        std::move(candidates),
        policy);
  }

 private:
  std::unique_ptr<ptn::EngineHost> inner_;
  int refusals_;
};

std::vector<Token> tokens(int count, int seed) {
  std::vector<Token> out;
  out.reserve(count);
  for (int i = 0; i < count; ++i) {
    out.push_back(static_cast<Token>(7 * i + 3 + 11 * seed));
  }
  return out;
}

// One generation: its prompt, then `steps` decodes, under `sampling`.
struct Generation {
  std::vector<Token> prompt;
  int steps = 0;
  batching::SamplingParams sampling = {};
  uint64_t seed = 0;
};

// What a run of generations produced: each one's tokens, and how many
// outputs carried more than one token, by generation.
struct Generated {
  std::vector<std::vector<Token>> tokens;
  std::vector<int> bursts;
};

batching::Input input(
    batching::SessionId sid,
    std::vector<Token> tokens,
    batching::Position position) {
  batching::Input in;
  in.sid = sid;
  in.size = tokens.size();
  in.offset = 0;
  in.payload = std::make_shared<const std::vector<Token>>(std::move(tokens));
  in.position = position;
  in.produce_output = true;
  return in;
}

// Runs `sessions[i]` through generations[i] concurrently: one batch of all
// prompts, then batches of every unfinished session's next token, until each
// has `steps` tokens past its first. A prompt with a `prepared[i]` is sent as
// that prepared input instead of its tokens.
Generated generate(
    batching::Executor& executor,
    const std::vector<batching::SessionId>& sessions,
    const std::vector<Generation>& generations,
    const std::vector<batching::Position>& starts = {},
    const std::vector<batching::PreparedInputPtr>& prepared = {}) {
  Generated out;
  out.tokens.resize(generations.size());
  out.bursts.assign(generations.size(), 0);
  for (size_t i = 0; i < sessions.size(); ++i) {
    executor.set_sampling(
        sessions[i], generations[i].sampling, generations[i].seed);
  }
  const auto start = [&](size_t i) { return starts.empty() ? 0 : starts[i]; };
  bool first = true;
  while (true) {
    batching::BatchInput batch;
    std::vector<size_t> owners;
    for (size_t i = 0; i < generations.size(); ++i) {
      const auto& generated = out.tokens[i];
      if (first) {
        batch.inputs.push_back(
            input(sessions[i], generations[i].prompt, start(i)));
        if (i < prepared.size() && prepared[i]) {
          batch.inputs.back().payload = prepared[i];
        }
      } else if (
          generated.size() <= static_cast<size_t>(generations[i].steps)) {
        batch.inputs.push_back(input(
            sessions[i],
            {generated.back()},
            start(i) +
                static_cast<batching::Position>(
                    generations[i].prompt.size() + generated.size() - 1)));
      } else {
        continue;
      }
      owners.push_back(i);
    }
    if (batch.inputs.empty()) {
      return out;
    }
    first = false;
    batching::BatchOutput result;
    const bool ok = executor.execute(batch, result);
    EXPECT_TRUE(ok);
    if (!ok) {
      return out;
    }
    for (size_t j = 0; j < owners.size(); ++j) {
      const auto& output = result.outputs.at(j);
      EXPECT_TRUE(output.has_value());
      if (!output) {
        return out;
      }
      auto& generated = out.tokens[owners[j]];
      const size_t want = generations[owners[j]].steps + 1;
      out.bursts[owners[j]] += output->tokens.size() > 1 ? 1 : 0;
      for (const Token token : output->tokens) {
        if (generated.size() < want) {
          generated.push_back(token);
        }
      }
    }
  }
}

class NativeDFlashExecutorTest : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
    const char* root = std::getenv("ET_NATIVE_DFLASH_FIXTURES");
    if (root == nullptr) {
      GTEST_SKIP() << "ET_NATIVE_DFLASH_FIXTURES is unset; it names the "
                      "directory export_dflash_fixtures.py writes";
    }
    root_ = root;
    ptn::register_ggml_cache_builders();
  }

  std::string path(const std::string& name) const {
    return root_ + "/" + name + ".ptn";
  }

  ptn::NativeExecutorConfig base(const std::string& name = "target") const {
    return {
        .model_path = path(name),
        .make_host = make_host,
        .cache_backend_id = ptn::kGgmlCacheBackendId,
        .max_sessions = 4,
        .max_session_tokens = 128};
  }

  ptn::NativeDFlashExecutorConfig config(
      const std::string& draft,
      const std::string& target = "target") const {
    return {
        .target = base(target),
        .draft_path = path(draft),
        .require_shared_constants = true};
  }

  std::unique_ptr<ptn::NativeExecutor> target_only(
      const std::string& name = "target") const {
    auto created = ptn::NativeExecutor::create(base(name));
    EXPECT_TRUE(created.ok());
    auto executor = std::move(created.get());
    EXPECT_TRUE(executor->initialize());
    return executor;
  }

  static std::unique_ptr<ptn::NativeDFlashExecutor> make_spec(
      ptn::NativeDFlashExecutorConfig cfg) {
    auto spec = ptn::create_native_dflash_executor(std::move(cfg));
    EXPECT_TRUE(spec->initialize());
    return spec;
  }

  // The check a pairing fails, at creation or initialization; empty if it
  // pairs.
  static std::string refusal(ptn::NativeDFlashExecutorConfig cfg) {
    try {
      ptn::create_native_dflash_executor(std::move(cfg))->initialize();
    } catch (const ptn::NativeDFlashPairingError& error) {
      return error.check();
    }
    return "";
  }

  static std::vector<batching::SessionId> open(
      batching::Executor& executor,
      size_t count) {
    std::vector<batching::SessionId> sessions;
    for (size_t i = 0; i < count; ++i) {
      const auto sid = executor.open_session();
      EXPECT_TRUE(sid.has_value());
      executor.set_sampling(sid.value_or(0), {}, 0);
      sessions.push_back(sid.value_or(0));
    }
    return sessions;
  }

  // Generations run alone, then concurrently, by `executor`.
  static std::vector<Generated> alone_and_together(
      batching::Executor& executor,
      const std::vector<Generation>& generations) {
    std::vector<Generated> out;
    Generated alone;
    for (const Generation& generation : generations) {
      const auto sessions = open(executor, 1);
      const Generated one = generate(executor, sessions, {generation});
      alone.tokens.push_back(one.tokens.at(0));
      alone.bursts.push_back(one.bursts.at(0));
      executor.close_session(sessions[0]);
    }
    out.push_back(std::move(alone));
    const auto sessions = open(executor, generations.size());
    out.push_back(generate(executor, sessions, generations));
    for (const auto sid : sessions) {
      executor.close_session(sid);
    }
    return out;
  }

  std::string root_;
};

std::vector<Generation> mixed_prompts(int steps) {
  return {
      {tokens(5, 0), steps},
      {tokens(17, 1), steps},
      {tokens(40, 2), steps},
      {tokens(3, 3), steps}};
}

// Greedy speculative decoding on Native produces the target's own tokens, for
// prompts of mixed lengths, one of them longer than a target call and than
// a draft call takes, alone and four at a time. The random draft's
// proposals are mostly rejected; the counting pair below accepts them.
TEST_P(NativeDFlashExecutorTest, MatchesTheTargetAloneAtConcurrency1And4) {
  constexpr int kSteps = 8;
  const auto generations = mixed_prompts(kSteps);
  const auto want = alone_and_together(*target_only(), generations);
  auto spec = make_spec(config(GetParam()));
  EXPECT_EQ(spec->algorithm(), GetParam() == "draft2" ? "dflash2" : "dflash");
  EXPECT_EQ(spec->drafter()->draft().shared_constant_keys().size(), 2);
  const auto got = alone_and_together(*spec, generations);
  for (size_t run = 0; run < 2; ++run) {
    SCOPED_TRACE(run == 0 ? "concurrency 1" : "concurrency 4");
    EXPECT_EQ(got[run].tokens, want[run].tokens);
    EXPECT_EQ(want[run].tokens, want[0].tokens);
  }
  // A draft call for each prompt, and one after each decode's verify.
  EXPECT_GE(spec->drafter()->draft_calls(), 2 * kSteps);
}

// A prompt sent as a prepared input, whose rows the base's token_embedding
// returns as an image request's text rows are, speculates as its tokens do:
// alone, it drafts and accepts exactly as its tokens do and decodes the
// target's greedy tokens; beside raw prompts too. The deep pair's draft taps
// layers 1 and 2, which text_decoder computes. The base exists only once the
// executor initializes, so the rows are read through the executor then; a fill
// bound to the base before that has no base and is refused.
TEST_P(NativeDFlashExecutorTest, PreparedPromptsSpeculateLikeTheirTokens) {
  namespace spec = batching::speculative;
  constexpr int kSteps = 8;
  const auto generations = mixed_prompts(kSteps);
  const auto want =
      alone_and_together(*target_only("target_deep"), generations);

  // The width of a decoder embedding row, from the base's decoder.in tap.
  auto tap_config = base("target_deep");
  tap_config.tap_names = {"decoder.in"};
  tap_config.taps_on_host = true;
  auto tapped = ptn::NativeExecutor::create(tap_config);
  ASSERT_TRUE(tapped.ok());
  ASSERT_TRUE((*tapped)->initialize());
  const auto tap_sid = (*tapped)->open_session();
  ASSERT_TRUE(tap_sid);
  (*tapped)->set_sampling(*tap_sid, {}, 0);
  batching::BatchOutput tap_out;
  spec::TapLease lease;
  ASSERT_TRUE((*tapped)->run({{input(*tap_sid, {3}, 0)}}, tap_out, lease));
  ASSERT_TRUE(lease.taps);
  const size_t width =
      static_cast<const ptn::NativeTapRows&>(*lease.taps).row_elements();
  ASSERT_GT(width, 0u);

  const ptn::NativeEmbeddingPrefill adapter(width);
  auto cfg = config(GetParam() + "_deep", "target_deep");
  cfg.target.prepared_prefill = adapter.provider();
  cfg.target.prepare_decoder_embeddings = true;
  auto created = ptn::create_native_dflash_executor(std::move(cfg));
  ptn::NativeExecutor* const before = created->target();
  EXPECT_EQ(before, nullptr);
  ASSERT_TRUE(created->initialize());
  ASSERT_NE(created->target(), nullptr);
  ptn::NativeDFlashExecutor* const executor = created.get();
  const auto prepare = [&](const std::vector<Token>& prompt, bool late) {
    return adapter.make_input(
        prompt,
        prompt.back(),
        [executor, before, late, prompt](
            size_t first, size_t rows, executorch::runtime::Span<float> dst) {
          ptn::NativeExecutor* decoder = late ? executor->target() : before;
          return decoder &&
              decoder->read_decoder_embeddings(
                  {prompt.data() + first, rows}, dst);
        });
  };

  // Control: a fill bound before initialization, when there was no base.
  {
    const auto sessions = open(*created, 1);
    batching::Input early = input(sessions[0], generations[0].prompt, 0);
    early.payload = prepare(generations[0].prompt, false);
    batching::BatchOutput out;
    EXPECT_FALSE(created->execute({{early}}, out));
    created->close_session(sessions[0]);
  }

  // Alone, each prompt as tokens and then prepared: the draft reads only the
  // base's taps, so both make the same draft calls and accept the same bursts.
  const auto alone = [&](const Generation& generation,
                         batching::PreparedInputPtr prepared) {
    const auto sessions = open(*created, 1);
    const auto calls = created->drafter()->draft_calls();
    Generated got =
        generate(*created, sessions, {generation}, {}, {std::move(prepared)});
    created->close_session(sessions[0]);
    return std::pair{std::move(got), created->drafter()->draft_calls() - calls};
  };
  for (size_t i = 0; i < generations.size(); ++i) {
    SCOPED_TRACE("prompt " + std::to_string(i) + " alone");
    const auto [raw, raw_calls] = alone(generations[i], nullptr);
    const auto [got, calls] =
        alone(generations[i], prepare(generations[i].prompt, true));
    EXPECT_EQ(got.tokens.at(0), want[0].tokens.at(i));
    EXPECT_GE(calls, static_cast<size_t>(kSteps));
    EXPECT_EQ(calls, raw_calls);
    EXPECT_EQ(got.bursts, raw.bursts);
  }
  // Two prepared prompts beside two raw ones, in the same steps.
  const auto sessions = open(*created, generations.size());
  const Generated together = generate(
      *created,
      sessions,
      generations,
      {},
      {prepare(generations[0].prompt, true),
       nullptr,
       prepare(generations[2].prompt, true),
       nullptr});
  EXPECT_EQ(together.tokens, want[1].tokens);
}

// Sampled sessions speculating on Native produce the target's own tokens for
// their seeds, beside greedy ones, alone and four at a time. That is exact on
// the CPU. A GPU picks its matmul kernels by a call's row count, so a verify
// row's logits match a decode row's only within a kernel bucket, and the
// random target's draws sit near ties those differences move, as they move
// target-only runs of other shapes: there, over fixed seeds, the speculative
// tokens must agree with the target's well past the first.
TEST_P(NativeDFlashExecutorTest, SampledSessionsMatchTheTargetAlone) {
  constexpr int kSteps = 12;
  auto spec = make_spec(config(GetParam()));
  auto target = target_only();
  size_t total = 0;
  size_t agreed = 0;
  for (uint64_t round = 0; round < (on_gpu() ? 8 : 1); ++round) {
    auto generations = mixed_prompts(kSteps);
    generations[0].sampling = {
        .temperature = 1.0f, .top_p = 0.95f, .top_k = 64};
    generations[1].sampling = {.temperature = 0.8f};
    generations[3].sampling = generations[0].sampling;
    for (size_t i = 0; i < generations.size(); ++i) {
      generations[i].seed = 100 + 1000 * round + i;
    }
    const auto want = alone_and_together(*target, generations);
    const auto got = alone_and_together(*spec, generations);
    for (size_t run = 0; run < 2; ++run) {
      SCOPED_TRACE(run == 0 ? "concurrency 1" : "concurrency 4");
      if (!on_gpu()) {
        EXPECT_EQ(got[run].tokens, want[run].tokens);
        EXPECT_EQ(want[run].tokens, want[0].tokens);
      }
      for (size_t g = 0; g < generations.size(); ++g) {
        if (!(generations[g].sampling.temperature > 0.0f)) {
          continue;
        }
        const auto& a = got[run].tokens[g];
        const auto& b = want[run].tokens[g];
        total += b.size();
        agreed += std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first -
            a.begin();
      }
    }
  }
  // Of the sampled generations' tokens, at least a quarter before their first
  // divergence; draws keyed by the wrong position agree on the first alone.
  EXPECT_GE(4 * agreed, total) << agreed << " of " << total;
  EXPECT_GE(spec->drafter()->draft_calls(), 2 * kSteps);
}

// A budget of 12 verify rows a step, 2 drafts each for 4 sessions, keeps the
// target's tokens.
TEST_F(NativeDFlashExecutorTest, MatchesTheTargetAloneUnderAVerifyBudget) {
  const auto generations = mixed_prompts(8);
  const auto want = alone_and_together(*target_only(), generations);
  auto cfg = config("draft");
  cfg.speculative.max_verify_rows = 12;
  auto spec = make_spec(std::move(cfg));
  const auto got = alone_and_together(*spec, generations);
  for (size_t run = 0; run < 2; ++run) {
    SCOPED_TRACE(run == 0 ? "concurrency 1" : "concurrency 4");
    EXPECT_EQ(got[run].tokens, want[run].tokens);
  }
  EXPECT_GT(spec->drafter()->draft_calls(), 0);
}

// A base refused its rows buffer reads tap rows from host memory, and the
// drafter it pairs with reads them there too, though the engine would grant
// the drafter a rows buffer of its own.
TEST_F(NativeDFlashExecutorTest, TheDrafterReadsTapRowsWhereTheBasePutsThem) {
  const auto generations = mixed_prompts(4);
  const auto want = alone_and_together(*target_only(), generations);
  auto cfg = config("draft");
  cfg.target.make_host = [] {
    return std::make_unique<RowsBufferRefusingHost>(1);
  };
  auto spec = make_spec(std::move(cfg));
  ASSERT_TRUE(spec->target()->taps_on_host());
  EXPECT_FALSE(spec->drafter()->on_device());
  const auto got = alone_and_together(*spec, generations);
  EXPECT_EQ(got[0].tokens, want[0].tokens);
  EXPECT_GT(spec->drafter()->draft_calls(), 0);
}

// The executor is created on one thread and initialized and run on another,
// as a runner's engine thread does: creating it builds no engine context.
TEST_P(NativeDFlashExecutorTest, InitializesAndRunsOnAnotherThread) {
  const std::vector<Generation> one = {mixed_prompts(12)[2]};
  auto target = target_only();
  const Generated want = generate(*target, open(*target, 1), one);
  auto spec = ptn::create_native_dflash_executor(config(GetParam()));
  EXPECT_EQ(spec->target(), nullptr);
  Generated got;
  std::thread engine([&] {
    ASSERT_TRUE(spec->initialize());
    got = generate(*spec, open(*spec, 1), one);
  });
  engine.join();
  EXPECT_EQ(got.tokens, want.tokens);
  EXPECT_GT(spec->drafter()->draft_calls(), 12);
  EXPECT_EQ(spec->drafter()->draft().shared_constant_keys().size(), 2);
}

// The drafter's engine context runs on the CPU threads of the base's
// execution policy.
TEST_F(NativeDFlashExecutorTest, TheDrafterRunsOnTheBasesCpuThreads) {
  auto cfg = config("counting_draft", "counting_target");
  cfg.target.execution_policy.cpu_threads = 3;
  auto spec = make_spec(std::move(cfg));
  EXPECT_EQ(
      dynamic_cast<const ptn::GgmlEngineContext&>(
          spec->drafter()->draft().context())
          .cpu_threads(),
      3);
}

// The counting target predicts t + 1 and the counting draft proposes it but
// for its third row, so each step keeps two proposals and the target's next
// token: on any device, the tokens are exact and every decode is a burst.
TEST_F(NativeDFlashExecutorTest, KeepsTheProposalsTheTargetAccepts) {
  auto spec = make_spec(config("counting_draft", "counting_target"));
  const auto sessions = open(*spec, 2);
  const Generated got =
      generate(*spec, sessions, {{{5, 6, 7}, 20}, {{40, 41}, 20}});
  std::vector<Token> first(21), second(21);
  for (int i = 0; i < 21; ++i) {
    first[i] = 8 + i;
    second[i] = 42 + i;
  }
  EXPECT_EQ(got.tokens, (std::vector<std::vector<Token>>{first, second}));
  // 3 tokens a burst after the first token: 7 bursts each.
  EXPECT_EQ(got.bursts, (std::vector<int>{7, 7}));
}

TEST_F(
    NativeDFlashExecutorTest,
    VerifiesConstrainedCountingDraftsAtTemperature) {
  auto spec = make_spec(config("counting_draft", "counting_target"));
  ASSERT_TRUE(spec->supports_token_constraints());
  const auto session = open(*spec, 1).front();
  // Ordinary prediction after 7 is 8. Force 31, allow the next draft (32),
  // then force a correction (45) and end on a draft hit (46).
  auto cursor = std::make_shared<batching::testing::ScriptConstraint>(
      std::vector<Token>{31, 32, 45, 46});
  cursor->free_positions = {1, 3}; // Both draft hits use the ordinary draw.
  spec->set_sampling(
      session, {.temperature = 1.f, .top_k = 1, .constraint = cursor}, 31);
  batching::BatchOutput out;
  ASSERT_TRUE(spec->execute({{input(session, {5, 6, 7}, 0)}}, out));
  ASSERT_EQ(out.outputs.at(0)->tokens, (std::vector<Token>{31}));
  ASSERT_TRUE(cursor->accept(31));
  ASSERT_TRUE(spec->execute({{input(session, {31}, 3)}}, out));
  ASSERT_EQ(out.outputs.at(0)->tokens, (std::vector<Token>{32, 45}));
  ASSERT_TRUE(cursor->accept(32));
  ASSERT_TRUE(cursor->accept(45));
  ASSERT_TRUE(spec->execute({{input(session, {45}, 5)}}, out));
  EXPECT_EQ(out.outputs.at(0)->tokens, (std::vector<Token>{46}));
  EXPECT_FALSE(cursor->terminated());
  EXPECT_EQ(spec->target()->frontier(session), 6);
  EXPECT_GT(spec->drafter()->draft_calls(), 0u);
}

TEST_F(NativeDFlashExecutorTest, UnavailableOwnerDoesNotLoseNeighborsDrafts) {
  auto spec = make_spec(config("counting_draft", "counting_target"));
  for (bool fail_prefill : {true, false}) {
    SCOPED_TRACE(fail_prefill);
    const auto sessions = open(*spec, 2);
    const auto bad = sessions[0], good = sessions[1];
    auto cursor = std::make_shared<batching::testing::ScriptConstraint>(
        std::vector<Token>{31, 32});
    cursor->fail_fill = fail_prefill;
    spec->set_sampling(bad, {.constraint = cursor}, 0);
    batching::BatchOutput out;
    ASSERT_TRUE(spec->execute(
        {{input(bad, {5, 6, 7}, 0), input(good, {40, 41}, 0)}}, out));
    ASSERT_EQ(out.outputs.size(), 2u);
    ASSERT_TRUE(out.outputs[0]);
    ASSERT_TRUE(out.outputs[1]);
    EXPECT_EQ(out.outputs[1]->tokens, (std::vector<Token>{42}));
    if (!fail_prefill) {
      ASSERT_EQ(out.outputs[0]->tokens, (std::vector<Token>{31}));
      ASSERT_TRUE(cursor->accept(31));
      cursor->fail_fill = true;
      ASSERT_TRUE(
          spec->execute({{input(bad, {31}, 3), input(good, {42}, 2)}}, out));
      ASSERT_EQ(out.outputs.size(), 2u);
      ASSERT_TRUE(out.outputs[0]);
      ASSERT_TRUE(out.outputs[1]);
      EXPECT_FALSE(out.outputs[1]->constraint_failed);
      EXPECT_EQ(out.outputs[1]->tokens, (std::vector<Token>{43, 44, 45}));
      EXPECT_EQ(spec->target()->frontier(bad), 3); // Abandoned verify.
    }
    EXPECT_FALSE(out.refused);
    EXPECT_EQ(out.outputs[0]->sid, bad);
    EXPECT_TRUE(out.outputs[0]->constraint_failed);
    EXPECT_TRUE(out.outputs[0]->tokens.empty());
    spec->close_session(bad);
    const Token anchor = fail_prefill ? 42 : 45;
    ASSERT_TRUE(
        spec->execute({{input(good, {anchor}, fail_prefill ? 2 : 5)}}, out));
    ASSERT_EQ(out.outputs.size(), 1u);
    ASSERT_TRUE(out.outputs[0]);
    EXPECT_EQ(out.outputs[0]->sid, good);
    EXPECT_FALSE(out.outputs[0]->constraint_failed);
    EXPECT_EQ(
        out.outputs[0]->tokens,
        (std::vector<Token>{anchor + 1, anchor + 2, anchor + 3}));
    spec->close_session(good);
  }
}

// A named session that turns greedy, then samples at a temperature, then
// turns greedy again, decodes as the target alone does, and speculates in
// every turn.
TEST_F(NativeDFlashExecutorTest, SpeculatesThroughATemperatureTurn) {
  const batching::SamplingParams hot{.temperature = 0.8f};
  const auto run = [&](batching::Executor& executor) {
    const auto sessions = open(executor, 1);
    std::vector<Generated> turns;
    std::vector<Token> context = tokens(9, 4);
    std::vector<Token> chunk = {300, 301, 302, 303, 304, 305};
    for (const auto& sampling :
         {batching::SamplingParams{}, hot, batching::SamplingParams{}}) {
      const auto start = static_cast<batching::Position>(
          turns.empty() ? 0 : context.size() - 1);
      Generation turn;
      if (turns.empty()) {
        turn.prompt = context;
      } else {
        // The last token, then a new chunk of the conversation.
        turn.prompt = {context.back()};
        turn.prompt.insert(turn.prompt.end(), chunk.begin(), chunk.end());
        for (Token& token : chunk) {
          token += 50;
        }
      }
      turn.steps = 12;
      turn.sampling = sampling;
      turn.seed = 7;
      turns.push_back(generate(executor, sessions, {turn}, {start}));
      if (!turns.empty() && start > 0) {
        context.insert(
            context.end(), turn.prompt.begin() + 1, turn.prompt.end());
      }
      const auto& generated = turns.back().tokens.at(0);
      context.insert(context.end(), generated.begin(), generated.end());
    }
    executor.close_session(sessions[0]);
    return turns;
  };
  const auto want = run(*target_only("counting_target"));
  auto spec = make_spec(config("counting_draft", "counting_target"));
  const auto got = run(*spec);
  ASSERT_EQ(got.size(), 3);
  for (size_t turn = 0; turn < 3; ++turn) {
    SCOPED_TRACE(turn);
    EXPECT_EQ(got[turn].tokens, want[turn].tokens);
  }
  for (size_t turn = 0; turn < 3; ++turn) {
    EXPECT_GT(got[turn].bursts[0], 0) << turn;
  }
}

// A draft call that fails, the third one, which drafts ahead after the
// second decodes' verify, degrades every drafter of the old epoch to plain
// decoding without failing a batch: the tokens stay the target's, a clone
// made afterwards decodes plain, and a session opened afterwards speculates
// under the new epoch.
TEST_F(NativeDFlashExecutorTest, ADraftFailureDegradesToPlainDecoding) {
  const std::vector<Generation> pair = {{{5, 6, 7}, 16}, {{40, 41}, 16}};
  const std::vector<Generation> late = {{{100, 101}, 16}};
  auto target = target_only("counting_target");
  const auto want = generate(*target, open(*target, 2), pair);
  const auto want_late = generate(*target, open(*target, 1), late);

  int calls = 0;
  auto cfg = config("counting_draft", "counting_target");
  cfg.before_draft_call_for_testing = [&calls] {
    if (++calls == 3) {
      throw std::runtime_error("injected draft failure");
    }
  };
  auto spec = make_spec(std::move(cfg));
  const auto sessions = open(*spec, 2);
  const Generated got = generate(*spec, sessions, pair);
  EXPECT_EQ(got.tokens, want.tokens);
  EXPECT_EQ(spec->drafter()->epoch(), 1);
  // Two verified bursts each, then plain decoding.
  EXPECT_EQ(got.bursts, (std::vector<int>{2, 2}));

  const auto saved = spec->clone(sessions[0], 3);
  ASSERT_TRUE(saved.has_value());
  spec->set_sampling(*saved, {}, 0);
  batching::BatchOutput out;
  ASSERT_TRUE(spec->execute(
      batching::BatchInput{{input(*saved, {want.tokens[0][0]}, 3)}}, out));
  EXPECT_EQ(out.outputs.at(0)->tokens, std::vector<Token>{want.tokens[0][1]});

  const Generated fresh = generate(*spec, open(*spec, 1), late);
  EXPECT_EQ(fresh.tokens, want_late.tokens);
  EXPECT_GT(fresh.bursts[0], 0);
}

// With drafters for two sessions, a session and its clone speculate and a
// third session opened beyond them decodes plain; all three decode as the
// target alone does.
TEST_F(NativeDFlashExecutorTest, ClonesCountAgainstDrafterCapacity) {
  const std::vector<Token> prompt = {5, 6, 7};
  const std::vector<Generation> other = {{{200, 201}, 12}};
  const auto run = [&](batching::Executor& executor) {
    const auto first = open(executor, 1);
    batching::BatchOutput out;
    EXPECT_TRUE(executor.execute(
        batching::BatchInput{{input(first[0], prompt, 0)}}, out));
    const Token next = out.outputs.at(0)->tokens.at(0);
    const auto clone = executor.clone(
        first[0], static_cast<batching::Position>(prompt.size()));
    EXPECT_TRUE(clone.has_value());
    const auto third = open(executor, 1);
    // Both prefix sessions continue from the prompt, the third from its own.
    Generated both = generate(
        executor,
        {first[0], *clone},
        {{{next}, 12}, {{next}, 12}},
        {static_cast<batching::Position>(prompt.size()),
         static_cast<batching::Position>(prompt.size())});
    const Generated alone = generate(executor, third, other);
    both.tokens.push_back(alone.tokens[0]);
    both.bursts.push_back(alone.bursts[0]);
    return both;
  };
  const Generated want = run(*target_only("counting_target"));
  auto cfg = config("counting_draft", "counting_target");
  cfg.draft_sessions = 2;
  auto spec = make_spec(std::move(cfg));
  const Generated got = run(*spec);
  EXPECT_EQ(got.tokens, want.tokens);
  EXPECT_GT(got.bursts[0], 0);
  EXPECT_GT(got.bursts[1], 0);
  EXPECT_EQ(got.bursts[2], 0);
}

// The drafter runs under the base's execution policy: F32 attention inputs,
// which need the draft cache in F32, decode as the target does under them,
// and are refused by name over an F16 draft cache.
TEST_P(NativeDFlashExecutorTest, TheDrafterInheritsTheBasesPolicy) {
  if (on_gpu()) {
    GTEST_SKIP() << "F32 attention inputs are a CPU diagnostic";
  }
  auto cfg = config(GetParam());
  cfg.target.execution_policy = {
      .cpu_threads = 2, .f32_attention_kv_for_testing = true};
  auto half = cfg;
  half.draft_kv_dtype = ptn::ScalarType::Half;
  EXPECT_EQ(refusal(std::move(half)), "policy");
  auto base_cfg = base();
  base_cfg.execution_policy = cfg.target.execution_policy;
  auto created = ptn::NativeExecutor::create(std::move(base_cfg));
  ASSERT_TRUE(created.ok());
  auto target = std::move(created.get());
  ASSERT_TRUE(target->initialize());
  const std::vector<Generation> one = {mixed_prompts(12)[2]};
  const Generated want = generate(*target, open(*target, 1), one);
  auto spec = make_spec(std::move(cfg));
  const Generated got = generate(*spec, open(*spec, 1), one);
  EXPECT_EQ(got.tokens, want.tokens);
  EXPECT_GT(spec->drafter()->draft_calls(), 12);
}

// Packages that do not pair are refused before either serves, by the check
// they fail.
TEST_F(NativeDFlashExecutorTest, RefusesPackagesThatDoNotPairByName) {
  struct Case {
    std::string draft;
    std::string target;
    std::string check;
  };
  for (const Case& c : std::vector<Case>{
           {"target", "target", "algorithm"},
           {"counting_draft", "counting_target_last", "selected_logits"},
           {"counting_draft", "counting_target_plain", "taps"},
           {"draft", "counting_target", "taps"},
           {"counting_draft", "target", "hidden_width"},
           {"counting_draft", "counting_target_rank4_tap", "hidden_width"},
           {"counting_draft", "counting_target_pooled_tap", "hidden_rows"},
           {"counting_draft_vocab", "counting_target", "vocab_size"},
           {"counting_draft_novocab", "counting_target", "vocab_size"},
           {"counting_draft_mask", "counting_target", "mask_token"},
           {"counting_draft_block", "counting_target", "block_size"},
           {"counting_draft", "counting_target_unlendable", "imports"},
           {"counting_draft_plain", "counting_target", "shared_constants"},
       }) {
    SCOPED_TRACE(c.draft + " on " + c.target);
    EXPECT_EQ(refusal(config(c.draft, c.target)), c.check);
  }
  // Without required sharing, a draft that imports nothing pairs with its
  // own copy of the embeddings.
  auto cfg = config("counting_draft_plain", "counting_target");
  cfg.require_shared_constants = false;
  auto spec = make_spec(std::move(cfg));
  EXPECT_TRUE(spec->drafter()->draft().shared_constant_keys().empty());
}

// The executor drafts the configured count a step, or a block less one for
// zero, and refuses more than a block makes, or one base call verifies, when
// it is created.
TEST_F(NativeDFlashExecutorTest, DraftsAtMostABlockLessOneAStep) {
  for (const auto& [wanted, drafts] :
       std::vector<std::pair<int, int>>{{0, 15}, {3, 3}, {15, 15}}) {
    auto cfg = config("draft");
    cfg.speculative.n_draft = wanted;
    EXPECT_EQ(ptn::create_native_dflash_executor(cfg)->n_draft(), drafts);
  }
  for (const int wanted : {16, -1}) {
    auto cfg = config("draft");
    cfg.speculative.n_draft = wanted;
    EXPECT_EQ(refusal(std::move(cfg)), "n_draft") << wanted;
  }
  // A base taking 7 tokens a call verifies up to 6 proposals of a draft whose
  // blocks are 8: 3 pair, the default 7 does not.
  auto narrow = config("counting_draft", "counting_target_narrow");
  narrow.speculative.n_draft = 3;
  EXPECT_EQ(make_spec(narrow)->n_draft(), 3);
  narrow.speculative.n_draft = 0;
  EXPECT_EQ(refusal(std::move(narrow)), "n_draft");
}

// A base whose embeddings differ in metadata from what the draft imports,
// here int4 groups for F32, is refused when the executor is created, naming
// the import and the mismatch.
TEST_F(NativeDFlashExecutorTest, RefusesABaseWhoseImportsDiffer) {
  try {
    ptn::create_native_dflash_executor(
        config("counting_draft", "counting_target_unlendable"));
    ADD_FAILURE() << "created over a base the draft cannot import from";
  } catch (const ptn::NativeDFlashPairingError& error) {
    EXPECT_EQ(error.check(), "imports");
    EXPECT_NE(
        std::string(error.what())
            .find("imported from base 'token_embd.weight', the base "
                  "constant's dtype, sizes or quantization differ"),
        std::string::npos)
        << error.what();
  }
}

// The first successful initialize() reports how much of the draft uses the
// base's storage, once: every constant it imports.
TEST_F(NativeDFlashExecutorTest, ReportsTheDraftsConstantSharingOnce) {
  auto cfg = config("counting_draft", "counting_target");
  std::vector<ptn::DFlashConstantSharing> reports;
  cfg.on_initialized = [&](const ptn::DFlashConstantSharing& sharing) {
    reports.push_back(sharing);
  };
  auto spec = ptn::create_native_dflash_executor(std::move(cfg));
  EXPECT_FALSE(spec->constant_sharing().has_value());
  ::testing::internal::CaptureStderr();
  const bool first = spec->initialize();
  const bool second = spec->initialize();
  const std::string log = ::testing::internal::GetCapturedStderr();
  ASSERT_TRUE(first && second);
  ASSERT_EQ(reports.size(), 1);
  EXPECT_EQ(reports[0].paired, 1);
  EXPECT_EQ(reports[0].shared, 1);
  EXPECT_EQ(reports[0].own_bytes, 0);
  ASSERT_TRUE(spec->constant_sharing().has_value());
  EXPECT_EQ(spec->constant_sharing()->shared, 1);
  const std::string line =
      "shares 1 of 1 paired constants with the base; 0 bytes held as its own "
      "copies";
#if ET_LOG_ENABLED
  EXPECT_NE(log.find(line), std::string::npos) << log;
  EXPECT_EQ(log.find(line), log.rfind(line)) << log;
#else
  (void)log;
#endif
}

// A callback that throws fails initialize(), and every later call rethrows
// it rather than reporting success; the executor then reports no sharing and
// opens no session.
TEST_F(NativeDFlashExecutorTest, RethrowsWhatTheInitializedCallbackThrew) {
  auto cfg = config("counting_draft", "counting_target");
  int calls = 0;
  cfg.on_initialized = [&](const ptn::DFlashConstantSharing&) {
    ++calls;
    throw std::runtime_error("callback failed");
  };
  std::vector<std::string> reported;
  cfg.on_initialize_failed = [&](const std::string& reason) {
    reported.push_back(reason);
  };
  auto spec = ptn::create_native_dflash_executor(std::move(cfg));
  EXPECT_THROW(spec->initialize(), std::runtime_error);
  EXPECT_THROW(spec->initialize(), std::runtime_error);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(reported, std::vector<std::string>{"callback failed"});
  // Nothing of the failed initialization is exposed.
  EXPECT_FALSE(spec->constant_sharing().has_value());
  EXPECT_FALSE(spec->open_session().has_value());
}

// A refused initialization logs why before it throws, and reports it once to
// its failure callback, in every build.
TEST_F(NativeDFlashExecutorTest, ARefusedInitializeLogsWhy) {
  auto cfg = config("counting_draft_plain", "counting_target");
  std::vector<std::string> reported;
  cfg.on_initialize_failed = [&](const std::string& reason) {
    reported.push_back(reason);
  };
  auto spec = ptn::create_native_dflash_executor(std::move(cfg));
  ::testing::internal::CaptureStderr();
  std::string refusal;
  for (int call = 0; call < 2; ++call) {
    try {
      spec->initialize();
    } catch (const std::exception& error) {
      refusal = error.what();
    }
  }
  const std::string log = ::testing::internal::GetCapturedStderr();
  ASSERT_FALSE(refusal.empty()) << "initialize() succeeded";
  EXPECT_EQ(reported, std::vector<std::string>{refusal});
#if ET_LOG_ENABLED
  EXPECT_NE(log.find(refusal), std::string::npos) << log;
#else
  (void)log;
#endif
}

// A failed initialization is final: a second call reports the same refusal,
// not the state the first one left.
TEST_F(NativeDFlashExecutorTest, ASecondInitializeReportsTheFirstRefusal) {
  auto spec = ptn::create_native_dflash_executor(
      config("counting_draft_plain", "counting_target"));
  for (int call = 0; call < 2; ++call) {
    SCOPED_TRACE("call " + std::to_string(call));
    try {
      spec->initialize();
      ADD_FAILURE() << "initialize() succeeded";
    } catch (const ptn::NativeDFlashPairingError& error) {
      EXPECT_EQ(error.check(), "shared_constants");
    } catch (const std::exception& error) {
      ADD_FAILURE() << error.what();
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Drafts,
    NativeDFlashExecutorTest,
    ::testing::Values("draft", "draft2"));

// The executor reports the base's limits from its package, before it
// initializes, so that a scheduler can size itself; they equal what a
// NativeExecutor on the same base reports, with and without a session cap
// below the package's context, and stay the same once initialized.
TEST_F(NativeDFlashExecutorTest, ReportsTheBasesLimitsBeforeInitializing) {
  for (const int cap : {0, 64}) {
    SCOPED_TRACE("max_session_tokens " + std::to_string(cap));
    auto cfg = config("draft");
    cfg.target.max_session_tokens = cap;
    auto created = ptn::NativeExecutor::create(cfg.target);
    ASSERT_TRUE(created.ok());
    const auto& plain = *created.get();
    const auto want = std::make_tuple(
        plain.vocab_size(),
        plain.max_session_tokens(),
        plain.preferred_batch_tokens());
    EXPECT_EQ(std::get<1>(want), cap > 0 ? cap : 256);
    auto spec = ptn::create_native_dflash_executor(std::move(cfg));
    const auto limits = [&] {
      return std::make_tuple(
          spec->vocab_size(),
          spec->max_session_tokens(),
          spec->preferred_batch_tokens());
    };
    EXPECT_EQ(limits(), want);
    ASSERT_TRUE(spec->initialize());
    EXPECT_EQ(limits(), want);
    EXPECT_EQ(spec->target()->preferred_batch_tokens(), std::get<2>(want));
  }
}

} // namespace
// cppcheck-suppress-end syntaxError

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

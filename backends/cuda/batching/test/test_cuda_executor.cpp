/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Drives CudaExecutor on the toy decoders that export_toy_decoder.py writes
// under $ET_CUDA_BATCHING_TOY_DIR, and checks every generation against the
// eager greedy continuation it recorded. Runs once per artifact: forward_{1,2,
// 4,8} + forward_others, and the sparser forward_{1,4} + forward_others with a
// five-row selector minimum, where steps pad across a gap. mg_widths carries
// Muse Glimmer's forward_{1,...,64} + forward_others and drives steps of every
// width up to 65.

#include <executorch/backends/cuda/batching/cuda_executor.h>
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/batching/prefix_cache.h>
#include <executorch/extension/llm/batching/runner.h>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace cb = ::executorch::backends::cuda::batching;
namespace batching = ::executorch::extension::llm::batching;
using ::executorch::extension::Module;
using ::executorch::runtime::Error;

namespace {

// Must match export_toy_decoder.py.
constexpr int kMaxStep = 32;
constexpr int kMaxCells = 256;
constexpr int kMaxContext = 64;
constexpr int kNewTokens = 6;
constexpr int kBFloat16 = 15; // ScalarType::BFloat16

struct Case {
  std::vector<batching::Token> prompt;
  std::vector<batching::Token> expected;
};

std::vector<batching::Token> parse_tokens(const std::string& text) {
  std::vector<batching::Token> tokens;
  std::istringstream in(text);
  batching::Token token;
  while (in >> token) {
    tokens.push_back(token);
  }
  return tokens;
}

class CudaExecutorTest : public ::testing::TestWithParam<const char*> {
 protected:
  void SetUp() override {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      GTEST_SKIP() << "CUDA device required";
    }
    const char* dir = std::getenv("ET_CUDA_BATCHING_TOY_DIR");
    if (dir == nullptr || *dir == '\0') {
      GTEST_SKIP() << "ET_CUDA_BATCHING_TOY_DIR is not set; run "
                      "export_toy_decoder.py first";
    }
    dir_ = std::string(dir) + "/" + GetParam();
    std::ifstream in(dir_ + "/expected.txt");
    ASSERT_TRUE(in.is_open()) << dir_ << "/expected.txt";
    std::string line;
    while (std::getline(in, line)) {
      const auto split = line.find(';');
      ASSERT_NE(split, std::string::npos) << line;
      cases_.push_back(
          {parse_tokens(line.substr(0, split)),
           parse_tokens(line.substr(split + 1))});
    }
    ASSERT_FALSE(cases_.empty());
  }

  std::unique_ptr<Module> module() const {
    return module_at(dir_);
  }

  static std::unique_ptr<Module> module_at(const std::string& dir) {
    return std::make_unique<Module>(
        dir + "/model.pte",
        std::vector<std::string>{dir + "/aoti_cuda_blob.ptd"},
        Module::LoadMode::File,
        /*event_tracer=*/nullptr,
        /*memory_allocator=*/nullptr,
        /*temp_allocator=*/nullptr,
        /*share_memory_arenas=*/false);
  }

  std::unique_ptr<cb::CudaExecutor> executor(
      cb::CudaExecutorOptions options = {},
      int max_sessions = 4) const {
    return executor_for(module(), options, max_sessions);
  }

  static std::unique_ptr<cb::CudaExecutor> executor_for(
      std::unique_ptr<Module> program,
      cb::CudaExecutorOptions options = {},
      int max_sessions = 4) {
    auto created = cb::CudaExecutor::create(
        std::move(program),
        max_sessions,
        // One cell is the padding scratch row.
        (kMaxCells - 1) / max_sessions > kMaxContext
            ? kMaxContext
            : (kMaxCells - 1) / max_sessions,
        kBFloat16,
        /*initial_capacity=*/16,
        options);
    EXPECT_EQ(created.error(), Error::Ok);
    return created.ok() ? std::move(created.get()) : nullptr;
  }

  // Runs every prompt concurrently through one runner; returns each
  // generation's tokens and its finish reason.
  struct Generation {
    std::vector<batching::Token> tokens;
    std::optional<batching::FinishReason> reason;
  };
  static std::vector<Generation> generate(
      batching::Runner& runner,
      const std::vector<std::vector<batching::Token>>& prompts) {
    std::vector<Generation> generations(prompts.size());
    std::vector<batching::Session> sessions;
    std::vector<batching::GenerationHandle> handles;
    std::mutex mutex;
    for (size_t i = 0; i < prompts.size(); ++i) {
      auto session = runner.open_session_async().get();
      EXPECT_TRUE(session.has_value()) << i;
      if (!session) {
        return generations;
      }
      batching::GenConfig config;
      config.max_new_tokens = kNewTokens;
      config.sampling.temperature = 0.0f;
      config.seed = 0;
      handles.push_back(session->generate_async(
          prompts[i], config, [&, i](const batching::GenerationUpdate& update) {
            std::lock_guard<std::mutex> guard(mutex);
            auto& tokens = generations[i].tokens;
            tokens.insert(
                tokens.end(), update.tokens.begin(), update.tokens.end());
          }));
      sessions.push_back(std::move(*session));
    }
    for (size_t i = 0; i < handles.size(); ++i) {
      handles[i].wait();
      generations[i].reason = handles[i].finish_reason();
    }
    return generations;
  }

  std::vector<std::vector<batching::Token>> prompts() const {
    std::vector<std::vector<batching::Token>> out;
    for (const Case& c : cases_) {
      out.push_back(c.prompt);
    }
    return out;
  }

  // Generates `new_tokens` greedily from `delta` on `session`, which may hold
  // a reused prefix. A capture, if given, wraps the callback.
  static std::vector<batching::Token> continue_on(
      const batching::Session& session,
      std::vector<batching::Token> delta,
      int new_tokens,
      batching::PrefixCache::PromptCapture* capture = nullptr) {
    std::vector<batching::Token> tokens;
    std::mutex mutex;
    batching::GenConfig config;
    config.max_new_tokens = new_tokens;
    config.seed = 0;
    batching::GenerationCallback on_update =
        [&](const batching::GenerationUpdate& update) {
          std::lock_guard<std::mutex> guard(mutex);
          tokens.insert(
              tokens.end(), update.tokens.begin(), update.tokens.end());
        };
    if (capture != nullptr) {
      on_update = capture->wrap(std::move(on_update));
    }
    auto handle =
        session.generate_async(std::move(delta), config, std::move(on_update));
    handle.wait();
    EXPECT_EQ(handle.finish_reason(), batching::FinishReason::NewTokenLimit);
    return tokens;
  }

  static std::unique_ptr<batching::Scheduler> scheduler() {
    // Up to four decodes per forward and prefill chunks of eight, so decodes
    // and prefills share forwards and a long prompt runs in several chunks.
    return batching::DecodeFirstScheduler::create(kMaxStep, 4, 8);
  }

  // One step of a hand-written schedule: (prompt index, tokens to feed).
  using Step = std::vector<std::pair<int, int>>;

  // Drives the executor directly through `schedule`, then decodes every
  // unfinished generation together until each has kNewTokens. Session i
  // samples with `sampling` and seed i. Returns each generation.
  std::vector<std::vector<batching::Token>> run_schedule(
      cb::CudaExecutor& exec,
      const std::vector<Step>& schedule,
      const batching::SamplingParams& sampling = {}) const {
    const size_t n = cases_.size();
    std::vector<batching::SessionId> sids(n);
    std::vector<std::vector<batching::Token>> history(n);
    std::vector<size_t> fed(n, 0);
    std::vector<std::vector<batching::Token>> generated(n);
    for (size_t i = 0; i < n; ++i) {
      auto sid = exec.open_session();
      EXPECT_TRUE(sid.has_value()) << i;
      sids[i] = sid.value_or(-1);
      exec.set_sampling(sids[i], sampling, i);
      history[i] = cases_[i].prompt;
    }
    auto run = [&](const Step& step) {
      batching::BatchInput batch;
      for (const auto& [i, count] : step) {
        const size_t take = static_cast<size_t>(count);
        EXPECT_LE(fed[i] + take, history[i].size()) << i;
        batch.inputs.push_back(batching::Input{
            sids[i],
            /*produce_output=*/fed[i] + take == history[i].size(),
            fed[i],
            take,
            std::make_shared<const std::vector<batching::Token>>(history[i]),
            /*position=*/0});
      }
      batching::BatchOutput out;
      EXPECT_TRUE(exec.execute(batch, out));
      for (size_t j = 0; j < step.size(); ++j) {
        const int i = step[j].first;
        fed[i] += static_cast<size_t>(step[j].second);
        if (batch.inputs[j].produce_output) {
          ASSERT_TRUE(out.outputs[j].has_value()) << i;
          const batching::Token token = out.outputs[j]->tokens.at(0);
          generated[i].push_back(token);
          history[i].push_back(token);
        }
      }
    };
    for (const Step& step : schedule) {
      run(step);
    }
    for (;;) {
      Step step;
      for (size_t i = 0; i < n; ++i) {
        if (generated[i].size() < static_cast<size_t>(kNewTokens)) {
          step.push_back({static_cast<int>(i), 1});
        }
      }
      if (step.empty()) {
        break;
      }
      run(step);
    }
    for (size_t i = 0; i < n; ++i) {
      exec.close_session(sids[i]);
    }
    return generated;
  }

  std::string dir_;
  std::vector<Case> cases_;
};

// The budgets of a shared pool of cells, which only the toy programs in the
// cell layout have.
class CudaExecutorCellTest : public CudaExecutorTest {};

} // namespace

TEST_P(CudaExecutorTest, ConcurrentGenerationsMatchEagerGreedy) {
  auto exec = executor();
  ASSERT_NE(exec, nullptr);
  EXPECT_EQ(exec->preferred_batch_tokens(), static_cast<size_t>(kMaxStep));
  // Every exported method, narrowest first, the dynamic one last.
  const auto methods = exec->method_calls();
  ASSERT_GE(methods.size(), 3u);
  EXPECT_EQ(methods.front().name, "forward_1");
  EXPECT_EQ(methods.back().name, "forward_others");
  EXPECT_EQ(
      exec->samples_on_device(), std::string(GetParam()) == "device_sampling");
  batching::Runner runner(*exec, scheduler());
  const auto generations = generate(runner, prompts());
  const auto kv = exec->kv_metrics();
  runner.shutdown();

  for (size_t i = 0; i < cases_.size(); ++i) {
    EXPECT_EQ(generations[i].reason, batching::FinishReason::NewTokenLimit)
        << i;
    EXPECT_EQ(generations[i].tokens, cases_[i].expected) << "prompt " << i;
  }
  // The pools grew from 16 rows to hold every sequence's tokens at once.
  size_t tokens = 0;
  for (const Case& c : cases_) {
    tokens += c.prompt.size() + kNewTokens;
  }
  EXPECT_GE(kv.flat_capacity, kv.logical_length);
  EXPECT_GE(kv.growth_count, 1);
  EXPECT_GT(kv.allocated_bytes, 0);
  EXPECT_LE(kv.logical_length, static_cast<int64_t>(tokens));

  // Batched: fewer forwards than running the generations one after another.
  const auto engine = runner.metrics();
  EXPECT_EQ(engine.steps_failed, 0u);
  EXPECT_GT(engine.decode_sessions_total, engine.steps / 2);
}

TEST_P(CudaExecutorTest, EagerDecodeMatchesTheCapturedGraph) {
  cb::CudaExecutorOptions options;
  options.cuda_graph_for_static_methods = false;
  auto exec = executor(options);
  ASSERT_NE(exec, nullptr);
  batching::Runner runner(*exec, scheduler());
  const auto generations = generate(runner, prompts());
  runner.shutdown();
  for (size_t i = 0; i < cases_.size(); ++i) {
    EXPECT_EQ(generations[i].tokens, cases_[i].expected) << "prompt " << i;
  }
}

TEST_P(CudaExecutorTest, SamePromptTwiceInOneBatchGeneratesTheSame) {
  auto exec = executor();
  ASSERT_NE(exec, nullptr);
  batching::Runner runner(*exec, scheduler());
  const auto& c = cases_.back();
  const auto generations = generate(runner, {c.prompt, c.prompt});
  runner.shutdown();
  EXPECT_EQ(generations[0].tokens, c.expected);
  EXPECT_EQ(generations[1].tokens, c.expected);
}

TEST_P(CudaExecutorTest, SessionsReuseCellsAcrossRounds) {
  auto exec = executor();
  ASSERT_NE(exec, nullptr);
  batching::Runner runner(*exec, scheduler());
  // Sessions close between rounds, so the second round refills freed cells
  // and must not read what the first left there.
  for (int round = 0; round < 2; ++round) {
    const auto generations = generate(runner, prompts());
    for (size_t i = 0; i < cases_.size(); ++i) {
      EXPECT_EQ(generations[i].tokens, cases_[i].expected)
          << "round " << round << " prompt " << i;
    }
  }
  runner.shutdown();
}

TEST_P(
    CudaExecutorTest,
    InterleavedMethodsMatchEagerGreedyWithAndWithoutGraphs) {
  // Prompts: [3], [5 9 1], [7 2 2 8 4 6 1], and 20 tokens. Each step's width,
  // in order: 20, 1, 4, 2, 4 (a partial prefill), 7, 3 -- then all four
  // decode together, narrowing as generations finish. Every static method and
  // forward_others runs, out of order, across pool growth from 16 rows, and
  // steps of 2, 3 and 7 tokens pad. Graph and eager runs must both reproduce
  // each prompt's unbatched greedy continuation, so padding touched no one
  // else's history.
  ASSERT_EQ(cases_.size(), 4u);
  const std::vector<Step> schedule = {
      {{3, 20}},
      {{3, 1}},
      {{1, 3}, {3, 1}},
      {{0, 1}, {1, 1}},
      {{2, 3}, {3, 1}},
      {{2, 4}, {0, 1}, {1, 1}, {3, 1}},
      {{0, 1}, {1, 1}, {3, 1}},
  };
  for (const bool graphs : {true, false}) {
    cb::CudaExecutorOptions options;
    options.cuda_graph_for_static_methods = graphs;
    auto exec = executor(options);
    ASSERT_NE(exec, nullptr);
    ASSERT_TRUE(exec->initialize());
    const auto generated = run_schedule(*exec, schedule);
    for (size_t i = 0; i < cases_.size(); ++i) {
      EXPECT_EQ(generated[i], cases_[i].expected)
          << "prompt " << i << (graphs ? " with graphs" : " eager");
    }
    for (const auto& method : exec->method_calls()) {
      EXPECT_GT(method.calls, 0u) << method.name;
    }
    EXPECT_GE(exec->kv_metrics().growth_count, 1);
  }
}

// Only the device_sampling program has the device samplers, so this suite is
// instantiated for it alone: a skipped instance would read, in CI, as the toy
// programs missing.
class CudaExecutorDeviceSamplingTest : public CudaExecutorTest {};

TEST_P(
    CudaExecutorDeviceSamplingTest,
    DeviceSamplerDrawsWhatTheHostSamplerDraws) {
  // dense/ has the same forwards and samples on the host. With one seed per
  // session, both must draw every token alike under top-k and top-p, with
  // mixed greedy/stochastic rows.
  const std::string host_dir = dir_.substr(0, dir_.rfind('/')) + "/dense";
  const std::vector<Step> schedule = {{{3, 20}}, {{0, 1}, {1, 3}, {2, 7}}};
  std::vector<batching::SamplingParams> policies(2);
  policies[0].temperature = 1.3f;
  policies[0].top_k = 3;
  policies[1].temperature = 0.8f;
  policies[1].top_p = 0.9f;
  for (const auto& policy : policies) {
    auto device = executor();
    auto host = executor_for(module_at(host_dir));
    ASSERT_NE(device, nullptr);
    ASSERT_NE(host, nullptr);
    ASSERT_TRUE(device->initialize());
    ASSERT_TRUE(host->initialize());
    ASSERT_TRUE(device->samples_on_device());
    ASSERT_FALSE(host->samples_on_device());
    const auto on_device = run_schedule(*device, schedule, policy);
    const auto on_host = run_schedule(*host, schedule, policy);
    EXPECT_EQ(on_device, on_host)
        << "temperature " << policy.temperature << " top_k " << policy.top_k
        << " top_p " << policy.top_p;
    // Sampling, not argmax: some generation leaves the greedy path.
    bool diverged = false;
    for (size_t i = 0; i < cases_.size(); ++i) {
      diverged |= on_device[i] != cases_[i].expected;
    }
    EXPECT_TRUE(diverged);
  }
}

TEST_P(CudaExecutorDeviceSamplingTest, KeyedSamplesDoNotDependOnBatching) {
  // Without top-k or top-p, each token is the Gumbel-max sample under noise
  // keyed by the session's seed and the token's position, so a different
  // schedule draws the same generations.
  batching::SamplingParams policy;
  policy.temperature = 1.0f;
  auto together = executor();
  auto apart = executor();
  ASSERT_NE(together, nullptr);
  ASSERT_NE(apart, nullptr);
  ASSERT_TRUE(together->initialize());
  ASSERT_TRUE(apart->initialize());
  const auto batched =
      run_schedule(*together, {{{3, 20}}, {{0, 1}, {1, 3}, {2, 7}}}, policy);
  const auto alone =
      run_schedule(*apart, {{{0, 1}}, {{1, 3}}, {{2, 7}}, {{3, 20}}}, policy);
  EXPECT_EQ(batched, alone);
  bool diverged = false;
  for (size_t i = 0; i < cases_.size(); ++i) {
    diverged |= batched[i] != cases_[i].expected;
  }
  EXPECT_TRUE(diverged);
}

TEST_P(CudaExecutorTest, PrefixCacheResumesFromACapturedPrompt) {
  // Each prompt's cold generation leaves a snapshot cloned at its prompt
  // boundary. That snapshot then serves the same prompt again and a prompt
  // extending it; both resume on the eager greedy path, so the clone carried
  // the prompt's exact KV and later writes did not disturb it.
  auto exec = executor();
  ASSERT_NE(exec, nullptr);
  batching::Runner runner(*exec, scheduler());
  batching::PrefixCache prefixes(2);
  constexpr int kKnown = 2;
  for (const Case& c : cases_) {
    if (c.prompt.size() < 2) {
      continue;
    }
    {
      auto cold = runner.open_session_async().get();
      ASSERT_TRUE(cold.has_value());
      auto capture = prefixes.capture_prompt(*cold, c.prompt);
      EXPECT_EQ(continue_on(*cold, c.prompt, kNewTokens, &capture), c.expected);
      EXPECT_TRUE(capture.collect());
    }

    auto same = prefixes.lookup(c.prompt);
    ASSERT_TRUE(same.has_value());
    EXPECT_EQ(same->matched_tokens, c.prompt.size() - 1);
    EXPECT_EQ(
        same->session.position(),
        static_cast<batching::Position>(c.prompt.size() - 1));
    EXPECT_EQ(
        continue_on(same->session, {c.prompt.back()}, kNewTokens), c.expected);

    std::vector<batching::Token> extended = c.prompt;
    extended.insert(
        extended.end(), c.expected.begin(), c.expected.begin() + kKnown);
    auto longer = prefixes.lookup(extended);
    ASSERT_TRUE(longer.has_value());
    EXPECT_EQ(longer->matched_tokens, c.prompt.size());
    const std::vector<batching::Token> suffix(
        extended.begin() + longer->matched_tokens, extended.end());
    EXPECT_EQ(
        continue_on(longer->session, suffix, kNewTokens - kKnown),
        std::vector<batching::Token>(
            c.expected.begin() + kKnown, c.expected.end()));
  }
  prefixes.clear();
  runner.shutdown();
  EXPECT_EQ(runner.metrics().steps_failed, 0u);
}

TEST_P(CudaExecutorCellTest, RefusesLimitsThePoolCannotHold) {
  // 8 sessions of the full 64-token context need 512 cells; the program has
  // 256.
  EXPECT_EQ(
      cb::CudaExecutor::create(module(), 8, kMaxContext, kBFloat16, 16, {})
          .error(),
      Error::InvalidArgument);
  // Longer than the model's context.
  EXPECT_EQ(
      cb::CudaExecutor::create(module(), 1, kMaxContext + 1, kBFloat16, 16, {})
          .error(),
      Error::InvalidArgument);
}

TEST(
    CudaExecutorHelionAttentionTest,
    PrefillRunsTheHelionMethodWhereItsKernelsRun) {
  const std::string_view helion = cb::kHelionAttentionDynamicMethod;
  const std::string_view plain = cb::kDynamicMethod;
  EXPECT_EQ(cb::dynamic_method(true, true, true), helion);
  EXPECT_EQ(cb::dynamic_method(true, false, true), plain);
  // A device its kernels are not built for keeps forward_others.
  EXPECT_EQ(cb::dynamic_method(true, true, false), plain);
  EXPECT_EQ(cb::dynamic_method(false, true, true), plain);
}

TEST(CudaExecutorHelionAttentionTest, RunsOnlyOnTheCapabilityItWasExportedFor) {
  // A program that records its capability runs the method only there: a
  // .pte exported on one GPU and served on another keeps forward_others.
  EXPECT_TRUE(cb::helion_attention_capability_matches(120, 12, 0));
  EXPECT_FALSE(cb::helion_attention_capability_matches(120, 8, 9));
  EXPECT_TRUE(cb::helion_attention_capability_matches(89, 8, 9));
  EXPECT_FALSE(cb::helion_attention_capability_matches(89, 12, 0));
  // One exported before the record: SM120, the only plan device then. An
  // untagged program's Helion method may hold SM120 kernels only, so an SM89
  // device keeps forward_others.
  EXPECT_TRUE(cb::helion_attention_capability_matches(std::nullopt, 12, 0));
  EXPECT_FALSE(cb::helion_attention_capability_matches(std::nullopt, 8, 9));
  EXPECT_FALSE(cb::helion_attention_capability_matches(std::nullopt, 10, 0));
}

TEST(CudaExecutorHelionAttentionTest, ChecksTheDeviceItIsGiven) {
  // The check reads the device it is given (initialize() passes the worker's),
  // not the calling thread's current one: a device past the last runs nothing.
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    count = 0;
  }
  EXPECT_FALSE(cb::helion_attention_device(std::nullopt, count));
  EXPECT_FALSE(cb::helion_attention_device(120, count));
}

TEST(CudaExecutorHelionAttentionTest, TheEnvironmentTurnsItOffInAnyCase) {
  const std::optional<bool> on = true;
  const std::optional<bool> off = false;
  for (const char* value : {"0", "false", "FALSE", "Off", "no", "NO"}) {
    EXPECT_EQ(cb::helion_attention_enabled(value), off) << value;
  }
  for (const char* value : {"1", "true", "True", "ON", "yes", ""}) {
    EXPECT_EQ(cb::helion_attention_enabled(value), on) << value;
  }
  EXPECT_EQ(cb::helion_attention_enabled(nullptr), on);
  for (const char* value : {"2", "disable", "of"}) {
    EXPECT_EQ(cb::helion_attention_enabled(value), std::nullopt) << value;
  }
}

TEST(CudaExecutorConfigTest, InvalidConfigIsRejectedBeforeLoading) {
  cb::CudaExecutorConfig config;
  EXPECT_EQ(cb::CudaExecutor::create(config).error(), Error::InvalidArgument);

  // A missing program must not mask invalid session limits, even without CUDA.
  config.model_path = "/nonexistent/cuda_executor_test/model.pte";
  config.load_mode = Module::LoadMode::File;
  config.max_sessions = 0;
  EXPECT_EQ(cb::CudaExecutor::create(config).error(), Error::InvalidArgument);

  config.max_sessions = 1;
  config.max_session_tokens = -1;
  EXPECT_EQ(cb::CudaExecutor::create(config).error(), Error::InvalidArgument);
}

TEST(CudaExecutorConfigTest, SequenceBudgetAboveExportIsRejectedBeforeInit) {
  const char* dir = std::getenv("ET_CUDA_BATCHING_TOY_DIR");
  if (dir == nullptr || *dir == '\0') {
    GTEST_SKIP() << "ET_CUDA_BATCHING_TOY_DIR is not set";
  }
  cb::CudaExecutorConfig config;
  config.model_path = std::string(dir) + "/sequence/model.pte";
  config.load_mode = Module::LoadMode::File;
  config.max_session_tokens = kMaxContext + 1;
  // No CUDA device or external weights are needed to reject a metadata limit.
  EXPECT_EQ(cb::CudaExecutor::create(config).error(), Error::InvalidArgument);
}

namespace {
class CudaExecutorSequenceTest : public CudaExecutorTest {};
} // namespace

TEST_P(CudaExecutorSequenceTest, SequenceBudgetCapsBackingRows) {
  // K and V each use two 16-wide BF16 heads, per physical column.
  constexpr int kRowBytes = 2 * 2 * 16 * sizeof(uint16_t);
  constexpr int kRingRows = 4 + kMaxStep - 1;
  constexpr int kRuntimeCap = 47;
  ASSERT_GE(cases_.size(), 2u);
  const Case& short_case = cases_[1];
  ASSERT_EQ(short_case.prompt.size(), 3u);
  ASSERT_FALSE(short_case.expected.empty());
  std::vector<std::vector<float>> reference_logits;
  for (const int token_budget : {0, kMaxContext, kRuntimeCap, 3}) {
    SCOPED_TRACE(token_budget);
    cb::CudaExecutorConfig config;
    config.model_path = dir_ + "/model.pte";
    config.data_files = {dir_ + "/aoti_cuda_blob.ptd"};
    config.load_mode = Module::LoadMode::File;
    config.max_session_tokens = token_budget;
    // Keep the uncapped reference fully allocated: if both runs grew, a copy
    // bug common to both could lose the same history and still compare equal.
    config.initial_capacity = token_budget == 0 ? kMaxContext
        : token_budget == 3                     ? -1
                                                : 16;
    config.options.cuda_graph_for_static_methods = false;
    auto created = cb::CudaExecutor::create(config);
    ASSERT_EQ(created.error(), Error::Ok);
    auto& exec = *created.get();
    ASSERT_TRUE(exec.initialize());
    const auto seq = exec.cache_control().seq_new();
    ASSERT_TRUE(seq.has_value());
    EXPECT_EQ(
        exec.max_session_tokens(),
        token_budget == 0 ? kMaxContext : token_budget);
    EXPECT_EQ(exec.preferred_batch_tokens(), static_cast<size_t>(kMaxStep));
    size_t logits_index = 0;
    auto compare_logits = [&](const cb::RawTargetOutput& out,
                              const std::vector<size_t>& selected) {
      EXPECT_EQ(out.selected_indices, selected);
      if (out.selected_indices != selected ||
          out.logits.scalar_type() != executorch::aten::ScalarType::Float ||
          out.logits.device_type() != executorch::aten::DeviceType::CPU ||
          out.logits.numel() <
              static_cast<int64_t>(selected.size()) * exec.vocab_size()) {
        return false;
      }
      const auto* logits = out.logits.const_data_ptr<float>();
      for (const size_t index : selected) {
        const auto* start = logits + index * exec.vocab_size();
        std::vector<float> row(start, start + exec.vocab_size());
        if (token_budget == 0) {
          reference_logits.push_back(std::move(row));
        } else {
          EXPECT_EQ(row, reference_logits.at(logits_index));
        }
        ++logits_index;
      }
      if (selected.size() == 2 && token_budget == 0) {
        // Catch an export that returns the same row for both selectors.
        EXPECT_NE(
            reference_logits[logits_index - 2],
            reference_logits[logits_index - 1]);
      }
      return true;
    };

    // The three-token prompt must run in forward_4 with padding, even when
    // one session has room for only three positions.
    cb::RawTargetStep step;
    step.tokens.assign(short_case.prompt.begin(), short_case.prompt.end());
    step.positions = {0, 1, 2};
    step.seq_ids = {*seq, *seq, *seq};
    step.logit_indices = {2};
    ASSERT_TRUE(exec.execute_raw(step, [&](const cb::RawTargetOutput& out) {
      const auto tokens = exec.argmax_rows(out.logits, 1);
      return tokens && tokens->front() == short_case.expected.front() &&
          compare_logits(out, {0});
    }));
    int position = 3;
    if (token_budget != 3) {
      // The equal budget grows 16 -> 32 -> 64, while the smaller one stops
      // at 47. The last step crosses the windowed layer's ring boundary.
      for (const int width : {13, 16, 15}) {
        step.tokens.assign(width, 1);
        step.positions.resize(width);
        std::iota(step.positions.begin(), step.positions.end(), position);
        step.seq_ids.assign(width, *seq);
        // The last token sees only this forward's writes (window 4, width
        // at least 13). The first also depends on history kept across growth.
        step.logit_indices = {0, width - 1};
        ASSERT_TRUE(exec.execute_raw(step, [&](const cb::RawTargetOutput& out) {
          return compare_logits(out, {0, 1});
        }));
        position += width;
      }
    }
    const auto kv = exec.kv_metrics();
    const int allocated = token_budget == 0 ? kMaxContext : token_budget;
    EXPECT_EQ(kv.logical_length, position);
    EXPECT_EQ(kv.flat_capacity, allocated);
    EXPECT_EQ(kv.physical_columns, 2); // One owner and scratch.
    EXPECT_EQ(
        kv.allocated_bytes,
        kv.physical_columns * kRowBytes *
            (allocated + std::min(allocated, kRingRows)));
    EXPECT_EQ(logits_index, token_budget == 3 ? 1u : 7u);
    EXPECT_EQ(kv.growth_count, token_budget == 0 || token_budget == 3 ? 0 : 2);
  }
}

INSTANTIATE_TEST_SUITE_P(
    Toy,
    CudaExecutorSequenceTest,
    ::testing::Values("sequence"));

TEST_P(CudaExecutorCellTest, ConfigAutoBudgetRespectsContextAndPaddingCell) {
  const std::vector<std::pair<int, int>> limits = {
      {1, kMaxContext}, {4, 63}, {8, 31}};
  for (const auto& [sessions, expected_budget] : limits) {
    SCOPED_TRACE(sessions);
    cb::CudaExecutorConfig config;
    config.model_path = dir_ + "/model.pte";
    config.data_files = {dir_ + "/aoti_cuda_blob.ptd"};
    config.load_mode = Module::LoadMode::File;
    config.max_sessions = sessions;
    config.initial_capacity = 16;
    config.options.cuda_graph_for_static_methods = false;
    auto created = cb::CudaExecutor::create(config);
    ASSERT_EQ(created.error(), Error::Ok);
    auto exec = std::move(created.get());
    ASSERT_NE(exec, nullptr);
    EXPECT_EQ(exec->max_session_tokens(), expected_budget);
    EXPECT_LT(exec->max_session_tokens() * sessions, kMaxCells);
    // The toy export publishes a 32-entry vocabulary.
    EXPECT_EQ(exec->vocab_size(), 32);
  }
}

TEST_P(CudaExecutorCellTest, ConfiguredBudgetsMatchEagerGreedy) {
  ASSERT_EQ(cases_.size(), 4u);
  for (const int token_budget : {0, 32}) {
    SCOPED_TRACE(token_budget);
    cb::CudaExecutorConfig config;
    config.model_path = dir_ + "/model.pte";
    config.data_files = {dir_ + "/aoti_cuda_blob.ptd"};
    config.load_mode = Module::LoadMode::File;
    config.max_sessions = 4;
    config.max_session_tokens = token_budget;
    config.kv_dtype = kBFloat16;
    config.initial_capacity = 16;
    config.options.cuda_graph_for_static_methods = false;
    auto created = cb::CudaExecutor::create(config);
    ASSERT_EQ(created.error(), Error::Ok);
    auto exec = std::move(created.get());
    ASSERT_NE(exec, nullptr);
    EXPECT_EQ(exec->max_session_tokens(), token_budget == 0 ? 63 : 32);
    batching::Runner runner(*exec, scheduler());
    const auto generations = generate(runner, prompts());
    runner.shutdown();
    ASSERT_EQ(generations.size(), cases_.size());
    for (size_t i = 0; i < cases_.size(); ++i) {
      EXPECT_EQ(generations[i].reason, batching::FinishReason::NewTokenLimit)
          << "prompt " << i;
      EXPECT_EQ(generations[i].tokens, cases_[i].expected) << "prompt " << i;
    }
    EXPECT_EQ(runner.metrics().steps_failed, 0u);
  }
}

TEST_P(CudaExecutorCellTest, ConfigRefusesOvercommitAndLegacyZeroBudget) {
  cb::CudaExecutorConfig config;
  config.model_path = dir_ + "/model.pte";
  config.data_files = {dir_ + "/aoti_cuda_blob.ptd"};
  config.load_mode = Module::LoadMode::File;
  config.max_sessions = 8;
  config.max_session_tokens = kMaxContext;
  config.initial_capacity = 16;
  config.options.cuda_graph_for_static_methods = false;
  EXPECT_EQ(cb::CudaExecutor::create(config).error(), Error::InvalidArgument);

  // Reserving the padding row leaves no token per session at 256 sessions.
  config.max_sessions = kMaxCells;
  config.max_session_tokens = 0;
  EXPECT_EQ(cb::CudaExecutor::create(config).error(), Error::InvalidArgument);
  EXPECT_EQ(
      cb::CudaExecutor::create(module(), 4, 0, kBFloat16, 16, {}).error(),
      Error::InvalidArgument);
}

TEST_P(CudaExecutorTest, KVStorageMustMatchTheProgram) {
  using ::executorch::extension::llm::cache::KVQuantImpl;
  using ::executorch::extension::llm::cache::KVStorage;
  cb::CudaExecutorConfig config;
  config.model_path = dir_ + "/model.pte";
  config.data_files = {dir_ + "/aoti_cuda_blob.ptd"};
  config.load_mode = Module::LoadMode::File;
  config.max_sessions = 4;
  config.initial_capacity = 16;
  config.options.cuda_graph_for_static_methods = false;
  // The toy stores floating K/V on its windowed layer, and on its
  // full-history one unless that stores NVFP4.
  const bool nvfp4 = std::string(GetParam()) == "nvfp4";
  const KVStorage held = nvfp4 ? KVStorage::NVFP4 : KVStorage::FP32;
  const std::string held_name = nvfp4 ? "nvfp4" : "fp32";
  EXPECT_EQ(cb::CudaExecutor::create(config).error(), Error::Ok);
  config.kv_storage = held;
  EXPECT_EQ(cb::CudaExecutor::create(config).error(), Error::Ok);
  for (const auto& [storage, name] :
       std::initializer_list<std::pair<KVStorage, const char*>>{
           {KVStorage::FP32, "fp32"},
           {KVStorage::Q4_GS32_ZPF16, "q4_gs32_zpf16"},
           {KVStorage::Q4_1, "q4_1"},
           {KVStorage::NVFP4, "nvfp4"}}) {
    if (storage == held) {
      continue;
    }
    const std::string message = std::string("asks layer 0 for ") + name +
        " storage, but the program stores " + held_name;
    SCOPED_TRACE(message);
    config.kv_storage = storage;
    ::testing::internal::CaptureStderr();
    const Error error = cb::CudaExecutor::create(config).error();
    const std::string log = ::testing::internal::GetCapturedStderr();
    EXPECT_EQ(error, Error::InvalidArgument);
#if ET_LOG_ENABLED
    EXPECT_NE(log.find(message), std::string::npos) << log;
#endif
  }
  // FP32 layers ignore kv_quant_impl; the CUDA cache stores quantized layers
  // packed and refuses to emulate them.
  config.kv_storage.reset();
  config.kv_quant_impl = KVQuantImpl::Emulated;
  if (nvfp4) {
    EXPECT_NE(cb::CudaExecutor::create(config).error(), Error::Ok);
    return;
  }
  EXPECT_EQ(cb::CudaExecutor::create(config).error(), Error::Ok);
}

INSTANTIATE_TEST_SUITE_P(
    Toy,
    CudaExecutorTest,
    ::testing::Values("dense", "sparse", "device_sampling", "nvfp4"));

INSTANTIATE_TEST_SUITE_P(
    Toy,
    CudaExecutorCellTest,
    ::testing::Values("dense", "sparse", "device_sampling"));

INSTANTIATE_TEST_SUITE_P(
    Toy,
    CudaExecutorDeviceSamplingTest,
    ::testing::Values("device_sampling"));

namespace {

// Must match export_toy_decoder.py's mg_widths artifact.
constexpr int kWidthsMaxStep = 96;
constexpr int kWidthsMaxCells = 1024;

int next_pow2(int n) {
  int p = 1;
  while (p < n) {
    p *= 2;
  }
  return p;
}

// Muse Glimmer's method set: forward_{1,2,...,64} and forward_others from 64.
class CudaExecutorWidthsTest : public CudaExecutorTest {};

} // namespace

// Steps of every width 1..65 (and 96, 97), each a random mix of sequences and
// chunk lengths: a static method's step pads up to the next power of two and
// drops the padding's rows, 65..96 runs forward_others unpadded, and 97 slices.
// Every output a step asks for is the eager greedy successor, so padding
// neither reaches a real row nor disturbs a later step through the cache.
TEST_P(CudaExecutorWidthsTest, EveryStepWidthUpTo65MatchesEagerGreedy) {
  const int sessions = static_cast<int>(cases_.size());
  ASSERT_LT(sessions * kMaxContext, kWidthsMaxCells);
  for (const bool graphs : {true, false}) {
    SCOPED_TRACE(graphs ? "cuda graphs" : "eager");
    cb::CudaExecutorOptions options;
    options.cuda_graph_for_static_methods = graphs;
    auto created = cb::CudaExecutor::create(
        module(),
        sessions,
        kMaxContext,
        kBFloat16,
        /*initial_capacity=*/16,
        options);
    ASSERT_EQ(created.error(), Error::Ok);
    auto& exec = *created.get();
    ASSERT_TRUE(exec.initialize());
    ASSERT_EQ(
        exec.preferred_batch_tokens(), static_cast<size_t>(kWidthsMaxStep));

    // Teacher forcing: each sequence is its prompt and eager continuation, so
    // a step may end any chunk at a position whose successor is known.
    std::vector<std::shared_ptr<const std::vector<batching::Token>>> seqs;
    for (const Case& c : cases_) {
      auto full = c.prompt;
      full.insert(full.end(), c.expected.begin(), c.expected.end());
      ASSERT_LE(full.size(), static_cast<size_t>(kMaxContext));
      seqs.push_back(std::make_shared<const std::vector<batching::Token>>(
          std::move(full)));
    }
    std::vector<batching::SessionId> sids(sessions, -1);
    std::vector<size_t> fed(sessions, 0);
    auto reset = [&] {
      for (int i = 0; i < sessions; ++i) {
        if (sids[i] >= 0) {
          exec.close_session(sids[i]);
        }
        auto sid = exec.open_session();
        ASSERT_TRUE(sid.has_value());
        sids[i] = *sid;
        exec.set_sampling(sids[i], {}, 0);
        fed[i] = 0;
      }
    };
    // Each sequence's last token has no known successor, so it is never fed.
    auto remaining = [&](int i) { return seqs[i]->size() - 1 - fed[i]; };
    reset();

    std::vector<int> widths;
    for (int round = 0; round < 6; ++round) {
      for (int n = 1; n <= 65; ++n) {
        widths.push_back(n);
      }
      widths.push_back(kWidthsMaxStep);
      widths.push_back(kWidthsMaxStep + 1);
    }
    std::mt19937 rng(1234);
    std::shuffle(widths.begin(), widths.end(), rng);

    size_t checked = 0;
    for (const int n : widths) {
      SCOPED_TRACE("step of " + std::to_string(n));
      size_t total = 0;
      for (int i = 0; i < sessions; ++i) {
        total += remaining(i);
      }
      if (total < static_cast<size_t>(n)) {
        reset();
      }
      // A random subset and split of the sequences that sums to n, each
      // sequence at most once.
      std::vector<int> order(sessions);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng);
      size_t after = 0;
      for (const int i : order) {
        after += remaining(i);
      }
      batching::BatchInput batch;
      std::vector<int> owner;
      size_t left = static_cast<size_t>(n);
      for (const int i : order) {
        after -= remaining(i);
        if (left == 0 || remaining(i) == 0) {
          continue;
        }
        const size_t most = std::min(remaining(i), left);
        // Enough that the sequences after this one can cover the rest.
        const size_t least = left > after ? left - after : 0;
        if (most < least || (least == 0 && rng() % 3 == 0)) {
          continue;
        }
        const size_t take = std::uniform_int_distribution<size_t>(
            std::max<size_t>(least, 1), most)(rng);
        const size_t end = fed[i] + take;
        // Ask for the chunk's last row whenever its successor is known, but
        // not always, so some steps want none.
        const bool known = end >= cases_[i].prompt.size();
        batch.inputs.push_back(batching::Input{
            sids[i], known && rng() % 4 != 0, fed[i], take, seqs[i], 0});
        owner.push_back(i);
        left -= take;
      }
      ASSERT_EQ(left, 0u);
      ASSERT_EQ(batch.size(), static_cast<size_t>(n));

      const auto before = exec.method_calls();
      batching::BatchOutput out;
      ASSERT_TRUE(exec.execute(batch, out));
      const auto calls = exec.method_calls();

      // The method(s) the width runs through.
      std::map<std::string, std::uint64_t> ran;
      for (size_t m = 0; m < calls.size(); ++m) {
        if (calls[m].calls != before[m].calls) {
          ran[calls[m].name] = calls[m].calls - before[m].calls;
        }
      }
      std::map<std::string, std::uint64_t> want;
      if (n <= 64) {
        want["forward_" + std::to_string(next_pow2(n))] = 1;
      } else if (n <= kWidthsMaxStep) {
        want["forward_others"] = 1;
      } else {
        want["forward_others"] = 1;
        want["forward_" + std::to_string(next_pow2(n - kWidthsMaxStep))] = 1;
      }
      EXPECT_EQ(ran, want);

      ASSERT_EQ(out.outputs.size(), batch.inputs.size());
      for (size_t j = 0; j < batch.inputs.size(); ++j) {
        const int i = owner[j];
        const auto& input = batch.inputs[j];
        const size_t end = input.offset + input.size;
        if (input.produce_output) {
          ASSERT_TRUE(out.outputs[j].has_value()) << "sequence " << i;
          EXPECT_EQ(out.outputs[j]->sid, sids[i]);
          ASSERT_EQ(out.outputs[j]->tokens.size(), 1u);
          EXPECT_EQ(out.outputs[j]->tokens[0], (*seqs[i])[end])
              << "sequence " << i << " after " << end << " tokens";
          ++checked;
        } else {
          EXPECT_FALSE(out.outputs[j].has_value()) << "sequence " << i;
        }
        fed[i] = end;
      }
    }
    EXPECT_GT(checked, widths.size());
    for (const batching::SessionId sid : sids) {
      exec.close_session(sid);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Toy,
    CudaExecutorWidthsTest,
    ::testing::Values("mg_widths"));

namespace {

// Must match export_toy_decoder.py.
constexpr int kVocab = 32;
constexpr int kDim = 64;
constexpr std::uint16_t kEmbedScaleBits = 0x4080; // bf16 4.0

// A prompt of token rows and rows from device memory, as a vision prompt is.
struct Segment {
  std::vector<batching::Token> tokens;
  int device_rows = 0;
};

struct ToyPrompt {
  // Device rows hold a placeholder token, which no one embeds.
  std::vector<std::int64_t> tokens;
  // Host [rows, kDim] bf16: every row as the program should see it.
  std::vector<std::uint16_t> rows;
  // Into one device tensor holding every device row of the prompt.
  std::vector<cb::EmbeddingSpan> spans;
};

::executorch::extension::TensorPtr upload(
    const std::uint16_t* rows,
    std::size_t count) {
  void* data = nullptr;
  EXPECT_EQ(
      cudaMalloc(&data, count * kDim * sizeof(std::uint16_t)), cudaSuccess);
  EXPECT_EQ(
      cudaMemcpy(
          data,
          rows,
          count * kDim * sizeof(std::uint16_t),
          cudaMemcpyHostToDevice),
      cudaSuccess);
  return ::executorch::extension::make_tensor_ptr(
      {1,
       static_cast<::executorch::aten::SizesType>(count),
       static_cast<::executorch::aten::SizesType>(kDim)},
      data,
      ::executorch::aten::ScalarType::BFloat16,
      ::executorch::aten::Device(::executorch::aten::DeviceType::CUDA, 0),
      ::executorch::aten::TensorShapeDynamism::STATIC,
      [](void* ptr) { (void)cudaFree(ptr); });
}

ToyPrompt make_prompt(const std::vector<Segment>& segments) {
  ToyPrompt prompt;
  std::vector<std::uint16_t> device_rows;
  std::vector<std::pair<std::size_t, std::size_t>> runs;
  for (const auto& segment : segments) {
    for (const auto token : segment.tokens) {
      prompt.tokens.push_back(static_cast<std::int64_t>(token));
      prompt.rows.resize(prompt.rows.size() + kDim, 0);
      prompt.rows[prompt.rows.size() - kDim + token] = kEmbedScaleBits;
    }
    if (segment.device_rows > 0) {
      runs.emplace_back(prompt.tokens.size(), segment.device_rows);
    }
    for (int r = 0; r < segment.device_rows; ++r) {
      prompt.tokens.push_back(0);
      for (int d = 0; d < kDim; ++d) {
        // Multiples of 1/16 in [-0.5, 0.5], exact in bf16, distinct per row.
        const int step = static_cast<int>(
            (prompt.tokens.size() * 31 + d * 7 + runs.size() * 13) % 17);
        const float value = (step - 8) / 16.0f;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        prompt.rows.push_back(static_cast<std::uint16_t>(bits >> 16));
      }
      device_rows.insert(
          device_rows.end(), prompt.rows.end() - kDim, prompt.rows.end());
    }
  }
  if (!runs.empty()) {
    auto pool = upload(device_rows.data(), device_rows.size() / kDim);
    std::size_t source_row = 0;
    for (const auto& [row, count] : runs) {
      prompt.spans.push_back({row, count, pool, source_row});
      source_row += count;
    }
  }
  return prompt;
}

// Each row's logits, in row order, from one raw step of every row of `prompt`
// at positions [0, rows) of a new sequence; and, with `taps`, the step's taps.
// The step runs through `spans`, else `prompt`'s host rows, else, with
// `tokens_only`, the token forwards.
std::vector<float> run_rows(
    cb::CudaExecutor& exec,
    const ToyPrompt& prompt,
    std::optional<std::vector<cb::EmbeddingSpan>> spans,
    std::vector<std::uint16_t>* taps = nullptr,
    bool tokens_only = false) {
  const auto seq = exec.cache_control().seq_new();
  EXPECT_TRUE(seq.has_value());
  const std::size_t total = prompt.tokens.size();
  cb::RawTargetStep step;
  step.tokens = prompt.tokens;
  step.seq_ids.assign(total, seq.value_or(0));
  for (std::size_t i = 0; i < total; ++i) {
    step.positions.push_back(static_cast<std::int64_t>(i));
    step.logit_indices.push_back(static_cast<std::int64_t>(i));
  }
  if (spans) {
    step.embedding_spans = std::move(spans);
  } else if (!tokens_only) {
    std::vector<std::uint8_t> bytes(prompt.rows.size() * sizeof(std::uint16_t));
    std::memcpy(bytes.data(), prompt.rows.data(), bytes.size());
    step.embeddings = ::executorch::extension::make_tensor_ptr(
        {1,
         static_cast<::executorch::aten::SizesType>(total),
         static_cast<::executorch::aten::SizesType>(kDim)},
        std::move(bytes),
        ::executorch::aten::ScalarType::BFloat16);
  }
  std::vector<float> logits(total * kVocab, NAN);
  const bool ok = exec.execute_raw(step, [&](const cb::RawTargetOutput& out) {
    const auto rows = out.selected_indices.size();
    std::vector<float> host(rows * kVocab);
    EXPECT_EQ(out.logits.scalar_type(), ::executorch::aten::ScalarType::Float);
    EXPECT_EQ(
        cudaMemcpy(
            host.data(),
            out.logits.const_data_ptr(),
            host.size() * sizeof(float),
            cudaMemcpyDefault),
        cudaSuccess);
    for (std::size_t r = 0; r < rows; ++r) {
      const auto row = step.logit_indices[out.selected_indices[r]];
      std::copy_n(
          host.begin() + r * kVocab, kVocab, logits.begin() + row * kVocab);
    }
    if (taps) {
      if (out.taps == nullptr || out.taps->size(2) != kDim ||
          out.taps->scalar_type() != ::executorch::aten::ScalarType::BFloat16) {
        ADD_FAILURE() << "the step's taps are not [1, rows, " << kDim
                      << "] bf16";
        return false;
      }
      const auto offset = static_cast<std::size_t>(out.offset) * kDim;
      const auto length = static_cast<std::size_t>(out.length) * kDim;
      taps->resize(offset + length);
      EXPECT_EQ(
          cudaMemcpy(
              taps->data() + offset,
              out.taps->const_data_ptr(),
              length * sizeof(std::uint16_t),
              cudaMemcpyDefault),
          cudaSuccess);
    }
    return true;
  });
  EXPECT_TRUE(ok);
  exec.cache_control().seq_rm(seq.value_or(0));
  return logits;
}

// The whole prompt as one device span, assembled on the host.
std::vector<cb::EmbeddingSpan> host_assembled_spans(const ToyPrompt& prompt) {
  const std::size_t total = prompt.tokens.size();
  return {{0, total, upload(prompt.rows.data(), total), 0}};
}

// Every row ran (no NaN left) and both agree bit for bit.
bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
  const auto finite = [](float value) { return std::isfinite(value); };
  return a.size() == b.size() && std::all_of(a.begin(), a.end(), finite) &&
      std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Every row ran, and both agree to 1e-3 of the largest logit: two programs
// compile separately and can pick different kernels.
bool close(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) {
    return false;
  }
  float error = 0.0f;
  float largest = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return false;
    }
    error = std::max(error, std::abs(a[i] - b[i]));
    largest = std::max(largest, std::abs(b[i]));
  }
  return largest > 0.0f && error <= 1e-3f * largest;
}

// Every element ran, and each pair agrees to four bf16 ulps of the larger,
// or near zero to one bf16 ulp of the largest element: bf16 taps from
// separately compiled programs.
bool bf16_close(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) {
    return false;
  }
  float largest = 0.0f;
  for (const float value : b) {
    largest = std::max(largest, std::abs(value));
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
        std::abs(a[i] - b[i]) >
            4.0f * 0x1p-7f * std::max(std::abs(a[i]), std::abs(b[i])) +
                0x1p-8f * largest) {
      return false;
    }
  }
  return largest > 0.0f;
}

std::vector<float> from_bf16(const std::vector<std::uint16_t>& bits) {
  std::vector<float> values(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    values[i] = ::executorch::aten::BFloat16(
        bits[i], ::executorch::aten::BFloat16::from_bits());
  }
  return values;
}

// A prepared prompt for the executor's own steps.
class ToyPrepared final : public batching::PreparedInput {
 public:
  explicit ToyPrepared(std::shared_ptr<const ToyPrompt> prompt)
      : prompt(std::move(prompt)) {}
  const void* kind() const override {
    return &kKind;
  }
  std::size_t size() const override {
    return prompt->tokens.size();
  }
  batching::PreparedInputPtr suffix(std::size_t) const override {
    return nullptr;
  }
  static char kKind;
  const std::shared_ptr<const ToyPrompt> prompt;
};
char ToyPrepared::kKind;

// Both ABIs' embedders over toy prompts and token feedback.
cb::InputEmbedder toy_embedder() {
  const auto slices = [](const std::vector<batching::Input>& inputs) {
    ToyPrompt step;
    for (const auto& input : inputs) {
      const ToyPrompt* prompt = nullptr;
      ToyPrompt feedback;
      if (const auto* tokens =
              std::get_if<batching::TokenInputPtr>(&input.payload)) {
        feedback = make_prompt({{**tokens}});
        prompt = &feedback;
      } else {
        prompt = static_cast<const ToyPrepared&>(
                     *std::get<batching::PreparedInputPtr>(input.payload))
                     .prompt.get();
      }
      const std::size_t base = step.tokens.size();
      const std::size_t end = input.offset + input.size;
      step.tokens.insert(
          step.tokens.end(),
          prompt->tokens.begin() + input.offset,
          prompt->tokens.begin() + end);
      step.rows.insert(
          step.rows.end(),
          prompt->rows.begin() + input.offset * kDim,
          prompt->rows.begin() + end * kDim);
      for (const auto& span : prompt->spans) {
        const std::size_t from = std::max(span.row, input.offset);
        const std::size_t until = std::min(span.row + span.count, end);
        if (from < until) {
          step.spans.push_back(
              {base + from - input.offset,
               until - from,
               span.source,
               span.source_row + from - span.row});
        }
      }
    }
    return step;
  };
  return {
      nullptr,
      [](const batching::PreparedInput& input) {
        return input.kind() == &ToyPrepared::kKind;
      },
      [slices](const std::vector<batching::Input>& inputs)
          -> ::executorch::runtime::Result<::executorch::extension::TensorPtr> {
        auto step = slices(inputs);
        std::vector<std::uint8_t> bytes(
            step.rows.size() * sizeof(std::uint16_t));
        std::memcpy(bytes.data(), step.rows.data(), bytes.size());
        return ::executorch::extension::make_tensor_ptr(
            {1,
             static_cast<::executorch::aten::SizesType>(step.tokens.size()),
             kDim},
            std::move(bytes),
            ::executorch::aten::ScalarType::BFloat16);
      },
      [slices](const std::vector<batching::Input>& inputs)
          -> ::executorch::runtime::Result<cb::EmbeddingPlan> {
        auto step = slices(inputs);
        return cb::EmbeddingPlan{std::move(step.tokens), std::move(step.spans)};
      }};
}

class CudaExecutorEmbeddingsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      GTEST_SKIP() << "CUDA device required";
    }
    const char* dir = std::getenv("ET_CUDA_BATCHING_TOY_DIR");
    if (dir == nullptr || *dir == '\0') {
      GTEST_SKIP() << "ET_CUDA_BATCHING_TOY_DIR is not set; run "
                      "export_toy_decoder.py first";
    }
    dir_ = dir;
  }

  std::unique_ptr<cb::CudaExecutor> executor(
      const char* artifact,
      std::optional<cb::InputEmbedder> embedder = std::nullopt,
      cb::CudaExecutorOptions options = {}) const {
    auto created = cb::CudaExecutor::create(
        module(artifact),
        /*max_sessions=*/2,
        kMaxContext,
        kBFloat16,
        /*initial_capacity=*/16,
        options);
    EXPECT_EQ(created.error(), Error::Ok) << artifact;
    if (!created.ok()) {
      return nullptr;
    }
    auto exec = std::move(created.get());
    if (embedder) {
      EXPECT_EQ(exec->set_input_embedder(std::move(*embedder)), Error::Ok);
    }
    EXPECT_TRUE(exec->initialize()) << artifact;
    return exec;
  }

  std::unique_ptr<Module> module(const char* artifact) const {
    const auto dir = dir_ + "/" + artifact;
    return std::make_unique<Module>(
        dir + "/model.pte",
        std::vector<std::string>{dir + "/aoti_cuda_blob.ptd"},
        Module::LoadMode::File,
        /*event_tracer=*/nullptr,
        /*memory_allocator=*/nullptr,
        /*temp_allocator=*/nullptr,
        /*share_memory_arenas=*/false);
  }

  // Image at the start, middle and end, several images, none, nothing but
  // device rows, and a prompt wider than one forward_from_embeddings step.
  static std::vector<std::vector<Segment>> layouts() {
    return {
        {{{3, 5, 9}}},
        {{{}, 4}, {{7, 2, 11}}},
        {{{1, 6}}, {{}, 3}, {{8, 8, 4}}},
        {{{2, 9, 13, 5}}, {{}, 5}},
        {{{4}}, {{}, 2}, {{6, 1}}, {{}, 3}, {{10}}, {{}, 1}, {{12, 3}}},
        {{{}, 6}},
        {{{5, 7}}, {{}, 12}, {{9, 1, 3}}, {{}, 20}, {{2, 4, 6, 8}}},
    };
  }

  std::string dir_;
};

} // namespace

TEST_F(CudaExecutorEmbeddingsTest, DeviceAssemblyMatchesHostAssembledRows) {
  for (const char* artifact :
       {"embeddings_device", "embeddings_device_sampling"}) {
    SCOPED_TRACE(artifact);
    auto exec = executor(artifact);
    ASSERT_NE(exec, nullptr);
    EXPECT_TRUE(exec->embeds_on_device());
    for (const auto& layout : layouts()) {
      const auto prompt = make_prompt(layout);
      SCOPED_TRACE(prompt.tokens.size());
      const auto assembled = run_rows(*exec, prompt, prompt.spans);
      const auto reference =
          run_rows(*exec, prompt, host_assembled_spans(prompt));
      EXPECT_TRUE(bitwise_equal(assembled, reference));
    }
  }
}

TEST_F(
    CudaExecutorEmbeddingsTest,
    DeviceAssemblyMatchesHostAssembledRowsOnACallerStream) {
  // The backend runs eagerly on a caller's stream: it refuses one with graphs.
  cb::CudaExecutorOptions options;
  options.cuda_graph_for_static_methods = false;
  auto exec = executor("embeddings_device", std::nullopt, options);
  ASSERT_NE(exec, nullptr);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  {
    ::executorch::extension::cuda::CallerStreamGuard guard(stream);
    for (const auto& layout : layouts()) {
      const auto prompt = make_prompt(layout);
      SCOPED_TRACE(prompt.tokens.size());
      const auto assembled = run_rows(*exec, prompt, prompt.spans);
      const auto reference =
          run_rows(*exec, prompt, host_assembled_spans(prompt));
      EXPECT_TRUE(bitwise_equal(assembled, reference));
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(CudaExecutorEmbeddingsTest, DeviceProgramMatchesTheHostProgram) {
  auto host = executor("embeddings_host");
  auto device = executor("embeddings_device");
  ASSERT_NE(host, nullptr);
  ASSERT_NE(device, nullptr);
  EXPECT_FALSE(host->embeds_on_device());
  for (const auto& layout : layouts()) {
    const auto prompt = make_prompt(layout);
    SCOPED_TRACE(prompt.tokens.size());
    EXPECT_TRUE(close(
        run_rows(*device, prompt, prompt.spans),
        run_rows(*host, prompt, std::nullopt)));
  }
}

TEST_F(CudaExecutorEmbeddingsTest, RefusesDeviceInputsItCannotAssemble) {
  const auto data = dir_ + "/embeddings_device/aoti_cuda_blob.ptd";
  const auto create = [&](const char* name) {
    return cb::CudaExecutor::create(
               std::make_unique<Module>(
                   dir_ + "/embeddings_refused/" + name + ".pte",
                   std::vector<std::string>{data},
                   Module::LoadMode::File),
               /*max_sessions=*/2,
               kMaxContext,
               kBFloat16,
               /*initial_capacity=*/16)
        .error();
  };
  // The rewrite itself keeps the program valid.
  EXPECT_EQ(create("unchanged"), Error::Ok);
  for (const char* name :
       {"host_and_device_inputs",
        "planned_input",
        "inputs_on_two_devices",
        "no_embed_text",
        "embed_text_float_rows",
        "embed_text_host_rows",
        "embed_text_device_tokens",
        "embed_text_narrow_tokens",
        "embed_text_wrong_hidden",
        "embed_text_rows_on_another_device"}) {
    EXPECT_EQ(create(name), Error::InvalidProgram) << name;
  }
}

TEST_F(CudaExecutorEmbeddingsTest, PreparedPromptsGenerateAsOnTheHostProgram) {
  const auto prompt = std::make_shared<const ToyPrompt>(
      make_prompt({{{3, 1}}, {{}, 4}, {{9, 2, 6}}, {{}, 3}}));
  std::vector<std::vector<batching::Token>> generations;
  for (const char* artifact :
       {"embeddings_host", "embeddings_device", "embeddings_device_sampling"}) {
    SCOPED_TRACE(artifact);
    auto exec = executor(artifact, toy_embedder());
    ASSERT_NE(exec, nullptr);
    const auto sid = exec->open_session();
    ASSERT_TRUE(sid);
    exec->set_sampling(*sid, {}, 0);
    batching::PreparedInputPtr prepared =
        std::make_shared<const ToyPrepared>(prompt);
    ASSERT_TRUE(exec->accepts(*prepared));
    // Prefill in two slices that split the first device run.
    const std::size_t split = 4;
    batching::BatchOutput out;
    ASSERT_TRUE(exec->execute({{{*sid, false, 0, split, prepared, 0}}}, out));
    ASSERT_TRUE(exec->execute(
        {{{*sid, true, split, prompt->tokens.size() - split, prepared, 0}}},
        out));
    ASSERT_TRUE(out.outputs[0]);
    std::vector<batching::Token> tokens{out.outputs[0]->tokens.at(0)};
    for (int i = 1; i < kNewTokens; ++i) {
      batching::BatchOutput next;
      ASSERT_TRUE(exec->execute(
          {{{*sid,
             true,
             0,
             1,
             std::make_shared<const std::vector<batching::Token>>(
                 std::vector<batching::Token>{tokens.back()}),
             static_cast<batching::Position>(
                 prompt->tokens.size() + tokens.size() - 1)}}},
          next));
      ASSERT_TRUE(next.outputs[0]);
      tokens.push_back(next.outputs[0]->tokens.at(0));
    }
    std::uint64_t embedded = 0;
    for (const auto& method : exec->method_calls()) {
      if (method.name == cb::kEmbeddingsMethod) {
        embedded = method.calls;
      }
    }
    EXPECT_EQ(embedded, 2u);
    exec->close_session(*sid);
    generations.push_back(std::move(tokens));
  }
  EXPECT_EQ(generations[1], generations[0]);
  EXPECT_EQ(generations[2], generations[0]);
}

TEST_F(CudaExecutorEmbeddingsTest, RejectsPlansTheProgramCannotTake) {
  auto device = executor("embeddings_device");
  auto host = executor("embeddings_host");
  ASSERT_NE(device, nullptr);
  ASSERT_NE(host, nullptr);
  const auto prompt = make_prompt({{{3, 5}}, {{}, 3}, {{7, 1}}, {{}, 2}});
  const auto total = prompt.tokens.size();
  const auto pool = prompt.spans.front().source;

  const auto rejects = [](cb::CudaExecutor& exec,
                          const ToyPrompt& prompt,
                          std::optional<std::vector<cb::EmbeddingSpan>> spans,
                          bool host_rows) {
    const auto seq = exec.cache_control().seq_new();
    cb::RawTargetStep step;
    const auto total = prompt.tokens.size();
    step.tokens = prompt.tokens;
    step.seq_ids.assign(total, seq.value_or(0));
    for (std::size_t i = 0; i < total; ++i) {
      step.positions.push_back(static_cast<std::int64_t>(i));
    }
    step.logit_indices.push_back(static_cast<std::int64_t>(total) - 1);
    step.embedding_spans = std::move(spans);
    if (host_rows) {
      step.embeddings = ::executorch::extension::make_tensor_ptr(
          {1, static_cast<::executorch::aten::SizesType>(total), kDim},
          std::vector<std::uint8_t>(total * kDim * 2),
          ::executorch::aten::ScalarType::BFloat16);
    }
    const bool ran =
        exec.execute_raw(step, [](const cb::RawTargetOutput&) { return true; });
    const int written = exec.cache_control().pos(seq.value_or(0));
    exec.cache_control().seq_rm(seq.value_or(0));
    return !ran && written == 0;
  };

  EXPECT_FALSE(rejects(*device, prompt, prompt.spans, false));
  // The program's ABI decides: no host rows on the device program, no spans on
  // the host program, and never both.
  EXPECT_TRUE(rejects(*device, prompt, std::nullopt, true));
  EXPECT_TRUE(rejects(*host, prompt, prompt.spans, false));
  EXPECT_TRUE(rejects(*device, prompt, prompt.spans, true));

  auto bad = [&](auto&& edit) {
    auto plan = prompt;
    edit(plan);
    return rejects(*device, plan, plan.spans, false);
  };
  // Every token must be in the vocabulary, placeholders under spans too.
  EXPECT_TRUE(bad([](auto& plan) { plan.tokens[0] = kVocab; }));
  EXPECT_TRUE(bad([](auto& plan) { plan.tokens[1] = -1; }));
  EXPECT_TRUE(bad([](auto& plan) { plan.tokens[2] = kVocab + 100; }));
  EXPECT_TRUE(bad([](auto& plan) { std::swap(plan.spans[0], plan.spans[1]); }));
  EXPECT_TRUE(
      bad([](auto& plan) { plan.spans[1].row = plan.spans[0].row + 1; }));
  EXPECT_TRUE(bad([&](auto& plan) { plan.spans[1].count = total; }));
  EXPECT_TRUE(bad([&](auto& plan) { plan.spans[1].row = total + 1; }));
  EXPECT_TRUE(bad([](auto& plan) { plan.spans[0].count = 0; }));
  EXPECT_TRUE(bad([](auto& plan) { plan.spans[1].source_row = 4; }));
  EXPECT_TRUE(bad([](auto& plan) { plan.spans[0].source = nullptr; }));
  EXPECT_TRUE(bad([&](auto& plan) {
    plan.spans[0].source = ::executorch::extension::make_tensor_ptr(
        {1, 5, kDim},
        std::vector<std::uint8_t>(5 * kDim * 2),
        ::executorch::aten::ScalarType::BFloat16);
  }));
  EXPECT_TRUE(bad([&](auto& plan) {
    plan.spans[0].source = ::executorch::extension::make_tensor_ptr(
        {1, 5, kDim},
        pool->mutable_data_ptr(),
        ::executorch::aten::ScalarType::Half,
        pool->device());
  }));
  EXPECT_TRUE(bad([&](auto& plan) {
    plan.spans[0].source = ::executorch::extension::make_tensor_ptr(
        {1, 2, kDim * 2},
        pool->mutable_data_ptr(),
        ::executorch::aten::ScalarType::BFloat16,
        pool->device());
  }));
}

TEST_F(CudaExecutorEmbeddingsTest, EmbedderMustMatchTheProgram) {
  for (const auto& [artifact, device] :
       {std::pair{"embeddings_host", false},
        std::pair{"embeddings_device", true}}) {
    SCOPED_TRACE(artifact);
    auto created = cb::CudaExecutor::create(
        module(artifact), 1, kMaxContext, kBFloat16, /*initial_capacity=*/16);
    ASSERT_EQ(created.error(), Error::Ok);
    auto& exec = *created.get();
    EXPECT_EQ(exec.embeds_on_device(), device);
    auto missing = toy_embedder();
    if (device) {
      missing.plan = nullptr;
    } else {
      missing.materialize = nullptr;
    }
    EXPECT_EQ(exec.set_input_embedder(missing), Error::InvalidArgument);
    EXPECT_EQ(exec.set_input_embedder(toy_embedder()), Error::Ok);
  }
  auto created = cb::CudaExecutor::create(
      module("dense"), 1, kMaxContext, kBFloat16, /*initial_capacity=*/16);
  ASSERT_EQ(created.error(), Error::Ok);
  EXPECT_FALSE(created.get()->embeds_on_device());
  EXPECT_EQ(
      created.get()->set_input_embedder(toy_embedder()), Error::NotSupported);
}

TEST_F(
    CudaExecutorEmbeddingsTest,
    TwoSequencesInOneWideStepMatchTheHostProgram) {
  const auto a = make_prompt({{{5, 7}}, {{}, 12}, {{9, 1, 3}}, {{}, 3}});
  const auto b = make_prompt({{{}, 4}, {{2, 4}}, {{}, 9}, {{6, 8, 10}}});
  auto host = executor("embeddings_host");
  auto device = executor("embeddings_device");
  ASSERT_NE(host, nullptr);
  ASSERT_NE(device, nullptr);
  const auto run = [&](cb::CudaExecutor& exec, bool plan) {
    const auto sa = exec.cache_control().seq_new();
    const auto sb = exec.cache_control().seq_new();
    EXPECT_TRUE(sa && sb);
    cb::RawTargetStep step;
    std::vector<cb::EmbeddingSpan> spans;
    std::vector<std::uint16_t> rows;
    for (const auto& [prompt, seq] : {std::pair{&a, *sa}, std::pair{&b, *sb}}) {
      const std::size_t base = step.tokens.size();
      step.tokens.insert(
          step.tokens.end(), prompt->tokens.begin(), prompt->tokens.end());
      for (std::size_t i = 0; i < prompt->tokens.size(); ++i) {
        step.seq_ids.push_back(seq);
        step.positions.push_back(static_cast<std::int64_t>(i));
        step.logit_indices.push_back(static_cast<std::int64_t>(base + i));
      }
      for (auto span : prompt->spans) {
        span.row += base;
        spans.push_back(span);
      }
      rows.insert(rows.end(), prompt->rows.begin(), prompt->rows.end());
    }
    const auto total = step.tokens.size();
    EXPECT_GT(total, static_cast<std::size_t>(kMaxStep));
    if (plan) {
      step.embedding_spans = std::move(spans);
    } else {
      std::vector<std::uint8_t> bytes(rows.size() * 2);
      std::memcpy(bytes.data(), rows.data(), bytes.size());
      step.embeddings = ::executorch::extension::make_tensor_ptr(
          {1, static_cast<::executorch::aten::SizesType>(total), kDim},
          std::move(bytes),
          ::executorch::aten::ScalarType::BFloat16);
    }
    std::vector<float> logits(total * kVocab, NAN);
    EXPECT_TRUE(exec.execute_raw(step, [&](const cb::RawTargetOutput& out) {
      std::vector<float> h(out.selected_indices.size() * kVocab);
      EXPECT_EQ(
          cudaMemcpy(
              h.data(),
              out.logits.const_data_ptr(),
              h.size() * 4,
              cudaMemcpyDefault),
          cudaSuccess);
      for (std::size_t r = 0; r < out.selected_indices.size(); ++r) {
        const auto row = step.logit_indices[out.selected_indices[r]];
        std::copy_n(
            h.begin() + r * kVocab, kVocab, logits.begin() + row * kVocab);
      }
      return true;
    }));
    exec.cache_control().seq_rm(*sa);
    exec.cache_control().seq_rm(*sb);
    return logits;
  };
  EXPECT_TRUE(close(run(*device, true), run(*host, false)));
}

TEST_F(
    CudaExecutorEmbeddingsTest,
    MixedPreparedAndTokenBatchGeneratesAsOnTheHostProgram) {
  const auto prompt = std::make_shared<const ToyPrompt>(
      make_prompt({{{3, 1}}, {{}, 4}, {{9, 2, 6}}, {{}, 3}}));
  const std::vector<batching::Token> text{4, 11, 2, 7, 13};
  std::vector<std::vector<batching::Token>> generations;
  for (const char* artifact :
       {"embeddings_host", "embeddings_device", "embeddings_device_sampling"}) {
    SCOPED_TRACE(artifact);
    auto exec = executor(artifact, toy_embedder());
    ASSERT_NE(exec, nullptr);
    const auto a = exec->open_session();
    const auto b = exec->open_session();
    ASSERT_TRUE(a && b);
    exec->set_sampling(*a, {}, 0);
    exec->set_sampling(*b, {}, 0);
    batching::BatchOutput out;
    ASSERT_TRUE(exec->execute(
        {{{*b,
           true,
           0,
           text.size(),
           std::make_shared<const std::vector<batching::Token>>(text),
           0}}},
        out));
    ASSERT_TRUE(out.outputs[0]);
    std::vector<batching::Token> tb{out.outputs[0]->tokens.at(0)};
    batching::PreparedInputPtr prepared =
        std::make_shared<const ToyPrepared>(prompt);
    // One step: b's decode row, then a's whole image prompt.
    batching::BatchOutput mixed;
    ASSERT_TRUE(exec->execute(
        {{{*b,
           true,
           0,
           1,
           std::make_shared<const std::vector<batching::Token>>(
               std::vector<batching::Token>{tb.back()}),
           static_cast<batching::Position>(text.size())},
          {*a, true, 0, prompt->tokens.size(), prepared, 0}}},
        mixed));
    ASSERT_TRUE(mixed.outputs[0] && mixed.outputs[1]);
    std::vector<batching::Token> gen{
        tb[0], mixed.outputs[0]->tokens.at(0), mixed.outputs[1]->tokens.at(0)};
    generations.push_back(gen);
    exec->close_session(*a);
    exec->close_session(*b);
  }
  EXPECT_EQ(generations[1], generations[0]);
  EXPECT_EQ(generations[2], generations[0]);
}

TEST_F(CudaExecutorEmbeddingsTest, DeviceProgramTapsMatchTheHostProgram) {
  auto host = executor("taps_host");
  auto device = executor("taps_device");
  ASSERT_NE(host, nullptr);
  ASSERT_NE(device, nullptr);
  EXPECT_TRUE(device->embeds_on_device());
  bool text_only = false;
  for (const auto& layout : layouts()) {
    const auto prompt = make_prompt(layout);
    SCOPED_TRACE(prompt.tokens.size());
    std::vector<std::uint16_t> device_taps;
    std::vector<std::uint16_t> host_taps;
    const auto device_logits =
        run_rows(*device, prompt, prompt.spans, &device_taps);
    EXPECT_TRUE(close(
        device_logits, run_rows(*host, prompt, std::nullopt, &host_taps)));
    EXPECT_EQ(device_taps.size(), prompt.tokens.size() * kDim);
    EXPECT_TRUE(bf16_close(from_bf16(device_taps), from_bf16(host_taps)));
    if (prompt.spans.empty()) {
      // A text step reads its taps from the token forwards, and they match
      // forward_from_embeddings'.
      text_only = true;
      std::vector<std::uint16_t> token_taps;
      EXPECT_TRUE(close(
          run_rows(
              *device,
              prompt,
              std::nullopt,
              &token_taps,
              /*tokens_only=*/true),
          device_logits));
      EXPECT_TRUE(bf16_close(from_bf16(token_taps), from_bf16(device_taps)));
    }
  }
  EXPECT_TRUE(text_only);
}

TEST_F(CudaExecutorEmbeddingsTest, EveryForwardMustReturnWhatTheOthersReturn) {
  const auto data = dir_ + "/taps_device/aoti_cuda_blob.ptd";
  const auto create = [&](const char* name) {
    return cb::CudaExecutor::create(
               std::make_unique<Module>(
                   dir_ + "/taps_refused/" + name + ".pte",
                   std::vector<std::string>{data},
                   Module::LoadMode::File),
               /*max_sessions=*/1,
               kMaxContext,
               kBFloat16,
               /*initial_capacity=*/16)
        .error();
  };
  // The rewrite itself keeps the program valid.
  EXPECT_EQ(create("unchanged"), Error::Ok);
  for (const char* name :
       {"embeddings_untapped",
        "embeddings_narrow_taps",
        "embeddings_float_taps",
        "embeddings_taps_elsewhere",
        "embeddings_logits_elsewhere",
        "embeddings_half_logits",
        "forward_narrow_taps",
        "long_taps",
        "rank2_taps"}) {
    EXPECT_EQ(create(name), Error::InvalidProgram) << name;
  }
}

TEST_F(CudaExecutorEmbeddingsTest, EmbedsARawCallersStepAsExecuteDoes) {
  // Two prompts: rows 4..9 of the first, crossing the end of one image and the
  // start of another, then all of the second.
  const auto first = std::make_shared<const ToyPrompt>(
      make_prompt({{{3, 1}}, {{}, 4}, {{9, 2, 6}}, {{}, 3}}));
  const auto second =
      std::make_shared<const ToyPrompt>(make_prompt({{{5}}, {{}, 2}}));
  const std::vector<batching::Input> inputs{
      {1, true, 4, 6, std::make_shared<const ToyPrepared>(first), 0},
      {2, true, 0, 3, std::make_shared<const ToyPrepared>(second), 0}};
  constexpr std::size_t kRows = 9;
  std::vector<std::int64_t> tokens(
      first->tokens.begin() + 4, first->tokens.begin() + 10);
  tokens.insert(tokens.end(), second->tokens.begin(), second->tokens.end());
  const auto placeholders = [] {
    cb::RawTargetStep step;
    step.tokens.assign(kRows, 0);
    return step;
  };
  const auto untouched = [&](const cb::RawTargetStep& step) {
    return step.tokens == placeholders().tokens && !step.embedding_spans &&
        step.embeddings == nullptr;
  };

  auto created = cb::CudaExecutor::create(
      module("taps_device"), 1, kMaxContext, kBFloat16, 16);
  ASSERT_EQ(created.error(), Error::Ok);
  auto& unready = *created.get();
  ASSERT_EQ(unready.set_input_embedder(toy_embedder()), Error::Ok);
  auto step = placeholders();
  // Embedding needs the methods loaded, and an embedder.
  EXPECT_EQ(unready.embed_inputs(inputs, step), Error::InvalidState);
  EXPECT_TRUE(untouched(step));
  auto unembedded = executor("taps_device");
  ASSERT_NE(unembedded, nullptr);
  EXPECT_EQ(unembedded->embed_inputs(inputs, step), Error::InvalidState);
  EXPECT_TRUE(untouched(step));

  // A device-input program takes the embedder's plan.
  auto device = executor("taps_device", toy_embedder());
  ASSERT_NE(device, nullptr);
  auto planned = placeholders();
  ASSERT_EQ(device->embed_inputs(inputs, planned), Error::Ok);
  EXPECT_EQ(planned.tokens, tokens);
  EXPECT_EQ(planned.embeddings, nullptr);
  ASSERT_TRUE(planned.embedding_spans);
  const auto& spans = *planned.embedding_spans;
  ASSERT_EQ(spans.size(), 3u);
  // The last two rows of the first image, the first row of the second, and
  // the second prompt's image.
  struct Expected {
    std::size_t row;
    std::size_t count;
    const cb::EmbeddingSpan& image;
    std::size_t image_row;
  };
  const std::array<Expected, 3> expected{
      {{0, 2, first->spans[0], 2},
       {5, 1, first->spans[1], 0},
       {7, 2, second->spans[0], 0}}};
  for (std::size_t i = 0; i < spans.size(); ++i) {
    EXPECT_EQ(spans[i].row, expected[i].row);
    EXPECT_EQ(spans[i].count, expected[i].count);
    EXPECT_EQ(spans[i].source, expected[i].image.source);
    EXPECT_EQ(
        spans[i].source_row,
        expected[i].image.source_row + expected[i].image_row);
  }

  // A host-input program takes the embedder's host rows, and both run the
  // same step.
  auto host = executor("taps_host", toy_embedder());
  ASSERT_NE(host, nullptr);
  auto materialized = placeholders();
  ASSERT_EQ(host->embed_inputs(inputs, materialized), Error::Ok);
  EXPECT_EQ(materialized.tokens, placeholders().tokens);
  EXPECT_FALSE(materialized.embedding_spans);
  ASSERT_NE(materialized.embeddings, nullptr);
  ASSERT_EQ(materialized.embeddings->numel(), kRows * kDim);
  ToyPrompt combined;
  combined.tokens = tokens;
  const auto* rows = static_cast<const std::uint16_t*>(
      materialized.embeddings->const_data_ptr());
  combined.rows.assign(rows, rows + kRows * kDim);
  EXPECT_TRUE(close(
      run_rows(*device, combined, std::move(planned.embedding_spans)),
      run_rows(*host, combined, std::nullopt)));

  // Refused, leaving the step as it was: an empty request, a step whose rows
  // the inputs do not cover, or an input slice past its prompt, empty or
  // without a payload, on either program; an embedder that fails or whose
  // plan or rows do not fit; and a call from inside execute_raw.
  const std::vector<std::vector<batching::Input>> malformed{
      {{1, true, 8, 6, inputs[0].payload, 0}, inputs[1]},
      {inputs[0], {1, true, 10, 0, inputs[0].payload, 0}, inputs[1]},
      {{1, true, 0, 6, batching::PreparedInputPtr{}, 0}, inputs[1]}};
  for (auto* exec : {device.get(), host.get()}) {
    cb::RawTargetStep empty;
    EXPECT_EQ(exec->embed_inputs({}, empty), Error::InvalidArgument);
    EXPECT_TRUE(
        empty.tokens.empty() && !empty.embedding_spans &&
        empty.embeddings == nullptr);
    step = placeholders();
    step.tokens.pop_back();
    const auto before = step.tokens;
    EXPECT_EQ(exec->embed_inputs(inputs, step), Error::InvalidArgument);
    EXPECT_EQ(step.tokens, before);
    EXPECT_FALSE(step.embedding_spans);
    EXPECT_EQ(step.embeddings, nullptr);
    for (const auto& bad : malformed) {
      step = placeholders();
      EXPECT_EQ(exec->embed_inputs(bad, step), Error::InvalidArgument);
      EXPECT_TRUE(untouched(step));
    }
  }
  auto failing = toy_embedder();
  failing.plan = [](const std::vector<batching::Input>&)
      -> ::executorch::runtime::Result<cb::EmbeddingPlan> {
    return Error::NotSupported;
  };
  failing.materialize = [](const std::vector<batching::Input>&)
      -> ::executorch::runtime::Result<::executorch::extension::TensorPtr> {
    return Error::NotSupported;
  };
  for (const char* artifact : {"taps_device", "taps_host"}) {
    auto failing_exec = executor(artifact, failing);
    ASSERT_NE(failing_exec, nullptr) << artifact;
    step = placeholders();
    EXPECT_EQ(failing_exec->embed_inputs(inputs, step), Error::NotSupported)
        << artifact;
    EXPECT_TRUE(untouched(step)) << artifact;
  }
  auto short_plan = toy_embedder();
  short_plan.plan =
      [plan = short_plan.plan](const std::vector<batching::Input>& inputs)
      -> ::executorch::runtime::Result<cb::EmbeddingPlan> {
    auto planned = plan(inputs);
    planned->tokens.pop_back();
    return planned;
  };
  auto short_device = executor("taps_device", short_plan);
  ASSERT_NE(short_device, nullptr);
  step = placeholders();
  EXPECT_EQ(short_device->embed_inputs(inputs, step), Error::Internal);
  EXPECT_TRUE(untouched(step));
  auto descending = toy_embedder();
  descending.plan =
      [plan = descending.plan](const std::vector<batching::Input>& inputs)
      -> ::executorch::runtime::Result<cb::EmbeddingPlan> {
    auto planned = plan(inputs);
    std::reverse(planned->spans.begin(), planned->spans.end());
    return planned;
  };
  auto descending_device = executor("taps_device", descending);
  ASSERT_NE(descending_device, nullptr);
  step = placeholders();
  EXPECT_EQ(descending_device->embed_inputs(inputs, step), Error::Internal);
  EXPECT_TRUE(untouched(step));
  auto float_rows = toy_embedder();
  float_rows.materialize = [](const std::vector<batching::Input>&)
      -> ::executorch::runtime::Result<::executorch::extension::TensorPtr> {
    return ::executorch::extension::make_tensor_ptr(
        {1, static_cast<::executorch::aten::SizesType>(kRows), kDim},
        std::vector<float>(kRows * kDim));
  };
  auto float_host = executor("taps_host", float_rows);
  ASSERT_NE(float_host, nullptr);
  step = placeholders();
  EXPECT_EQ(float_host->embed_inputs(inputs, step), Error::Internal);
  EXPECT_TRUE(untouched(step));
  const auto text = make_prompt({{{3, 1}}});
  cb::RawTargetStep text_step;
  text_step.tokens = text.tokens;
  text_step.positions = {0, 1};
  text_step.seq_ids.assign(2, device->cache_control().seq_new().value_or(0));
  text_step.logit_indices = {1};
  bool inside = false;
  EXPECT_TRUE(device->execute_raw(text_step, [&](const cb::RawTargetOutput&) {
    step = placeholders();
    EXPECT_EQ(device->embed_inputs(inputs, step), Error::InvalidState);
    EXPECT_TRUE(untouched(step));
    inside = true;
    return true;
  }));
  EXPECT_TRUE(inside);
}

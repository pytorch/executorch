// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/llm/batching/native_executor.h>

#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

namespace {

namespace batching = executorch::extension::llm::batching;
namespace cache = executorch::extension::llm::cache;
using batching::Token;

class NativeExecutorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
    const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
    if (path == nullptr) {
      GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN names no package; see "
                      "export_toy_llm.py";
    }
    ptn::register_ggml_cache_builders();
    auto created = ptn::NativeExecutor::create(
        {.model_path = path,
         .make_host = [] { return ptn::GgmlEngineHost::create(); },
         .cache_backend_id = ptn::kGgmlCacheBackendId,
         .max_sessions = 4,
         .max_session_tokens = 64});
    ASSERT_TRUE(created.ok());
    executor_ = std::move(created.get());
    ASSERT_TRUE(executor_->initialize());
  }

  batching::SessionId open() {
    const auto session = executor_->open_session();
    EXPECT_TRUE(session.has_value());
    executor_->set_sampling(*session, batching::SamplingParams{}, 0);
    return *session;
  }

  static batching::Input input(
      batching::SessionId session,
      std::vector<Token> tokens,
      batching::Position position) {
    batching::Input in;
    in.sid = session;
    in.size = tokens.size();
    in.offset = 0;
    in.payload = batching::TokenInputPtr(
        std::make_shared<std::vector<Token>>(std::move(tokens)));
    in.position = position;
    in.produce_output = true;
    return in;
  }

  // Runs one batch and returns each input's next token.
  std::vector<Token> step(std::vector<batching::Input> inputs) {
    batching::BatchOutput out;
    EXPECT_TRUE(executor_->execute(batching::BatchInput{inputs}, out));
    std::vector<Token> tokens;
    for (const auto& output : out.outputs) {
      EXPECT_TRUE(output.has_value());
      tokens.push_back(output ? output->tokens.at(0) : 0);
    }
    return tokens;
  }

  // Greedy tokens after `prompt`, decoding `steps` more, in a session alone.
  std::vector<Token> generate_alone(
      const std::vector<Token>& prompt,
      int steps) {
    const batching::SessionId session = open();
    std::vector<Token> tokens = step({input(session, prompt, 0)});
    for (int i = 1; i < steps; ++i) {
      tokens.push_back(step({input(
          session,
          {tokens.back()},
          static_cast<batching::Position>(prompt.size()) + i - 1)})[0]);
    }
    executor_->close_session(session);
    return tokens;
  }

  std::unique_ptr<ptn::NativeExecutor> executor_;
};

std::vector<Token> tokens(int count, int seed) {
  std::vector<Token> out;
  for (int i = 0; i < count; ++i) {
    out.push_back((seed + 7 * i) % 120 + 1);
  }
  return out;
}

std::vector<Token> concat(std::vector<Token> a, const std::vector<Token>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

class PreparedStub final : public batching::PreparedInput {
 public:
  explicit PreparedStub(size_t size) : size_(size) {}
  const void* kind() const override {
    return &kKind;
  }
  size_t size() const override {
    return size_;
  }
  std::shared_ptr<const batching::PreparedInput> suffix(
      size_t /*start*/) const override {
    return nullptr;
  }

 private:
  static inline char kKind;
  size_t size_;
};

class DtypeRecordingCache final : public cache::CellCache {
 public:
  DtypeRecordingCache(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& config)
      : CellCache(geometry, config), dtype(config.kv_dtype) {}

  const int dtype;
};

class DtypeTestContext final : public ptn::EngineContext {
 public:
  DtypeTestContext(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package)
      : EngineContext(std::move(program), std::move(package)) {}

 protected:
  std::unique_ptr<ptn::EngineExecutable> compile_method(
      const ptn::Method&) override {
    throw std::logic_error("dtype test only creates the context");
  }
};

class DtypeTestHost final : public ptn::EngineHost {
 public:
  DtypeTestHost(int& default_queries, int& resolved_dtype)
      : default_queries_(default_queries), resolved_dtype_(resolved_dtype) {}

  const std::string& name() const override {
    static const std::string name = "dtype-test";
    return name;
  }
  const std::string& device_name() const override {
    return name();
  }
  ptn::ScalarType default_kv_dtype() const override {
    ++default_queries_;
    return ptn::ScalarType::BFloat16;
  }

  std::unique_ptr<ptn::EngineContext> create_context(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package) override {
    return std::make_unique<DtypeTestContext>(
        std::move(program), std::move(package));
  }
  std::unique_ptr<ptn::EngineContext> create_context_with_options(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& options) override {
    const auto installed =
        cache::CacheRegistry::global().get(options.at(cache::kCacheKeyOption));
    if (!installed) {
      throw std::logic_error("dtype test expected an installed cache");
    }
    resolved_dtype_ = static_cast<const DtypeRecordingCache&>(*installed).dtype;
    return create_context(std::move(program), std::move(package));
  }

 private:
  int& default_queries_;
  int& resolved_dtype_;
};

} // namespace

TEST(NativeExecutorCreateTest, UsesEngineKvDefaultOnlyForAuto) {
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN names no package";
  }
  executorch::runtime::runtime_init();
  static const auto registered = cache::CacheFactory::global().register_builder(
      "dtype-test",
      cache::kind::kBatched,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        return std::make_shared<DtypeRecordingCache>(geometry, cfg);
      });
  ASSERT_EQ(registered, executorch::runtime::Error::Ok);
  int default_queries = 0;
  int resolved_dtype = -1;
  const ptn::NativeExecutorConfig legacy{
      .model_path = path,
      .make_host =
          [&] {
            return std::make_unique<DtypeTestHost>(
                default_queries, resolved_dtype);
          },
      .cache_backend_id = "dtype-test"};
  const auto check = [&](const ptn::NativeExecutorConfig& config,
                         ptn::ScalarType expected,
                         int queries) {
    default_queries = 0;
    resolved_dtype = -1;
    ASSERT_TRUE(ptn::NativeExecutor::create(config).ok());
    EXPECT_EQ(resolved_dtype, static_cast<int>(expected));
    EXPECT_EQ(default_queries, queries);
  };
  using ptn::ScalarType;
  check(legacy, ScalarType::Float, 0);
  auto config = legacy;
  config.kv_dtype = std::nullopt;
  check(config, ScalarType::BFloat16, 1);
  config.kv_dtype = ScalarType::Half;
  check(config, ScalarType::Half, 0);
  config.kv_dtype = ScalarType::Float;
  check(config, ScalarType::Float, 0);
}

TEST(NativeExecutorCreateTest, RefusesUnsupportedExecutionPolicy) {
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN names no package";
  }
  executorch::runtime::runtime_init();
  int default_queries = 0;
  int resolved_dtype = -1;
  for (const auto& options :
       {ptn::EngineExecutionPolicy{.cpu_threads = 2},
        ptn::EngineExecutionPolicy{.f32_attention_kv_for_testing = true}}) {
    // The fake host inherits the base refusal policy. Even an unregistered
    // cache backend must get the option error first.
    auto result = ptn::NativeExecutor::create(
        {.model_path = path,
         .make_host =
             [&] {
               return std::make_unique<DtypeTestHost>(
                   default_queries, resolved_dtype);
             },
         .cache_backend_id = "no-cache",
         .execution_policy = options});
    EXPECT_EQ(result.error(), executorch::runtime::Error::NotSupported);
  }
}

TEST(NativeExecutorCreateTest, RefusesF32AttentionWithAHalfCache) {
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN names no package";
  }
  executorch::runtime::runtime_init();
  ptn::register_ggml_cache_builders();
  auto result = ptn::NativeExecutor::create(
      {.model_path = path,
       .make_host = [] { return ptn::GgmlEngineHost::create(); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .kv_dtype = ptn::ScalarType::Half,
       .execution_policy = {.f32_attention_kv_for_testing = true}});
  EXPECT_EQ(result.error(), executorch::runtime::Error::NotSupported);
}

TEST(NativeExecutorCreateTest, GgmlRefusesUnsupportedExplicitKvDtype) {
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN names no package";
  }
  executorch::runtime::runtime_init();
  ptn::register_ggml_cache_builders();
  auto host = ptn::GgmlEngineHost::create();
  EXPECT_EQ(host->default_kv_dtype(), ptn::ScalarType::Float);
  auto result = ptn::NativeExecutor::create(
      {.model_path = path,
       .make_host = [] { return ptn::GgmlEngineHost::create(); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .kv_dtype = ptn::ScalarType::BFloat16});
  EXPECT_FALSE(result.ok());
}

TEST(NativeExecutorCreateTest, RefusesAMissingEngine) {
  executorch::runtime::runtime_init();
  EXPECT_EQ(
      ptn::NativeExecutor::create({.model_path = "unused.ptn"}).error(),
      executorch::runtime::Error::InvalidArgument);
}

TEST(NativeExecutorCreateTest, RefusesAFactoryReturningNoEngine) {
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN names no package";
  }
  executorch::runtime::runtime_init();
  ptn::register_ggml_cache_builders();
  EXPECT_EQ(
      ptn::NativeExecutor::create(
          {.model_path = path,
           .make_host = [] { return std::unique_ptr<ptn::EngineHost>(); },
           .cache_backend_id = ptn::kGgmlCacheBackendId})
          .error(),
      executorch::runtime::Error::InvalidArgument);
}

// Two sessions decoded in one batch give each the tokens it gets alone.
TEST_F(NativeExecutorTest, BatchedSessionsMatchSessionsAlone) {
  const std::vector<Token> a = {3, 14, 15, 92, 65};
  const std::vector<Token> b = {27, 18, 28};
  const std::vector<Token> want_a = generate_alone(a, 6);
  const std::vector<Token> want_b = generate_alone(b, 6);

  const batching::SessionId sa = open();
  const batching::SessionId sb = open();
  std::vector<Token> got_a, got_b;
  std::vector<Token> next = step({input(sa, a, 0), input(sb, b, 0)});
  for (int i = 0; i < 6; ++i) {
    got_a.push_back(next[0]);
    got_b.push_back(next[1]);
    if (i + 1 < 6) {
      next = step(
          {input(sa, {next[0]}, static_cast<batching::Position>(a.size()) + i),
           input(
               sb, {next[1]}, static_cast<batching::Position>(b.size()) + i)});
    }
  }
  EXPECT_EQ(got_a, want_a);
  EXPECT_EQ(got_b, want_b);
}

// A clone continues exactly as its source does, and a prompt wider than the
// method runs as several forwards.
TEST_F(NativeExecutorTest, ClonesContinueLikeTheirSource) {
  std::vector<Token> prompt;
  for (Token t = 1;
       t <= static_cast<Token>(executor_->preferred_batch_tokens()) + 5;
       ++t) {
    prompt.push_back(t % 100);
  }
  const auto position = static_cast<batching::Position>(prompt.size());
  const batching::SessionId source = open();
  const Token first = step({input(source, prompt, 0)})[0];
  const auto clone = executor_->clone(source, position);
  ASSERT_TRUE(clone.has_value());
  executor_->set_sampling(*clone, batching::SamplingParams{}, 0);
  const std::vector<Token> next = step(
      {input(source, {first}, position), input(*clone, {first}, position)});
  EXPECT_EQ(next[0], next[1]);
}

// One batch carries a session's decode and another's prompt, wider than the
// method, so the prompt's last token is selected in a later forward.
TEST_F(NativeExecutorTest, MixedPrefillAndDecodeMatchSessionsAlone) {
  const std::vector<Token> a = {3, 14, 15, 92, 65};
  std::vector<Token> b;
  for (Token t = 1;
       t <= static_cast<Token>(executor_->preferred_batch_tokens()) + 5;
       ++t) {
    b.push_back(t % 100);
  }
  const std::vector<Token> want_a = generate_alone(a, 4);
  const std::vector<Token> want_b = generate_alone(b, 3);

  const batching::SessionId sa = open();
  const batching::SessionId sb = open();
  const auto la = static_cast<batching::Position>(a.size());
  const auto lb = static_cast<batching::Position>(b.size());
  std::vector<Token> got_a = step({input(sa, a, 0)});
  std::vector<Token> next =
      step({input(sa, {got_a.back()}, la), input(sb, b, 0)});
  got_a.push_back(next[0]);
  std::vector<Token> got_b = {next[1]};
  for (batching::Position i = 1; i < 3; ++i) {
    next = step(
        {input(sa, {got_a.back()}, la + i),
         input(sb, {got_b.back()}, lb + i - 1)});
    got_a.push_back(next[0]);
    got_b.push_back(next[1]);
  }
  EXPECT_EQ(got_a, want_a);
  EXPECT_EQ(got_b, want_b);
}

// A refused batch, here a position past the session's length, fails without
// changing the session, which then continues as it would have.
TEST_F(NativeExecutorTest, RefusedBatchLeavesTheSession) {
  const std::vector<Token> prompt = {3, 14, 15, 92, 65};
  const std::vector<Token> want = generate_alone(prompt, 3);
  const batching::SessionId session = open();
  const auto length = static_cast<batching::Position>(prompt.size());
  std::vector<Token> got = step({input(session, prompt, 0)});
  batching::BatchOutput out;
  EXPECT_FALSE(executor_->execute(
      batching::BatchInput{{input(session, {got.back()}, length + 1)}}, out));
  for (batching::Position i = 0; i < 2; ++i) {
    got.push_back(step({input(session, {got.back()}, length + i)})[0]);
  }
  EXPECT_EQ(got, want);
}

// A clone of a prefix diverges from its source, and continues after the source
// closes, each matching a session fed its whole sequence alone.
TEST_F(NativeExecutorTest, PrefixClonesDivergeFromTheirSource) {
  const std::vector<Token> prefix = tokens(6, 3);
  const std::vector<Token> source_seq = concat(prefix, tokens(4, 50));
  const std::vector<Token> clone_seq = concat(prefix, tokens(5, 90));
  const std::vector<Token> want_source = generate_alone(source_seq, 4);
  const std::vector<Token> want_clone = generate_alone(clone_seq, 6);
  const auto ls = static_cast<batching::Position>(source_seq.size());
  const auto lc = static_cast<batching::Position>(clone_seq.size());

  const batching::SessionId source = open();
  std::vector<Token> got_source = step({input(source, source_seq, 0)});
  const auto clone = executor_->clone(source, prefix.size());
  ASSERT_TRUE(clone.has_value());
  executor_->set_sampling(*clone, batching::SamplingParams{}, 0);
  std::vector<Token> got_clone = step({input(
      *clone,
      {clone_seq.begin() + prefix.size(), clone_seq.end()},
      prefix.size())});
  for (batching::Position i = 1; i < 4; ++i) {
    const std::vector<Token> next = step(
        {input(source, {got_source.back()}, ls + i - 1),
         input(*clone, {got_clone.back()}, lc + i - 1)});
    got_source.push_back(next[0]);
    got_clone.push_back(next[1]);
  }
  EXPECT_EQ(got_source, want_source);

  executor_->close_session(source);
  for (batching::Position i = 4; i < 6; ++i) {
    got_clone.push_back(
        step({input(*clone, {got_clone.back()}, lc + i - 1)})[0]);
  }
  EXPECT_EQ(got_clone, want_clone);
}

// Feeding from an earlier position discards the session's later tokens.
TEST_F(NativeExecutorTest, RewindDiscardsLaterTokens) {
  const std::vector<Token> prompt = tokens(8, 11);
  const std::vector<Token> want = generate_alone(prompt, 3);
  const auto length = static_cast<batching::Position>(prompt.size());
  const batching::SessionId session = open();
  step({input(
      session,
      concat({prompt.begin(), prompt.begin() + 3}, tokens(5, 77)),
      0)});
  std::vector<Token> got =
      step({input(session, {prompt.begin() + 3, prompt.end()}, 3)});
  for (batching::Position i = 1; i < 3; ++i) {
    got.push_back(step({input(session, {got.back()}, length + i - 1)})[0]);
  }
  EXPECT_EQ(got, want);
}

// A prompt split into chunks of one batch spans several forwards, one of which
// selects no row; only the last chunk produces a token.
TEST_F(NativeExecutorTest, ChunkedPromptInOneBatchMatchesOneInput) {
  const int width = static_cast<int>(executor_->preferred_batch_tokens());
  const std::vector<Token> prompt = tokens(2 * width + 3, 5);
  const std::vector<Token> want = generate_alone(prompt, 3);
  const auto length = static_cast<batching::Position>(prompt.size());
  const batching::SessionId session = open();
  const auto payload = std::make_shared<std::vector<Token>>(prompt);
  std::vector<batching::Input> chunks;
  size_t offset = 0;
  for (const size_t size :
       {static_cast<size_t>(width + 2),
        static_cast<size_t>(width - 1),
        size_t{2}}) {
    batching::Input in = input(session, {}, 0);
    in.payload = batching::TokenInputPtr(payload);
    in.offset = offset;
    in.size = size;
    offset += size;
    in.produce_output = offset == prompt.size();
    chunks.push_back(in);
  }
  ASSERT_EQ(offset, prompt.size());
  batching::BatchOutput out;
  ASSERT_TRUE(executor_->execute(batching::BatchInput{chunks}, out));
  ASSERT_EQ(out.outputs.size(), 3);
  EXPECT_FALSE(out.outputs[0].has_value());
  EXPECT_FALSE(out.outputs[1].has_value());
  ASSERT_TRUE(out.outputs[2].has_value());
  std::vector<Token> got = {out.outputs[2]->tokens.at(0)};
  for (batching::Position i = 1; i < 3; ++i) {
    got.push_back(step({input(session, {got.back()}, length + i - 1)})[0]);
  }
  EXPECT_EQ(got, want);
}

// Opens and clones past max_sessions are refused, a session cannot grow past
// max_session_tokens, and closed sessions free their sequences for reuse.
TEST_F(NativeExecutorTest, CapacityLimitsAndSequenceReuse) {
  std::vector<batching::SessionId> sessions;
  for (int i = 0; i < 4; ++i) {
    sessions.push_back(open());
  }
  EXPECT_FALSE(executor_->open_session().has_value());
  step({input(sessions[0], tokens(3, 1), 0)});
  EXPECT_FALSE(executor_->clone(sessions[0], 2).has_value());
  batching::BatchOutput out;
  EXPECT_TRUE(executor_->execute(
      batching::BatchInput{{input(sessions[1], tokens(64, 1), 0)}}, out));
  EXPECT_FALSE(executor_->execute(
      batching::BatchInput{{input(sessions[1], {1}, 64)}}, out));
  for (const batching::SessionId session : sessions) {
    executor_->close_session(session);
  }

  const std::vector<Token> prompt = tokens(5, 9);
  const std::vector<Token> want = generate_alone(prompt, 2);
  for (int i = 0; i < 150; ++i) {
    const batching::SessionId session = open();
    step({input(session, tokens(3, i), 0)});
    executor_->close_session(session);
  }
  EXPECT_EQ(generate_alone(prompt, 2), want);
}

TEST_F(NativeExecutorTest, RefusesPreparedInputs) {
  batching::Input in = input(open(), {}, 0);
  in.payload = batching::PreparedInputPtr(std::make_shared<PreparedStub>(4));
  in.size = 4;
  batching::BatchOutput out;
  EXPECT_FALSE(executor_->execute(batching::BatchInput{{in}}, out));
}

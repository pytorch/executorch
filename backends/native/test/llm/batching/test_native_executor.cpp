// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// The batching API is ET_EXPERIMENTAL (deprecated-as-experimental); this
// file tests it.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/backends/native/llm/batching/native_embedding_prefill.h>
#include <executorch/backends/native/llm/batching/native_executor.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/backends/native/test/runtime/TestProgram.h>
#include <executorch/extension/llm/batching/test/script_constraint.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

// The tests use the experimental API they test, as cache_test.cpp does.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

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
      GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN is unset; it names the "
                      "package export_toy_llm.py writes";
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

  batching::SessionId open(
      const batching::SamplingParams& params = {},
      uint64_t seed = 0) {
    const auto session = executor_->open_session();
    EXPECT_TRUE(session.has_value());
    executor_->set_sampling(*session, params, seed);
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

  // Tokens after `prompt`, decoding `steps` more, in a session alone.
  std::vector<Token> generate_alone(
      const std::vector<Token>& prompt,
      int steps,
      const batching::SamplingParams& params = {},
      uint64_t seed = 0) {
    const batching::SessionId session = open(params, seed);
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

enum class VerifyFault { None, Execute, CopyLogits, Finish };

class FaultingVerifyCache final : public cache::CellCache {
 public:
  using CellCache::CellCache;

  bool declare_step(const std::vector<int32_t>& ids) override {
    if (!CellCache::declare_step(ids)) {
      return false;
    }
    declared = ids;
    return true;
  }

  bool rewind(int32_t seq_id, int position) override {
    return !refuse_rewind && CellCache::rewind(seq_id, position);
  }

  std::vector<int32_t> declared;
  bool refuse_rewind = false;
};

// The cache the latest verify-rollback test built.
std::weak_ptr<FaultingVerifyCache>& rollback_test_cache() {
  static std::weak_ptr<FaultingVerifyCache> cache;
  return cache;
}

// Place real cells, then fault after the forward, in the logits copy, or at
// the verify's finish.
class FaultingVerifyExecutable final : public ptn::EngineExecutable {
 public:
  FaultingVerifyExecutable(
      FaultingVerifyCache& cache,
      const VerifyFault& fault,
      std::optional<int> device_rows)
      : cache_(cache), fault_(fault), device_rows_(device_rows) {}

  size_t num_inputs() const override {
    return 3;
  }
  size_t num_outputs() const override {
    return 1;
  }
  std::vector<int64_t> input_sizes(size_t) const override {
    return {};
  }
  std::vector<int64_t> output_sizes(size_t) const override {
    return {};
  }
  ptn::ScalarType input_dtype(size_t) const override {
    return ptn::ScalarType::Long;
  }
  ptn::ScalarType output_dtype(size_t) const override {
    return ptn::ScalarType::Float;
  }
  void resize_input(size_t, const std::vector<int64_t>&) override {}
  void set_input(size_t i, const void* data, size_t n, ptn::ScalarType)
      override {
    if (i == 1) {
      const auto* entries = static_cast<const int64_t*>(data);
      positions_.assign(entries, entries + n);
    }
  }
  void execute() override {
    if (device_rows_ &&
        std::any_of(positions_.begin(), positions_.end(), [&](int32_t p) {
          return p >= *device_rows_;
        })) {
      throw ptn::ResourceExhausted("test device has no room to grow");
    }
    // A verify's rows fit one step, far below int's range.
    if (!cache_.place_step(
            0, positions_.data(), static_cast<int>(positions_.size()))) {
      throw std::runtime_error("test cache refused verify");
    }
    cache_.end_step();
    if (fault_ == VerifyFault::Execute) {
      throw std::runtime_error("test fault after verify placement");
    }
    if (fault_ == VerifyFault::Finish) {
      // One owner is short; finish_verify must refuse the whole group.
      const auto seq = cache_.declared.front();
      if (!cache_.rewind(seq, cache_.pos(seq) - 1)) {
        throw std::runtime_error("could not inject finish fault");
      }
    }
  }
  void get_output(size_t, void* data, size_t n, ptn::ScalarType) override {
    if (fault_ == VerifyFault::CopyLogits) {
      throw std::runtime_error(
          "test logits copy failed after verify placement");
    }
    std::fill_n(static_cast<float*>(data), n, 0.0f);
  }

 private:
  FaultingVerifyCache& cache_;
  const VerifyFault& fault_;
  std::optional<int> device_rows_;
  std::vector<int32_t> positions_;
};

class FaultingVerifyContext final : public ptn::EngineContext {
 public:
  FaultingVerifyContext(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      std::shared_ptr<FaultingVerifyCache> cache,
      const VerifyFault& fault,
      std::optional<int> device_rows)
      : EngineContext(std::move(program), std::move(package)),
        cache_(std::move(cache)),
        fault_(fault),
        device_rows_(device_rows) {}

 protected:
  std::unique_ptr<ptn::EngineExecutable> compile_method(
      const ptn::Method&) override {
    return std::make_unique<FaultingVerifyExecutable>(
        *cache_, fault_, device_rows_);
  }

 private:
  std::shared_ptr<FaultingVerifyCache> cache_;
  const VerifyFault& fault_;
  std::optional<int> device_rows_;
};

// A step reaching position `device_rows` or past it throws ResourceExhausted
// before placing cells, as an engine refuses a KV-cache growth the device has
// no room for.
class FaultingVerifyHost final : public ptn::EngineHost {
 public:
  explicit FaultingVerifyHost(
      const VerifyFault& fault,
      std::optional<int> device_rows = std::nullopt)
      : fault_(fault), device_rows_(device_rows) {}
  const std::string& name() const override {
    static const std::string name = "verify-fault-test";
    return name;
  }
  const std::string& device_name() const override {
    return name();
  }
  // NOLINTNEXTLINE(clang-diagnostic-missing-noreturn): overrides a virtual.
  std::unique_ptr<ptn::EngineContext> create_context(
      std::shared_ptr<const ptn::Program>,
      std::shared_ptr<const ptn::Package>) override {
    throw std::logic_error("verify test needs an installed cache");
  }
  std::unique_ptr<ptn::EngineContext> create_context_with_options(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& options) override {
    auto cache =
        cache::CacheRegistry::global().get(options.at(cache::kCacheKeyOption));
    if (!cache) {
      throw std::logic_error("verify test expected an installed cache");
    }
    return std::make_unique<FaultingVerifyContext>(
        std::move(program),
        std::move(package),
        std::static_pointer_cast<FaultingVerifyCache>(std::move(cache)),
        fault_,
        device_rows_);
  }

 private:
  const VerifyFault& fault_;
  std::optional<int> device_rows_;
};

// An executor over the fault-test engine whose device has room for
// `device_rows` rows: a step reaching past them is refused before it runs.
std::unique_ptr<ptn::NativeExecutor> executor_with_device_rows(
    int device_rows,
    int max_session_tokens = 64) {
  static const auto registered = cache::CacheFactory::global().register_builder(
      "device-rows-test",
      cache::kind::kBatched,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        return std::make_shared<FaultingVerifyCache>(geometry, cfg);
      });
  EXPECT_EQ(registered, executorch::runtime::Error::Ok);
  static const VerifyFault kNoFault = VerifyFault::None;
  auto created = ptn::NativeExecutor::create(
      {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
       .make_host =
           [device_rows] {
             return std::make_unique<FaultingVerifyHost>(kNoFault, device_rows);
           },
       .cache_backend_id = "device-rows-test",
       .max_sessions = 4,
       .max_session_tokens = max_session_tokens});
  if (!created.ok()) {
    ADD_FAILURE() << "creating the executor failed";
    return nullptr;
  }
  auto executor = std::move(created.get());
  EXPECT_TRUE(executor->initialize());
  return executor;
}

class DtypeTestContext final : public ptn::EngineContext {
 public:
  DtypeTestContext(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      int& compile_attempts)
      : EngineContext(std::move(program), std::move(package)),
        compile_attempts_(compile_attempts) {}

 protected:
  std::unique_ptr<ptn::EngineExecutable> compile_method(
      const ptn::Method&) override {
    ++compile_attempts_;
    throw std::logic_error("dtype test only creates the context");
  }

 private:
  int& compile_attempts_;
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
        std::move(program), std::move(package), compile_attempts);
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

  int compile_attempts = 0;

 private:
  int& default_queries_;
  int& resolved_dtype_;
};

// The ggml host, allowing only its first `buffers` rows buffers.
class RowsBufferLimitHost final : public ptn::EngineHost {
 public:
  explicit RowsBufferLimitHost(int buffers)
      : inner_(ptn::GgmlEngineHost::create()), buffers_(buffers) {}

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
    if (buffers_-- <= 0) {
      throw std::runtime_error("no more rows buffers");
    }
    return inner_->create_rows_buffer(dtype, rows, row_elements);
  }

 private:
  std::unique_ptr<ptn::GgmlEngineHost> inner_;
  int buffers_;
};

executorch::runtime::Error register_dtype_test_cache() {
  static const auto registered = cache::CacheFactory::global().register_builder(
      "dtype-test",
      cache::kind::kBatched,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        return std::make_shared<DtypeRecordingCache>(geometry, cfg);
      });
  return registered;
}

} // namespace

TEST(NativeExecutorCreateTest, UsesEngineKvDefaultOnlyForAuto) {
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN is unset";
  }
  executorch::runtime::runtime_init();
  ASSERT_EQ(register_dtype_test_cache(), executorch::runtime::Error::Ok);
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

TEST(NativeExecutorCreateTest, DoesNotRetryFailedInitialization) {
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN is unset";
  }
  executorch::runtime::runtime_init();
  ASSERT_EQ(register_dtype_test_cache(), executorch::runtime::Error::Ok);
  int default_queries = 0;
  int resolved_dtype = -1;
  auto created = ptn::NativeExecutor::create(
      {.model_path = path,
       .make_host =
           [&] {
             return std::make_unique<DtypeTestHost>(
                 default_queries, resolved_dtype);
           },
       .cache_backend_id = "dtype-test"});
  ASSERT_TRUE(created.ok());
  auto& executor = *created.get();
  auto& host = static_cast<DtypeTestHost&>(executor.engine_host());
  EXPECT_FALSE(executor.initialize());
  EXPECT_FALSE(executor.initialize());
  EXPECT_EQ(host.compile_attempts, 1);
}

TEST(NativeExecutorCreateTest, PresizedCompileFailureNamesRowsAndDoesNotRetry) {
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN is unset";
  }
  executorch::runtime::runtime_init();
  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  static const auto registered = cache::CacheFactory::global().register_builder(
      "presized-failure-test",
      cache::kind::kBatched,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        EXPECT_EQ(cfg.initial_capacity, cfg.capacity);
        EXPECT_EQ(cfg.capacity, 1024);
        return std::make_shared<DtypeRecordingCache>(geometry, cfg);
      });
  ASSERT_EQ(registered, executorch::runtime::Error::Ok);
  int default_queries = 0;
  int resolved_dtype = -1;
  auto created = ptn::NativeExecutor::create(
      {.model_path = path,
       .make_host =
           [&] {
             return std::make_unique<DtypeTestHost>(
                 default_queries, resolved_dtype);
           },
       .cache_backend_id = "presized-failure-test",
       .max_sessions = 4,
       .max_session_tokens = 256,
       .offgraph_initial_capacity = 1024});
  ASSERT_TRUE(created.ok());
  auto& executor = *created.get();
  testing::internal::CaptureStderr();
  EXPECT_FALSE(executor.initialize());
  EXPECT_FALSE(executor.initialize());
  const auto diagnostic = testing::internal::GetCapturedStderr();
  EXPECT_NE(
      diagnostic.find("startup with 1024 initial off-graph K/V rows failed: "
                      "dtype test only creates the context"),
      std::string::npos);
  EXPECT_EQ(
      static_cast<DtypeTestHost&>(executor.engine_host()).compile_attempts, 1);
}

TEST(NativeExecutorCreateTest, RefusesUnsupportedExecutionPolicy) {
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN is unset";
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
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN is unset";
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
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN is unset";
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
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN is unset";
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

TEST_F(NativeExecutorTest, FailedVerifyRollsBackEveryOwnerAndAllowsRetry) {
  namespace spec = batching::speculative;
  constexpr char kBackend[] = "verify-fault-test";
  static const auto registered = cache::CacheFactory::global().register_builder(
      kBackend,
      cache::kind::kBatched,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        return std::make_shared<FaultingVerifyCache>(geometry, cfg);
      });
  ASSERT_EQ(registered, executorch::runtime::Error::Ok);
  VerifyFault fault = VerifyFault::None;
  auto created = ptn::NativeExecutor::create(
      {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
       .make_host = [&] { return std::make_unique<FaultingVerifyHost>(fault); },
       .cache_backend_id = kBackend,
       .max_sessions = 2});
  ASSERT_TRUE(created.ok());
  auto target = std::move(created.get());
  ASSERT_TRUE(target->initialize());
  const auto a = target->open_session();
  const auto b = target->open_session();
  ASSERT_TRUE(a && b);
  spec::VerifyResult result;
  ASSERT_TRUE(target->verify({{*a, 1, {2}, {}}}, result));
  ASSERT_TRUE(target->commit(*a, {0}));
  const std::vector<spec::VerifyOwner> owners{
      {*a, 3, {4}, {}}, {*b, 5, {6}, {}}};
  for (const auto injected :
       {VerifyFault::Execute, VerifyFault::CopyLogits, VerifyFault::Finish}) {
    SCOPED_TRACE(static_cast<int>(injected));
    fault = injected;
    EXPECT_FALSE(target->verify(owners, result));
    EXPECT_TRUE(result.logits.empty());
    EXPECT_TRUE(result.first_row.empty());
    EXPECT_EQ(target->frontier(*a), 1);
    EXPECT_EQ(target->frontier(*b), 0);
    // The logical frontiers aren't enough: retry requires dropped cells and
    // a still-reserved sequence ID, including for the owner at position zero.
    fault = VerifyFault::None;
    ASSERT_TRUE(target->verify(owners, result));
    EXPECT_EQ(result.first_row, (std::vector<size_t>{0, 2}));
    ASSERT_TRUE(target->commit(*a, {}));
    ASSERT_TRUE(target->commit(*b, {}));
  }
  ASSERT_TRUE(target->verify(owners, result));
  ASSERT_TRUE(target->commit(*a, {0}));
  ASSERT_TRUE(target->commit(*b, {0}));
  EXPECT_EQ(target->frontier(*a), 2);
  EXPECT_EQ(target->frontier(*b), 1);
}

// A verify that fails after writing rows, whose rollback the cache refuses,
// returns no logits and leaves its session pending: a plain decode or clone
// of it is refused, while an unrelated session decodes its next request.
TEST_F(NativeExecutorTest, FailedVerifyRollbackLeavesOnlyItsSessionPending) {
  namespace spec = batching::speculative;
  constexpr char kBackend[] = "verify-rollback-test";
  static const auto registered = cache::CacheFactory::global().register_builder(
      kBackend,
      cache::kind::kBatched,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        auto cache = std::make_shared<FaultingVerifyCache>(geometry, cfg);
        rollback_test_cache() = cache;
        return cache;
      });
  ASSERT_EQ(registered, executorch::runtime::Error::Ok);
  VerifyFault fault = VerifyFault::None;
  auto created = ptn::NativeExecutor::create(
      {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
       .make_host = [&] { return std::make_unique<FaultingVerifyHost>(fault); },
       .cache_backend_id = kBackend,
       .max_sessions = 3});
  ASSERT_TRUE(created.ok());
  auto target = std::move(created.get());
  ASSERT_TRUE(target->initialize());
  const auto cache = rollback_test_cache().lock();
  ASSERT_TRUE(cache);
  const auto a = target->open_session();
  const auto b = target->open_session();
  ASSERT_TRUE(a && b);
  target->set_sampling(*a, batching::SamplingParams{}, 0);
  target->set_sampling(*b, batching::SamplingParams{}, 0);
  spec::VerifyResult result;
  ASSERT_TRUE(target->verify({{*a, 1, {2}, {}}}, result));
  ASSERT_TRUE(target->commit(*a, {0}));
  const auto decode = [&](batching::SessionId sid, batching::Position at) {
    batching::BatchInput batch;
    batch.inputs.push_back(
        {sid,
         true,
         0,
         1,
         std::make_shared<const std::vector<batching::Token>>(
             std::vector<batching::Token>{7}),
         at});
    batching::BatchOutput out;
    return target->execute(batch, out) && out.outputs.at(0).has_value();
  };

  // Before the fault, a decodes plain and clones.
  ASSERT_TRUE(decode(*a, 1));
  ASSERT_EQ(target->frontier(*a), 2);
  const auto copy = target->clone(*a, 2);
  ASSERT_TRUE(copy);
  target->close_session(*copy);

  fault = VerifyFault::Execute;
  cache->refuse_rewind = true;
  EXPECT_FALSE(target->verify({{*a, 3, {4, 5}, {}}}, result));
  EXPECT_TRUE(result.logits.empty());
  EXPECT_TRUE(result.first_row.empty());
  fault = VerifyFault::None;
  EXPECT_FALSE(decode(*a, 2));
  EXPECT_FALSE(target->clone(*a, 2));
  EXPECT_FALSE(target->verify({{*a, 3, {4}, {}}}, result));
  ASSERT_TRUE(decode(*b, 0));
  EXPECT_EQ(target->frontier(*b), 1);
  ASSERT_TRUE(decode(*b, 1));
  EXPECT_EQ(target->frontier(*b), 2);
}

TEST_F(NativeExecutorTest, SpeculativeCheckAndChainCommitMatchPlainDecode) {
  namespace spec = batching::speculative;
  const auto a = open();
  const auto b = open();
  const std::vector<Token> prompt{3, 14, 15};
  step({input(a, prompt, 0), input(b, prompt, 0)});
  ASSERT_EQ(executor_->frontier(a), 3);
  spec::TargetPlan plan;
  EXPECT_FALSE(
      executor_->check({{input(a, {14, 15}, 1), input(b, {9}, 5)}}, plan));
  EXPECT_TRUE(plan.rewinds.empty());
  EXPECT_EQ(executor_->frontier(a), 3);
  ASSERT_TRUE(executor_->check({{input(a, {14, 15}, 1)}}, plan));
  ASSERT_EQ(plan.rewinds.size(), 1);
  EXPECT_EQ(executor_->frontier(a), 3);
  ASSERT_TRUE(executor_->apply(plan));
  EXPECT_EQ(executor_->frontier(a), 1);
  batching::BatchOutput replay;
  spec::TapLease plain_lease;
  ASSERT_TRUE(executor_->run({{input(a, {14, 15}, 1)}}, replay, plain_lease));
  ASSERT_EQ(executor_->frontier(a), 3);
  EXPECT_FALSE(plain_lease.taps);

  const auto reference = executor_->clone(a, 3);
  ASSERT_TRUE(reference);
  executor_->set_sampling(*reference, batching::SamplingParams{}, 0);
  spec::VerifyResult verify;
  EXPECT_FALSE(executor_->verify({{b, 9, {}, {}}, {a, 8, {11}, {0}}}, verify));
  EXPECT_EQ(executor_->frontier(b), 3);
  ASSERT_TRUE(
      executor_->verify({{b, 9, {}, {}}, {a, 8, {11, 12}, {}}}, verify));
  EXPECT_EQ(verify.first_row, (std::vector<size_t>{0, 1}));
  const size_t vocab = executor_->vocab_size();
  ASSERT_EQ(verify.logits.size(), 4 * vocab);
  EXPECT_EQ(executor_->frontier(a), 3);
  EXPECT_FALSE(executor_->commit(a, {0, 2}));
  EXPECT_EQ(executor_->frontier(a), 3);
  ASSERT_TRUE(executor_->commit(a, {0, 1}));
  ASSERT_TRUE(executor_->commit(b, {0}));
  EXPECT_EQ(executor_->frontier(a), 5);
  EXPECT_EQ(executor_->frontier(b), 4);

  const auto reference_prediction = step({input(*reference, {8, 11}, 3)});
  const auto start = verify.logits.begin() + 2 * vocab;
  const auto verified_prediction =
      static_cast<Token>(std::max_element(start, start + vocab) - start);
  EXPECT_EQ(verified_prediction, reference_prediction.at(0));
  const auto clone = executor_->clone(a, 5);
  ASSERT_TRUE(clone);
  executor_->set_sampling(*clone, batching::SamplingParams{}, 0);
  const auto continuation = step(
      {input(a, {verified_prediction}, 5),
       input(*reference, {verified_prediction}, 5),
       input(*clone, {verified_prediction}, 5)});
  ASSERT_EQ(continuation.size(), 3);
  EXPECT_EQ(continuation[0], continuation[1]);
  EXPECT_EQ(continuation[0], continuation[2]);
  executor_->close_session(a);
  EXPECT_EQ(executor_->frontier(a), -1);
}

// One result handed to every verify keeps its storage through narrower,
// wider and refused verifies, and shows exactly each verify's rows, as a
// fresh result does.
TEST_F(NativeExecutorTest, ReusedVerifyResultShowsExactlyItsRows) {
  namespace spec = batching::speculative;
  const auto a = open();
  const auto b = open();
  const std::vector<Token> prompt{3, 14, 15};
  step({input(a, prompt, 0), input(b, prompt, 0)});
  const size_t vocab = executor_->vocab_size();
  spec::VerifyResult kept;
  const float* storage = nullptr;
  for (const std::vector<Token>& proposals :
       std::vector<std::vector<Token>>{{11, 12, 13}, {11}, {}, {11, 12, 13}}) {
    SCOPED_TRACE(proposals.size());
    if (proposals.empty()) {
      EXPECT_FALSE(executor_->verify({{a, 8, {11}, {0}}}, kept));
      EXPECT_TRUE(kept.logits.empty());
      EXPECT_TRUE(kept.first_row.empty());
      EXPECT_GE(kept.logits.capacity(), 4 * vocab);
      continue;
    }
    ASSERT_TRUE(executor_->verify({{a, 8, proposals, {}}}, kept));
    ASSERT_TRUE(executor_->commit(a, {}));
    spec::VerifyResult fresh;
    ASSERT_TRUE(executor_->verify({{b, 8, proposals, {}}}, fresh));
    ASSERT_TRUE(executor_->commit(b, {}));
    EXPECT_EQ(kept.logits.size(), (1 + proposals.size()) * vocab);
    EXPECT_EQ(kept.logits, fresh.logits);
    EXPECT_EQ(kept.first_row, fresh.first_row);
    EXPECT_GE(kept.logits.capacity(), 4 * vocab);
    if (storage == nullptr) {
      storage = kept.logits.data();
    }
    EXPECT_EQ(kept.logits.data(), storage);
  }
}

TEST_F(NativeExecutorTest, VerifyLeavesOtherResultsAlone) {
  namespace spec = batching::speculative;
  const auto a = open();
  const auto b = open();
  step({input(a, {3, 14, 15}, 0), input(b, {9, 2, 6}, 0)});
  spec::VerifyResult first;
  ASSERT_TRUE(executor_->verify({{a, 8, {11, 12}, {}}}, first));
  ASSERT_TRUE(executor_->commit(a, {}));
  const std::vector<float> before = first.logits;
  spec::VerifyResult second;
  ASSERT_TRUE(executor_->verify({{b, 5, {3}, {}}}, second));
  ASSERT_TRUE(executor_->commit(b, {}));

  EXPECT_EQ(first.logits, before);
  EXPECT_NE(first.logits.data(), second.logits.data());
}

TEST_F(NativeExecutorTest, LendsWeightsAndDeviceTapRowsFromTheSameHost) {
  namespace spec = batching::speculative;
  auto created = ptn::NativeExecutor::create(
      {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
       .make_host = [] { return ptn::GgmlEngineHost::create(); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .max_session_tokens = 64,
       .tap_names = {"blk.1.inp"}});
  ASSERT_TRUE(created.ok());
  executor_ = std::move(created.get());
  ASSERT_TRUE(executor_->initialize());
  EXPECT_EQ(executor_->max_session_tokens(), 64);
  EXPECT_FALSE(executor_->annotated_weight("blk.1.inp"));
  const auto key = executor_->annotated_weight("token_embd.weight");
  ASSERT_TRUE(key);
  const auto sharing = executor_->export_constants({{"draft.embed", *key}});
  EXPECT_EQ(sharing.policy, ptn::SharePolicy::kIfIdentical);
  ASSERT_TRUE(sharing.source);
  ASSERT_EQ(sharing.keys.size(), 1);
  EXPECT_EQ(sharing.keys[0].source_key, *key);

  const auto session = open();
  spec::VerifyResult verified;
  ASSERT_TRUE(executor_->verify({{session, 8, {11, 12}, {}}}, verified));
  ASSERT_TRUE(verified.lease.taps);
  const auto& rows =
      static_cast<const ptn::NativeTapRows&>(*verified.lease.taps);
  ASSERT_TRUE(rows.buffer());
  EXPECT_EQ(rows.buffer()->host(), sharing.source->host());
  EXPECT_TRUE(rows.host_rows().empty());
  EXPECT_EQ(rows.rows(), 3);
  EXPECT_EQ(verified.lease.map.size(), 3);
  ASSERT_TRUE(executor_->commit(session, {0, 1}));
  EXPECT_EQ(executor_->frontier(session), 2);
  EXPECT_EQ(rows.rows(), 3);
}

TEST_F(NativeExecutorTest, RepeatedInitializationPreservesTapLayoutAndLogits) {
  namespace spec = batching::speculative;
  auto created = ptn::NativeExecutor::create(
      {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
       .make_host = [] { return ptn::GgmlEngineHost::create(); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .tap_names = {"decoder.in", "blk.1.inp"}});
  ASSERT_TRUE(created.ok());
  auto& target = *created.get();
  ASSERT_TRUE(target.initialize());
  const auto sid = target.open_session();
  ASSERT_TRUE(sid.has_value());
  const std::vector<spec::VerifyOwner> owners{{*sid, 8, {11, 12}, {}}};
  spec::VerifyResult before;
  ASSERT_TRUE(target.verify(owners, before));
  ASSERT_TRUE(before.lease.taps);
  const auto& layout =
      static_cast<const ptn::NativeTapRows&>(*before.lease.taps);
  const auto row_elements = layout.row_elements();
  const auto row_count = layout.rows();
  // The toy model has 128 columns for each of the two requested activations.
  EXPECT_EQ(row_elements, 256u);
  ASSERT_TRUE(target.commit(*sid, {}));
  ASSERT_TRUE(target.initialize());
  EXPECT_EQ(target.frontier(*sid), 0);
  spec::VerifyResult after;
  ASSERT_TRUE(target.verify(owners, after));
  ASSERT_TRUE(after.lease.taps);
  const auto& repeated =
      static_cast<const ptn::NativeTapRows&>(*after.lease.taps);
  EXPECT_EQ(repeated.row_elements(), row_elements);
  EXPECT_EQ(repeated.rows(), row_count);
  EXPECT_EQ(after.first_row, before.first_row);
  EXPECT_EQ(after.logits, before.logits);
}

// The logits as a tap have a row only for each selected token: a run whose
// tap rows differ from its step's is refused after the forward.
TEST_F(NativeExecutorTest, RefusesATapWithoutOneRowPerStepRow) {
  namespace spec = batching::speculative;
  auto created = ptn::NativeExecutor::create(
      {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
       .make_host = [] { return ptn::GgmlEngineHost::create(); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .max_session_tokens = 64,
       .tap_names = {"result_output"}});
  ASSERT_TRUE(created.ok());
  executor_ = std::move(created.get());
  ASSERT_TRUE(executor_->initialize());
  const auto session = open();
  batching::BatchInput batch;
  batch.inputs.push_back(input(session, tokens(4, 3), 0));
  batching::BatchOutput out;
  spec::TapLease lease;
  EXPECT_FALSE(executor_->run(batch, out, lease));
  EXPECT_FALSE(lease.taps);
}

// A tap's rows are its leading dims when its last dim is the tap's width:
// [2, 128] holds as many values as 4 rows of 64 but is not 4 rows of 64.
TEST(NativeTapRowsTest, OutputsHoldRowsOfTheTapWidth) {
  EXPECT_EQ(ptn::tap_output_rows({4, 64}, 64), 4);
  EXPECT_EQ(ptn::tap_output_rows({1, 4, 64}, 64), 4);
  EXPECT_EQ(ptn::tap_output_rows({0, 64}, 64), 0);
  EXPECT_EQ(ptn::tap_output_rows({2, 128}, 64), -1);
  EXPECT_EQ(ptn::tap_output_rows({64}, 64), 1);
  EXPECT_EQ(ptn::tap_output_rows({}, 64), -1);
  EXPECT_EQ(ptn::tap_output_rows({-4, 64}, 64), -1);
  constexpr int64_t kHuge = int64_t{1} << 40;
  EXPECT_EQ(ptn::tap_output_rows({kHuge, kHuge, 64}, 64), -1);
}

// initialize() settles where tap rows go: in host memory for an engine
// without rows buffers, and once on the device, a rows buffer the engine
// cannot grow fails the step instead of moving the rows to host memory.
TEST_F(NativeExecutorTest, InitializeSettlesWhereTapRowsGo) {
  namespace spec = batching::speculative;
  EXPECT_FALSE(executor_->taps_on_host());
  for (const bool asked : {false, true}) {
    auto created = ptn::NativeExecutor::create(
        {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
         .make_host = [] { return ptn::GgmlEngineHost::create(); },
         .cache_backend_id = ptn::kGgmlCacheBackendId,
         .max_session_tokens = 64,
         .tap_names = {"blk.1.inp"},
         .taps_on_host = asked});
    ASSERT_TRUE(created.ok());
    ASSERT_TRUE(created.get()->initialize());
    EXPECT_EQ(created.get()->taps_on_host(), asked);
  }

  auto bufferless = ptn::NativeExecutor::create(
      {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
       .make_host = [] { return std::make_unique<RowsBufferLimitHost>(0); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .max_session_tokens = 64,
       .tap_names = {"blk.1.inp"}});
  ASSERT_TRUE(bufferless.ok());
  auto& host_taps = *bufferless.get();
  EXPECT_FALSE(host_taps.taps_on_host());
  ASSERT_TRUE(host_taps.initialize());
  EXPECT_TRUE(host_taps.taps_on_host());
  const auto sid = host_taps.open_session();
  ASSERT_TRUE(sid.has_value());
  spec::VerifyResult verified;
  ASSERT_TRUE(host_taps.verify({{*sid, 8, {11, 12}, {}}}, verified));
  const auto& rows =
      static_cast<const ptn::NativeTapRows&>(*verified.lease.taps);
  EXPECT_FALSE(rows.buffer());
  EXPECT_EQ(rows.host_rows().size(), 3 * rows.row_elements());

  auto one_buffer = ptn::NativeExecutor::create(
      {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
       .make_host = [] { return std::make_unique<RowsBufferLimitHost>(1); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .max_sessions = 2,
       .max_session_tokens = 64,
       .tap_names = {"blk.1.inp"}});
  ASSERT_TRUE(one_buffer.ok());
  auto& device_taps = *one_buffer.get();
  ASSERT_TRUE(device_taps.initialize());
  EXPECT_FALSE(device_taps.taps_on_host());
  const auto a = device_taps.open_session();
  const auto b = device_taps.open_session();
  ASSERT_TRUE(a && b);
  const auto widest = static_cast<int>(device_taps.preferred_batch_tokens());
  batching::BatchInput batch;
  batch.inputs.push_back(input(*a, tokens(widest, 1), 0));
  batch.inputs.push_back(input(*b, tokens(1, 2), 0));
  batching::BatchOutput out;
  spec::TapLease lease;
  EXPECT_FALSE(device_taps.run(batch, out, lease));
  EXPECT_FALSE(device_taps.taps_on_host());
}

// A batch wider than one forward runs as two slices, and every row's tap and
// map entry belongs to its own input, outputs requested or not.
TEST_F(NativeExecutorTest, SlicedRowsEachKeepTheirTapRow) {
  namespace spec = batching::speculative;
  constexpr int64_t kHidden = 128;
  auto created = ptn::NativeExecutor::create(
      {.model_path = std::getenv("ET_NATIVE_BATCHING_PTN"),
       .make_host = [] { return ptn::GgmlEngineHost::create(); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .max_sessions = 2,
       .max_session_tokens = 64,
       .tap_names = {"blk.1.inp"},
       .taps_on_host = true});
  ASSERT_TRUE(created.ok());
  executor_ = std::move(created.get());
  ASSERT_TRUE(executor_->initialize());
  const auto first_sid = open();
  const auto second_sid = open();
  const auto width = executor_->max_step_rows();
  ASSERT_GT(width, 2);
  // A step is a few dozen rows.
  auto first = input(first_sid, tokens(static_cast<int>(width) - 2, 3), 0);
  first.produce_output = false;
  // The second input starts at offset 1 of its tokens, after a one-token
  // prefill.
  step({input(second_sid, {7}, 0)});
  auto second = input(second_sid, tokens(6, 5), 0);
  second.offset = 1;
  second.size = 5;
  batching::BatchOutput out;
  spec::TapLease lease;
  ASSERT_TRUE(executor_->run({{first, second}}, out, lease));
  ASSERT_EQ(out.outputs.size(), 2);
  EXPECT_FALSE(out.outputs[0]);
  EXPECT_TRUE(out.outputs[1]);
  ASSERT_TRUE(lease.taps);
  EXPECT_EQ(lease.taps->rows(), width + 3);
  ASSERT_EQ(lease.map.size(), width + 3);
  const auto& rows = static_cast<const ptn::NativeTapRows&>(*lease.taps);
  ASSERT_EQ(rows.row_elements(), static_cast<size_t>(kHidden));
  ASSERT_EQ(rows.host_rows().size(), (width + 3) * kHidden);
  for (size_t r = 0; r < lease.map.size(); ++r) {
    const bool in_second = r >= width - 2;
    EXPECT_EQ(lease.map[r].input, in_second ? 1u : 0u);
    EXPECT_EQ(lease.map[r].sid, in_second ? second_sid : first_sid);
    EXPECT_EQ(lease.map[r].position, in_second ? r - (width - 2) + 1 : r);
    const auto row = rows.host_rows().begin() + r * kHidden;
    EXPECT_TRUE(std::any_of(
        row, row + kHidden, [](float x) { return x > 1e-5f || x < -1e-5f; }))
        << "row " << r;
  }
}

TEST(NativeExecutorCreateTest, ForwardsQuantizedCacheOptions) {
  namespace cache = executorch::extension::llm::cache;
  using executorch::runtime::Error;
  const char* path = std::getenv("ET_NATIVE_BATCHING_PTN");
  if (path == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_PTN names no package";
  }
  executorch::runtime::runtime_init();
  ptn::register_ggml_cache_builders();
  auto& factory = cache::CacheFactory::global();
  auto received = std::make_shared<std::optional<cache::CacheConfig>>();
  constexpr char kRecordingBackend[] = "NativeExecutorTestRecordingGgml";
  ASSERT_EQ(
      factory.register_builder(
          kRecordingBackend,
          cache::kind::kBatched,
          [received](const auto& geometry, const auto& config) {
            *received = config;
            auto built = cache::CacheFactory::global().build(
                ptn::kGgmlCacheBackendId,
                cache::kind::kBatched,
                geometry,
                config);
            return built.ok() ? built.get() : nullptr;
          }),
      Error::Ok);
  for (const auto impl :
       {cache::KVQuantImpl::Auto, cache::KVQuantImpl::Emulated}) {
    const std::vector layers{cache::KVStorage::FP32, cache::KVStorage::Q4_1};
    received->reset();
    auto executor = ptn::NativeExecutor::create(
        {.model_path = path,
         .make_host = [] { return ptn::GgmlEngineHost::create(); },
         .cache_backend_id = kRecordingBackend,
         .layer_storage = layers,
         .kv_quant_impl = impl});
    ASSERT_TRUE(executor.ok()) << static_cast<int>(executor.error());
    ASSERT_TRUE(received->has_value());
    EXPECT_EQ(received->value().layer_storage, layers);
    EXPECT_EQ(received->value().kv_quant_impl, impl);
    EXPECT_TRUE(executor.get()->initialize());
  }
  auto refused = ptn::NativeExecutor::create(
      {.model_path = path,
       .make_host = [] { return ptn::GgmlEngineHost::create(); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .layer_storage = {
           cache::KVStorage::FP32, cache::KVStorage::Q4_GS32_ZPF16}});
  EXPECT_EQ(refused.error(), Error::Internal);
}

// The toy package with token_embedding and text_decoder beside forward, or
// nullptr when the environment names none.
const char* multimodal_package() {
  return std::getenv("ET_NATIVE_BATCHING_MULTIMODAL_PTN");
}

#define SKIP_WITHOUT_MULTIMODAL_PACKAGE()                          \
  if (multimodal_package() == nullptr) {                           \
    GTEST_SKIP() << "ET_NATIVE_BATCHING_MULTIMODAL_PTN is unset; " \
                    "export_toy_llm.py --multimodal writes it";    \
  }

// Runs the toy package's text_decoder for prepared slices, with a prepared
// prefill that records each slice it binds and feeds every row an embedding
// of its packed row.
ptn::NativeExecutorConfig prepared_config(
    std::vector<std::pair<size_t, size_t>>& slices,
    bool taps_on_host = true) {
  ptn::NativePreparedPrefill prefill{
      .accepts =
          [](const batching::PreparedInput& p) {
            return p.kind() == PreparedStub(1).kind();
          },
      .bind_slice =
          [&slices](
              ptn::EngineExecutable& executable,
              size_t embeddings_slot,
              const batching::BatchInput&,
              size_t offset,
              size_t rows) {
            slices.emplace_back(offset, rows);
            const int64_t hidden =
                executable.input_sizes(embeddings_slot).back();
            std::vector<float> embeddings(rows * hidden);
            for (size_t row = 0; row < rows; ++row) {
              for (int64_t c = 0; c < hidden; ++c) {
                embeddings[row * hidden + c] =
                    (static_cast<float>(offset + row) + c * 0.01f) / 128.0f;
              }
            }
            executable.resize_input(
                embeddings_slot, {1, static_cast<int64_t>(rows), hidden});
            executable.set_input(
                embeddings_slot,
                embeddings.data(),
                embeddings.size(),
                ptn::ScalarType::Float);
            return true;
          }};
  return {
      .model_path = multimodal_package(),
      .make_host = [] { return ptn::GgmlEngineHost::create(); },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = 2,
      .max_session_tokens = 64,
      .tap_names = {"blk.1.inp"},
      .taps_on_host = taps_on_host,
      .prepared_prefill = std::move(prefill)};
}

// Packages whose text_decoder takes more rows a call than the toy's hidden
// width, 128: exported with --max_seq_length 129, 130 and 256, ':'-separated.
TEST_F(NativeExecutorTest, TextDecoderTakesMoreRowsACallThanTheHiddenWidth) {
  const char* paths = std::getenv("ET_NATIVE_BATCHING_MULTIMODAL_BOUND_PTNS");
  if (paths == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_MULTIMODAL_BOUND_PTNS is unset; "
                    "export_toy_llm.py --multimodal --max_seq_length N "
                    "writes them";
  }
  std::vector<size_t> rows;
  std::stringstream list(paths);
  for (std::string path; std::getline(list, path, ':');) {
    SCOPED_TRACE(path);
    std::vector<std::pair<size_t, size_t>> slices;
    auto config = prepared_config(slices);
    config.model_path = path;
    auto created = ptn::NativeExecutor::create(config);
    ASSERT_TRUE(created.ok());
    EXPECT_TRUE((*created)->initialize());
    rows.push_back((*created)->max_step_rows());
  }
  EXPECT_EQ(rows, (std::vector<size_t>{128, 129, 255}));
}

// The first `rows` rows of `buffer`, read back through a copy `host` runs.
std::vector<float> read_rows(
    ptn::EngineHost& host,
    std::shared_ptr<const ptn::RowsBuffer> buffer,
    int64_t rows,
    int64_t width) {
  ptn::testing::TestProgram program;
  program.input("x", ptn::testing::fbs::ScalarType::FLOAT, {rows, width});
  program.call(
      "out",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("x")}, {"other", 1.0}},
      ptn::testing::fbs::ScalarType::FLOAT,
      {rows, width});
  const auto bytes = program.finish("out");
  auto context = host.create_context(
      ptn::testing::load_program(bytes), ptn::testing::make_package(bytes));
  auto reader = context->compile("forward");
  reader->read_input_rows(0, std::move(buffer), {{0, rows}});
  reader->execute();
  std::vector<float> out(static_cast<size_t>(rows * width));
  reader->get_output(0, out.data(), out.size(), ptn::ScalarType::Float);
  return out;
}

// A prepared input's slice binds its overridden input, and its rows keep
// their own tap rows beside a raw input's, in host memory or in the rows
// buffer both methods write.
TEST_F(NativeExecutorTest, PreparedAndRawSlicesUseDistinctTapRows) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  namespace spec = batching::speculative;
  std::vector<std::vector<float>> tapped;
  for (const bool taps_on_host : {true, false}) {
    SCOPED_TRACE(taps_on_host);
    std::vector<std::pair<size_t, size_t>> slices;
    auto created =
        ptn::NativeExecutor::create(prepared_config(slices, taps_on_host));
    ASSERT_TRUE(created.ok());
    executor_ = std::move(created.get());
    ASSERT_TRUE(executor_->initialize());
    const auto raw_sid = open();
    const auto prepared_sid = open();
    const auto step_rows = executor_->max_step_rows();
    ASSERT_GT(step_rows, 2);
    // A step is a few dozen rows.
    auto raw = input(raw_sid, tokens(static_cast<int>(step_rows) - 2, 3), 0);
    raw.produce_output = false;
    batching::Input prepared{
        .sid = prepared_sid,
        .produce_output = true,
        .offset = 1,
        .size = 5,
        .payload =
            batching::PreparedInputPtr(std::make_shared<PreparedStub>(6)),
        .position = 0};
    // Append after a one-token prefill, so a prepared view can start at
    // offset 1.
    step({input(prepared_sid, {7}, 0)});
    spec::TargetPlan plan;
    ASSERT_TRUE(executor_->check({{raw, prepared}}, plan));
    EXPECT_TRUE(plan.rewinds.empty());
    EXPECT_EQ(executor_->frontier(raw_sid), 0);
    EXPECT_EQ(executor_->frontier(prepared_sid), 1);
    batching::BatchOutput out;
    spec::TapLease lease;
    ASSERT_TRUE(executor_->run({{raw, prepared}}, out, lease));
    EXPECT_EQ(
        slices, (std::vector<std::pair<size_t, size_t>>{{step_rows - 2, 5}}));
    ASSERT_EQ(out.outputs.size(), 2);
    EXPECT_FALSE(out.outputs[0]);
    EXPECT_TRUE(out.outputs[1]);
    ASSERT_TRUE(lease.taps);
    EXPECT_EQ(lease.taps->rows(), step_rows + 3);
    ASSERT_EQ(lease.map.size(), step_rows + 3);
    const auto& rows = static_cast<const ptn::NativeTapRows&>(*lease.taps);
    // The toy's hidden width.
    const size_t hidden = rows.row_elements();
    ASSERT_GT(hidden, 0u);
    EXPECT_EQ(rows.buffer() == nullptr, taps_on_host);
    tapped.push_back(
        taps_on_host ? rows.host_rows()
                     : read_rows(
                           executor_->engine_host(),
                           rows.buffer(),
                           static_cast<int64_t>(step_rows + 3),
                           static_cast<int64_t>(hidden)));
    ASSERT_EQ(tapped.back().size(), (step_rows + 3) * hidden);
    for (size_t r = 0; r < lease.map.size(); ++r) {
      const bool is_prepared = r >= step_rows - 2;
      EXPECT_EQ(lease.map[r].input, is_prepared ? 1u : 0u);
      EXPECT_EQ(lease.map[r].sid, is_prepared ? prepared_sid : raw_sid);
      EXPECT_EQ(
          lease.map[r].position, is_prepared ? r - (step_rows - 2) + 1 : r);
      const auto row = tapped.back().begin() + r * hidden;
      EXPECT_TRUE(std::any_of(
          row, row + hidden, [](float x) { return x > 1e-5f || x < -1e-5f; }));
    }
  }
  EXPECT_EQ(tapped[0], tapped[1]);
}

// Growing the tap rows frees the rows buffer they replace, though the prepared
// method, which only prepared slices run, last wrote it.
TEST_F(NativeExecutorTest, GrownTapRowsFreeTheBufferThePreparedMethodWrote) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  namespace spec = batching::speculative;
  std::vector<std::pair<size_t, size_t>> slices;
  auto created = ptn::NativeExecutor::create(
      prepared_config(slices, /*taps_on_host=*/false));
  ASSERT_TRUE(created.ok());
  executor_ = std::move(created.get());
  ASSERT_TRUE(executor_->initialize());
  const auto raw_sid = open();
  const auto prepared_sid = open();
  step({input(prepared_sid, {7}, 0)});
  batching::Input prepared{
      .sid = prepared_sid,
      .produce_output = true,
      .offset = 1,
      .size = 5,
      .payload = batching::PreparedInputPtr(std::make_shared<PreparedStub>(6)),
      .position = 0};
  batching::BatchOutput out;
  spec::TapLease lease;
  ASSERT_TRUE(executor_->run({{prepared}}, out, lease));
  ASSERT_EQ(slices.size(), 1u);
  ASSERT_TRUE(lease.taps);
  const std::weak_ptr<const ptn::RowsBuffer> replaced =
      static_cast<const ptn::NativeTapRows&>(*lease.taps).buffer();
  ASSERT_FALSE(replaced.expired());
  const auto wide = static_cast<int>(executor_->max_step_rows()) + 1;
  ASSERT_TRUE(
      executor_->run({{input(raw_sid, tokens(wide, 3), 0)}}, out, lease));
  ASSERT_TRUE(out.outputs.at(0));
  lease = {};
  step({input(raw_sid, {out.outputs[0]->tokens.at(0)}, wide)});
  EXPECT_TRUE(replaced.expired());
}

// A prepared slice its provider refuses fails the step before any rewind, so
// the session keeps its tokens and decodes as if never asked.
TEST_F(NativeExecutorTest, RefusedPreparedSliceLeavesTheSessionUnrewound) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  namespace spec = batching::speculative;
  const std::vector<Token> prompt = tokens(6, 5);
  std::vector<std::pair<size_t, size_t>> slices;
  auto config = prepared_config(slices);
  config.prepared_prefill->bind_slice = [](auto&&...) { return false; };
  auto created = ptn::NativeExecutor::create(std::move(config));
  ASSERT_TRUE(created.ok());
  executor_ = std::move(created.get());
  ASSERT_TRUE(executor_->initialize());
  const std::vector<Token> want = generate_alone(prompt, 3);
  const auto sid = open();
  std::vector<Token> got = step({input(sid, prompt, 0)});
  const auto length = static_cast<batching::Position>(prompt.size());
  batching::Input prepared{
      .sid = sid,
      .produce_output = true,
      .offset = 0,
      .size = 2,
      .payload = batching::PreparedInputPtr(std::make_shared<PreparedStub>(2)),
      .position = 2};
  spec::TargetPlan plan;
  ASSERT_TRUE(executor_->check({{prepared}}, plan));
  ASSERT_EQ(plan.rewinds.size(), 1u);
  batching::BatchOutput out;
  EXPECT_FALSE(executor_->execute({{prepared}}, out));
  EXPECT_EQ(executor_->frontier(sid), length);
  for (batching::Position i = 1; i < 3; ++i) {
    got.push_back(step({input(sid, {got.back()}, length + i - 1)})[0]);
  }
  EXPECT_EQ(got, want);
}

// A prepared slice after a raw one in the same step readies its rows before
// the raw slice commits: refusing them leaves both sessions as they were.
TEST_F(NativeExecutorTest, RefusedPreparedSliceAfterARawSliceCommitsNothing) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  std::vector<std::pair<size_t, size_t>> slices;
  auto config = prepared_config(slices);
  config.prepared_prefill->prepare_slice = [](auto&&...) { return false; };
  auto created = ptn::NativeExecutor::create(std::move(config));
  ASSERT_TRUE(created.ok());
  executor_ = std::move(created.get());
  ASSERT_TRUE(executor_->initialize());
  const auto raw_sid = open();
  const auto prepared_sid = open();
  step({input(prepared_sid, {7}, 0)});
  auto raw = input(raw_sid, tokens(4, 3), 0);
  raw.produce_output = false;
  batching::Input prepared{
      .sid = prepared_sid,
      .produce_output = true,
      .offset = 1,
      .size = 3,
      .payload = batching::PreparedInputPtr(std::make_shared<PreparedStub>(4)),
      .position = 0};
  batching::BatchOutput out;
  EXPECT_FALSE(executor_->execute({{raw, prepared}}, out));
  EXPECT_TRUE(slices.empty());
  EXPECT_EQ(executor_->frontier(raw_sid), 0);
  EXPECT_EQ(executor_->frontier(prepared_sid), 1);
}

// Prefills `prompt`'s token embeddings, read from a raw run's `decoder.in`
// tap, through text_decoder's prepared prefill, after a raw
// first token, and expects the greedy token and verify logits of the
// raw-token prefill.
void expect_embeddings_prefill_like_their_tokens(const char* package) {
  namespace spec = batching::speculative;
  const std::vector<Token> prompt = {3, 14, 15, 92, 65};
  const auto make_host = [] { return ptn::GgmlEngineHost::create(); };
  const auto token_input = [](batching::SessionId sid,
                              std::vector<Token> tokens) {
    batching::Input in;
    in.sid = sid;
    in.size = tokens.size();
    in.offset = 0;
    in.payload = batching::TokenInputPtr(
        std::make_shared<std::vector<Token>>(std::move(tokens)));
    in.position = 0;
    in.produce_output = true;
    return in;
  };
  auto raw_created = ptn::NativeExecutor::create(
      {.model_path = package,
       .make_host = make_host,
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .max_sessions = 1,
       .max_session_tokens = 64,
       .tap_names = {"decoder.in"},
       .taps_on_host = true});
  ASSERT_TRUE(raw_created.ok());
  auto& raw = *raw_created.get();
  ASSERT_TRUE(raw.initialize());
  const auto raw_sid = raw.open_session();
  ASSERT_TRUE(raw_sid);
  raw.set_sampling(*raw_sid, batching::SamplingParams{}, 0);
  batching::BatchOutput raw_out;
  spec::TapLease lease;
  ASSERT_TRUE(raw.run({{token_input(*raw_sid, prompt)}}, raw_out, lease));
  ASSERT_TRUE(raw_out.outputs.at(0) && lease.taps);
  const Token want = raw_out.outputs[0]->tokens.at(0);
  const std::vector<float> want_prefill(
      raw.decode_logits_data(), raw.decode_logits_data() + raw.vocab_size());
  const auto& tapped = static_cast<const ptn::NativeTapRows&>(*lease.taps);
  const std::vector<float> embeddings = tapped.host_rows();
  const auto hidden = static_cast<int64_t>(tapped.row_elements());
  ASSERT_EQ(embeddings.size(), prompt.size() * hidden);
  spec::VerifyResult want_logits;
  ASSERT_TRUE(raw.verify({{*raw_sid, want, {11}, {}}}, want_logits));

  std::vector<std::pair<size_t, size_t>> slices;
  ptn::NativePreparedPrefill prefill{
      .accepts =
          [](const batching::PreparedInput& p) {
            return p.kind() == PreparedStub(1).kind();
          },
      .bind_slice =
          [&](ptn::EngineExecutable& executable,
              size_t embeddings_slot,
              const batching::BatchInput&,
              size_t offset,
              size_t rows) {
            slices.emplace_back(offset, rows);
            // The batch holds only the prepared view, which starts at the
            // prompt's second token.
            executable.resize_input(
                embeddings_slot, {1, static_cast<int64_t>(rows), hidden});
            executable.set_input(
                embeddings_slot,
                embeddings.data() + (1 + offset) * hidden,
                rows * hidden,
                ptn::ScalarType::Float);
            return true;
          }};
  auto prepared_created = ptn::NativeExecutor::create(
      {.model_path = package,
       .make_host = make_host,
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .max_sessions = 1,
       .max_session_tokens = 64,
       .prepared_prefill = std::move(prefill)});
  ASSERT_TRUE(prepared_created.ok());
  auto& prepared = *prepared_created.get();
  ASSERT_TRUE(prepared.initialize());
  const auto sid = prepared.open_session();
  ASSERT_TRUE(sid);
  prepared.set_sampling(*sid, batching::SamplingParams{}, 0);
  batching::BatchOutput first;
  ASSERT_TRUE(prepared.execute({{token_input(*sid, {prompt[0]})}}, first));
  batching::Input view{
      .sid = *sid,
      .produce_output = true,
      .offset = 1,
      .size = prompt.size() - 1,
      .payload = batching::PreparedInputPtr(
          std::make_shared<PreparedStub>(prompt.size())),
      .position = 0};
  batching::BatchOutput out;
  ASSERT_TRUE(prepared.execute({{view}}, out));
  EXPECT_EQ(slices, (std::vector<std::pair<size_t, size_t>>{{0, 4}}));
  ASSERT_TRUE(out.outputs.at(0));
  EXPECT_EQ(out.outputs[0]->tokens.at(0), want);
  float worst = 0.0f;
  for (int32_t i = 0; i < prepared.vocab_size(); ++i) {
    worst = std::max(
        worst, std::abs(prepared.decode_logits_data()[i] - want_prefill[i]));
  }
  EXPECT_LE(worst, 1e-5f);
  spec::VerifyResult got;
  ASSERT_TRUE(prepared.verify({{*sid, want, {11}, {}}}, got));
  ASSERT_EQ(got.logits.size(), 2 * prepared.vocab_size());
  ASSERT_EQ(got.logits.size(), want_logits.logits.size());
  worst = 0.0f;
  for (size_t i = 0; i < got.logits.size(); ++i) {
    worst = std::max(worst, std::abs(got.logits[i] - want_logits.logits[i]));
  }
  EXPECT_LE(worst, 1e-5f);
}

// text_decoder, fed forward's own decoder.in rows, prefills as forward does.
TEST_F(NativeExecutorTest, PreparedEmbeddingsPrefillLikeTheirTokens) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  expect_embeddings_prefill_like_their_tokens(multimodal_package());
}

// Prepared prefills need text_decoder and token_embedding, declared, and
// every tap a value text_decoder computes: its layer 0 input is its own input.
TEST_F(NativeExecutorTest, PreparedPrefillsRefuseWhatTextDecoderCannotServe) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  std::vector<std::pair<size_t, size_t>> slices;
  auto text_only = prepared_config(slices);
  text_only.model_path = std::getenv("ET_NATIVE_BATCHING_PTN");
  auto plain = ptn::NativeExecutor::create(std::move(text_only));
  ASSERT_TRUE(plain.ok());
  EXPECT_FALSE(plain.get()->initialize());
  auto layer0 = prepared_config(slices);
  layer0.tap_names = {"blk.0.inp"};
  auto input_tap = ptn::NativeExecutor::create(std::move(layer0));
  ASSERT_TRUE(input_tap.ok());
  EXPECT_FALSE(input_tap.get()->initialize());
  auto served = ptn::NativeExecutor::create(prepared_config(slices));
  ASSERT_TRUE(served.ok());
  EXPECT_TRUE(served.get()->initialize());
}

// text_decoder reuses every weight forward loads: compiling it beside forward
// loads no more constant bytes than forward alone.
TEST_F(NativeExecutorTest, TextDecoderLoadsNoConstantsBeyondForwards) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  const auto counters = [](const ptn::NativeExecutor& executor) {
    const auto& context =
        dynamic_cast<const ptn::GgmlEngineContext&>(executor.engine_context());
    return std::pair{
        context.materialized_constant_bytes(),
        context.in_place_constant_bytes()};
  };
  std::vector<std::pair<size_t, size_t>> slices;
  auto plain_config = prepared_config(slices);
  plain_config.prepared_prefill.reset();
  auto plain = ptn::NativeExecutor::create(std::move(plain_config));
  ASSERT_TRUE(plain.ok());
  ASSERT_TRUE(plain.get()->initialize());
  auto both = ptn::NativeExecutor::create(prepared_config(slices));
  ASSERT_TRUE(both.ok());
  ASSERT_TRUE(both.get()->initialize());
  EXPECT_GT(counters(*plain.get()).first + counters(*plain.get()).second, 0u);
  EXPECT_EQ(counters(*both.get()), counters(*plain.get()));
}

// A suffix of an adapter's prepared input fills only the rows its slice
// binds, from the original prompt's rows, and prefills as the tokens do.
TEST_F(NativeExecutorTest, EmbeddingAdapterReadsTheOriginalRowsOfASuffix) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  namespace spec = batching::speculative;
  const std::vector<Token> prompt = {3, 14, 15, 92, 65};
  ptn::NativeExecutorConfig config{
      .model_path = multimodal_package(),
      .make_host = [] { return ptn::GgmlEngineHost::create(); },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = 1,
      .max_session_tokens = 64,
      .tap_names = {"decoder.in"},
      .taps_on_host = true};
  auto raw = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(raw.ok());
  ASSERT_TRUE((*raw)->initialize());
  const auto raw_sid = (*raw)->open_session();
  ASSERT_TRUE(raw_sid);
  (*raw)->set_sampling(*raw_sid, batching::SamplingParams{}, 0);
  batching::BatchOutput raw_out;
  spec::TapLease lease;
  ASSERT_TRUE((*raw)->run({{input(*raw_sid, prompt, 0)}}, raw_out, lease));
  ASSERT_TRUE(lease.taps);
  ASSERT_TRUE(raw_out.outputs.at(0));
  const auto& tapped = static_cast<const ptn::NativeTapRows&>(*lease.taps);
  const size_t width = tapped.row_elements();
  ASSERT_EQ(tapped.host_rows().size(), prompt.size() * width);

  config.tap_names.clear();
  ptn::NativeEmbeddingPrefill adapter(width);
  config.prepared_prefill = adapter.provider();
  auto prepared = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(prepared.ok());
  ASSERT_TRUE((*prepared)->initialize());
  const auto sid = (*prepared)->open_session();
  ASSERT_TRUE(sid);
  (*prepared)->set_sampling(*sid, batching::SamplingParams{}, 0);
  batching::BatchOutput out;
  ASSERT_TRUE((*prepared)->execute({{input(*sid, {3, 14}, 0)}}, out));
  std::vector<std::pair<size_t, size_t>> slices;
  const auto fill =
      [&](size_t first, size_t rows, executorch::runtime::Span<float> dst) {
        slices.emplace_back(first, rows);
        std::copy_n(
            tapped.host_rows().data() + first * width, dst.size(), dst.data());
        return true;
      };
  const ptn::NativeEmbeddingPrefill other(width);
  ASSERT_FALSE((*prepared)->accepts(*other.make_input(prompt, 65, fill)));
  auto full = adapter.make_input(prompt, 65, fill);
  ASSERT_TRUE(full);
  ASSERT_TRUE((*prepared)->accepts(*full));
  auto view = full->suffix(1);
  ASSERT_TRUE(view);
  EXPECT_EQ(view->initial_detokenization_token(), 65);
  EXPECT_FALSE(view->prefix_identity());
  EXPECT_FALSE(view->suffix(view->size()));
  batching::Input selected{
      .sid = *sid,
      .produce_output = true,
      .offset = 1,
      .size = 3,
      .payload = std::move(view),
      .position = 1};
  ASSERT_TRUE((*prepared)->execute({{selected}}, out));
  EXPECT_EQ(slices, (std::vector<std::pair<size_t, size_t>>{{2, 3}}));
  EXPECT_EQ((*prepared)->frontier(*sid), 5);
  ASSERT_TRUE(out.outputs.at(0));
  EXPECT_EQ(out.outputs[0]->tokens, raw_out.outputs[0]->tokens);
}

// token_embedding's rows are forward's decoder.in rows, bit for bit, in each
// slice of a prompt wider than a step. A text prompt of them decodes as its
// tokens do; an image prompt replaces the rows on both sides of the slice
// boundary, and its taps there change.
TEST_F(NativeExecutorTest, EmbeddingAdapterProjectsTextAcrossAnImageSplit) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  namespace spec = batching::speculative;
  using executorch::runtime::Span;
  ptn::NativeExecutorConfig config{
      .model_path = multimodal_package(),
      .make_host = [] { return ptn::GgmlEngineHost::create(); },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = 2,
      .max_session_tokens = 64,
      .tap_names = {"decoder.in", "blk.1.inp"},
      .taps_on_host = true};
  auto raw = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(raw.ok());
  ASSERT_TRUE((*raw)->initialize());
  const auto raw_sid = (*raw)->open_session();
  ASSERT_TRUE(raw_sid);
  (*raw)->set_sampling(*raw_sid, batching::SamplingParams{}, 0);
  const size_t chunk = (*raw)->preferred_batch_tokens();
  ASSERT_GT(chunk, 2u);
  const auto prompt = tokens(static_cast<int>(chunk) + 3, 3);
  batching::BatchOutput raw_out;
  spec::TapLease raw_lease;
  ASSERT_TRUE((*raw)->run({{input(*raw_sid, prompt, 0)}}, raw_out, raw_lease));
  ASSERT_TRUE(raw_lease.taps);
  const auto& tapped = static_cast<const ptn::NativeTapRows&>(*raw_lease.taps);
  const size_t width = tapped.row_elements() / 2;
  ASSERT_EQ(tapped.row_elements(), width * 2);
  ASSERT_EQ(tapped.rows(), prompt.size());

  ptn::NativeEmbeddingPrefill adapter(width);
  config.tap_names = {"blk.1.inp"};
  config.prepared_prefill = adapter.provider();
  config.prepare_decoder_embeddings = true;
  int initialized = 0;
  config.prepared_prefill->initialize = [&](ptn::EngineHost&) {
    ++initialized;
  };
  auto prepared = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(prepared.ok());
  auto& exec = **prepared;
  ASSERT_TRUE(exec.initialize());
  ASSERT_TRUE(exec.initialize());
  EXPECT_EQ(initialized, 1);
  const auto sid = exec.open_session();
  ASSERT_TRUE(sid);
  const auto image_sid = exec.open_session();
  ASSERT_TRUE(image_sid);
  exec.set_sampling(*sid, batching::SamplingParams{}, 0);
  exec.set_sampling(*image_sid, batching::SamplingParams{}, 0);
  const size_t image_first = chunk - 1;
  const size_t image_end = chunk + 1;
  std::vector<size_t> image_rows_per_slice;
  const auto fill = [&](bool image) {
    return [&, image](size_t first, size_t rows, Span<float> dst) {
      if (!exec.read_decoder_embeddings({prompt.data() + first, rows}, dst)) {
        return false;
      }
      size_t copied = 0;
      for (size_t index = first; index < first + rows; ++index) {
        float* row = dst.data() + (index - first) * width;
        const float* want = tapped.host_rows().data() + index * width * 2;
        EXPECT_EQ(std::memcmp(row, want, width * sizeof(float)), 0);
        if (image && index >= image_first && index < image_end) {
          std::fill_n(row, width, index == image_first ? 0.25f : -0.5f);
          ++copied;
        }
      }
      if (image) {
        image_rows_per_slice.push_back(copied);
      }
      return true;
    };
  };
  const auto request = [&](batching::SessionId owner, bool image) {
    return batching::Input{
        .sid = owner,
        .produce_output = true,
        .offset = 0,
        .size = prompt.size(),
        .payload = adapter.make_input(prompt, prompt.back(), fill(image)),
        .position = 0};
  };
  batching::BatchOutput text_out;
  ASSERT_TRUE(exec.execute({{request(*sid, false)}}, text_out));
  ASSERT_TRUE(text_out.outputs.at(0));
  ASSERT_TRUE(raw_out.outputs.at(0));
  EXPECT_EQ(text_out.outputs[0]->tokens, raw_out.outputs[0]->tokens);
  batching::BatchOutput image_out;
  spec::TapLease image_lease;
  ASSERT_TRUE(exec.run({{request(*image_sid, true)}}, image_out, image_lease));
  EXPECT_EQ(image_rows_per_slice, (std::vector<size_t>{1, 1}));
  EXPECT_EQ(exec.frontier(*image_sid), prompt.size());
  ASSERT_TRUE(image_lease.taps);
  const auto& rows = static_cast<const ptn::NativeTapRows&>(*image_lease.taps);
  ASSERT_EQ(rows.host_rows().size(), prompt.size() * width);
  for (size_t i = image_first; i < image_end; ++i) {
    const float* want = tapped.host_rows().data() + i * width * 2 + width;
    EXPECT_NE(
        std::memcmp(
            rows.host_rows().data() + i * width, want, width * sizeof(float)),
        0);
    EXPECT_EQ(image_lease.map.at(i).position, i);
  }
}

// Raw rows beside an adapter's prepared rows in one step decode as they do
// alone.
TEST_F(NativeExecutorTest, RawRowsBesideAdapterRowsMatchDecodingAlone) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  const std::vector<Token> prompt = {3, 14, 15};
  const std::vector<Token> image_prompt = tokens(6, 9);
  ptn::NativeExecutorConfig config{
      .model_path = multimodal_package(),
      .make_host = [] { return ptn::GgmlEngineHost::create(); },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = 4,
      .max_session_tokens = 64};
  auto alone = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(alone.ok());
  executor_ = std::move(alone.get());
  ASSERT_TRUE(executor_->initialize());
  const std::vector<Token> want = generate_alone(prompt, 4);

  auto probe = ptn::NativeExecutor::create(
      {.model_path = multimodal_package(),
       .make_host = [] { return ptn::GgmlEngineHost::create(); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .max_sessions = 1,
       .max_session_tokens = 64,
       .tap_names = {"decoder.in"},
       .taps_on_host = true});
  ASSERT_TRUE(probe.ok());
  ASSERT_TRUE((*probe)->initialize());
  const auto probe_sid = (*probe)->open_session();
  ASSERT_TRUE(probe_sid);
  (*probe)->set_sampling(*probe_sid, batching::SamplingParams{}, 0);
  batching::BatchOutput probe_out;
  batching::speculative::TapLease lease;
  ASSERT_TRUE((*probe)->run({{input(*probe_sid, {3}, 0)}}, probe_out, lease));
  ASSERT_TRUE(lease.taps);
  const size_t width =
      static_cast<const ptn::NativeTapRows&>(*lease.taps).row_elements();

  ptn::NativeEmbeddingPrefill adapter(width);
  config.prepared_prefill = adapter.provider();
  config.prepare_decoder_embeddings = true;
  auto created = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(created.ok());
  executor_ = std::move(created.get());
  ASSERT_TRUE(executor_->initialize());
  ptn::NativeExecutor& exec = *executor_;
  const auto raw_sid = open();
  const auto prepared_sid = open();
  batching::Input prepared{
      .sid = prepared_sid,
      .produce_output = true,
      .offset = 0,
      .size = image_prompt.size(),
      .payload = adapter.make_input(
          image_prompt,
          image_prompt.back(),
          [&](size_t first, size_t rows, executorch::runtime::Span<float> dst) {
            if (!exec.read_decoder_embeddings(
                    {image_prompt.data() + first, rows}, dst)) {
              return false;
            }
            std::fill_n(dst.data(), width, 0.125f);
            return true;
          }),
      .position = 0};
  std::vector<Token> got = step({input(raw_sid, prompt, 0), prepared});
  got.resize(1);
  for (int i = 1; i < 4; ++i) {
    got.push_back(step({input(
        raw_sid,
        {got.back()},
        static_cast<batching::Position>(prompt.size()) + i - 1)})[0]);
  }
  EXPECT_EQ(got, want);
}

// An adapter slice whose rows fail to fill, after a raw slice in the same
// step, fails the step before anything commits: both sessions keep their
// frontiers and the raw one then decodes as it does alone.
TEST_F(
    NativeExecutorTest,
    RefusedAdapterSliceAfterARawSliceLeavesBothSessions) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  const std::vector<Token> prompt = {3, 14, 15};
  ptn::NativeExecutorConfig config{
      .model_path = multimodal_package(),
      .make_host = [] { return ptn::GgmlEngineHost::create(); },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = 4,
      .max_session_tokens = 64};
  auto alone = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(alone.ok());
  executor_ = std::move(alone.get());
  ASSERT_TRUE(executor_->initialize());
  const std::vector<Token> want = generate_alone(prompt, 3);

  const ptn::NativeEmbeddingPrefill adapter(16);
  config.prepared_prefill = adapter.provider();
  config.prepared_prefill->validate = nullptr;
  auto created = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(created.ok());
  executor_ = std::move(created.get());
  ASSERT_TRUE(executor_->initialize());
  const auto raw_sid = open();
  const auto prepared_sid = open();
  step({input(prepared_sid, {7}, 0)});
  int fills = 0;
  batching::Input prepared{
      .sid = prepared_sid,
      .produce_output = true,
      .offset = 0,
      .size = 4,
      .payload = adapter.make_input(
          {8, 9, 10, 11},
          11,
          [&](size_t, size_t, executorch::runtime::Span<float>) {
            ++fills;
            return false;
          }),
      .position = 1};
  batching::BatchOutput out;
  EXPECT_FALSE(
      executor_->execute({{input(raw_sid, prompt, 0), prepared}}, out));
  EXPECT_EQ(fills, 1);
  EXPECT_EQ(executor_->frontier(raw_sid), 0);
  EXPECT_EQ(executor_->frontier(prepared_sid), 1);
  std::vector<Token> got = step({input(raw_sid, prompt, 0)});
  for (int i = 1; i < 3; ++i) {
    got.push_back(step({input(
        raw_sid,
        {got.back()},
        static_cast<batching::Position>(prompt.size()) + i - 1)})[0]);
  }
  EXPECT_EQ(got, want);
}

TEST(NativeEmbeddingPrefillTest, RefusesAZeroWidthAndEmptyInputs) {
  EXPECT_THROW(ptn::NativeEmbeddingPrefill(0), std::invalid_argument);
  const ptn::NativeEmbeddingPrefill adapter(4);
  const auto fill = [](size_t, size_t, executorch::runtime::Span<float>) {
    return true;
  };
  EXPECT_FALSE(adapter.make_input({}, std::nullopt, fill));
  EXPECT_FALSE(adapter.make_input({3}, std::nullopt, nullptr));
  EXPECT_TRUE(adapter.make_input({3}, std::nullopt, fill));
}

// The provider keeps no rows between calls, so copies of it, as copies of a
// config carry, fill each batch its own rows however their calls interleave.
TEST(NativeEmbeddingPrefillTest, CopiedProvidersFillEachBatchItsOwnRows) {
  const ptn::NativeEmbeddingPrefill adapter(1);
  const auto provider = adapter.provider();
  EXPECT_FALSE(provider.prepare_slice);
  EXPECT_FALSE(provider.bind_slice);
  const auto copy = provider;
  const auto batch = [&](float base) {
    return batching::BatchInput{{batching::Input{
        .sid = 0,
        .produce_output = false,
        .offset = 0,
        .size = 2,
        .payload = adapter.make_input(
            {1, 2},
            std::nullopt,
            [base](
                size_t first,
                size_t rows,
                executorch::runtime::Span<float> out) {
              for (size_t r = 0; r < rows; ++r) {
                out[r] = base + static_cast<float>(first + r);
              }
              return true;
            }),
        .position = 0}}};
  };
  const auto a = batch(10000);
  const auto b = batch(20000);
  const auto rows_a = provider.fill_slice(a, 0, 2);
  const auto rows_b = copy.fill_slice(b, 0, 2);
  ASSERT_TRUE(rows_a && rows_b);
  EXPECT_EQ(*rows_a, (std::vector<float>{10000, 10001}));
  EXPECT_EQ(*rows_b, (std::vector<float>{20000, 20001}));
  EXPECT_EQ(copy.fill_slice(a, 1, 1), (std::vector<float>{10001}));
  // Rows past the batch fail the slice.
  EXPECT_FALSE(provider.fill_slice(a, 1, 2));
}

// The toy's hidden width (export_toy_llm.py).
constexpr size_t kToyWidth = 128;

ptn::NativeExecutorConfig adapter_config(
    const char* package,
    const ptn::NativeEmbeddingPrefill& adapter) {
  return {
      .model_path = package,
      .make_host = [] { return ptn::GgmlEngineHost::create(); },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = 2,
      .max_session_tokens = 64,
      .prepared_prefill = adapter.provider(),
      .prepare_decoder_embeddings = true};
}

// The tokens each prompt decodes alone through forward.
std::vector<std::vector<Token>> decoded_alone(
    const std::vector<std::vector<Token>>& prompts) {
  auto created = ptn::NativeExecutor::create(
      {.model_path = multimodal_package(),
       .make_host = [] { return ptn::GgmlEngineHost::create(); },
       .cache_backend_id = ptn::kGgmlCacheBackendId,
       .max_sessions = 1,
       .max_session_tokens = 64});
  EXPECT_TRUE(created.ok() && (*created)->initialize());
  std::vector<std::vector<Token>> decoded;
  for (const auto& prompt : prompts) {
    auto& exec = **created;
    const auto sid = exec.open_session();
    EXPECT_TRUE(sid);
    exec.set_sampling(*sid, batching::SamplingParams{}, 0);
    const batching::Input in{
        .sid = *sid,
        .produce_output = true,
        .offset = 0,
        .size = prompt.size(),
        .payload = batching::TokenInputPtr(
            std::make_shared<std::vector<Token>>(prompt)),
        .position = 0};
    batching::BatchOutput out;
    EXPECT_TRUE(exec.execute({{in}}, out));
    decoded.push_back(
        out.outputs.at(0) ? out.outputs[0]->tokens : std::vector<Token>{});
    exec.close_session(*sid);
  }
  return decoded;
}

// A prepared prompt whose rows are token_embedding's, read as each slice
// asks; `reads` records the rows of each read.
batching::Input embedded(
    ptn::NativeExecutor& exec,
    const ptn::NativeEmbeddingPrefill& adapter,
    batching::SessionId sid,
    std::vector<Token> prompt,
    std::vector<size_t>& reads) {
  const size_t size = prompt.size();
  const Token seed = prompt.back();
  auto ids = std::make_shared<const std::vector<Token>>(prompt);
  return batching::Input{
      .sid = sid,
      .produce_output = true,
      .offset = 0,
      .size = size,
      .payload = adapter.make_input(
          std::move(prompt),
          seed,
          [&exec, &reads, ids](
              size_t first, size_t rows, executorch::runtime::Span<float> dst) {
            reads.push_back(rows);
            return exec.read_decoder_embeddings(
                {ids->data() + first, rows}, dst);
          }),
      .position = 0};
}

// A slice reads each input's rows at once, so a full slice can read a single
// row: one prompt's B - 1 rows and another's one, in one decoder call.
TEST_F(NativeExecutorTest, OneRowEmbeddingReadsFillASlice) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  const ptn::NativeEmbeddingPrefill adapter(kToyWidth);
  auto created = ptn::NativeExecutor::create(
      adapter_config(multimodal_package(), adapter));
  ASSERT_TRUE(created.ok());
  auto& exec = **created;
  ASSERT_TRUE(exec.initialize());
  const size_t chunk = exec.preferred_batch_tokens();
  ASSERT_GT(chunk, 2u);
  const std::vector<std::vector<Token>> prompts{
      tokens(static_cast<int>(chunk) - 1, 3), {7}};
  std::vector<size_t> reads;
  batching::BatchInput batch;
  for (const auto& prompt : prompts) {
    const auto sid = exec.open_session();
    ASSERT_TRUE(sid);
    exec.set_sampling(*sid, batching::SamplingParams{}, 0);
    batch.inputs.push_back(embedded(exec, adapter, *sid, prompt, reads));
  }
  batching::BatchOutput out;
  ASSERT_TRUE(exec.execute(batch, out));
  EXPECT_EQ(reads, (std::vector<size_t>{chunk - 1, 1}));
  ASSERT_TRUE(out.outputs.at(0) && out.outputs.at(1));
  EXPECT_EQ(
      (std::vector<std::vector<Token>>{
          out.outputs[0]->tokens, out.outputs[1]->tokens}),
      decoded_alone(prompts));
}

// Executors created from copies of one config share no staged rows: their
// steps, interleaved, each prefill their own prompt over two slices.
TEST_F(NativeExecutorTest, ExecutorsFromOneConfigPrefillTheirOwnRows) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  const ptn::NativeEmbeddingPrefill adapter(kToyWidth);
  const auto config = adapter_config(multimodal_package(), adapter);
  auto first = ptn::NativeExecutor::create(config);
  auto second = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(first.ok() && second.ok());
  ASSERT_TRUE((*first)->initialize() && (*second)->initialize());
  const int rows = static_cast<int>((*first)->preferred_batch_tokens()) + 3;
  const std::vector<std::vector<Token>> prompts{
      tokens(rows, 3), tokens(rows, 9)};
  std::vector<size_t> reads;
  std::vector<std::vector<Token>> got;
  for (size_t i = 0; i < prompts.size(); ++i) {
    auto& exec = i == 0 ? **first : **second;
    const auto sid = exec.open_session();
    ASSERT_TRUE(sid);
    exec.set_sampling(*sid, batching::SamplingParams{}, 0);
    batching::BatchOutput out;
    ASSERT_TRUE(exec.execute(
        {{embedded(exec, adapter, *sid, prompts[i], reads)}}, out));
    ASSERT_TRUE(out.outputs.at(0));
    got.push_back(out.outputs[0]->tokens);
  }
  EXPECT_EQ(got, decoded_alone(prompts));
}

// A token_embedding that cannot read one row is refused at startup, since a
// slice can need a one-row read; the package still serves without decoder
// embeddings. export_toy_llm.py --token_embedding_min_rows 2 writes it.
TEST_F(NativeExecutorTest, RefusesATokenEmbeddingThatCannotReadOneRow) {
  const char* package = std::getenv("ET_NATIVE_BATCHING_EMBEDDING_MIN_2_PTN");
  if (package == nullptr) {
    GTEST_SKIP() << "ET_NATIVE_BATCHING_EMBEDDING_MIN_2_PTN is unset";
  }
  const ptn::NativeEmbeddingPrefill adapter(kToyWidth);
  auto refused = ptn::NativeExecutor::create(adapter_config(package, adapter));
  ASSERT_TRUE(refused.ok());
  EXPECT_FALSE((*refused)->initialize());
  auto config = adapter_config(package, adapter);
  config.prepare_decoder_embeddings = false;
  auto served = ptn::NativeExecutor::create(std::move(config));
  ASSERT_TRUE(served.ok());
  EXPECT_TRUE((*served)->initialize());
}

// The executor refuses an adapter whose rows are not text_decoder's
// inputs_embeds width, decoder embeddings without a prepared prefill, and
// decoder embeddings from a package without token_embedding.
TEST_F(NativeExecutorTest, RefusesAMismatchedEmbeddingAdapter) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  const auto config = [](const char* package,
                         std::optional<ptn::NativePreparedPrefill> prefill,
                         bool decoder_embeddings) {
    return ptn::NativeExecutorConfig{
        .model_path = package,
        .make_host = [] { return ptn::GgmlEngineHost::create(); },
        .cache_backend_id = ptn::kGgmlCacheBackendId,
        .max_sessions = 1,
        .max_session_tokens = 16,
        .prepared_prefill = std::move(prefill),
        .prepare_decoder_embeddings = decoder_embeddings};
  };
  // The toy's rows are wider than one element.
  const ptn::NativeEmbeddingPrefill narrow(1);
  auto created = ptn::NativeExecutor::create(
      config(multimodal_package(), narrow.provider(), false));
  ASSERT_TRUE(created.ok());
  EXPECT_FALSE((*created)->initialize());
  EXPECT_EQ(
      ptn::NativeExecutor::create(
          config(multimodal_package(), std::nullopt, true))
          .error(),
      executorch::runtime::Error::InvalidArgument);
  auto text_only = ptn::NativeExecutor::create(
      config(std::getenv("ET_NATIVE_BATCHING_PTN"), narrow.provider(), true));
  ASSERT_TRUE(text_only.ok());
  EXPECT_FALSE((*text_only)->initialize());
}

// Reading decoder embeddings refuses before initialization, without
// prepare_decoder_embeddings, no rows, more rows than a step, a destination
// of another size and a token outside the vocabulary.
TEST_F(NativeExecutorTest, DecoderEmbeddingsRefuseBadReads) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  ptn::NativeExecutorConfig config{
      .model_path = multimodal_package(),
      .make_host = [] { return ptn::GgmlEngineHost::create(); },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = 1,
      .max_session_tokens = 64,
      .tap_names = {"decoder.in"},
      .taps_on_host = true};
  auto raw = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(raw.ok());
  ASSERT_TRUE((*raw)->initialize());
  const auto sid = (*raw)->open_session();
  ASSERT_TRUE(sid);
  (*raw)->set_sampling(*sid, batching::SamplingParams{}, 0);
  const auto prompt = tokens(2, 3);
  batching::BatchOutput out;
  batching::speculative::TapLease lease;
  ASSERT_TRUE((*raw)->run({{input(*sid, prompt, 0)}}, out, lease));
  ASSERT_TRUE(lease.taps);
  const size_t width =
      static_cast<const ptn::NativeTapRows&>(*lease.taps).row_elements();
  std::vector<float> row(width);
  EXPECT_FALSE(
      (*raw)->read_decoder_embeddings({prompt.data(), 1}, {row.data(), width}));

  ptn::NativeEmbeddingPrefill adapter(width);
  config.tap_names = {};
  config.prepared_prefill = adapter.provider();
  config.prepare_decoder_embeddings = true;
  auto created = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(created.ok());
  auto& exec = **created;
  EXPECT_FALSE(
      exec.read_decoder_embeddings({prompt.data(), 1}, {row.data(), width}));
  ASSERT_TRUE(exec.initialize());
  EXPECT_TRUE(
      exec.read_decoder_embeddings({prompt.data(), 1}, {row.data(), width}));
  EXPECT_FALSE(exec.read_decoder_embeddings(
      {prompt.data(), size_t{0}}, {row.data(), size_t{0}}));
  EXPECT_FALSE(exec.read_decoder_embeddings(
      {prompt.data(), 1}, {row.data(), width - 1}));
  const std::vector<Token> many(exec.preferred_batch_tokens() + 1, 3);
  std::vector<float> rows(many.size() * width);
  EXPECT_FALSE(exec.read_decoder_embeddings(
      {many.data(), many.size()}, {rows.data(), rows.size()}));
  const Token unknown = Token{1} << 40;
  EXPECT_FALSE(
      exec.read_decoder_embeddings({&unknown, 1}, {row.data(), width}));
}

// A decoder method's inputs bind by name, in any order; a missing, repeated
// or unknown input is refused, and so is one with both or neither of tokens
// and embeddings.
TEST(NativeInputSlotsTest, BindsByNameAndRefusesUnknownInputs) {
  // The refusals log.
  executorch::runtime::runtime_init();
  const auto slots = [](std::vector<std::string> inputs) {
    return ptn::native_input_slots({std::move(inputs), {}});
  };
  const auto raw = slots({"input_ids", "cache_position", "logits_to_keep"});
  ASSERT_TRUE(raw);
  EXPECT_EQ(raw->tokens, 0u);
  EXPECT_FALSE(raw->embeddings);
  EXPECT_EQ(raw->positions, 1u);
  EXPECT_EQ(raw->selector, 2u);
  const auto rows =
      slots({"logits_to_keep", "inputs_embeds", "cache_position"});
  ASSERT_TRUE(rows);
  EXPECT_FALSE(rows->tokens);
  EXPECT_EQ(rows->embeddings, 1u);
  EXPECT_EQ(rows->positions, 2u);
  EXPECT_EQ(rows->selector, 0u);
  EXPECT_FALSE(slots({"inputs_embeds", "cache_position"}));
  EXPECT_FALSE(
      slots({"inputs_embeds", "cache_position", "logits_to_keep", "mask"}));
  EXPECT_FALSE(slots(
      {"input_ids", "inputs_embeds", "cache_position", "logits_to_keep"}));
  EXPECT_FALSE(slots({"cache_position", "logits_to_keep"}));
  EXPECT_FALSE(slots(
      {"inputs_embeds", "inputs_embeds", "cache_position", "logits_to_keep"}));
}

// Raw rows in a step beside a prepared input decode as they do alone: the
// prepared method only runs slices of prepared rows.
TEST_F(NativeExecutorTest, RawRowsBesidePreparedRowsMatchDecodingAlone) {
  SKIP_WITHOUT_MULTIMODAL_PACKAGE();
  const std::vector<Token> prompt = {3, 14, 15};
  std::vector<std::pair<size_t, size_t>> slices;
  auto created = ptn::NativeExecutor::create(prepared_config(slices));
  ASSERT_TRUE(created.ok());
  executor_ = std::move(created.get());
  ASSERT_TRUE(executor_->initialize());
  ASSERT_GT(executor_->max_step_rows(), prompt.size() + 5);
  const std::vector<Token> want = generate_alone(prompt, 4);
  const auto raw_sid = open();
  const auto prepared_sid = open();
  step({input(prepared_sid, {7}, 0)});
  batching::Input prepared{
      .sid = prepared_sid,
      .produce_output = true,
      .offset = 1,
      .size = 5,
      .payload = batching::PreparedInputPtr(std::make_shared<PreparedStub>(6)),
      .position = 0};
  std::vector<Token> got = step({input(raw_sid, prompt, 0), prepared});
  got.resize(1);
  EXPECT_EQ(slices, (std::vector<std::pair<size_t, size_t>>{{3, 5}}));
  for (int i = 1; i < 4; ++i) {
    got.push_back(step({input(
        raw_sid,
        {got.back()},
        static_cast<batching::Position>(prompt.size()) + i - 1)})[0]);
  }
  EXPECT_EQ(got, want);
}

// Two sessions decoded in one batch give each the tokens it gets alone.
// A step no wider than the widest before it keeps the decode logits storage,
// and a narrower step samples only its own rows.
TEST_F(NativeExecutorTest, DecodeStepsReuseTheirLogitsStorage) {
  const std::vector<Token> a = {3, 14, 15, 92, 65};
  const std::vector<Token> b = {27, 18, 28};
  const auto length_a = static_cast<batching::Position>(a.size());
  const auto length_b = static_cast<batching::Position>(b.size());
  const std::vector<Token> want_a = generate_alone(a, 3);
  const std::vector<Token> want_b = generate_alone(b, 2);

  const batching::SessionId sa = open();
  const batching::SessionId sb = open();
  const std::vector<Token> first = step({input(sa, a, 0), input(sb, b, 0)});
  const float* storage = executor_->decode_logits_data();
  ASSERT_NE(storage, nullptr);
  const Token second_a = step({input(sa, {first[0]}, length_a)})[0];
  EXPECT_EQ(executor_->decode_logits_data(), storage);
  const std::vector<Token> both = step(
      {input(sa, {second_a}, length_a + 1), input(sb, {first[1]}, length_b)});
  EXPECT_EQ(executor_->decode_logits_data(), storage);

  EXPECT_EQ((std::vector<Token>{first[0], second_a, both[0]}), want_a);
  EXPECT_EQ((std::vector<Token>{first[1], both[1]}), want_b);
}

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

TEST_F(NativeExecutorTest, MasksMixedRowsBeforeCutsAndClearsOnNewGeneration) {
  ASSERT_TRUE(executor_->supports_token_constraints());
  const std::vector<Token> prompt{3, 14, 15};
  const auto ordinary = generate_alone(prompt, 1).front();
  const Token forced = (ordinary + 33) % executor_->vocab_size();
  const auto mask = std::make_shared<batching::testing::ScriptConstraint>(
      std::vector<Token>{forced});
  for (const float temperature : {0.0f, 1.0f}) {
    const auto reference = open();
    const auto constrained = open(
        {.temperature = temperature,
         .top_p = .1f,
         .top_k = 1,
         .constraint = mask});
    const auto plain = open();
    EXPECT_EQ(
        step({input(constrained, prompt, 0), input(plain, prompt, 0)}),
        (std::vector<Token>{forced, ordinary}));
    EXPECT_FALSE(mask->terminated());
    executor_->set_sampling(constrained, {}, 0);
    auto prefix = prompt;
    prefix.push_back(forced);
    const auto got = step(
        {input(constrained, {forced}, prompt.size()),
         input(reference, prefix, 0)});
    ASSERT_EQ(got.size(), 2u);
    EXPECT_EQ(got[0], got[1]);
    executor_->close_session(constrained);
    executor_->close_session(plain);
    executor_->close_session(reference);
  }
}

TEST_F(NativeExecutorTest, UnavailableSamplingRowDoesNotFailItsNeighbor) {
  const std::vector<Token> prompt{3, 14, 15};
  const auto want = generate_alone(prompt, 2);
  ASSERT_EQ(want.size(), 2u);
  for (size_t failed : {0u, 1u}) {
    SCOPED_TRACE(failed);
    const size_t peer = 1 - failed;
    auto cursor = std::make_shared<batching::testing::ScriptConstraint>(
        std::vector<Token>{7});
    cursor->fail_fill = true;
    const auto bad = open({.constraint = cursor});
    const auto good = open();
    batching::BatchInput batch{{input(bad, prompt, 0), input(good, prompt, 0)}};
    if (failed != 0) {
      std::swap(batch.inputs.front(), batch.inputs.back());
    }
    batching::BatchOutput out;
    ASSERT_TRUE(executor_->execute(batch, out));
    EXPECT_FALSE(out.refused);
    ASSERT_EQ(out.outputs.size(), 2u);
    ASSERT_TRUE(out.outputs[failed]);
    EXPECT_EQ(out.outputs[failed]->sid, bad);
    EXPECT_TRUE(out.outputs[failed]->constraint_failed);
    EXPECT_TRUE(out.outputs[failed]->tokens.empty());
    ASSERT_TRUE(out.outputs[peer]);
    EXPECT_EQ(out.outputs[peer]->sid, good);
    EXPECT_FALSE(out.outputs[peer]->constraint_failed);
    EXPECT_EQ(out.outputs[peer]->tokens, (std::vector<Token>{want[0]}));
    executor_->close_session(bad);
    EXPECT_EQ(step({input(good, {want[0]}, 3)}), (std::vector<Token>{want[1]}));
    executor_->close_session(good);
  }
}

// A seeded sampled session draws the same tokens alone, batched beside
// another, with its prompt chunked, and from verify rows sampled at their
// positions.
TEST_F(NativeExecutorTest, SampledDrawsDependOnlyOnTheSeedAndPosition) {
  const batching::SamplingParams hot{
      .temperature = 1.0f, .top_p = 0.95f, .top_k = 64};
  const std::vector<Token> prompt = tokens(9, 4);
  const auto length = static_cast<batching::Position>(prompt.size());
  const std::vector<Token> want = generate_alone(prompt, 6, hot, 11);
  EXPECT_NE(generate_alone(prompt, 6, hot, 12), want);

  const batching::SessionId session = open(hot, 11);
  const batching::SessionId other = open(hot, 5);
  batching::Input head =
      input(session, {prompt.begin(), prompt.begin() + 4}, 0);
  head.produce_output = false;
  batching::BatchOutput out;
  ASSERT_TRUE(executor_->execute(
      batching::BatchInput{
          {head,
           input(other, tokens(3, 9), 0),
           input(session, {prompt.begin() + 4, prompt.end()}, 4)}},
      out));
  ASSERT_TRUE(out.outputs.at(2).has_value());
  std::vector<Token> got = {out.outputs[2]->tokens.at(0)};
  for (batching::Position i = 1; i < 3; ++i) {
    got.push_back(step(
        {input(other, {7}, 2 + i),
         input(session, {got.back()}, length + i - 1)})[1]);
  }
  EXPECT_EQ(got, std::vector<Token>(want.begin(), want.begin() + 3));

  namespace spec = batching::speculative;
  spec::VerifyResult verify;
  ASSERT_TRUE(
      executor_->verify({{session, want[2], {want[3], want[4]}, {}}}, verify));
  const size_t vocab = executor_->vocab_size();
  // Out of order and one row twice: each draw is its position's.
  for (const size_t k : std::initializer_list<size_t>{2, 0, 1, 0}) {
    std::vector<float> row(
        verify.logits.begin() + k * vocab,
        verify.logits.begin() + (k + 1) * vocab);
    EXPECT_EQ(
        executor_->sample(
            session,
            row.data(),
            length + 3 + static_cast<batching::Position>(k)),
        want[3 + k])
        << k;
  }
  EXPECT_TRUE(executor_->samples_by_position());
  EXPECT_TRUE(executor_->commit(session, {}));
}

// Native cuts top-k, then top-p. With top_k 4 and top_p 0.25 the nucleus of
// these logits is token 1 alone (0.29 of the top-4 mass); top-k alone, the
// default Sampler's cuts, would draw tokens 2 to 4 about 71% of the time.
TEST_F(NativeExecutorTest, DrawsCutTopKThenTopP) {
  const size_t vocab = executor_->vocab_size();
  ASSERT_GT(vocab, 4u);
  std::vector<float> logits(vocab, -30.0f);
  logits[1] = 1.0f;
  logits[2] = 0.9f;
  logits[3] = 0.8f;
  logits[4] = 0.7f;
  const batching::SessionId session =
      open({.temperature = 1.0f, .top_p = 0.25f, .top_k = 4}, 5);
  for (batching::Position p = 0; p < 200; ++p) {
    std::vector<float> row = logits;
    ASSERT_EQ(executor_->sample(session, row.data(), p), Token{1}) << p;
  }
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

// A batch the device has no room for is refused before it runs: the session
// keeps its frontier and then serves a batch that fits.
TEST_F(NativeExecutorTest, RefusesAGrowthWithoutHeadroomAndKeepsTheSession) {
  auto executor = executor_with_device_rows(/*device_rows=*/4);
  ASSERT_NE(executor, nullptr);
  const auto session = executor->open_session();
  ASSERT_TRUE(session.has_value());
  executor->set_sampling(*session, {}, 0);
  batching::BatchOutput out;
  EXPECT_FALSE(executor->execute(
      batching::BatchInput{{input(*session, tokens(8, 3), 0)}}, out));
  EXPECT_TRUE(out.refused);
  EXPECT_EQ(executor->frontier(*session), 0);

  ASSERT_TRUE(executor->execute(
      batching::BatchInput{{input(*session, tokens(4, 3), 0)}}, out));
  EXPECT_FALSE(out.refused);
  EXPECT_TRUE(out.outputs.at(0).has_value());
  EXPECT_EQ(executor->frontier(*session), 4);
}

// Once one forward of a batch has run, the cache has moved, so a refusal of a
// later forward fails the batch without reporting it refused.
TEST_F(NativeExecutorTest, ReportsARefusalOnlyBeforeTheFirstForward) {
  const int width = static_cast<int>(executor_->preferred_batch_tokens());
  auto executor = executor_with_device_rows(/*device_rows=*/width, 4 * width);
  ASSERT_NE(executor, nullptr);
  const auto session = executor->open_session();
  ASSERT_TRUE(session.has_value());
  executor->set_sampling(*session, {}, 0);
  batching::BatchOutput out;
  EXPECT_FALSE(executor->execute(
      batching::BatchInput{{input(*session, tokens(2 * width, 3), 0)}}, out));
  EXPECT_FALSE(out.refused);
}

// A batch that rewinds a session has truncated it by the time the device
// refuses its forward, so the failure is not reported as refused.
TEST_F(NativeExecutorTest, RefusalAfterARewindIsNotReportedRefused) {
  auto executor = executor_with_device_rows(/*device_rows=*/4);
  ASSERT_NE(executor, nullptr);
  const auto session = executor->open_session();
  ASSERT_TRUE(session.has_value());
  executor->set_sampling(*session, {}, 0);
  batching::BatchOutput out;
  ASSERT_TRUE(executor->execute(
      batching::BatchInput{{input(*session, tokens(4, 3), 0)}}, out));
  ASSERT_EQ(executor->frontier(*session), 4);

  EXPECT_FALSE(executor->execute(
      batching::BatchInput{{input(*session, tokens(3, 9), 2)}}, out));
  EXPECT_FALSE(out.refused);
}

// A verify the device has no room for is refused before it runs, its owner
// left at its frontier; a verify that fits runs.
TEST_F(NativeExecutorTest, RefusesAVerifyThatWouldGrowWithoutHeadroom) {
  namespace spec = batching::speculative;
  auto executor = executor_with_device_rows(/*device_rows=*/4);
  ASSERT_NE(executor, nullptr);
  const auto session = executor->open_session();
  ASSERT_TRUE(session.has_value());
  executor->set_sampling(*session, {}, 0);
  batching::BatchOutput out;
  ASSERT_TRUE(executor->execute(
      batching::BatchInput{{input(*session, tokens(3, 3), 0)}}, out));
  ASSERT_EQ(executor->frontier(*session), 3);

  spec::VerifyResult result;
  EXPECT_FALSE(executor->verify({{*session, 5, {6, 7}, {}}}, result));
  EXPECT_TRUE(result.refused);
  EXPECT_EQ(executor->frontier(*session), 3);

  ASSERT_TRUE(executor->verify({{*session, 5, {}, {}}}, result));
  EXPECT_FALSE(result.refused);
  ASSERT_TRUE(executor->commit(*session, {0}));
  EXPECT_EQ(executor->frontier(*session), 4);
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

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

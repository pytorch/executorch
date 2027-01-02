/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests the experimental batching API (facebook-hte-Deprecated).
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/batching/runner.h>
#include <executorch/extension/llm/batching/test/fake_executor.h>
#include <executorch/extension/llm/batching/token_constraint.h>
#include <executorch/runtime/platform/runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using executorch::extension::llm::batching::AcceptanceError;
using executorch::extension::llm::batching::AcceptanceResult;
using executorch::extension::llm::batching::DecodeFirstScheduler;
using executorch::extension::llm::batching::EngineMetrics;
using executorch::extension::llm::batching::Executor;
using executorch::extension::llm::batching::FinishReason;
using executorch::extension::llm::batching::GenConfig;
using executorch::extension::llm::batching::GenerationHandle;
using executorch::extension::llm::batching::GenerationUpdate;
using executorch::extension::llm::batching::IdleMaintenanceResult;
using executorch::extension::llm::batching::InitializationState;
using executorch::extension::llm::batching::Position;
using executorch::extension::llm::batching::PreparedInput;
using executorch::extension::llm::batching::PreparedInputPtr;
using executorch::extension::llm::batching::Runner;
using executorch::extension::llm::batching::SamplingParams;
using executorch::extension::llm::batching::Scheduler;
using executorch::extension::llm::batching::Session;
using executorch::extension::llm::batching::SessionId;
using executorch::extension::llm::batching::stamped;
using executorch::extension::llm::batching::Task;
using executorch::extension::llm::batching::Token;
using executorch::extension::llm::batching::TokenInputPtr;
using executorch::extension::llm::batching::testing::FakeExecutor;

namespace {

constexpr std::chrono::seconds kTimeout{5};

static_assert(std::is_move_constructible<Session>::value);
static_assert(std::is_move_assignable<Session>::value);
static_assert(!std::is_copy_constructible<Session>::value);
static_assert(!std::is_copy_assignable<Session>::value);

class ExecutorWithoutSampling : public Executor {
 public:
  std::optional<SessionId> open_session() override {
    return std::nullopt;
  }

  void close_session(SessionId) override {}

  bool execute(
      const executorch::extension::llm::batching::BatchInput&,
      executorch::extension::llm::batching::BatchOutput&) override {
    return false;
  }
};

static_assert(std::is_abstract<ExecutorWithoutSampling>::value);

class Updates {
 public:
  void operator()(const GenerationUpdate& update) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tokens_.insert(tokens_.end(), update.tokens.begin(), update.tokens.end());
      if (update.finish_reason) {
        finish_ = *update.finish_reason;
        error_message_ = update.error_message;
        resource_exhausted_ = update.resource_exhausted;
        terminal_calls_++;
      }
    }
    cv_.notify_all();
  }

  bool wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, kTimeout, [this] { return finish_.has_value(); });
  }

  std::vector<Token> tokens() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tokens_;
  }

  std::optional<FinishReason> finish() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return finish_;
  }

  std::string error_message() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_message_;
  }

  int terminal_calls() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return terminal_calls_;
  }

  bool resource_exhausted() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return resource_exhausted_;
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<Token> tokens_;
  std::optional<FinishReason> finish_;
  std::string error_message_;
  bool resource_exhausted_ = false;
  int terminal_calls_ = 0;
};

struct Fixture {
  explicit Fixture(
      FakeExecutor& executor,
      std::int32_t max_decode_sequences = 4,
      std::int32_t max_prefill_chunk_size = 8)
      : runner(
            executor,
            DecodeFirstScheduler::create(
                2 * max_prefill_chunk_size + max_decode_sequences,
                max_decode_sequences,
                static_cast<std::size_t>(max_prefill_chunk_size))) {}

  Runner runner;
};

class CloneExecutor : public FakeExecutor {
 public:
  struct CloneCall {
    SessionId source;
    Position upto;
    std::size_t inputs_before_clone;
    std::thread::id thread;
  };

  std::optional<SessionId> open_session() override {
    auto sid = FakeExecutor::open_session();
    if (sid) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      history_.emplace(*sid, std::vector<Token>{});
    }
    return sid;
  }

  void close_session(SessionId sid) override {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      history_.erase(sid);
    }
    FakeExecutor::close_session(sid);
  }

  std::optional<SessionId> clone(SessionId source, Position upto) override {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      clones_.push_back(
          {source, upto, seen().size(), std::this_thread::get_id()});
    }
    {
      std::unique_lock<std::mutex> lock(gate_mutex_);
      in_clone_ = true;
      gate_cv_.notify_all();
      gate_cv_.wait(lock, [this] { return !held_; });
      in_clone_ = false;
    }
#if ET_HAS_EXCEPTIONS
    if (throw_clone) {
      throw std::runtime_error("clone failed");
    }
#endif
    if (refuse_clone) {
      return std::nullopt;
    }
    std::vector<Token> prefix;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      const auto source_history = history_.find(source);
      if (source_history == history_.end() || upto < 0 ||
          static_cast<std::size_t>(upto) > source_history->second.size()) {
        return std::nullopt;
      }
      prefix.assign(
          source_history->second.begin(),
          source_history->second.begin() + upto);
    }
    auto sid = open_session();
    if (sid) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      history_.at(*sid) = std::move(prefix);
    }
    return sid;
  }

  bool execute(
      const executorch::extension::llm::batching::BatchInput& batch,
      executorch::extension::llm::batching::BatchOutput& out) override {
    if (!FakeExecutor::execute(batch, out)) {
      return false;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (std::size_t i = 0; i < batch.inputs.size(); ++i) {
      const auto& input = batch.inputs[i];
      auto& history = history_.at(input.sid);
      const auto start = input.position + static_cast<Position>(input.offset);
      if (start < 0 || static_cast<std::size_t>(start) > history.size()) {
        return false;
      }
      history.resize(start);
      history.insert(
          history.end(),
          std::get<TokenInputPtr>(input.payload)->begin() + input.offset,
          std::get<TokenInputPtr>(input.payload)->begin() + input.offset +
              input.size);
      const auto& output = out.outputs[i];
      if (output && !output->tokens.empty()) {
        history.insert(
            history.end(), output->tokens.begin(), output->tokens.end() - 1);
      }
    }
    return true;
  }

  std::vector<Token> history(SessionId sid) const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return history_.at(sid);
  }

  std::vector<CloneCall> clones() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return clones_;
  }

  void hold_clone() {
    std::lock_guard<std::mutex> lock(gate_mutex_);
    held_ = true;
  }

  void release_clone() {
    {
      std::lock_guard<std::mutex> lock(gate_mutex_);
      held_ = false;
    }
    gate_cv_.notify_all();
  }

  bool wait_for_clone() {
    std::unique_lock<std::mutex> lock(gate_mutex_);
    return gate_cv_.wait_for(lock, kTimeout, [this] { return in_clone_; });
  }

  bool refuse_clone = false;
  bool throw_clone = false;

 private:
  mutable std::mutex state_mutex_;
  std::map<SessionId, std::vector<Token>> history_;
  std::vector<CloneCall> clones_;
  std::mutex gate_mutex_;
  std::condition_variable gate_cv_;
  bool held_ = false;
  bool in_clone_ = false;
};

enum class CloneStop { Cancel, Close, Shutdown };

class CloneStopTest : public ::testing::TestWithParam<CloneStop> {};

Session open(Runner& runner) {
  auto future = runner.open_session_async();
  // Not ASSERT_: this helper returns a value, so a fatal assertion cannot
  // early-return from it. Bail explicitly, or the get() below would block
  // forever on exactly the bug the timeout is here to catch.
  if (future.wait_for(kTimeout) != std::future_status::ready) {
    ADD_FAILURE() << "open_session_async did not settle within the timeout";
    return Session{};
  }
  auto session = future.get();
  EXPECT_TRUE(session.has_value());
  return session ? std::move(*session) : Session{};
}

SessionId last_opened(const FakeExecutor& executor) {
  const std::vector<SessionId> opened = executor.opened();
  EXPECT_FALSE(opened.empty());
  return opened.empty() ? SessionId{} : opened.back();
}

bool wait_for_open_count(const FakeExecutor& executor, int expected) {
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (executor.open_count() == expected) {
      return true;
    }
    std::this_thread::yield();
  }
  return executor.open_count() == expected;
}

std::vector<Token> tokens(int n, Token first = 100) {
  std::vector<Token> result;
  result.reserve(n);
  for (int i = 0; i < n; ++i) {
    result.push_back(first + i);
  }
  return result;
}

GenConfig config(std::int32_t max_new_tokens) {
  GenConfig result;
  result.max_new_tokens = max_new_tokens;
  return result;
}

GenerationHandle generate(
    const Session& session,
    std::vector<Token> delta,
    GenConfig generation_config,
    const std::shared_ptr<Updates>& updates) {
  return session.generate_async(
      std::move(delta),
      std::move(generation_config),
      [updates](const GenerationUpdate& update) { (*updates)(update); });
}

class RejectingScheduler : public Scheduler {
 public:
  bool submit(std::vector<Task>) override {
    return false;
  }
  bool has_work() const override {
    return false;
  }
  std::vector<Task> get_work() override {
    return {};
  }
  std::vector<Task> cancel(SessionId) override {
    return {};
  }
  std::size_t max_prefill_chunk_size() const override {
    return 8;
  }
  std::vector<Task> clear() override {
    return {};
  }
};

} // namespace

TEST(GenerationHandleTest, DefaultHandleIsInvalid) {
  GenerationHandle handle;

  EXPECT_FALSE(handle.valid());
  EXPECT_FALSE(handle.done());
  EXPECT_FALSE(handle.finish_reason().has_value());
  handle.cancel();
  handle.wait();
}

TEST(RunnerMaintenanceTest, IdleHookRunsBetweenBatchesOnTheEngineThread) {
  class IdleExecutor : public FakeExecutor {
   public:
    IdleMaintenanceResult on_idle() override {
      EXPECT_FALSE(in_execute());
      EXPECT_NE(std::this_thread::get_id(), caller);
      ++idle_calls;
      return IdleMaintenanceResult::Ok;
    }
    bool execute(
        const executorch::extension::llm::batching::BatchInput& batch,
        executorch::extension::llm::batching::BatchOutput& output) override {
      if (++execute_calls == 1) {
        idle_before_first = idle_calls.load();
      } else if (execute_calls == 2) {
        EXPECT_EQ(idle_calls.load(), idle_before_first);
      }
      return FakeExecutor::execute(batch, output);
    }
    const std::thread::id caller = std::this_thread::get_id();
    std::atomic<int> idle_calls{0};
    int execute_calls = 0;
    int idle_before_first = 0;
  } executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  executor.hold();
  auto updates = std::make_shared<Updates>();
  auto handle = generate(session, tokens(1), config(2), updates);
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!executor.in_execute() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_TRUE(executor.in_execute());
  const int idle_calls = executor.idle_calls.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  EXPECT_EQ(executor.idle_calls.load(), idle_calls);
  executor.release();
  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(executor.execute_calls, 2);
  while (executor.idle_calls.load() == idle_calls &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_GT(executor.idle_calls.load(), idle_calls);
}

TEST(RunnerMaintenanceTest, QueuedOpenRunsBeforeIdleMaintenance) {
  class IdleExecutor : public FakeExecutor {
   public:
    IdleMaintenanceResult on_idle() override {
      if (expect_open.load() && open_count() < 3) {
        ++before_open;
      }
      ++idle_calls;
      return IdleMaintenanceResult::Ok;
    }
    std::atomic<bool> expect_open{false};
    std::atomic<int> before_open{0};
    std::atomic<int> idle_calls{0};
  } executor;
  std::promise<std::future<std::optional<Session>>> pending;
  auto callback_future = pending.get_future();
  Fixture fixture(executor);
  Session first = open(fixture.runner);
  Session cancelled = open(fixture.runner);
  executor.hold();
  auto updates = std::make_shared<Updates>();
  auto running = generate(first, tokens(1), config(1), updates);
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!executor.in_execute() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  if (!executor.in_execute()) {
    executor.release();
    FAIL() << "execute gate was not reached";
  }
  // Queue a generation while the engine is busy, then cancel it before its
  // StartCommand is handled. Its terminal callback enqueues an open from the
  // engine thread while process_pending_commands_ is draining its old inbox.
  auto handle = cancelled.generate_async(
      tokens(1), config(1), [&](const GenerationUpdate& update) {
        if (update.finish_reason == FinishReason::Cancelled) {
          executor.expect_open = true;
          pending.set_value(fixture.runner.open_session_async());
        }
      });
  handle.cancel();
  executor.release();
  ASSERT_EQ(callback_future.wait_for(kTimeout), std::future_status::ready);
  auto future = callback_future.get();
  ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
  auto session = future.get();
  ASSERT_TRUE(session.has_value());
  running.wait();
  handle.wait();
  EXPECT_EQ(executor.before_open.load(), 0);
}

TEST(RunnerMaintenanceTest, RecordsIsolatedFailureAndStillPolls) {
  class IdleExecutor : public FakeExecutor {
   public:
    IdleMaintenanceResult on_idle() override {
      if (++calls == 1) {
        return IdleMaintenanceResult::FailedKeepPolling;
      }
      later_poll.set_value();
      return IdleMaintenanceResult::Failed;
    }
    int calls = 0;
    std::promise<void> later_poll;
  } executor;
  auto later = executor.later_poll.get_future();
  Fixture fixture(executor);
  ASSERT_EQ(later.wait_for(kTimeout), std::future_status::ready);
  fixture.runner.shutdown();
  EXPECT_EQ(executor.calls, 2);
  EXPECT_EQ(fixture.runner.metrics().idle_maintenance_failures, 2u);
}

TEST(RunnerMaintenanceTest, FailedIdleHookWaitsForAnotherBatchBeforeRetrying) {
  executorch::runtime::runtime_init();
  class IdleExecutor : public FakeExecutor {
   public:
    IdleMaintenanceResult on_idle() override {
      ++idle_calls;
      return IdleMaintenanceResult::Failed;
    }
    std::atomic<int> idle_calls{0};
  } executor;
  Fixture fixture(executor);
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (executor.idle_calls.load() == 0 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  ASSERT_EQ(executor.idle_calls.load(), 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(executor.idle_calls.load(), 1);

  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  auto handle = generate(session, tokens(1), config(1), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
  while (executor.idle_calls.load() < 2 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_EQ(executor.idle_calls.load(), 2);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(executor.idle_calls.load(), 2);
  fixture.runner.shutdown();
  EXPECT_EQ(fixture.runner.metrics().idle_maintenance_failures, 2u);
}

TEST(
    RunnerMaintenanceTest,
    OwnerClosureRearmsFailedMaintenanceWithoutAForward) {
  class IdleExecutor : public FakeExecutor {
   public:
    IdleMaintenanceResult on_idle() override {
      ++idle_calls;
      return IdleMaintenanceResult::Failed;
    }
    std::atomic<int> idle_calls{0};
  } executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (executor.idle_calls.load() == 0 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  ASSERT_EQ(executor.idle_calls.load(), 1);
  session = Session{};
  while (executor.idle_calls.load() < 2 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_EQ(executor.idle_calls.load(), 2);
  fixture.runner.shutdown();
  EXPECT_EQ(fixture.runner.metrics().idle_maintenance_failures, 2u);
}

#if ET_HAS_EXCEPTIONS
TEST(RunnerMaintenanceTest, ThrowingIdleHookIsReportedAndSuspended) {
  executorch::runtime::runtime_init();
  class IdleExecutor : public FakeExecutor {
   public:
    IdleMaintenanceResult on_idle() override {
      ++idle_calls;
      throw std::runtime_error("idle maintenance failed");
    }
    std::atomic<int> idle_calls{0};
  } executor;
  Fixture fixture(executor);
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (executor.idle_calls.load() == 0 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  ASSERT_EQ(executor.idle_calls.load(), 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(executor.idle_calls.load(), 1);
  fixture.runner.shutdown();
  EXPECT_EQ(fixture.runner.metrics().idle_maintenance_failures, 1u);
}
#endif

TEST(GenerationHandleTest, MoveTransfersValidity) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  GenerationHandle original = generate(session, tokens(1), config(1), updates);

  GenerationHandle moved = std::move(original);

  EXPECT_FALSE(original.valid());
  EXPECT_FALSE(original.done());
  EXPECT_FALSE(original.finish_reason().has_value());
  EXPECT_TRUE(moved.valid());
  ASSERT_TRUE(updates->wait());
  moved.wait();
  EXPECT_TRUE(moved.done());
}

TEST(SettlementTest, PublishesBeforeNotificationAndReleasesCaptures) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto capture = std::make_shared<int>(42);
  std::weak_ptr<int> retained = capture;
  std::atomic<int> settled_calls{0};
  bool terminal_returned = false;
  std::promise<void> entered;
  auto notified = entered.get_future();
  std::promise<void> release;
  auto released = release.get_future();
  GenerationHandle handle = session.generate_async(
      tokens(2),
      config(1),
      [&](const GenerationUpdate& update) {
        EXPECT_TRUE(update.finish_reason.has_value());
        EXPECT_FALSE(handle.done());
        terminal_returned = true;
      },
      [&, capture = std::move(capture)] {
        ++settled_calls;
        EXPECT_EQ(*capture, 42);
        EXPECT_TRUE(terminal_returned);
        EXPECT_TRUE(handle.done());
        EXPECT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
        EXPECT_TRUE(handle.error_message().empty());
        const auto metrics = handle.metrics();
        EXPECT_EQ(metrics.n_prompt_tokens, 2);
        EXPECT_EQ(metrics.n_generated_tokens, 1);
        EXPECT_EQ(metrics.n_prefill_steps, 1);
        EXPECT_GE(metrics.t_end, metrics.t_first_token);
        entered.set_value();
        // Deliberately hold notification to test the weaker handle boundary.
        EXPECT_EQ(released.wait_for(kTimeout), std::future_status::ready);
      });
  auto waiter = std::async(std::launch::async, [&] { handle.wait(); });
  executor.release();

  EXPECT_EQ(notified.wait_for(kTimeout), std::future_status::ready);
  EXPECT_TRUE(handle.done());
  EXPECT_EQ(waiter.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(retained.expired());
  release.set_value();
  fixture.runner.shutdown();
  EXPECT_EQ(settled_calls.load(), 1);
  EXPECT_TRUE(retained.expired());
  EXPECT_TRUE(handle.valid());
}

TEST(SettlementTest, SmallCallbackDestructionCanReenterDone) {
  executorch::runtime::runtime_init();
  struct Watchdog {
    std::promise<void> finished;
    std::thread thread{[done = finished.get_future()]() mutable {
      if (done.wait_for(kTimeout * 6) != std::future_status::ready) {
        ADD_FAILURE() << "settlement callback test or teardown deadlocked";
        std::abort();
      }
    }};

    ~Watchdog() {
      finished.set_value();
      thread.join();
    }
  } watchdog;
  struct State {
    GenerationHandle handle;
    std::atomic<bool> armed{false};
    std::atomic<int> destructions{0};
    int destructions_at_call = 0;
    int calls = 0;
    std::promise<void> settled;
  } state;
  auto notified = state.settled.get_future();
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  ASSERT_TRUE(session.valid());

  // Destroy every callable copy, not just a final shared_ptr capture. libc++
  // keeps this nothrow-copyable target inline and destroys a copy during swap.
  struct SmallCallback {
    State* state;

    ~SmallCallback() {
      if (state->armed.load()) {
        EXPECT_TRUE(state->handle.done());
        ++state->destructions;
      }
    }

    void operator()() const {
      EXPECT_TRUE(state->handle.done());
      state->destructions_at_call = state->destructions.load();
      ++state->calls;
      state->settled.set_value();
    }
  };
  static_assert(sizeof(SmallCallback) == sizeof(void*));
  static_assert(std::is_nothrow_copy_constructible<SmallCallback>::value);
  state.handle =
      session.generate_async(tokens(2), config(1), {}, SmallCallback{&state});
  // Submission's temporary copies are gone and the handle is initialized
  // before the held executor can reach generation completion.
  state.armed.store(true);
  executor.release();
  EXPECT_EQ(notified.wait_for(kTimeout), std::future_status::ready);
  fixture.runner.shutdown();
  EXPECT_EQ(state.calls, 1);
  EXPECT_GT(state.destructions.load(), 0);
#if defined(_LIBCPP_VERSION) && !defined(_LIBCPP_ABI_OPTIMIZED_FUNCTION)
  EXPECT_GT(state.destructions_at_call, 0)
      << "the inline callable copy must be destroyed before invocation";
#endif
  EXPECT_EQ(state.handle.finish_reason(), FinishReason::NewTokenLimit);
}

TEST(SettlementTest, SynchronousRejectionsNotifyInlineAndReleaseCaptures) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session closed = open(fixture.runner);
  Session empty;
  fixture.runner.shutdown();
  for (const Session* session : {&empty, &closed}) {
    auto capture = std::make_shared<int>(42);
    std::weak_ptr<int> retained = capture;
    int update_calls = 0;
    int settled_calls = 0;
    const auto caller = std::this_thread::get_id();
    auto handle = session->generate_async(
        tokens(1),
        config(1),
        [&](const GenerationUpdate&) { ++update_calls; },
        [&, capture = std::move(capture)] {
          ++settled_calls;
          EXPECT_EQ(*capture, 42);
          EXPECT_EQ(update_calls, 1);
          EXPECT_EQ(std::this_thread::get_id(), caller);
        });
    EXPECT_EQ(settled_calls, 1);
    EXPECT_TRUE(handle.done());
    EXPECT_EQ(
        handle.finish_reason(),
        session == &empty ? FinishReason::Failed : FinishReason::Cancelled);
    EXPECT_EQ(
        handle.error_message(),
        session == &empty ? "session is not initialized" : "");
    EXPECT_EQ(handle.metrics().n_generated_tokens, 0);
    EXPECT_TRUE(retained.expired());
  }
}

TEST(SettlementTest, ReportsStopAndExecutorFailureAfterPublication) {
  for (bool fail : {false, true}) {
    FakeExecutor executor;
    executor.hold();
    executor.fail_batches_from = fail ? 0 : -1;
    executor.stop_token = 999;
    Fixture fixture(executor);
    Session session = open(fixture.runner);
    auto generation_config = config(2);
    generation_config.stop_tokens = {999};
    std::atomic<int> settled_calls{0};
    std::promise<void> settled;
    auto notified = settled.get_future();
    GenerationHandle handle =
        session.generate_async(tokens(2), generation_config, {}, [&] {
          ++settled_calls;
          EXPECT_TRUE(handle.done());
          EXPECT_EQ(
              handle.finish_reason(),
              fail ? FinishReason::Failed : FinishReason::StopToken);
          EXPECT_EQ(
              handle.error_message(),
              fail ? "executor failed to execute the batch" : "");
          EXPECT_EQ(handle.metrics().n_generated_tokens, fail ? 0 : 1);
          EXPECT_TRUE(stamped(handle.metrics().t_end));
          settled.set_value();
        });
    executor.release();
    EXPECT_EQ(notified.wait_for(kTimeout), std::future_status::ready);
    fixture.runner.shutdown();
    EXPECT_EQ(settled_calls.load(), 1);
  }
}

TEST(SettlementTest, CancellationClosureAndShutdownNotifyExactlyOnce) {
  for (CloneStop stop :
       {CloneStop::Cancel, CloneStop::Close, CloneStop::Shutdown}) {
    FakeExecutor executor;
    executor.hold();
    Fixture fixture(executor);
    Session session = open(fixture.runner);
    std::atomic<int> settled_calls{0};
    std::promise<void> settled;
    auto notified = settled.get_future();
    GenerationHandle handle = session.generate_async(
        tokens(2),
        config(2),
        [&](const GenerationUpdate& update) {
          if (!update.finish_reason) {
            if (stop == CloneStop::Cancel) {
              handle.cancel();
            } else if (stop == CloneStop::Close) {
              session = Session{};
            } else {
              fixture.runner.shutdown();
            }
          }
        },
        [&] {
          ++settled_calls;
          EXPECT_TRUE(handle.done());
          EXPECT_EQ(handle.finish_reason(), FinishReason::Cancelled);
          EXPECT_TRUE(handle.error_message().empty());
          EXPECT_EQ(handle.metrics().n_generated_tokens, 1);
          EXPECT_GE(handle.metrics().t_end, handle.metrics().t_first_token);
          settled.set_value();
        });
    executor.release();
    EXPECT_EQ(notified.wait_for(kTimeout), std::future_status::ready);
    fixture.runner.shutdown();
    EXPECT_EQ(settled_calls.load(), 1);
  }
}

#if ET_HAS_EXCEPTIONS
TEST(SettlementTest, UpdateExceptionsPublishFailureBeforeNotification) {
  for (int budget : {1, 2}) {
    FakeExecutor executor;
    executor.hold();
    Fixture fixture(executor);
    Session session = open(fixture.runner);
    std::atomic<int> update_calls{0};
    std::atomic<int> settled_calls{0};
    std::promise<void> settled;
    auto notified = settled.get_future();
    GenerationHandle handle = session.generate_async(
        tokens(2),
        config(budget),
        [&](const GenerationUpdate& update) {
          ++update_calls;
          EXPECT_EQ(update.finish_reason.has_value(), budget == 1);
          throw std::runtime_error("update failed");
        },
        [&] {
          ++settled_calls;
          EXPECT_TRUE(handle.done());
          EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
          EXPECT_EQ(handle.error_message(), "update failed");
          EXPECT_EQ(handle.metrics().n_generated_tokens, 1);
          EXPECT_GE(handle.metrics().t_end, handle.metrics().t_first_token);
          settled.set_value();
        });
    executor.release();
    EXPECT_EQ(notified.wait_for(kTimeout), std::future_status::ready);
    fixture.runner.shutdown();
    EXPECT_EQ(update_calls.load(), 1);
    EXPECT_EQ(settled_calls.load(), 1);
  }
}

TEST(SettlementTest, NotificationExceptionsAreContainedAndCapturesReleased) {
  for (bool standard_exception : {false, true}) {
    FakeExecutor executor;
    Fixture fixture(executor);
    Session session = open(fixture.runner);
    auto capture = std::make_shared<int>(42);
    std::weak_ptr<int> retained = capture;
    std::atomic<int> settled_calls{0};
    auto handle = session.generate_async(
        tokens(2), config(1), {}, [&, capture = std::move(capture)] {
          ++settled_calls;
          EXPECT_EQ(*capture, 42);
          if (standard_exception) {
            throw std::runtime_error("notification failed");
          }
          throw 7;
        });
    handle.wait();
    auto updates = std::make_shared<Updates>();
    auto next = generate(session, tokens(1), config(1), updates);
    EXPECT_TRUE(updates->wait());
    fixture.runner.shutdown();
    EXPECT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
    EXPECT_TRUE(handle.error_message().empty());
    EXPECT_EQ(handle.metrics().n_generated_tokens, 1);
    EXPECT_EQ(next.finish_reason(), FinishReason::NewTokenLimit);
    EXPECT_EQ(settled_calls.load(), 1);
    EXPECT_TRUE(retained.expired());
  }

  Session empty;
  int settled_calls = 0;
  GenerationHandle rejected;
  EXPECT_NO_THROW(
      rejected = empty.generate_async(
          tokens(1),
          config(1),
          [](const GenerationUpdate&) {
            throw std::runtime_error("inline update failed");
          },
          [&] {
            ++settled_calls;
            throw std::runtime_error("inline notification failed");
          }));
  EXPECT_EQ(settled_calls, 1);
  EXPECT_TRUE(rejected.done());
  EXPECT_EQ(rejected.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(rejected.error_message(), "inline update failed");
}
#endif

TEST(SessionTest, DefaultSessionRejectsGenerationSynchronously) {
  Session session;
  EXPECT_FALSE(session.valid());
  auto updates = std::make_shared<Updates>();
  const std::thread::id caller_thread = std::this_thread::get_id();
  std::thread::id callback_thread;

  GenerationHandle handle = session.generate_async(
      tokens(1), config(1), [&](const GenerationUpdate& update) {
        callback_thread = std::this_thread::get_id();
        (*updates)(update);
      });

  EXPECT_EQ(callback_thread, caller_thread);
  EXPECT_TRUE(handle.valid());
  EXPECT_TRUE(handle.done());
  EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(handle.error_message(), "session is not initialized");
  ASSERT_TRUE(updates->wait());
  EXPECT_TRUE(updates->tokens().empty());
  EXPECT_EQ(updates->finish(), FinishReason::Failed);
  EXPECT_EQ(updates->error_message(), handle.error_message());
  EXPECT_EQ(updates->terminal_calls(), 1);
}

#if ET_HAS_EXCEPTIONS
TEST(SessionTest, SynchronousCallbackExceptionIsContained) {
  Session session;
  bool callback_called = false;
  GenerationHandle handle;

  EXPECT_NO_THROW(
      handle = session.generate_async(
          tokens(1), config(1), [&](const GenerationUpdate&) {
            callback_called = true;
            throw std::runtime_error("callback failed");
          }));

  EXPECT_TRUE(callback_called);
  EXPECT_TRUE(handle.done());
  EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(handle.error_message(), "callback failed");
}

TEST(SessionTest, NonStandardCallbackExceptionUsesFallbackMessage) {
  Session session;
  GenerationHandle handle;

  EXPECT_NO_THROW(
      handle = session.generate_async(
          tokens(1), config(1), [](const GenerationUpdate&) { throw 7; }));

  EXPECT_TRUE(handle.done());
  EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(
      handle.error_message(),
      "generation callback threw a non-standard exception");
}
#endif

TEST(SessionTest, DestructionClosesThroughTheEngineThread) {
  FakeExecutor executor;
  Fixture fixture(executor);
  {
    Session session = open(fixture.runner);
    EXPECT_TRUE(session.valid());
    EXPECT_EQ(executor.open_count(), 1);
  }

  ASSERT_TRUE(wait_for_open_count(executor, 0));
  EXPECT_EQ(executor.closed().size(), 1u);
}

TEST(SessionTest, MoveTransfersOwnershipAndRejectsTheSource) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session original = open(fixture.runner);
  Session owner = std::move(original);

  EXPECT_FALSE(original.valid());
  EXPECT_TRUE(owner.valid());
  EXPECT_EQ(executor.open_count(), 1);

  auto rejected_updates = std::make_shared<Updates>();
  GenerationHandle rejected =
      generate(original, tokens(1), config(1), rejected_updates);
  EXPECT_TRUE(rejected.done());
  EXPECT_EQ(rejected.finish_reason(), FinishReason::Failed);
  ASSERT_TRUE(rejected_updates->wait());
  EXPECT_EQ(rejected_updates->finish(), FinishReason::Failed);
  EXPECT_EQ(rejected_updates->terminal_calls(), 1);
  EXPECT_TRUE(executor.seen().empty());

  auto owner_updates = std::make_shared<Updates>();
  GenerationHandle accepted =
      generate(owner, tokens(1), config(1), owner_updates);
  ASSERT_TRUE(owner_updates->wait());
  EXPECT_EQ(owner_updates->finish(), FinishReason::NewTokenLimit);

  owner = Session{};
  ASSERT_TRUE(wait_for_open_count(executor, 0));
  EXPECT_EQ(executor.closed().size(), 1u);
}

TEST(SessionTest, CapacityRefusalIsReported) {
  FakeExecutor executor;
  executor.capacity = 1;
  Fixture fixture(executor);
  Session first = open(fixture.runner);

  auto refused = fixture.runner.open_session_async();
  ASSERT_EQ(refused.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(refused.get().has_value());
}

TEST(SessionTest, DestructionCancelsActiveGenerationWithoutWaiting) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  GenerationHandle handle = generate(session, tokens(2), config(1), updates);
  while (!executor.in_execute()) {
    std::this_thread::yield();
  }

  auto destroyed = std::async(
      std::launch::async,
      [session = std::move(session)]() mutable { session = Session{}; });
  ASSERT_EQ(destroyed.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(updates->finish().has_value());
  executor.release();

  ASSERT_TRUE(updates->wait());
  EXPECT_EQ(updates->finish(), FinishReason::Cancelled);
  EXPECT_EQ(updates->terminal_calls(), 1);
  ASSERT_TRUE(wait_for_open_count(executor, 0));
  EXPECT_EQ(executor.closed().size(), 1u);
}

TEST(GenerationTest, SeedIsSetBeforeTasksExecute) {
  FakeExecutor executor;
  Fixture fixture(executor);
  auto updates = std::make_shared<Updates>();
  GenConfig generation_config = config(1);
  generation_config.seed = 1234;

  Session session = open(fixture.runner);
  const SessionId session_id = last_opened(executor);
  GenerationHandle handle =
      generate(session, tokens(2), generation_config, updates);
  ASSERT_TRUE(updates->wait());

  EXPECT_TRUE(executor.has_sampling_state(session_id));
  EXPECT_EQ(executor.sampling_seed(session_id), 1234u);
  EXPECT_FALSE(executor.seen().empty());
  EXPECT_FALSE(executor.executed_without_sampling_state());
}

// The policy is installed on the session rather than copied onto every Input,
// so this is the only place it can be observed reaching the executor.
TEST(GenerationTest, SamplingPolicyIsInstalledOnTheSession) {
  FakeExecutor executor;
  Fixture fixture(executor);
  auto updates = std::make_shared<Updates>();
  GenConfig generation_config = config(1);
  generation_config.sampling.temperature = 0.7f;
  generation_config.sampling.top_p = 0.8f;
  generation_config.sampling.top_k = 9;

  Session session = open(fixture.runner);
  const SessionId session_id = last_opened(executor);
  GenerationHandle handle =
      generate(session, tokens(2), generation_config, updates);
  ASSERT_TRUE(updates->wait());

  const std::optional<SamplingParams> installed =
      executor.sampling_params(session_id);
  ASSERT_TRUE(installed.has_value());
  EXPECT_FLOAT_EQ(installed->temperature, 0.7f);
  EXPECT_FLOAT_EQ(installed->top_p, 0.8f);
  EXPECT_EQ(installed->top_k, 9);
  EXPECT_FALSE(executor.executed_without_sampling_state());
}

TEST(GenerationTest, WaitBlocksUntilTerminalCallbackReturns) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  std::mutex callback_mutex;
  std::condition_variable callback_cv;
  bool callback_entered = false;
  bool release_callback = false;

  GenerationHandle handle = session.generate_async(
      tokens(2), config(1), [&](const GenerationUpdate& update) {
        if (!update.finish_reason) {
          return;
        }
        std::unique_lock<std::mutex> lock(callback_mutex);
        callback_entered = true;
        callback_cv.notify_all();
        callback_cv.wait(lock, [&] { return release_callback; });
      });
  executor.release();

  {
    std::unique_lock<std::mutex> lock(callback_mutex);
    ASSERT_TRUE(
        callback_cv.wait_for(lock, kTimeout, [&] { return callback_entered; }));
  }
  EXPECT_FALSE(handle.done());
  EXPECT_FALSE(handle.finish_reason().has_value());
  auto waiter = std::async(std::launch::async, [&] { handle.wait(); });
  EXPECT_EQ(
      waiter.wait_for(std::chrono::milliseconds(20)),
      std::future_status::timeout);

  {
    std::lock_guard<std::mutex> lock(callback_mutex);
    release_callback = true;
  }
  callback_cv.notify_all();

  ASSERT_EQ(waiter.wait_for(kTimeout), std::future_status::ready);
  EXPECT_TRUE(handle.done());
  EXPECT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
}

#if ET_HAS_EXCEPTIONS
TEST(GenerationTest, NonterminalCallbackExceptionFailsOnlyItsGeneration) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  std::atomic<int> callback_calls{0};

  GenerationHandle failed = session.generate_async(
      tokens(2), config(2), [&](const GenerationUpdate& update) {
        callback_calls++;
        if (!update.finish_reason) {
          throw std::runtime_error("callback failed");
        }
      });
  auto waiter = std::async(std::launch::async, [&] { failed.wait(); });

  ASSERT_EQ(waiter.wait_for(kTimeout), std::future_status::ready);
  EXPECT_EQ(failed.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(failed.error_message(), "callback failed");
  EXPECT_EQ(callback_calls.load(), 1)
      << "a callback that throws must not be invoked again";

  auto updates = std::make_shared<Updates>();
  GenerationHandle next = generate(session, tokens(1), config(1), updates);
  ASSERT_TRUE(updates->wait());
  next.wait();
  EXPECT_EQ(next.finish_reason(), FinishReason::NewTokenLimit);
  EXPECT_TRUE(next.error_message().empty());
}

TEST(GenerationTest, CallbackExceptionWinsWhenCallbackRequestsShutdown) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  std::atomic<int> callback_calls{0};

  GenerationHandle failed = session.generate_async(
      tokens(2), config(2), [&](const GenerationUpdate& update) {
        callback_calls++;
        if (!update.finish_reason) {
          fixture.runner.shutdown();
          throw std::runtime_error("callback failed during shutdown");
        }
      });

  failed.wait();
  EXPECT_EQ(failed.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(failed.error_message(), "callback failed during shutdown");
  EXPECT_EQ(callback_calls.load(), 1);
}

TEST(GenerationTest, CallbackExceptionWinsOverExternalShutdown) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  std::mutex callback_mutex;
  std::condition_variable callback_cv;
  bool callback_entered = false;
  bool release_callback = false;

  GenerationHandle failed = session.generate_async(
      tokens(2), config(2), [&](const GenerationUpdate& update) {
        if (update.finish_reason) {
          return;
        }
        std::unique_lock<std::mutex> lock(callback_mutex);
        callback_entered = true;
        callback_cv.notify_all();
        callback_cv.wait(lock, [&] { return release_callback; });
        throw std::runtime_error("callback failed during external shutdown");
      });

  {
    std::unique_lock<std::mutex> lock(callback_mutex);
    ASSERT_TRUE(
        callback_cv.wait_for(lock, kTimeout, [&] { return callback_entered; }));
  }
  auto shutdown =
      std::async(std::launch::async, [&] { fixture.runner.shutdown(); });
  {
    std::lock_guard<std::mutex> lock(callback_mutex);
    release_callback = true;
  }
  callback_cv.notify_all();

  ASSERT_EQ(shutdown.wait_for(kTimeout), std::future_status::ready);
  failed.wait();
  EXPECT_EQ(failed.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(failed.error_message(), "callback failed during external shutdown");
}

TEST(GenerationTest, TerminalCallbackExceptionFailsOnlyItsGeneration) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  std::atomic<bool> terminal_callback_called{false};

  GenerationHandle failed = session.generate_async(
      tokens(2), config(1), [&](const GenerationUpdate& update) {
        if (update.finish_reason) {
          terminal_callback_called = true;
          throw std::runtime_error("callback failed");
        }
      });
  auto waiter = std::async(std::launch::async, [&] { failed.wait(); });

  ASSERT_EQ(waiter.wait_for(kTimeout), std::future_status::ready);
  EXPECT_TRUE(terminal_callback_called.load());
  EXPECT_EQ(failed.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(failed.error_message(), "callback failed");

  auto updates = std::make_shared<Updates>();
  GenerationHandle next = generate(session, tokens(1), config(1), updates);
  ASSERT_TRUE(updates->wait());
  next.wait();
  EXPECT_EQ(next.finish_reason(), FinishReason::NewTokenLimit);
}
#endif

TEST(GenerationTest, NullSeedInitializesNondeterministicSamplingState) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  const SessionId session_id = last_opened(executor);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(2), config(1), updates);
  ASSERT_TRUE(updates->wait());

  EXPECT_TRUE(executor.has_sampling_state(session_id));
  EXPECT_FALSE(executor.sampling_seed(session_id).has_value());
  EXPECT_FALSE(executor.executed_without_sampling_state());
}

TEST(GenerationTest, RejectsNonPositiveTokenBudgetWithMessage) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(1), config(0), updates);

  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(handle.error_message(), "max_new_tokens must be greater than zero");
  EXPECT_EQ(updates->error_message(), handle.error_message());
}

TEST(GenerationTest, RejectsEmptyDeltaWithMessage) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, {}, config(1), updates);

  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(handle.error_message(), "generation delta must not be empty");
  EXPECT_EQ(updates->error_message(), handle.error_message());
}

TEST(GenerationTest, ActiveGenerationRejectsDuplicateWithoutReseeding) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  const SessionId session_id = last_opened(executor);

  auto active_updates = std::make_shared<Updates>();
  GenConfig active_config = config(2);
  active_config.seed = 12;
  GenerationHandle active =
      generate(session, tokens(2), active_config, active_updates);
  while (!executor.in_execute()) {
    std::this_thread::yield();
  }

  auto duplicate_updates = std::make_shared<Updates>();
  GenConfig duplicate_config = config(1);
  duplicate_config.seed = 37;
  GenerationHandle duplicate =
      generate(session, tokens(1), duplicate_config, duplicate_updates);
  executor.release();

  ASSERT_TRUE(duplicate_updates->wait());
  ASSERT_TRUE(active_updates->wait());
  duplicate.wait();
  EXPECT_EQ(duplicate_updates->finish(), FinishReason::Failed);
  EXPECT_EQ(
      duplicate.error_message(), "session already has an active generation");
  EXPECT_EQ(duplicate_updates->error_message(), duplicate.error_message());
  EXPECT_EQ(active_updates->finish(), FinishReason::NewTokenLimit);
  EXPECT_EQ(executor.sampling_seed(session_id), 12u);
  for (const FakeExecutor::Seen& seen : executor.seen()) {
    EXPECT_EQ(seen.sampling_seed, 12u);
  }
}

TEST(GenerationTest, ANewGenerationReseedsTheExistingSession) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  const SessionId session_id = last_opened(executor);

  auto first_updates = std::make_shared<Updates>();
  GenConfig first_config = config(1);
  first_config.seed = 11;
  GenerationHandle first =
      generate(session, tokens(2), first_config, first_updates);
  ASSERT_TRUE(first_updates->wait());
  ASSERT_EQ(executor.sampling_seed(session_id), 11u);
  const std::vector<Token> first_tokens = first_updates->tokens();
  ASSERT_EQ(first_tokens.size(), 1u);
  std::mt19937_64 first_rng(11);
  EXPECT_EQ(first_tokens[0], session_id * 1000 + first_rng() % 1000);

  auto second_updates = std::make_shared<Updates>();
  GenConfig second_config = config(1);
  second_config.seed = 22;
  GenerationHandle second =
      generate(session, tokens(1), second_config, second_updates);
  ASSERT_TRUE(second_updates->wait());
  EXPECT_EQ(executor.sampling_seed(session_id), 22u);
  const std::vector<Token> second_tokens = second_updates->tokens();
  ASSERT_EQ(second_tokens.size(), 1u);
  std::mt19937_64 second_rng(22);
  EXPECT_EQ(second_tokens[0], session_id * 1000 + second_rng() % 1000);
}

TEST(CloneTest, DefaultMovedFromAndClosedSessionsRefuseSynchronously) {
  Session empty;
  auto invalid = empty.clone_async(0);
  ASSERT_EQ(
      invalid.wait_for(std::chrono::seconds(0)), std::future_status::ready);
  EXPECT_FALSE(invalid.get());

  CloneExecutor executor;
  Fixture fixture(executor);
  Session source = open(fixture.runner);
  Session owner = std::move(source);
  auto moved = source.clone_async(0);
  ASSERT_EQ(moved.wait_for(std::chrono::seconds(0)), std::future_status::ready);
  EXPECT_FALSE(moved.get());

  fixture.runner.shutdown();
  auto closed = owner.clone_async(0);
  ASSERT_EQ(
      closed.wait_for(std::chrono::seconds(0)), std::future_status::ready);
  EXPECT_FALSE(closed.get());
  EXPECT_TRUE(executor.clones().empty());
}

TEST(CloneTest, DefaultExecutorRefusesWithoutPoisoningSource) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session source = open(fixture.runner);
  auto first = std::make_shared<Updates>();
  auto generation = generate(source, tokens(3), config(1), first);
  ASSERT_TRUE(first->wait());
  generation.wait();

  auto unsupported = source.clone_async(3);
  ASSERT_EQ(unsupported.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(unsupported.get());
  EXPECT_EQ(source.position(), 3);
  auto next = std::make_shared<Updates>();
  auto continued = generate(source, tokens(2), config(1), next);
  ASSERT_TRUE(next->wait());
  continued.wait();
  EXPECT_EQ(continued.finish_reason(), FinishReason::NewTokenLimit);
  EXPECT_EQ(executor.open_count(), 1);
}

TEST(CloneTest, CopiesOnlyCommittedPrefixAndStartsIdleWithoutSampling) {
  CloneExecutor executor;
  Fixture fixture(executor, 1, 3);
  Session source = open(fixture.runner);
  const auto source_id = last_opened(executor);
  auto source_updates = std::make_shared<Updates>();
  auto initial_config = config(1);
  initial_config.seed = 11;
  auto initial = generate(source, tokens(6), initial_config, source_updates);
  ASSERT_TRUE(source_updates->wait());
  initial.wait();
  ASSERT_EQ(source.position(), 6);

  auto future = source.clone_async(3);
  ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
  auto child = future.get();
  ASSERT_TRUE(child);
  const auto child_id = last_opened(executor);
  EXPECT_NE(child_id, source_id);
  EXPECT_EQ(child->position(), 3);
  EXPECT_EQ(executor.history(child_id), tokens(3));
  EXPECT_FALSE(executor.has_sampling_state(child_id));
  EXPECT_EQ(executor.sampling_seed(source_id), 11u);

  auto child_updates = std::make_shared<Updates>();
  auto child_config = config(1);
  child_config.seed = 29;
  auto branch = generate(*child, tokens(5, 200), child_config, child_updates);
  ASSERT_TRUE(child_updates->wait());
  branch.wait();
  EXPECT_EQ(branch.finish_reason(), FinishReason::NewTokenLimit);
  EXPECT_EQ(child->position(), 8);
  EXPECT_EQ(branch.metrics().n_prompt_tokens, 5);
  EXPECT_EQ(branch.metrics().n_prefilled_tokens, 5);
  const auto seen = executor.seen();
  ASSERT_EQ(seen.size(), 4u);
  EXPECT_EQ(seen[2].session, child_id);
  EXPECT_EQ(seen[2].effective_position(), 3);
  EXPECT_EQ(seen[2].size, 3u);
  EXPECT_EQ(seen[3].effective_position(), 6);
  EXPECT_EQ(seen[3].size, 2u);
  auto expected = tokens(3);
  const auto suffix = tokens(5, 200);
  expected.insert(expected.end(), suffix.begin(), suffix.end());
  EXPECT_EQ(executor.history(child_id), expected);
  EXPECT_EQ(executor.history(source_id), tokens(6));
  EXPECT_EQ(source.position(), 6);

  auto continued_updates = std::make_shared<Updates>();
  auto continued =
      generate(source, tokens(1, 300), config(1), continued_updates);
  ASSERT_TRUE(continued_updates->wait());
  continued.wait();
  EXPECT_EQ(executor.seen().back().effective_position(), 6);
  EXPECT_EQ(executor.seen().back().size, 2u);
  EXPECT_EQ(executor.history(source_id)[6], source_updates->tokens().back());
  EXPECT_EQ(executor.history(child_id), expected);
}

TEST(CloneTest, EmptyBoundaryIsDelegatedAndCloneCanBeCloned) {
  CloneExecutor executor;
  Fixture fixture(executor);
  Session source = open(fixture.runner);
  auto first = source.clone_async(0);
  ASSERT_EQ(first.wait_for(kTimeout), std::future_status::ready);
  auto child = first.get();
  ASSERT_TRUE(child);
  EXPECT_EQ(child->position(), 0);
  auto updates = std::make_shared<Updates>();
  auto handle = generate(*child, tokens(3), config(1), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();

  auto second = child->clone_async(2);
  ASSERT_EQ(second.wait_for(kTimeout), std::future_status::ready);
  auto grandchild = second.get();
  ASSERT_TRUE(grandchild);
  const auto grandchild_id = last_opened(executor);
  child.reset();
  source = Session{};
  ASSERT_TRUE(wait_for_open_count(executor, 1));
  EXPECT_EQ(grandchild->position(), 2);
  EXPECT_EQ(executor.history(grandchild_id), tokens(2));
}

TEST(CloneTest, RejectsNegativeFutureAndPendingTokenBoundaries) {
  CloneExecutor executor;
  Fixture fixture(executor);
  Session source = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  auto handle = generate(source, tokens(3), config(1), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();
  ASSERT_EQ(source.position(), 3);
  ASSERT_EQ(updates->tokens().size(), 1u);

  for (Position upto :
       {Position{-1}, Position{4}, std::numeric_limits<Position>::max()}) {
    auto refused = source.clone_async(upto);
    ASSERT_EQ(refused.wait_for(kTimeout), std::future_status::ready);
    EXPECT_FALSE(refused.get());
  }
  EXPECT_TRUE(executor.clones().empty());
  EXPECT_EQ(executor.history(last_opened(executor)), tokens(3));
}

TEST(CloneTest, FirstOutputCallbackClonesBeforeNextForward) {
  CloneExecutor executor;
  Fixture fixture(executor, 1, 3);
  Session source = open(fixture.runner);
  const auto source_id = last_opened(executor);
  std::future<std::optional<Session>> snapshot;
  auto updates = std::make_shared<Updates>();
  auto handle = source.generate_async(
      tokens(9), config(3), [&](const GenerationUpdate& update) {
        if (!update.tokens.empty() && !snapshot.valid()) {
          snapshot = source.clone_async(9);
        }
        (*updates)(update);
      });
  ASSERT_TRUE(updates->wait());
  handle.wait();
  ASSERT_TRUE(snapshot.valid());
  ASSERT_EQ(snapshot.wait_for(kTimeout), std::future_status::ready);
  auto child = snapshot.get();
  ASSERT_TRUE(child);
  const auto calls = executor.clones();
  ASSERT_EQ(calls.size(), 1u);
  EXPECT_EQ(calls[0].source, source_id);
  EXPECT_EQ(calls[0].upto, 9);
  EXPECT_EQ(calls[0].inputs_before_clone, 3u);
  EXPECT_NE(calls[0].thread, std::this_thread::get_id());
  EXPECT_EQ(executor.seen().size(), 5u);
  EXPECT_EQ(source.position(), 11);
  EXPECT_EQ(child->position(), 9);
  EXPECT_EQ(executor.history(last_opened(executor)), tokens(9));
}

TEST(CloneTest, TerminalCallbackCloneSurvivesImmediateSourceDestruction) {
  CloneExecutor executor;
  Fixture fixture(executor);
  Session source = open(fixture.runner);
  const auto source_id = last_opened(executor);
  std::future<std::optional<Session>> snapshot;
  auto updates = std::make_shared<Updates>();
  auto handle = source.generate_async(
      tokens(3), config(1), [&](const GenerationUpdate& update) {
        if (update.finish_reason == FinishReason::NewTokenLimit) {
          snapshot = source.clone_async(3);
          source = Session{};
        }
        (*updates)(update);
      });
  ASSERT_TRUE(updates->wait());
  handle.wait();
  ASSERT_TRUE(snapshot.valid());
  ASSERT_EQ(snapshot.wait_for(kTimeout), std::future_status::ready);
  auto child = snapshot.get();
  ASSERT_TRUE(child);
  ASSERT_TRUE(wait_for_open_count(executor, 1));
  EXPECT_EQ(executor.closed(), (std::vector<SessionId>{source_id}));
  EXPECT_EQ(child->position(), 3);
  EXPECT_EQ(executor.history(last_opened(executor)), tokens(3));
}

TEST(CloneTest, SpeculativeStatePastAcceptedPositionCannotBeCloned) {
  CloneExecutor executor;
  executor.tokens_per_prefill = 4;
  Fixture fixture(executor);
  Session source = open(fixture.runner);
  const auto source_id = last_opened(executor);
  auto updates = std::make_shared<Updates>();
  auto handle = generate(source, tokens(4), config(2), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();
  ASSERT_EQ(source.position(), 6);
  ASSERT_EQ(executor.history(source_id).size(), 7u);

  auto refused = source.clone_async(7);
  ASSERT_EQ(refused.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(refused.get());
  EXPECT_TRUE(executor.clones().empty());

  auto prompt_future = source.clone_async(4);
  ASSERT_EQ(prompt_future.wait_for(kTimeout), std::future_status::ready);
  auto prompt = prompt_future.get();
  ASSERT_TRUE(prompt);
  const auto prompt_id = last_opened(executor);
  EXPECT_EQ(executor.history(prompt_id), tokens(4));

  auto accepted_future = source.clone_async(6);
  ASSERT_EQ(accepted_future.wait_for(kTimeout), std::future_status::ready);
  auto accepted = accepted_future.get();
  ASSERT_TRUE(accepted);
  auto expected = tokens(4);
  const auto emitted = updates->tokens();
  expected.insert(expected.end(), emitted.begin(), emitted.end());
  EXPECT_EQ(executor.history(last_opened(executor)), expected);
  EXPECT_EQ(accepted->position(), 6);
  EXPECT_EQ(executor.history(source_id).size(), 7u);
}

TEST(CloneTest, RefusalAndCapacityPressureLeaveSourceUsable) {
  for (bool capacity_refusal : {false, true}) {
    CloneExecutor executor;
    executor.refuse_clone = !capacity_refusal;
    executor.capacity = capacity_refusal ? 1 : 8;
    Fixture fixture(executor);
    Session source = open(fixture.runner);
    auto updates = std::make_shared<Updates>();
    auto handle = generate(source, tokens(3), config(1), updates);
    ASSERT_TRUE(updates->wait());
    handle.wait();

    auto refused = source.clone_async(2);
    ASSERT_EQ(refused.wait_for(kTimeout), std::future_status::ready);
    EXPECT_FALSE(refused.get());
    EXPECT_EQ(executor.open_count(), 1);
    EXPECT_EQ(source.position(), 3);
    auto next = std::make_shared<Updates>();
    auto continued = generate(source, tokens(1), config(1), next);
    ASSERT_TRUE(next->wait());
    continued.wait();
    EXPECT_EQ(continued.finish_reason(), FinishReason::NewTokenLimit);
    EXPECT_EQ(source.position(), 5);
  }
}

#if ET_HAS_EXCEPTIONS
TEST(CloneTest, ExecutorExceptionSettlesFutureAndKeepsEngineRunning) {
  CloneExecutor executor;
  executor.throw_clone = true;
  Fixture fixture(executor);
  Session source = open(fixture.runner);
  auto refused = source.clone_async(0);
  ASSERT_EQ(refused.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(refused.get());
  EXPECT_EQ(executor.open_count(), 1);
  auto updates = std::make_shared<Updates>();
  auto handle = generate(source, tokens(3), config(1), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
}
#endif

TEST(CloneTest, FailedOrMalformedExecutorStateIsNotCloned) {
  for (int failure = 0; failure < 3; ++failure) {
    CloneExecutor executor;
    executor.fail_batches_from = failure == 0 ? 0 : -1;
    executor.empty_tokens = failure == 1;
    executor.wrong_sid = failure == 2;
    Fixture fixture(executor);
    Session source = open(fixture.runner);
    auto updates = std::make_shared<Updates>();
    auto handle = generate(source, tokens(3), config(1), updates);
    ASSERT_TRUE(updates->wait());
    handle.wait();
    ASSERT_EQ(handle.finish_reason(), FinishReason::Failed);
    auto refused = source.clone_async(0);
    ASSERT_EQ(refused.wait_for(kTimeout), std::future_status::ready);
    EXPECT_FALSE(refused.get());
    EXPECT_TRUE(executor.clones().empty());
  }
}

TEST(CloneTest, CancelledPrefillExposesOnlyItsConsumedPrefix) {
  CloneExecutor executor;
  executor.hold();
  Fixture fixture(executor, 1, 2);
  Session source = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  auto handle = generate(source, tokens(8), config(1), updates);
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!executor.in_execute() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  const bool executing = executor.in_execute();
  handle.cancel();
  auto consumed = source.clone_async(4);
  auto unconsumed = source.clone_async(8);
  executor.release();
  ASSERT_TRUE(executing);
  ASSERT_TRUE(updates->wait());
  handle.wait();
  ASSERT_EQ(handle.finish_reason(), FinishReason::Cancelled);
  EXPECT_EQ(source.position(), 4);
  ASSERT_EQ(consumed.wait_for(kTimeout), std::future_status::ready);
  auto child = consumed.get();
  ASSERT_TRUE(child);
  EXPECT_EQ(child->position(), 4);
  EXPECT_EQ(executor.history(last_opened(executor)), tokens(4));
  ASSERT_EQ(unconsumed.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(unconsumed.get());
  EXPECT_EQ(executor.clones().size(), 1u);
}

TEST_P(CloneStopTest, CloneCompletesIndependentlyUnlessRunnerStops) {
  CloneExecutor executor;
  executor.hold_clone();
  Fixture fixture(executor);
  Session source = open(fixture.runner);
  std::future<std::optional<Session>> snapshot;
  auto updates = std::make_shared<Updates>();
  auto handle = source.generate_async(
      tokens(4), config(2), [&](const GenerationUpdate& update) {
        if (!update.tokens.empty() && !snapshot.valid()) {
          snapshot = source.clone_async(4);
        }
        (*updates)(update);
      });
  const bool cloning = executor.wait_for_clone();
  if (!cloning) {
    executor.release_clone();
    fixture.runner.shutdown();
  }
  ASSERT_TRUE(cloning);
  std::thread stopping;
  bool stopped_admission = false;
  switch (GetParam()) {
    case CloneStop::Cancel:
      handle.cancel();
      break;
    case CloneStop::Close:
      source = Session{};
      break;
    case CloneStop::Shutdown:
      stopping = std::thread([&] { fixture.runner.shutdown(); });
      const auto deadline = std::chrono::steady_clock::now() + kTimeout;
      while (std::chrono::steady_clock::now() < deadline) {
        auto probe = fixture.runner.open_session_async();
        if (probe.wait_for(std::chrono::seconds(0)) ==
            std::future_status::ready) {
          stopped_admission = !probe.get();
          if (stopped_admission) {
            break;
          }
        }
        std::this_thread::yield();
      }
      break;
  }
  executor.release_clone();
  if (stopping.joinable()) {
    stopping.join();
  }
  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(handle.finish_reason(), FinishReason::Cancelled);
  EXPECT_EQ(updates->tokens().size(), 1u);
  ASSERT_TRUE(snapshot.valid());
  ASSERT_EQ(snapshot.wait_for(kTimeout), std::future_status::ready);
  auto child = snapshot.get();
  if (GetParam() == CloneStop::Shutdown) {
    EXPECT_TRUE(stopped_admission);
    EXPECT_FALSE(child);
    EXPECT_EQ(executor.opened().size(), 2u);
    EXPECT_EQ(executor.closed().size(), 2u);
    EXPECT_EQ(executor.open_count(), 0);
  } else {
    ASSERT_TRUE(child);
    EXPECT_EQ(child->position(), 4);
    EXPECT_EQ(executor.history(last_opened(executor)), tokens(4));
  }
  EXPECT_EQ(executor.seen().size(), 1u);
  if (GetParam() == CloneStop::Cancel) {
    auto next = std::make_shared<Updates>();
    auto continued = generate(source, tokens(1), config(1), next);
    ASSERT_TRUE(next->wait());
    continued.wait();
    EXPECT_EQ(continued.finish_reason(), FinishReason::NewTokenLimit);
    EXPECT_EQ(executor.seen().back().effective_position(), 4);
    EXPECT_EQ(executor.seen().back().size, 2u);
  }
}

INSTANTIATE_TEST_SUITE_P(
    CloneTest,
    CloneStopTest,
    ::testing::Values(CloneStop::Cancel, CloneStop::Close, CloneStop::Shutdown),
    [](const ::testing::TestParamInfo<CloneStop>& info) {
      switch (info.param) {
        case CloneStop::Cancel:
          return "Cancel";
        case CloneStop::Close:
          return "Close";
        case CloneStop::Shutdown:
          return "Shutdown";
      }
      return "Unknown";
    });

TEST(CloneTest, CallbackShutdownSettlesQueuedCloneWithoutCallingExecutor) {
  CloneExecutor executor;
  Fixture fixture(executor);
  Session source = open(fixture.runner);
  std::future<std::optional<Session>> snapshot;
  auto updates = std::make_shared<Updates>();
  auto handle = source.generate_async(
      tokens(4), config(2), [&](const GenerationUpdate& update) {
        if (!update.tokens.empty()) {
          snapshot = source.clone_async(4);
          fixture.runner.shutdown();
        }
        (*updates)(update);
      });
  ASSERT_TRUE(updates->wait());
  handle.wait();
  fixture.runner.shutdown();
  ASSERT_TRUE(snapshot.valid());
  ASSERT_EQ(snapshot.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(snapshot.get());
  EXPECT_TRUE(executor.clones().empty());
  EXPECT_EQ(executor.open_count(), 0);
}

TEST(CloneTest, AbandonedFutureReleasesItsOwnedSession) {
  for (bool abandon_before_completion : {false, true}) {
    CloneExecutor executor;
    Fixture fixture(executor);
    Session source = open(fixture.runner);
    auto updates = std::make_shared<Updates>();
    auto handle = generate(source, tokens(4), config(1), updates);
    ASSERT_TRUE(updates->wait());
    handle.wait();
    if (abandon_before_completion) {
      executor.hold_clone();
    }
    auto future = source.clone_async(3);
    if (abandon_before_completion) {
      const bool cloning = executor.wait_for_clone();
      future = {};
      executor.release_clone();
      ASSERT_TRUE(cloning);
    } else {
      ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
      future = {};
    }
    // The barrier is processed after the clone, so an open_count of one below
    // cannot pass before the abandoned clone has actually been created.
    Session barrier = open(fixture.runner);
    barrier = Session{};
    ASSERT_TRUE(wait_for_open_count(executor, 1));
    EXPECT_EQ(executor.opened().size(), 3u);
    EXPECT_EQ(executor.closed().size(), 2u);
    EXPECT_TRUE(source.valid());
    EXPECT_EQ(source.position(), 4);
    fixture.runner.shutdown();
    EXPECT_EQ(executor.closed().size(), executor.opened().size());
  }
}

// Disallow a particular token, and record the prefix seen by each fork to
// distinguish the cursor in the executor from the caller's reusable seed.
class RecordingConstraint final
    : public executorch::extension::llm::batching::TokenConstraint {
 public:
  explicit RecordingConstraint(Token forbidden) : forbidden_(forbidden) {}

  std::unique_ptr<TokenConstraint> fork() const override {
    return std::make_unique<RecordingConstraint>(*this);
  }
  bool accept(Token token) override {
    if (token == forbidden_) {
      return false;
    }
    seen.push_back(token);
    return true;
  }
  bool terminated() const override {
    return terminal && !seen.empty() && seen.back() == *terminal;
  }
  bool fill_mask(std::int32_t* words, std::size_t n) const override {
    if (refuse_mask) {
      return false;
    }
    std::fill_n(words, n, -1);
    if (forbidden_ / 32 < n) {
      words[forbidden_ / 32] &= ~(std::uint32_t{1} << (forbidden_ % 32));
    }
    return true;
  }
  bool on_retained(const std::vector<Token>& ids, bool finished) noexcept
      override {
    commits.emplace_back(ids, finished);
    return !refuse_commit;
  }
  std::vector<std::pair<std::vector<Token>, bool>> commits;
  bool refuse_commit = false;
  bool refuse_mask = false;
  std::vector<Token> seen;
  std::optional<Token> terminal;

 private:
  Token forbidden_;
};

class ConstraintExecutor : public FakeExecutor {
 public:
  bool supports_token_constraints() const override {
    return true;
  }
  void set_sampling(
      SessionId session,
      const SamplingParams& params,
      std::optional<std::uint64_t> seed) override {
    installed =
        std::static_pointer_cast<RecordingConstraint>(params.constraint);
    FakeExecutor::set_sampling(session, params, seed);
  }
  std::shared_ptr<RecordingConstraint> installed;
};

TEST(GenerationTest, UnsupportedConstraintRejectedBeforeRunning) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto cfg = config(3);
  cfg.sampling.constraint = std::make_shared<RecordingConstraint>(999);
  auto updates = std::make_shared<Updates>();
  auto handle = generate(session, tokens(1), cfg, updates);
  handle.wait();
  EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
  EXPECT_TRUE(executor.seen().empty());
}

TEST(GenerationTest, ConstraintAdvancesOnlyForRetainedBurstPrefix) {
  ConstraintExecutor executor;
  executor.tokens_per_decode = executor.tokens_per_prefill = 4;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto cfg = config(6);
  auto initial =
      std::make_shared<RecordingConstraint>(std::numeric_limits<Token>::max());
  cfg.sampling.constraint = initial;
  for (int turn = 0; turn < 2; ++turn) {
    auto updates = std::make_shared<Updates>();
    auto handle = generate(session, tokens(1), cfg, updates);
    handle.wait();
    ASSERT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
    ASSERT_EQ(updates->tokens().size(), 6u);
    ASSERT_NE(executor.installed, initial);
    const auto retained = updates->tokens();
    EXPECT_EQ(executor.installed->seen, retained);
    const auto& commits = executor.installed->commits;
    ASSERT_EQ(commits.size(), 2u);
    EXPECT_EQ(
        commits[0].first,
        std::vector<Token>(retained.begin(), retained.begin() + 4));
    EXPECT_FALSE(commits[0].second);
    EXPECT_EQ(
        commits[1].first,
        std::vector<Token>(retained.begin() + 4, retained.end()));
    EXPECT_TRUE(commits[1].second);
    EXPECT_TRUE(initial->seen.empty());
    EXPECT_TRUE(initial->commits.empty());
  }
}

TEST(GenerationTest, ConstraintTerminalStopsWithinBurstWithoutAnotherDraw) {
  ConstraintExecutor executor;
  executor.tokens_per_prefill = 4;
  executor.stop_token = 42;
  executor.emit_before_stop = 2;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto cfg = config(8);
  auto initial = std::make_shared<RecordingConstraint>(999);
  initial->terminal = 42;
  cfg.sampling.constraint = initial;
  auto updates = std::make_shared<Updates>();
  auto handle = generate(session, tokens(2), cfg, updates);
  handle.wait();
  ASSERT_EQ(handle.finish_reason(), FinishReason::StopToken);
  ASSERT_EQ(updates->tokens().size(), 3u);
  EXPECT_EQ(updates->tokens().back(), 42u);
  EXPECT_EQ(executor.installed->seen, updates->tokens());
  ASSERT_EQ(executor.installed->commits.size(), 1u);
  EXPECT_EQ(executor.installed->commits[0].first, updates->tokens());
  EXPECT_TRUE(executor.installed->commits[0].second);
  EXPECT_EQ(executor.seen().size(), 1u);
}

TEST(GenerationTest, IllegalRetainedTokenSuppressesEntireBurst) {
  ConstraintExecutor executor;
  executor.tokens_per_prefill = 4;
  executor.stop_token = 99;
  executor.emit_before_stop = 2;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto cfg = config(4);
  cfg.sampling.constraint = std::make_shared<RecordingConstraint>(99);
  auto updates = std::make_shared<Updates>();
  auto handle = generate(session, tokens(2), cfg, updates);
  handle.wait();
  EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
  EXPECT_TRUE(updates->tokens().empty());
  EXPECT_TRUE(executor.installed->commits.empty());
}

TEST(GenerationTest, FailedRetainedCommitPublishesNothingAndPreventsReuse) {
  ConstraintExecutor executor;
  Fixture fixture(executor);
  auto session = open(fixture.runner);
  auto cfg = config(1);
  auto constraint = std::make_shared<RecordingConstraint>(999);
  constraint->refuse_commit = true;
  cfg.sampling.constraint = constraint;
  for (int i = 0; i < 2; ++i) {
    auto updates = std::make_shared<Updates>();
    auto handle = generate(session, tokens(1), cfg, updates);
    handle.wait();
    EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
    EXPECT_TRUE(updates->tokens().empty());
  }
  EXPECT_EQ(executor.seen().size(), 1u);
}

TEST(FailureTest, ConstraintErrorIsOwnerLocalEvenWhenCancelled) {
  class MaskExecutor : public ConstraintExecutor {
   public:
    bool execute(
        const executorch::extension::llm::batching::BatchInput& batch,
        executorch::extension::llm::batching::BatchOutput& out) override {
      if (!FakeExecutor::execute(batch, out)) {
        return false;
      }
      for (std::size_t i = 0; i < batch.inputs.size(); ++i) {
        const auto& input = batch.inputs[i];
        const auto policy = sampling_params(input.sid);
        std::int32_t mask;
        if (input.produce_output && policy->constraint &&
            !policy->constraint->fill_mask(&mask, 1)) {
          out.outputs[i] =
              executorch::extension::llm::batching::Output::constraint_error(
                  input.sid);
        }
      }
      return true;
    }
  };
  for (bool cancel : {false, true}) {
    SCOPED_TRACE(cancel);
    MaskExecutor executor;
    executor.stop_token = 7;
    Fixture fixture(executor, 4, 2);
    auto failing = open(fixture.runner);
    const auto failed_id = last_opened(executor);
    auto peer = open(fixture.runner);
    auto seed = std::make_shared<RecordingConstraint>(999);
    seed->refuse_mask = true;
    auto cfg = config(2);
    cfg.sampling.constraint = seed;
    cfg.prefill_breakpoints = {6};
    Updates failed_updates, peer_updates;
    GenerationHandle failed, healthy;
    int prefill_calls = 0;

    // Submit from one engine-thread callback: the next batch contains the
    // peer's output, then both chunks of the failing owner's second turn.
    auto first = failing.generate_async(tokens(2), config(1), [&](const auto&) {
      healthy = peer.generate_async(tokens(2), config(2), [&](const auto& u) {
        EXPECT_EQ(failing.position(), 2);
        if (cancel) {
          failed.cancel();
        }
        peer_updates(u);
      });
      failed = failing.generate_async(
          tokens(3), cfg, std::ref(failed_updates), {}, [&](Position) {
            ++prefill_calls;
          });
    });
    first.wait();
    ASSERT_EQ(first.finish_reason(), FinishReason::NewTokenLimit);
    failed.wait();
    healthy.wait();
    const auto reason = cancel ? FinishReason::Cancelled : FinishReason::Failed;
    EXPECT_EQ(failed.finish_reason(), reason);
    EXPECT_EQ(failed_updates.finish(), reason);
    EXPECT_EQ(
        failed.error_message(),
        cancel ? "" : "executor token constraint failed");
    EXPECT_EQ(failed_updates.terminal_calls(), 1);
    EXPECT_TRUE(failed_updates.tokens().empty());
    EXPECT_FALSE(failed_updates.resource_exhausted());
    EXPECT_EQ(prefill_calls, 0);
    EXPECT_EQ(failing.position(), 2);
    EXPECT_EQ(failed.metrics().n_prefilled_tokens, 0);
    EXPECT_EQ(healthy.finish_reason(), FinishReason::NewTokenLimit);
    EXPECT_EQ(peer_updates.tokens(), (std::vector<Token>{7, 7}));
    EXPECT_EQ(peer.position(), 3);
    EXPECT_EQ(executor.batch_sizes(), (std::vector<int>{1, 3, 1}));

    auto retry = failing.generate_async(tokens(1), config(1), {});
    retry.wait();
    EXPECT_EQ(retry.finish_reason(), FinishReason::Failed);
    EXPECT_EQ(
        retry.error_message(),
        "session cannot continue after an executor failure");
    failing = Session{};
    auto next = peer.generate_async(tokens(1), config(1), {});
    next.wait();
    EXPECT_EQ(next.finish_reason(), FinishReason::NewTokenLimit);
    EXPECT_EQ(peer.position(), 5); // Exactly one carried token, no replay.
    EXPECT_EQ(executor.batch_sizes(), (std::vector<int>{1, 3, 1, 1}));
    EXPECT_EQ(executor.closed(), std::vector<SessionId>{failed_id});
    EXPECT_FALSE(executor.has_sampling_state(failed_id));
  }
}

TEST(FailureTest, MalformedConstraintErrorIsNotAProviderFailure) {
  using executorch::extension::llm::batching::Output;
  enum class Invalid { Owner, Tokens, Slot };
  class BadDescriptorExecutor : public FakeExecutor {
   public:
    Invalid invalid;
    SessionId owner;
    SessionId peer;
    bool execute(
        const executorch::extension::llm::batching::BatchInput& batch,
        executorch::extension::llm::batching::BatchOutput& out) override {
      if (!FakeExecutor::execute(batch, out)) {
        return false;
      }
      for (std::size_t i = 0; i < batch.inputs.size(); ++i) {
        const auto& input = batch.inputs[i];
        if (input.sid == owner &&
            input.produce_output != (invalid == Invalid::Slot)) {
          out.outputs[i] = Output::constraint_error(
              invalid == Invalid::Owner ? peer : owner);
          if (invalid == Invalid::Tokens) {
            out.outputs[i]->tokens = {42};
          }
        }
      }
      return true;
    }
  };
  for (auto invalid : {Invalid::Owner, Invalid::Tokens, Invalid::Slot}) {
    SCOPED_TRACE(static_cast<int>(invalid));
    BadDescriptorExecutor executor;
    executor.invalid = invalid;
    Fixture fixture(executor, 4, 2);
    auto owner = open(fixture.runner);
    executor.owner = last_opened(executor);
    auto peer = open(fixture.runner);
    executor.peer = last_opened(executor);
    Updates updates;
    auto failed = owner.generate_async(tokens(4), config(1), std::ref(updates));
    failed.wait();
    EXPECT_EQ(failed.finish_reason(), FinishReason::Failed);
    EXPECT_EQ(failed.error_message(), "executor returned an invalid output");
    EXPECT_TRUE(updates.tokens().empty());
    EXPECT_EQ(owner.position(), 0);
    auto healthy = peer.generate_async(tokens(1), config(1), {});
    healthy.wait();
    EXPECT_EQ(healthy.finish_reason(), FinishReason::NewTokenLimit);
  }
}

TEST(DeltaTest, FreshSessionStartsAtZero) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(3), config(1), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();

  ASSERT_EQ(updates->finish(), FinishReason::NewTokenLimit);
  ASSERT_EQ(executor.seen().size(), 1u);
  EXPECT_EQ(executor.seen()[0].position, 0);
  EXPECT_EQ(executor.seen()[0].offset, 0u);
  EXPECT_EQ(executor.seen()[0].effective_position(), 0);
}

TEST(DeltaTest, ChunksUseDeltaBasePlusOffset) {
  FakeExecutor executor;
  // The scheduler's chunk size is what splits the prompt.
  Fixture fixture(executor, 2, 4);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(10), config(1), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();

  const std::vector<FakeExecutor::Seen> seen = executor.seen();
  ASSERT_EQ(seen.size(), 3u);
  EXPECT_EQ(seen[0].position, 0);
  EXPECT_EQ(seen[0].offset, 0u);
  EXPECT_EQ(seen[0].size, 4u);
  EXPECT_EQ(seen[0].effective_position(), 0);
  EXPECT_EQ(seen[1].position, 0);
  EXPECT_EQ(seen[1].offset, 4u);
  EXPECT_EQ(seen[1].size, 4u);
  EXPECT_EQ(seen[1].effective_position(), 4);
  EXPECT_EQ(seen[2].position, 0);
  EXPECT_EQ(seen[2].offset, 8u);
  EXPECT_EQ(seen[2].size, 2u);
  EXPECT_EQ(seen[2].effective_position(), 8);
  EXPECT_EQ(handle.metrics().n_prefilled_tokens, 10);
}

// The session owns its position, so a later turn appends rather than
// restarting. The caller supplies only the new tokens.
TEST(DeltaTest, SecondTurnContinuesWhereTheFirstEnded) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);

  auto first_updates = std::make_shared<Updates>();
  GenerationHandle first =
      generate(session, tokens(3), config(2), first_updates);
  ASSERT_TRUE(first_updates->wait());
  ASSERT_EQ(first_updates->finish(), FinishReason::NewTokenLimit);

  const Position after_first = session.position();

  auto second_updates = std::make_shared<Updates>();
  GenerationHandle second =
      generate(session, std::vector<Token>{500}, config(1), second_updates);
  ASSERT_TRUE(second_updates->wait());
  EXPECT_EQ(second_updates->finish(), FinishReason::NewTokenLimit);

  const std::vector<FakeExecutor::Seen> seen = executor.seen();
  ASSERT_GE(seen.size(), 3u);
  EXPECT_EQ(seen.back().effective_position(), after_first)
      << "the second turn must append, not restart at 0";
  EXPECT_GT(seen.back().effective_position(), 0);
  EXPECT_EQ(seen.back().size, 2u)
      << "the delta carries the token the first turn emitted but never fed";
  first.wait();
  second.wait();
  EXPECT_EQ(first.metrics().n_prefilled_tokens, 3);
  EXPECT_EQ(first.metrics().n_decode_steps, 1);
  EXPECT_EQ(second.metrics().n_prompt_tokens, 1);
  EXPECT_EQ(second.metrics().n_prefilled_tokens, 2);
}

// Each open_session_async() gets its own position, so one session's progress
// not move another.
TEST(DeltaTest, PositionIsPerSession) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session first = open(fixture.runner);
  Session second = open(fixture.runner);
  const SessionId second_id = last_opened(executor);

  auto first_updates = std::make_shared<Updates>();
  generate(first, tokens(4), config(1), first_updates);
  ASSERT_TRUE(first_updates->wait());
  ASSERT_EQ(first_updates->finish(), FinishReason::NewTokenLimit);

  auto second_updates = std::make_shared<Updates>();
  generate(second, tokens(2), config(1), second_updates);
  ASSERT_TRUE(second_updates->wait());
  ASSERT_EQ(second_updates->finish(), FinishReason::NewTokenLimit);

  for (const FakeExecutor::Seen& slice : executor.seen()) {
    if (slice.session == second_id && slice.size == 2u) {
      EXPECT_EQ(slice.effective_position(), 0)
          << "the second session must open at 0";
    }
  }
}

// The executor no longer names a position, so the continuation lands where the
// runner puts it: right after the delta, since the single produced token is
// not committed until it is fed back.
TEST(DeltaTest, GeneratedTokenFollowsTheDelta) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(2), config(2), updates);
  ASSERT_TRUE(updates->wait());

  const std::vector<FakeExecutor::Seen> seen = executor.seen();
  ASSERT_EQ(seen.size(), 2u);
  EXPECT_EQ(seen[0].effective_position(), 0);
  EXPECT_EQ(seen[1].effective_position(), 2);
}

// The caller no longer names a position, so the only rejectable input left is
// the delta itself and the token budget.
TEST(DeltaTest, InvalidInitialRangesFailBeforeBeginning) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  const SessionId session_id = last_opened(executor);

  auto empty_delta = std::make_shared<Updates>();
  generate(session, {}, config(1), empty_delta);
  ASSERT_TRUE(empty_delta->wait());
  EXPECT_EQ(empty_delta->finish(), FinishReason::Failed);
  EXPECT_EQ(empty_delta->terminal_calls(), 1);

  auto bad_budget = std::make_shared<Updates>();
  generate(session, tokens(1), config(0), bad_budget);
  ASSERT_TRUE(bad_budget->wait());
  EXPECT_EQ(bad_budget->finish(), FinishReason::Failed);
  EXPECT_EQ(bad_budget->terminal_calls(), 1);

  EXPECT_FALSE(executor.has_sampling_state(session_id));
  EXPECT_TRUE(executor.seen().empty());
}

// A malformed answer is a contract violation whether or not the runner needed
// the part that is broken. Here the token budget ends the generation on the
// same step that answers badly, and the result is still Failed rather than
// NewTokenLimit.
TEST(DeltaTest, MalformedOutputFailsEvenWhenTheGenerationEnds) {
  FakeExecutor executor;
  executor.empty_tokens = true;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(2), config(1), updates);
  ASSERT_TRUE(updates->wait());

  EXPECT_EQ(updates->finish(), FinishReason::Failed);
  EXPECT_EQ(updates->terminal_calls(), 1);
  EXPECT_EQ(executor.seen().size(), 1u) << "nothing further is scheduled";
}

TEST(DeltaTest, UnexpectedOutputForLeadingChunkFailsAndPoisonsSession) {
  class UnexpectedOutputExecutor : public FakeExecutor {
   public:
    bool execute(
        const executorch::extension::llm::batching::BatchInput& batch,
        executorch::extension::llm::batching::BatchOutput& out) override {
      if (!FakeExecutor::execute(batch, out)) {
        return false;
      }
      for (std::size_t i = 0; i < batch.inputs.size(); ++i) {
        if (!batch.inputs[i].produce_output) {
          out.outputs[i] = executorch::extension::llm::batching::Output{
              batch.inputs[i].sid, {999}};
          break;
        }
      }
      return true;
    }
  } executor;
  Fixture fixture(executor, 2, 2);
  Session session = open(fixture.runner);

  auto first = std::make_shared<Updates>();
  GenerationHandle first_handle =
      generate(session, tokens(4), config(1), first);
  ASSERT_TRUE(first->wait());
  first_handle.wait();
  EXPECT_EQ(first_handle.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(
      first_handle.error_message(), "executor returned an invalid output");

  auto second = std::make_shared<Updates>();
  GenerationHandle second_handle =
      generate(session, tokens(1), config(1), second);
  ASSERT_TRUE(second->wait());
  second_handle.wait();
  EXPECT_EQ(second_handle.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(
      second_handle.error_message(),
      "session cannot continue after an executor failure");
}

TEST(DeltaTest, MalformedOutputFailsWithoutAnotherTask) {
  for (int malformed = 0; malformed < 2; ++malformed) {
    FakeExecutor executor;
    if (malformed == 0) {
      executor.empty_tokens = true;
    } else {
      executor.wrong_sid = true;
    }
    Fixture fixture(executor);
    Session session = open(fixture.runner);
    auto updates = std::make_shared<Updates>();

    GenerationHandle handle = generate(session, tokens(2), config(2), updates);
    ASSERT_TRUE(updates->wait());
    EXPECT_EQ(updates->finish(), FinishReason::Failed);
    EXPECT_EQ(updates->terminal_calls(), 1);
    EXPECT_EQ(executor.seen().size(), 1u);
  }
}

// A malformed answer means the forward ran but said nothing the runner can
// trust, so the session is retired rather than left at a position built on it.
TEST(FailureTest, MalformedOutputRetiresTheSession) {
  FakeExecutor executor;
  executor.empty_tokens = true;
  Fixture fixture(executor);
  Session session = open(fixture.runner);

  auto first = std::make_shared<Updates>();
  GenerationHandle first_handle =
      generate(session, tokens(2), config(2), first);
  ASSERT_TRUE(first->wait());
  first_handle.wait();
  ASSERT_EQ(first->finish(), FinishReason::Failed);
  EXPECT_EQ(
      first_handle.error_message(), "executor returned an invalid output");
  EXPECT_EQ(first->error_message(), first_handle.error_message());

  auto second = std::make_shared<Updates>();
  generate(session, tokens(1), config(1), second);
  ASSERT_TRUE(second->wait());
  EXPECT_EQ(second->finish(), FinishReason::Failed)
      << "a poisoned session must not accept further generations";
}

// A refused batch ran nothing, so its generation fails as out of memory while
// the session keeps its state and takes the next generation from the same
// position. A batch that failed after running poisons it instead.
TEST(FailureTest, RefusedBatchFailsWithoutPoisoningTheSession) {
  FakeExecutor executor;
  executor.refuse_batches = 1;
  Fixture fixture(executor);
  Session session = open(fixture.runner);

  auto refused = std::make_shared<Updates>();
  GenerationHandle handle = generate(session, tokens(2), config(2), refused);
  ASSERT_TRUE(refused->wait());
  handle.wait();
  EXPECT_EQ(refused->finish(), FinishReason::Failed);
  EXPECT_TRUE(refused->resource_exhausted());
  EXPECT_EQ(
      handle.error_message(), "not enough device memory to run this step");
  EXPECT_EQ(session.position(), 0);

  auto retried = std::make_shared<Updates>();
  generate(session, tokens(2), config(2), retried);
  ASSERT_TRUE(retried->wait());
  EXPECT_EQ(retried->finish(), FinishReason::NewTokenLimit);
  EXPECT_FALSE(retried->resource_exhausted());
  EXPECT_EQ(retried->tokens().size(), 2u);
  const auto seen = executor.seen();
  ASSERT_GE(seen.size(), 2u);
  EXPECT_EQ(seen[0].effective_position(), 0);
  EXPECT_EQ(seen[1].effective_position(), 0);
}

TEST(FailureTest, FailedBatchIsNotReportedAsOutOfMemory) {
  FakeExecutor executor;
  executor.fail_batches_from = 0;
  Fixture fixture(executor);
  Session session = open(fixture.runner);

  auto failed = std::make_shared<Updates>();
  generate(session, tokens(2), config(2), failed);
  ASSERT_TRUE(failed->wait());
  EXPECT_EQ(failed->finish(), FinishReason::Failed);
  EXPECT_FALSE(failed->resource_exhausted());

  auto next = std::make_shared<Updates>();
  generate(session, tokens(1), config(1), next);
  ASSERT_TRUE(next->wait());
  EXPECT_EQ(next->finish(), FinishReason::Failed)
      << "a batch that failed after running still poisons its sessions";
}

// Stopping is the runner's decision alone. The executor has no way to end a
// generation, so all that happens is the runner schedules nothing further.
TEST(DeltaTest, StopTokenSchedulesNothingFurther) {
  FakeExecutor executor;
  executor.stop_token = 999;
  executor.emit_before_stop = 1;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  GenConfig generation_config = config(50);
  generation_config.stop_tokens = {999};
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle =
      generate(session, tokens(2), generation_config, updates);
  ASSERT_TRUE(updates->wait());

  EXPECT_EQ(updates->finish(), FinishReason::StopToken);
  EXPECT_EQ(updates->terminal_calls(), 1);
  EXPECT_EQ(executor.seen().size(), 2u)
      << "the prompt and one decode, then nothing further is scheduled";
}

TEST(GenerationTest, StopTokenIsIncludedInUpdates) {
  FakeExecutor executor;
  executor.stop_token = 999;
  executor.emit_before_stop = 2;
  Fixture fixture(executor);
  GenConfig generation_config = config(50);
  generation_config.stop_tokens = {999};
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle =
      generate(session, tokens(2), generation_config, updates);
  ASSERT_TRUE(updates->wait());
  EXPECT_EQ(updates->finish(), FinishReason::StopToken);
  const std::vector<Token> emitted = updates->tokens();
  ASSERT_EQ(emitted.size(), 3u);
  EXPECT_EQ(emitted.back(), 999);
}

TEST(GenerationTest, ImmediateStopTokenIsDeliveredAndWinsOverBudget) {
  FakeExecutor executor;
  executor.stop_token = 999;
  executor.emit_before_stop = 0;
  Fixture fixture(executor);
  GenConfig generation_config = config(1);
  generation_config.stop_tokens = {999};
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  generate(session, tokens(2), generation_config, updates);
  ASSERT_TRUE(updates->wait());

  EXPECT_EQ(updates->tokens(), (std::vector<Token>{999}));
  EXPECT_EQ(updates->finish(), FinishReason::StopToken);
  EXPECT_EQ(updates->terminal_calls(), 1);
  EXPECT_EQ(executor.seen().size(), 1u)
      << "the prompt produces STOP, so no continuation is scheduled";
}

TEST(SpeculativeTest, FirstBurstRecordsIntraBurstTokenLatencies) {
  FakeExecutor executor;
  executor.tokens_per_prefill = 3;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(2), config(3), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();

  const auto metrics = handle.metrics();
  EXPECT_EQ(metrics.n_generated_tokens, 3);
  EXPECT_EQ(metrics.itl_count, 2);
  EXPECT_EQ(metrics.itl_sum_us, 0);
  EXPECT_EQ(metrics.itl_min_us, 0);
  EXPECT_EQ(metrics.itl_max_us, 0);
  EXPECT_EQ(
      metrics.decode_tokens_per_sec(), std::numeric_limits<double>::infinity());
}

// Regression: the runner counts a step's produced tokens as far as the
// executor committed them, so the next turn resumes past them rather than on
// top of them. The last token of a run is not committed until it is fed back,
// which is what `pending` carries across the turn boundary.
TEST(SpeculativeTest, TerminalStepPositionCarriesToTheNextTurn) {
  FakeExecutor executor;
  executor.tokens_per_decode = 3;
  Fixture fixture(executor);
  Session session = open(fixture.runner);

  auto first = std::make_shared<Updates>();
  generate(session, tokens(2), config(4), first);
  ASSERT_TRUE(first->wait());
  ASSERT_EQ(first->finish(), FinishReason::NewTokenLimit);
  const std::size_t emitted = first->tokens().size();
  const Position after_first = session.position();

  // The prompt plus every token the callback delivered, less the last one,
  // which is emitted but not fed until the next turn carries it.
  EXPECT_EQ(after_first, static_cast<Position>(2 + emitted - 1));

  auto second = std::make_shared<Updates>();
  generate(session, tokens(1), config(1), second);
  ASSERT_TRUE(second->wait());
  ASSERT_EQ(second->finish(), FinishReason::NewTokenLimit);

  EXPECT_EQ(executor.seen().back().effective_position(), after_first)
      << "the second turn must resume at the carried token, not past it";
  EXPECT_EQ(executor.seen().back().size, 2u)
      << "the delta carries the token the first turn emitted but never fed";
}

TEST(SpeculativeTest, StopTokenInAcceptedRunDropsOnlyTheSuffix) {
  FakeExecutor executor;
  executor.tokens_per_decode = 3;
  executor.stop_token = 999;
  executor.emit_before_stop = 2;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  GenConfig generation_config = config(50);
  generation_config.stop_tokens = {999};
  auto first = std::make_shared<Updates>();

  generate(session, tokens(2), generation_config, first);
  ASSERT_TRUE(first->wait());
  ASSERT_EQ(first->finish(), FinishReason::StopToken);
  const auto emitted = first->tokens();
  ASSERT_EQ(emitted.size(), 3u);
  EXPECT_EQ(emitted.back(), 999);
  EXPECT_EQ(session.position(), static_cast<Position>(2 + emitted.size()))
      << "the speculative suffix after STOP must not remain in the session";

  const auto position_after_stop = session.position();
  auto second = std::make_shared<Updates>();
  generate(session, tokens(1), config(1), second);
  ASSERT_TRUE(second->wait());

  const auto seen = executor.seen();
  ASSERT_FALSE(seen.empty());
  EXPECT_EQ(seen.back().effective_position(), position_after_stop);
  EXPECT_EQ(seen.back().size, 1u)
      << "a committed STOP needs no pending token carried into the next turn";
}

TEST(SpeculativeTest, FinalStopTokenCarriesToTheNextTurn) {
  FakeExecutor executor;
  executor.tokens_per_decode = 3;
  executor.stop_token = 999;
  executor.emit_before_stop = 3;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  GenConfig generation_config = config(50);
  generation_config.stop_tokens = {999};
  auto first = std::make_shared<Updates>();

  generate(session, tokens(2), generation_config, first);
  ASSERT_TRUE(first->wait());
  ASSERT_EQ(first->finish(), FinishReason::StopToken);
  const auto emitted = first->tokens();
  ASSERT_EQ(emitted.size(), 4u);
  EXPECT_EQ(emitted.back(), 999);
  const auto position_after_stop = session.position();
  EXPECT_EQ(position_after_stop, static_cast<Position>(2 + emitted.size() - 1))
      << "the final STOP is delivered but remains uncommitted until fed back";

  auto second = std::make_shared<Updates>();
  generate(session, tokens(1), config(1), second);
  ASSERT_TRUE(second->wait());

  const auto seen = executor.seen();
  ASSERT_FALSE(seen.empty());
  EXPECT_EQ(seen.back().effective_position(), position_after_stop);
  EXPECT_EQ(seen.back().size, 2u)
      << "the next delta carries the final uncommitted STOP";
}

TEST(SpeculativeTest, AcceptedRunUsesExecutorPosition) {
  FakeExecutor executor;
  executor.tokens_per_decode = 3;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(2), config(7), updates);
  ASSERT_TRUE(updates->wait());
  EXPECT_EQ(updates->finish(), FinishReason::NewTokenLimit);
  EXPECT_EQ(updates->tokens().size(), 7u);

  const std::vector<FakeExecutor::Seen> seen = executor.seen();
  ASSERT_GE(seen.size(), 3u);
  EXPECT_EQ(seen[0].effective_position(), 0);
  EXPECT_EQ(seen[1].effective_position(), 2);
  EXPECT_EQ(seen[2].effective_position(), 5);
}

// An executor may leave one session's output out of a step, for example when
// its logits cannot be sampled. Only that session fails; the others in the
// step keep generating.
TEST(FailureTest, MissingOutputFailsOnlyItsSession) {
  class DroppingExecutor : public FakeExecutor {
   public:
    bool execute(
        const executorch::extension::llm::batching::BatchInput& batch,
        executorch::extension::llm::batching::BatchOutput& out) override {
      if (!FakeExecutor::execute(batch, out)) {
        return false;
      }
      for (std::size_t i = 0; i < batch.inputs.size(); ++i) {
        if (batch.inputs.size() > 1 && batch.inputs[i].sid == dropped &&
            batch.inputs[i].produce_output) {
          out.outputs[i].reset();
          dropped_in_shared_step = true;
        }
      }
      return true;
    }

    std::atomic<SessionId> dropped{0};
    std::atomic<bool> dropped_in_shared_step{false};
  } executor;
  Fixture fixture(executor);
  Session failing = open(fixture.runner);
  executor.dropped = last_opened(executor);
  Session healthy = open(fixture.runner);

  executor.hold();
  auto failing_updates = std::make_shared<Updates>();
  GenerationHandle failing_handle =
      generate(failing, tokens(2), config(8), failing_updates);
  auto healthy_updates = std::make_shared<Updates>();
  GenerationHandle healthy_handle =
      generate(healthy, tokens(2), config(2), healthy_updates);
  executor.release();

  ASSERT_TRUE(failing_updates->wait());
  ASSERT_TRUE(healthy_updates->wait());
  failing_handle.wait();
  healthy_handle.wait();
  EXPECT_TRUE(executor.dropped_in_shared_step.load());
  EXPECT_EQ(failing_updates->finish(), FinishReason::Failed);
  EXPECT_EQ(
      failing_handle.error_message(), "executor returned an invalid output");
  EXPECT_EQ(healthy_updates->finish(), FinishReason::NewTokenLimit);
  EXPECT_EQ(healthy_updates->tokens().size(), 2u);
}

TEST(FailureTest, SchedulerRejectionEndsTheGeneration) {
  FakeExecutor executor;
  Runner runner(executor, std::make_unique<RejectingScheduler>());
  Session session = open(runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(2), config(2), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(updates->finish(), FinishReason::Failed);
  EXPECT_EQ(handle.error_message(), "scheduler rejected generation tasks");
  EXPECT_EQ(updates->error_message(), handle.error_message());
  EXPECT_EQ(updates->terminal_calls(), 1);
  EXPECT_TRUE(executor.seen().empty());
}

TEST(FailureTest, FailureOnLeadingPrefillChunksEndsGeneration) {
  FakeExecutor executor;
  executor.fail_batches_from = 0;
  Fixture fixture(executor, 1, 4);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(10), config(1), updates);

  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(updates->finish(), FinishReason::Failed);
  EXPECT_EQ(handle.error_message(), "executor failed to execute the batch");
  EXPECT_EQ(updates->error_message(), handle.error_message());
  EXPECT_EQ(updates->terminal_calls(), 1);
  const std::vector<FakeExecutor::Seen> seen = executor.seen();
  ASSERT_EQ(seen.size(), 2u);
  EXPECT_EQ(seen[0].size, 4u);
  EXPECT_EQ(seen[1].size, 4u);
  EXPECT_EQ(handle.metrics().n_prompt_tokens, 10);
  EXPECT_EQ(handle.metrics().n_prefilled_tokens, 0);
}

TEST(FailureTest, ExecutorFailurePoisonsTheSession) {
  FakeExecutor executor;
  executor.fail_batches_from = 0;
  Fixture fixture(executor);
  Session session = open(fixture.runner);

  auto first_updates = std::make_shared<Updates>();
  GenerationHandle first =
      generate(session, tokens(2), config(2), first_updates);
  ASSERT_TRUE(first_updates->wait());
  first.wait();
  ASSERT_EQ(first_updates->finish(), FinishReason::Failed);
  EXPECT_EQ(first.error_message(), "executor failed to execute the batch");
  EXPECT_EQ(first_updates->error_message(), first.error_message());

  executor.fail_batches_from = -1;
  auto second_updates = std::make_shared<Updates>();
  GenerationHandle second =
      generate(session, tokens(1), config(1), second_updates);
  ASSERT_TRUE(second_updates->wait());
  second.wait();
  EXPECT_EQ(second_updates->finish(), FinishReason::Failed);
  EXPECT_EQ(
      second.error_message(),
      "session cannot continue after an executor failure");
  EXPECT_EQ(second_updates->error_message(), second.error_message());
}

TEST(CancelTest, ExplicitCancellationEndsTheGeneration) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  GenerationHandle handle =
      generate(session, tokens(2), config(100000), updates);

  handle.cancel();
  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(updates->finish(), FinishReason::Cancelled);
  EXPECT_TRUE(handle.error_message().empty());
  EXPECT_TRUE(updates->error_message().empty());
  EXPECT_EQ(updates->terminal_calls(), 1);
}

TEST(CancelTest, CompletionObservesAllConsumedChunksInBatch) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor, 1, 2);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  Position position_in_terminal_callback = -1;

  GenerationHandle handle = session.generate_async(
      tokens(4), config(100000), [&](const GenerationUpdate& update) {
        (*updates)(update);
        if (update.finish_reason) {
          position_in_terminal_callback = session.position();
        }
      });
  while (!executor.in_execute()) {
    std::this_thread::yield();
  }
  handle.cancel();
  executor.release();

  handle.wait();
  EXPECT_EQ(handle.finish_reason(), FinishReason::Cancelled);
  EXPECT_EQ(position_in_terminal_callback, 4);
  EXPECT_EQ(session.position(), 4);
  EXPECT_EQ(handle.metrics().n_prefilled_tokens, 4);
}

TEST(CancelTest, InterleavedPrefillCountsAllExecutedChunksBeforeCancellation) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor, 4, 2);
  Session barrier = open(fixture.runner);
  Session first = open(fixture.runner);
  const auto first_id = last_opened(executor);
  Session second = open(fixture.runner);
  const auto second_id = last_opened(executor);
  auto barrier_updates = std::make_shared<Updates>();
  auto first_updates = std::make_shared<Updates>();
  auto second_updates = std::make_shared<Updates>();
  auto barrier_handle =
      generate(barrier, tokens(2), config(1), barrier_updates);
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!executor.in_execute() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_TRUE(executor.in_execute());

  // Queue both prompts behind the barrier to force A, B, A, B in one batch.
  GenerationHandle second_handle;
  auto first_handle = first.generate_async(
      tokens(4), config(1), [&](const GenerationUpdate& update) {
        second_handle.cancel();
        (*first_updates)(update);
      });
  second_handle = generate(second, tokens(6), config(1), second_updates);
  executor.release();

  ASSERT_TRUE(first_updates->wait());
  ASSERT_TRUE(second_updates->wait());
  first_handle.wait();
  second_handle.wait();
  EXPECT_EQ(first_handle.finish_reason(), FinishReason::NewTokenLimit);
  EXPECT_EQ(second_handle.finish_reason(), FinishReason::Cancelled);
  EXPECT_EQ(first_handle.metrics().n_prefilled_tokens, 4);
  EXPECT_EQ(second_handle.metrics().n_prompt_tokens, 6);
  EXPECT_EQ(second_handle.metrics().n_prefilled_tokens, 4);
  EXPECT_EQ(second_handle.metrics().n_generated_tokens, 0);
  EXPECT_EQ(first_handle.metrics().n_prefill_steps, 1);
  EXPECT_EQ(second_handle.metrics().n_prefill_steps, 1);
  EXPECT_EQ(second.position(), 4);
  EXPECT_TRUE(second_updates->tokens().empty());
  EXPECT_EQ(second_updates->terminal_calls(), 1);
  EXPECT_EQ(executor.batch_sizes(), (std::vector<int>{1, 4}));
  const auto seen = executor.seen();
  ASSERT_EQ(seen.size(), 5u);
  EXPECT_EQ(seen[1].session, first_id);
  EXPECT_EQ(seen[2].session, second_id);
  EXPECT_EQ(seen[3].session, first_id);
  EXPECT_EQ(seen[4].session, second_id);
  EXPECT_EQ(seen[2].offset, 0u);
  EXPECT_EQ(seen[4].offset, 2u);
}

// The callback runs on the engine thread while handle_output_ still holds a
// reference into sessions_. Retiring the session from inside it must be safe:
// the close is queued, not applied, so the record survives the call and the
// generation ends Cancelled on the next pass.
TEST(CancelTest, CallbackMayRetireItsOwnSession) {
  FakeExecutor executor;
  Fixture fixture(executor);
  auto updates = std::make_shared<Updates>();
  std::optional<Session> session = open(fixture.runner);
  bool dropped = false;

  GenerationHandle handle = session->generate_async(
      tokens(2), config(100000), [&](const GenerationUpdate& update) {
        (*updates)(update);
        if (!update.finish_reason && !dropped) {
          dropped = true;
          session.reset();
        }
      });

  ASSERT_TRUE(updates->wait());
  EXPECT_TRUE(dropped) << "the test never exercised the reentrant drop";
  EXPECT_EQ(updates->finish(), FinishReason::Cancelled);
  EXPECT_EQ(updates->terminal_calls(), 1);
}

// The session tracks what the executor consumed, not what the runner asked
// for, so a cancelled generation leaves it where the executor actually stopped
// rather than back where its first chunk started.
TEST(CancelTest, PositionSurvivesACancelledGeneration) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);

  auto cancelled = std::make_shared<Updates>();
  GenerationHandle handle =
      generate(session, tokens(4), config(100000), cancelled);
  // Let it consume the prompt and emit before cutting it short.
  while (cancelled->tokens().empty()) {
    std::this_thread::yield();
  }
  handle.cancel();
  ASSERT_TRUE(cancelled->wait());
  ASSERT_EQ(cancelled->finish(), FinishReason::Cancelled);

  const std::size_t consumed = executor.seen().size();
  ASSERT_GT(consumed, 0u);

  auto resumed = std::make_shared<Updates>();
  generate(session, tokens(1), config(1), resumed);
  ASSERT_TRUE(resumed->wait());
  ASSERT_EQ(resumed->finish(), FinishReason::NewTokenLimit);

  const std::vector<FakeExecutor::Seen> seen = executor.seen();
  ASSERT_GT(seen.size(), consumed);
  EXPECT_GE(seen.back().effective_position(), 4)
      << "the resumed turn must start past the prompt the executor consumed, "
         "not back at 0";
}

// Cancelling during decode leaves the session holding exactly the delta plus
// the tokens the callback delivered: every position the runner advanced was
// paid for by a token the caller was told about.
//
// The cancel lands while the executor is held, so the continuation carrying the
// last delivered token is dropped before it can run. That is the case that
// loses a token unless something carries it across the turn.
TEST(CancelTest, DecodeCancelAdvancesOnlyForDeliveredTokens) {
  FakeExecutor executor;
  executor.tokens_per_decode = 3;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  ASSERT_EQ(session.position(), 0);

  const std::vector<Token> delta = tokens(4);
  auto updates = std::make_shared<Updates>();
  GenerationHandle handle = generate(session, delta, config(100000), updates);

  // Let the prompt finish prefilling and a run land, so the cancel falls during
  // decode rather than part way through the delta.
  while (updates->tokens().empty()) {
    std::this_thread::yield();
  }
  // Freeze the engine inside execute, then cancel, so the queued continuation
  // is dropped rather than executed.
  executor.hold();
  handle.cancel();
  executor.release();
  ASSERT_TRUE(updates->wait());
  ASSERT_EQ(updates->finish(), FinishReason::Cancelled);

  const std::size_t delivered = updates->tokens().size();
  ASSERT_GT(delivered, 0u);

  // Never more than the delta plus what the caller received. It sits one short
  // while a delivered token is still waiting to be fed.
  const auto grown = static_cast<std::size_t>(session.position());
  EXPECT_LE(grown, delta.size() + delivered);
  EXPECT_GE(grown, delta.size() + delivered - 1);

  // The shortfall is a carry, not a loss: the next turn feeds it ahead of its
  // own delta, so the executor sees every delivered token.
  const std::size_t carried = delta.size() + delivered - grown;
  auto resumed = std::make_shared<Updates>();
  generate(session, tokens(1), config(1), resumed);
  ASSERT_TRUE(resumed->wait());
  ASSERT_EQ(resumed->finish(), FinishReason::NewTokenLimit);

  const FakeExecutor::Seen last_delta = executor.seen().back();
  EXPECT_EQ(last_delta.effective_position(), static_cast<Position>(grown));
  EXPECT_EQ(last_delta.size, 1u + carried)
      << "a token delivered but not yet fed must ride with the next delta";
}

TEST(SessionTest, DestroyingASessionEndsItsGeneration) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  GenerationHandle handle =
      generate(session, tokens(2), config(100000), updates);

  session = Session{};
  ASSERT_TRUE(updates->wait());
  EXPECT_EQ(updates->finish(), FinishReason::Cancelled);
}

// A Session holds the runner's internals alive past ~Runner, and closing it
// reaches the scheduler. The runner therefore owns the scheduler: were it
// borrowed, this ordering would leave that reference dangling.
TEST(LifetimeTest, SessionOutlivingTheRunnerStillClosesCleanly) {
  FakeExecutor executor;
  Session session;
  {
    Fixture fixture(executor);
    session = open(fixture.runner);
  }
  session = Session{};
}

TEST(ShutdownTest, EndsLiveAndRejectsNewWork) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  const std::vector<SessionId> opened = executor.opened();
  auto live_updates = std::make_shared<Updates>();
  std::atomic<bool> invalid_in_terminal_callback{false};
  GenerationHandle live = session.generate_async(
      tokens(2), config(100000), [&](const GenerationUpdate& update) {
        if (update.finish_reason) {
          invalid_in_terminal_callback.store(!session.valid());
        }
        (*live_updates)(update);
      });
  while (!executor.in_execute()) {
    std::this_thread::yield();
  }

  auto stopping =
      std::async(std::launch::async, [&] { fixture.runner.shutdown(); });
  std::vector<std::future<std::optional<Session>>> admitted_opens;
  while (true) {
    auto opened_session = fixture.runner.open_session_async();
    if (opened_session.wait_for(std::chrono::milliseconds(1)) ==
        std::future_status::ready) {
      EXPECT_FALSE(opened_session.get().has_value());
      break;
    }
    admitted_opens.push_back(std::move(opened_session));
  }
  executor.release();
  ASSERT_EQ(stopping.wait_for(kTimeout), std::future_status::ready);
  for (auto& opened_session : admitted_opens) {
    ASSERT_EQ(opened_session.wait_for(kTimeout), std::future_status::ready);
    EXPECT_FALSE(opened_session.get().has_value());
  }
  ASSERT_TRUE(live_updates->wait());
  EXPECT_EQ(live_updates->finish(), FinishReason::Cancelled);
  EXPECT_TRUE(invalid_in_terminal_callback.load());
  EXPECT_FALSE(session.valid());
  EXPECT_EQ(executor.open_count(), 0);
  EXPECT_EQ(executor.closed(), opened);

  auto rejected_open = fixture.runner.open_session_async();
  ASSERT_EQ(rejected_open.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(rejected_open.get().has_value());

  auto rejected_updates = std::make_shared<Updates>();
  const std::thread::id caller_thread = std::this_thread::get_id();
  std::thread::id callback_thread;
  GenerationHandle rejected = session.generate_async(
      tokens(1), config(1), [&](const GenerationUpdate& update) {
        callback_thread = std::this_thread::get_id();
        (*rejected_updates)(update);
      });

  EXPECT_EQ(callback_thread, caller_thread);
  EXPECT_TRUE(rejected.done());
  EXPECT_EQ(rejected.finish_reason(), FinishReason::Cancelled);
  ASSERT_TRUE(rejected_updates->wait());
  EXPECT_TRUE(rejected_updates->tokens().empty());
  EXPECT_EQ(rejected_updates->finish(), FinishReason::Cancelled);
  EXPECT_EQ(rejected_updates->terminal_calls(), 1);
}

TEST(ShutdownTest, DiscardsInFlightOutputAndCancelsGeneration) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  GenerationHandle handle = generate(session, tokens(2), config(1), updates);
  while (!executor.in_execute()) {
    std::this_thread::yield();
  }

  std::thread stopping([&] { fixture.runner.shutdown(); });
  std::vector<std::future<std::optional<Session>>> admitted_opens;
  while (true) {
    auto opened = fixture.runner.open_session_async();
    if (opened.wait_for(std::chrono::milliseconds(1)) ==
        std::future_status::ready) {
      EXPECT_FALSE(opened.get().has_value());
      break;
    }
    admitted_opens.push_back(std::move(opened));
  }
  executor.release();
  stopping.join();

  for (auto& opened : admitted_opens) {
    ASSERT_EQ(opened.wait_for(kTimeout), std::future_status::ready);
    EXPECT_FALSE(opened.get().has_value());
  }
  ASSERT_TRUE(updates->wait());
  EXPECT_TRUE(updates->tokens().empty());
  EXPECT_EQ(updates->finish(), FinishReason::Cancelled);
  EXPECT_EQ(updates->terminal_calls(), 1);
  EXPECT_EQ(executor.seen().size(), 1u);
  EXPECT_EQ(executor.open_count(), 0);
  handle.wait();
  EXPECT_EQ(handle.metrics().n_prefilled_tokens, 2);
  EXPECT_EQ(handle.metrics().n_generated_tokens, 0);
  EXPECT_EQ(session.position(), 0);
}

TEST(ShutdownTest, ConcurrentCallersWaitForFullStop) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  GenerationHandle handle = generate(session, tokens(2), config(2), updates);
  while (!executor.in_execute()) {
    std::this_thread::yield();
  }

  auto owner =
      std::async(std::launch::async, [&] { fixture.runner.shutdown(); });
  while (true) {
    auto opened = fixture.runner.open_session_async();
    if (opened.wait_for(std::chrono::milliseconds(1)) ==
        std::future_status::ready) {
      EXPECT_FALSE(opened.get().has_value());
      break;
    }
  }

  constexpr int kWaiters = 3;
  std::vector<std::future<void>> waiters;
  for (int i = 0; i < kWaiters; ++i) {
    waiters.push_back(
        std::async(std::launch::async, [&] { fixture.runner.shutdown(); }));
  }
  EXPECT_EQ(
      owner.wait_for(std::chrono::milliseconds(20)),
      std::future_status::timeout);
  for (auto& waiter : waiters) {
    EXPECT_EQ(
        waiter.wait_for(std::chrono::milliseconds(20)),
        std::future_status::timeout);
  }

  executor.release();
  ASSERT_EQ(owner.wait_for(kTimeout), std::future_status::ready);
  for (auto& waiter : waiters) {
    ASSERT_EQ(waiter.wait_for(kTimeout), std::future_status::ready);
  }

  ASSERT_TRUE(updates->wait());
  EXPECT_EQ(updates->finish(), FinishReason::Cancelled);
  EXPECT_EQ(executor.open_count(), 0);
  EXPECT_EQ(executor.closed(), executor.opened());
}

TEST(ShutdownTest, CallbackShutdownStopsLaterOutputsInTheSameBatch) {
  FakeExecutor executor;
  executor.hold();
  Fixture fixture(executor);
  Session barrier = open(fixture.runner);
  Session first = open(fixture.runner);
  Session second = open(fixture.runner);
  auto barrier_updates = std::make_shared<Updates>();
  auto first_updates = std::make_shared<Updates>();
  auto second_updates = std::make_shared<Updates>();

  GenerationHandle barrier_handle =
      generate(barrier, tokens(2), config(1), barrier_updates);
  while (!executor.in_execute()) {
    std::this_thread::yield();
  }
  std::atomic<bool> requested{false};
  GenerationHandle first_handle = first.generate_async(
      tokens(2), config(2), [&](const GenerationUpdate& update) {
        (*first_updates)(update);
        if (!update.finish_reason && !requested.exchange(true)) {
          fixture.runner.shutdown();
        }
      });
  GenerationHandle second_handle =
      generate(second, tokens(2), config(2), second_updates);
  executor.release();

  while (!requested.load()) {
    std::this_thread::yield();
  }
  fixture.runner.shutdown();

  ASSERT_TRUE(barrier_updates->wait());
  ASSERT_TRUE(first_updates->wait());
  ASSERT_TRUE(second_updates->wait());
  EXPECT_EQ(first_updates->tokens().size(), 1u);
  EXPECT_TRUE(second_updates->tokens().empty());
  EXPECT_EQ(first_updates->finish(), FinishReason::Cancelled);
  EXPECT_EQ(second_updates->finish(), FinishReason::Cancelled);
  EXPECT_EQ(first_updates->terminal_calls(), 1);
  EXPECT_EQ(second_updates->terminal_calls(), 1);
  EXPECT_EQ(executor.batch_sizes(), (std::vector<int>{1, 2}));
  EXPECT_EQ(first_handle.metrics().n_prefilled_tokens, 2);
  EXPECT_EQ(second_handle.metrics().n_prefilled_tokens, 2);
  EXPECT_EQ(first_handle.metrics().n_generated_tokens, 1);
  EXPECT_EQ(second_handle.metrics().n_generated_tokens, 0);
}

TEST(ShutdownTest, CallbackCanRequestShutdown) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  std::atomic<bool> requested{false};

  GenerationHandle handle = session.generate_async(
      tokens(2), config(2), [&](const GenerationUpdate& update) {
        (*updates)(update);
        if (!update.finish_reason && !requested.exchange(true)) {
          fixture.runner.shutdown();
        }
      });

  while (!requested.load()) {
    std::this_thread::yield();
  }
  fixture.runner.shutdown();

  ASSERT_TRUE(updates->wait());
  EXPECT_EQ(updates->tokens().size(), 1u);
  EXPECT_EQ(updates->finish(), FinishReason::Cancelled);
  EXPECT_EQ(updates->terminal_calls(), 1);
  EXPECT_EQ(executor.seen().size(), 1u);
  EXPECT_EQ(executor.open_count(), 0);
}

TEST(ShutdownTest, ClosesRemainingSessionsExactlyOnce) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session first = open(fixture.runner);
  Session second = open(fixture.runner);
  Session third = open(fixture.runner);
  std::vector<SessionId> opened = executor.opened();
  second = Session{};
  ASSERT_TRUE(wait_for_open_count(executor, 2));

  fixture.runner.shutdown();

  EXPECT_EQ(executor.open_count(), 0);
  std::vector<SessionId> closed = executor.closed();
  std::sort(opened.begin(), opened.end());
  std::sort(closed.begin(), closed.end());
  EXPECT_EQ(closed, opened);
}

TEST(ShutdownTest, ConcurrentAdmissionDoesNotStrandCallers) {
  FakeExecutor executor;
  executor.capacity = 64;
  Fixture fixture(executor);
  std::vector<Session> sessions;
  for (int i = 0; i < 16; ++i) {
    sessions.push_back(open(fixture.runner));
  }

  std::atomic<bool> go{false};
  std::atomic<int> stranded{0};
  std::vector<std::thread> callers;
  for (int thread = 0; thread < 4; ++thread) {
    callers.emplace_back([&, thread] {
      while (!go.load()) {
        std::this_thread::yield();
      }
      for (int i = thread; i < static_cast<int>(sessions.size()); i += 4) {
        auto updates = std::make_shared<Updates>();
        GenerationHandle handle =
            generate(sessions[i], tokens(2), config(2), updates);
        if (!updates->wait()) {
          stranded++;
          return;
        }
      }
    });
  }

  go.store(true);
  std::this_thread::yield();
  fixture.runner.shutdown();
  for (std::thread& caller : callers) {
    caller.join();
  }
  EXPECT_EQ(stranded.load(), 0);
}

// --- engine-tier metrics ---------------------------------------------------
//
// EngineMetrics is only stable once the engine thread is joined, so every test
// here shuts the runner down before reading it.

namespace {

// The four terminal reasons partition the completions, so this is the tally
// that reveals a terminal path which forgot to account for itself.
void expect_balanced(const EngineMetrics& m, std::uint64_t expected_starts) {
  EXPECT_EQ(m.generations_started, expected_starts);
  EXPECT_EQ(m.generations_completed, m.generations_started)
      << "every generation the engine started must also be counted as done";
  EXPECT_EQ(
      m.finished_stop_token + m.finished_token_limit + m.finished_cancelled +
          m.finished_failed,
      m.generations_completed)
      << "the per-reason tallies must partition the completions";
}

} // namespace

TEST(EngineMetricsTest, CountsStepsSequencesAndTokens) {
  FakeExecutor executor;
  // Chunk 8 with a 20-token budget, so a 10-token prompt arrives as 8 + 2 and
  // both chunks still fit in one batch.
  Fixture fixture(executor, 4, 8);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(10), config(3), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();
  ASSERT_EQ(updates->finish(), FinishReason::NewTokenLimit);

  session = Session{};
  fixture.runner.shutdown();
  const EngineMetrics m = fixture.runner.metrics();

  // One prefill step carrying both chunks, then one decode step per token
  // after the first, which the prefill produced.
  EXPECT_EQ(m.steps, 3u);
  EXPECT_EQ(m.steps_failed, 0u);
  EXPECT_EQ(m.steps_with_prefill, 1u);
  EXPECT_EQ(m.steps_with_decode, 2u);
  // Charged once per session per step, not once per chunk.
  EXPECT_EQ(m.prefill_sessions_total, 1u);
  EXPECT_EQ(m.decode_sessions_total, 2u);
  EXPECT_EQ(m.prefill_tokens_total, 10u);
  EXPECT_EQ(m.decode_tokens_total, 2u);
  // The prompt plus the tokens fed back. The last token delivered is still
  // pending, so it was never an input.
  EXPECT_EQ(m.model_input_tokens(), 12u);
  EXPECT_EQ(handle.metrics().n_prefilled_tokens, 10);
  EXPECT_EQ(m.total_prompt_tokens, 10);
  EXPECT_EQ(m.total_generated_tokens, 3);
  EXPECT_EQ(m.ttft_count, 1u);
  // The one sample is the minimum and the whole sum. Stated as a relation
  // rather than "> 0" so it holds however fast the machine is.
  EXPECT_EQ(m.min_ttft_us(), m.ttft_sum_us);
  EXPECT_EQ(m.ttft_max_us, m.ttft_sum_us);
  expect_balanced(m, 1);
  EXPECT_EQ(m.finished_token_limit, 1u);
}

TEST(EngineMetricsTest, StartsAndCompletionsBalanceAcrossMixedOutcomes) {
  FakeExecutor executor;
  executor.stop_token = 999;
  executor.emit_before_stop = 1;
  Fixture fixture(executor);

  // Runs to a stop token.
  Session stopping = open(fixture.runner);
  GenConfig stop_config = config(50);
  stop_config.stop_tokens = {999};
  auto stopped = std::make_shared<Updates>();
  generate(stopping, tokens(2), stop_config, stopped);
  ASSERT_TRUE(stopped->wait());

  // Rejected by validation once it reaches the engine.
  Session invalid = open(fixture.runner);
  auto rejected = std::make_shared<Updates>();
  generate(invalid, tokens(2), config(0), rejected);
  ASSERT_TRUE(rejected->wait());

  // Cancelled explicitly.
  Session cancelling = open(fixture.runner);
  auto cancelled = std::make_shared<Updates>();
  GenerationHandle doomed =
      generate(cancelling, tokens(2), config(100000), cancelled);
  doomed.cancel();
  ASSERT_TRUE(cancelled->wait());

  stopping = Session{};
  invalid = Session{};
  cancelling = Session{};
  fixture.runner.shutdown();
  const EngineMetrics m = fixture.runner.metrics();

  expect_balanced(m, 3);
  EXPECT_EQ(m.finished_stop_token, 1u);
  EXPECT_EQ(m.finished_failed, 1u) << "the rejected budget is a failure";
  EXPECT_EQ(m.finished_cancelled, 1u);
  EXPECT_EQ(m.finished_token_limit, 0u);
}

TEST(EngineMetricsTest, FailedBatchIsCountedWithoutCreditingItsTokens) {
  FakeExecutor executor;
  executor.fail_batches_from = 0;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  generate(session, tokens(4), config(2), updates);
  ASSERT_TRUE(updates->wait());
  ASSERT_EQ(updates->finish(), FinishReason::Failed);

  session = Session{};
  fixture.runner.shutdown();
  const EngineMetrics m = fixture.runner.metrics();

  EXPECT_EQ(m.steps, 1u);
  EXPECT_EQ(m.steps_failed, 1u);
  // The sequence was in the batch, but a failed execute leaves what the model
  // consumed unknown, so its tokens are not credited as throughput.
  EXPECT_EQ(m.prefill_sessions_total, 1u);
  EXPECT_EQ(m.prefill_tokens_total, 0u);
  EXPECT_EQ(m.model_input_tokens(), 0u);
  EXPECT_EQ(m.total_generated_tokens, 0);
  // Never reached a first token, so it contributes no TTFT sample and leaves
  // the minimum untouched.
  EXPECT_EQ(m.ttft_count, 0u);
  EXPECT_EQ(m.min_ttft_us(), 0);
  expect_balanced(m, 1);
  EXPECT_EQ(m.finished_failed, 1u);
}

TEST(EngineMetricsTest, SingleTokenGenerationReportsZeroMinimumItl) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  GenerationHandle handle = generate(session, tokens(2), config(1), updates);
  ASSERT_TRUE(updates->wait());
  handle.wait();

  // One token means no gap was ever sampled. The raw field still holds its
  // sentinel; the accessor is what callers should read.
  const auto m = handle.metrics();
  EXPECT_EQ(m.n_generated_tokens, 1);
  EXPECT_EQ(m.itl_count, 0);
  EXPECT_EQ(m.min_itl_us(), 0);
  EXPECT_EQ(m.itl_mean_us(), 0.0);
  EXPECT_EQ(m.itl_min_us, std::numeric_limits<std::int64_t>::max());
}

#if ET_HAS_EXCEPTIONS
// Regression: this path claims the terminal itself rather than going through
// complete_generation_, so it once published nothing and counted nothing,
// leaving completions permanently behind starts.
TEST(EngineMetricsTest, CallbackExceptionIsCountedAsACompletedFailure) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);

  GenerationHandle failed = session.generate_async(
      tokens(2), config(4), [](const GenerationUpdate& update) {
        if (!update.finish_reason) {
          throw std::runtime_error("callback failed");
        }
      });
  failed.wait();
  ASSERT_EQ(failed.finish_reason(), FinishReason::Failed);

  session = Session{};
  fixture.runner.shutdown();
  const EngineMetrics m = fixture.runner.metrics();

  expect_balanced(m, 1);
  EXPECT_EQ(m.finished_failed, 1u);
  // The tokens delivered before the callback threw still count as generated.
  EXPECT_GT(m.total_generated_tokens, 0);
}
#endif

// The three latency buckets are a partition of step_latency_sum_us: every step
// holds decode, prefill, or both, and its whole latency lands in exactly one.
// Without this, a step kind added later could quietly go unaccounted.
TEST(EngineMetricsTest, LatencyBucketsPartitionTotalStepTime) {
  FakeExecutor executor;
  // Chunk 2 with a 10-token budget, so a 6-token prompt needs several chunks
  // and the run produces decode-only, prefill-only, and mixed steps.
  Fixture fixture(executor, 2, 2);
  Session first = open(fixture.runner);
  Session second = open(fixture.runner);

  auto first_updates = std::make_shared<Updates>();
  generate(first, tokens(6), config(6), first_updates);
  auto second_updates = std::make_shared<Updates>();
  generate(second, tokens(6), config(6), second_updates);
  ASSERT_TRUE(first_updates->wait());
  ASSERT_TRUE(second_updates->wait());

  first = Session{};
  second = Session{};
  fixture.runner.shutdown();
  const EngineMetrics m = fixture.runner.metrics();

  EXPECT_EQ(
      m.decode_only_latency_sum_us + m.mixed_latency_sum_us +
          m.prefill_only_latency_sum_us,
      m.step_latency_sum_us);
  EXPECT_EQ(
      m.decode_only_steps() + m.mixed_steps() + m.prefill_only_steps(),
      m.steps);
  // Only the attributable subset feeds the decode-only rate.
  EXPECT_LE(m.decode_only_tokens, m.decode_tokens_total);
  expect_balanced(m, 2);
}

TEST(EngineMetricsTest, ReportsContextConcurrencyAndRefusals) {
  FakeExecutor executor;
  executor.capacity = 2;
  Fixture fixture(executor);
  Session first = open(fixture.runner);
  Session second = open(fixture.runner);

  // A third open has nowhere to go, which is invisible without the counter.
  auto refused = fixture.runner.open_session_async();
  ASSERT_EQ(refused.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(refused.get().has_value());

  auto first_updates = std::make_shared<Updates>();
  generate(first, tokens(4), config(3), first_updates);
  auto second_updates = std::make_shared<Updates>();
  generate(second, tokens(4), config(3), second_updates);
  ASSERT_TRUE(first_updates->wait());
  ASSERT_TRUE(second_updates->wait());

  first = Session{};
  second = Session{};
  fixture.runner.shutdown();
  const EngineMetrics m = fixture.runner.metrics();

  EXPECT_EQ(m.sessions_refused, 1u);
  EXPECT_GE(m.peak_concurrent_generations, 1u);
  EXPECT_LE(m.peak_concurrent_generations, 2u);
  // Each session ends holding its prompt plus the tokens it was fed back, and
  // context is summed across the batch, so the mean is at least one prompt.
  EXPECT_GT(m.mean_context_per_step(), 0.0);
  EXPECT_GE(m.context_max, 4);
  // Counts, not the rate derived from them: a fake executor's whole run is a
  // few microseconds, so us_between can floor it to 0 and the rate accessor
  // then reports exactly 0.0. That says nothing about the metric.
  EXPECT_GT(m.decode_only_steps(), 0u);
  EXPECT_GT(m.decode_only_tokens, 0u);
  EXPECT_GT(m.mean_decode_step_sessions(), 0.0);
}

// Regression: context is a property of a session, not of a task. A prompt that
// arrives as several chunks of one step is one context; summing per chunk
// counted it once per chunk and inflated the total.
TEST(EngineMetricsTest, MultiChunkPromptCountsContextOncePerSession) {
  FakeExecutor executor;
  // Chunk 2 with a 6-token budget, so a 6-token prompt fits as 3 chunks in a
  // single step. max_new_tokens 1 ends the generation on that step's output,
  // leaving exactly one step to account for.
  Fixture fixture(executor, 2, 2);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  generate(session, tokens(6), config(1), updates);
  ASSERT_TRUE(updates->wait());
  ASSERT_EQ(updates->finish(), FinishReason::NewTokenLimit);

  session = Session{};
  fixture.runner.shutdown();
  const EngineMetrics m = fixture.runner.metrics();

  ASSERT_EQ(m.steps, 1u) << "the whole prompt should fit in one step";
  // The session ends that step holding 6 tokens. Per-chunk summing would give
  // 2 + 4 + 6 = 12.
  EXPECT_EQ(m.context_sum, 6);
  EXPECT_EQ(m.context_max, 6);
  EXPECT_DOUBLE_EQ(m.mean_context_per_step(), 6.0);
}

TEST(EngineMetricsTest, InitializationIsTimedAndKeptOutOfTheWall) {
  FakeExecutor executor;
  // Large enough to dwarf the fake's steps, so the comparison below is not a
  // race between two similar durations.
  executor.initialize_delay = std::chrono::milliseconds(50);
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  generate(session, tokens(2), config(2), updates);
  ASSERT_TRUE(updates->wait());

  session = Session{};
  fixture.runner.shutdown();
  const EngineMetrics m = fixture.runner.metrics();

  EXPECT_GE(m.init_us, 40000) << "setup should be measured, not dropped";
  // wall_us() starts at the first step. Were setup folded into it, the wall
  // could not be shorter than setup.
  EXPECT_GT(static_cast<double>(m.init_us), m.wall_us())
      << "one-time setup must stay outside the run window";
}

// --- executor initialization -----------------------------------------------

TEST(InitializeTest, RunsOnceBeforeAnythingElseIsAskedOfTheExecutor) {
  FakeExecutor executor;
  Fixture fixture(executor);
  Session session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();

  generate(session, tokens(2), config(2), updates);
  ASSERT_TRUE(updates->wait());

  session = Session{};
  fixture.runner.shutdown();

  EXPECT_EQ(executor.initialize_calls(), 1);
  EXPECT_FALSE(executor.called_before_initialize())
      << "setup must land before the executor is asked to do any work";
}

// An executor that cannot come up must not be handed sessions. The failure
// surfaces as a refused open, since the runner is already running by then.
TEST(InitializeTest, FailureStopsTheRunnerAndRefusesSessions) {
  FakeExecutor executor;
  executor.fail_initialize = true;
  Fixture fixture(executor);

  auto refused = fixture.runner.open_session_async();
  ASSERT_EQ(refused.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(refused.get().has_value());

  fixture.runner.shutdown();
  EXPECT_EQ(executor.initialize_calls(), 1);
  EXPECT_EQ(fixture.runner.metrics().steps, 0u);
  EXPECT_TRUE(executor.seen().empty()) << "no batch should have run";
  EXPECT_TRUE(executor.opened().empty())
      << "a session must not be opened on an executor that failed to start";
}

namespace {

enum class InitializeOutcome {
  Success,
  Failure,
#if ET_HAS_EXCEPTIONS
  Exception,
  NonStandardException,
#endif
};

class GatedInitializeExecutor : public FakeExecutor {
 public:
  explicit GatedInitializeExecutor(InitializeOutcome outcome)
      : outcome_(outcome) {
    fail_initialize = outcome_ == InitializeOutcome::Failure;
  }

  bool initialize() override {
    const bool ready = FakeExecutor::initialize();
    {
      std::unique_lock<std::mutex> lock(mutex_);
      entered_ = true;
      cv_.notify_all();
      cv_.wait(lock, [this] { return released_; });
    }
#if ET_HAS_EXCEPTIONS
    if (outcome_ == InitializeOutcome::Exception) {
      throw std::runtime_error("initialize failed");
    }
    if (outcome_ == InitializeOutcome::NonStandardException) {
      throw 7;
    }
#endif
    return ready;
  }

  bool wait_for_initialize() {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, kTimeout, [this] { return entered_; });
  }

  void release_initialize() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      released_ = true;
    }
    cv_.notify_all();
  }

 private:
  const InitializeOutcome outcome_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool entered_ = false;
  bool released_ = false;
};

class AcceptanceInput : public PreparedInput {
 public:
  explicit AcceptanceInput(bool compatible = true) : compatible(compatible) {}

  ~AcceptanceInput() override {
    if (on_destroy) {
      on_destroy();
    }
  }

  const void* kind() const override {
    static char kind;
    return &kind;
  }

  std::size_t size() const override {
    return 1;
  }

  PreparedInputPtr suffix(std::size_t start) const override {
    return start == 0 ? std::make_shared<AcceptanceInput>(compatible) : nullptr;
  }
  const bool compatible;
  std::function<void()> on_destroy;
};

class AcceptanceExecutor : public GatedInitializeExecutor {
 public:
  explicit AcceptanceExecutor(
      InitializeOutcome outcome = InitializeOutcome::Success)
      : GatedInitializeExecutor(outcome) {}

  bool initialize() override {
    const bool ready = GatedInitializeExecutor::initialize();
    engine_thread = std::this_thread::get_id();
    return ready;
  }

  bool accepts(const PreparedInput& input) const override {
    EXPECT_EQ(std::this_thread::get_id(), engine_thread);
    ++accept_calls;
    if (on_accept) {
      on_accept();
    }
    return static_cast<const AcceptanceInput&>(input).compatible;
  }

  std::thread::id engine_thread;
  mutable std::atomic<int> accept_calls{0};
  std::function<void()> on_accept;
};

class InitializeStateTest : public ::testing::TestWithParam<InitializeOutcome> {
};

} // namespace

TEST_P(InitializeStateTest, AcceptanceWaitsForInitializationAndDrainsFailure) {
  AcceptanceExecutor executor(GetParam());
  Fixture fixture(executor);
  EXPECT_TRUE(executor.wait_for_initialize());
  auto input = std::make_shared<AcceptanceInput>();
  std::weak_ptr<const PreparedInput> retained = input;
  auto future = fixture.runner.accepts_async(std::move(input));
  EXPECT_EQ(
      future.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
  EXPECT_EQ(executor.accept_calls.load(), 0);
  EXPECT_FALSE(retained.expired());
  executor.release_initialize();

  ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
  const bool succeeds = GetParam() == InitializeOutcome::Success;
  const auto result = future.get();
  EXPECT_EQ(
      result,
      succeeds ? AcceptanceResult{true}
               : AcceptanceResult{AcceptanceError::Unavailable});
  EXPECT_TRUE(retained.expired());
  EXPECT_EQ(executor.accept_calls.load(), succeeds ? 1 : 0);
  if (!succeeds) {
    auto refused =
        fixture.runner.accepts_async(std::make_shared<AcceptanceInput>());
    ASSERT_EQ(
        refused.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    EXPECT_EQ(refused.get(), AcceptanceResult{AcceptanceError::Unavailable});
  }
  fixture.runner.shutdown();
  EXPECT_TRUE(executor.opened().empty());
  EXPECT_TRUE(executor.closed().empty());
  EXPECT_TRUE(executor.seen().empty());
}

TEST(AcceptanceTest, ChecksMetadataWithoutSessionsAndRejectsNull) {
  AcceptanceExecutor executor;
  executor.capacity = 0;
  executor.release_initialize();
  Fixture fixture(executor);
  for (bool compatible : {true, false}) {
    auto input = std::make_shared<AcceptanceInput>(compatible);
    // A repeated check must not reserve capacity or require a session.
    for (int i = 0; i < 2; ++i) {
      auto future = fixture.runner.accepts_async(input);
      ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
      const auto result = future.get();
      ASSERT_TRUE(std::holds_alternative<bool>(result));
      EXPECT_EQ(std::get<bool>(result), compatible);
    }
  }
  auto null = fixture.runner.accepts_async(nullptr);
  ASSERT_EQ(null.wait_for(kTimeout), std::future_status::ready);
  const auto null_result = null.get();
  ASSERT_TRUE(std::holds_alternative<bool>(null_result));
  EXPECT_FALSE(std::get<bool>(null_result));
  fixture.runner.shutdown();
  EXPECT_NE(executor.engine_thread, std::this_thread::get_id());
  EXPECT_EQ(executor.accept_calls.load(), 4);
  EXPECT_TRUE(executor.opened().empty());
  EXPECT_TRUE(executor.closed().empty());
  EXPECT_TRUE(executor.seen().empty());
  EXPECT_EQ(fixture.runner.metrics().generations_started, 0u);
}

TEST(AcceptanceTest, GenerationStillChecksAcceptedInput) {
  AcceptanceExecutor executor;
  executor.release_initialize();
  Fixture fixture(executor);
  PreparedInputPtr input = std::make_shared<AcceptanceInput>();
  auto future = fixture.runner.accepts_async(input);
  ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
  const auto result = future.get();
  ASSERT_TRUE(std::holds_alternative<bool>(result));
  EXPECT_TRUE(std::get<bool>(result));
  auto session = open(fixture.runner);
  auto updates = std::make_shared<Updates>();
  auto handle = session.generate_async(
      input, config(1), [updates](const GenerationUpdate& update) {
        (*updates)(update);
      });
  ASSERT_TRUE(updates->wait());
  handle.wait();
  EXPECT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
  EXPECT_EQ(executor.accept_calls.load(), 2);
}

#if ET_HAS_EXCEPTIONS
TEST(AcceptanceTest, ExceptionsFailTheQueryAndLeaveEngineUsable) {
  for (bool standard_exception : {false, true}) {
    AcceptanceExecutor executor;
    executor.on_accept = [standard_exception] {
      if (standard_exception) {
        throw std::runtime_error("acceptance failed");
      }
      throw 7;
    };
    executor.release_initialize();
    Fixture fixture(executor);
    auto input = std::make_shared<AcceptanceInput>();
    std::weak_ptr<const PreparedInput> retained = input;
    auto future = fixture.runner.accepts_async(std::move(input));
    ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
    EXPECT_EQ(future.get(), AcceptanceResult{AcceptanceError::Failed});
    EXPECT_TRUE(retained.expired());
    EXPECT_TRUE(executor.opened().empty());
    auto session = open(fixture.runner);
    auto updates = std::make_shared<Updates>();
    auto handle = generate(session, tokens(1), config(1), updates);
    ASSERT_TRUE(updates->wait());
    handle.wait();
    EXPECT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
  }
}
#endif

TEST(AcceptanceTest, ReleasesInputBeforeAcknowledgementEvenWithDroppedFuture) {
  for (bool dropped : {false, true}) {
    AcceptanceExecutor executor;
    Fixture fixture(executor);
    EXPECT_TRUE(executor.wait_for_initialize());
    std::future<AcceptanceResult> future;
    auto input = std::make_shared<AcceptanceInput>();
    std::weak_ptr<const PreparedInput> retained = input;
    input->on_destroy = [&] {
      if (!dropped) {
        EXPECT_EQ(
            future.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
      }
      // Admission takes the control lock, so destruction must run outside it.
      (void)fixture.runner.accepts_async(nullptr);
    };
    future = fixture.runner.accepts_async(std::move(input));
    if (dropped) {
      future = {};
    }
    EXPECT_FALSE(retained.expired());
    auto barrier = fixture.runner.accepts_async(nullptr);
    executor.release_initialize();
    ASSERT_EQ(barrier.wait_for(kTimeout), std::future_status::ready);
    const auto barrier_result = barrier.get();
    ASSERT_TRUE(std::holds_alternative<bool>(barrier_result));
    EXPECT_FALSE(std::get<bool>(barrier_result));
    EXPECT_TRUE(retained.expired());
    if (!dropped) {
      ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
      const auto result = future.get();
      ASSERT_TRUE(std::holds_alternative<bool>(result));
      EXPECT_TRUE(std::get<bool>(result));
    }
    EXPECT_EQ(executor.accept_calls.load(), 1);
  }
}

TEST(AcceptanceTest, ShutdownDuringCheckDiscardsResultAndDrainsQueuedInput) {
  AcceptanceExecutor executor;
  std::promise<void> entered;
  auto checking = entered.get_future();
  std::promise<void> release;
  auto released = release.get_future();
  executor.on_accept = [&] {
    entered.set_value();
    EXPECT_EQ(released.wait_for(kTimeout), std::future_status::ready);
  };
  executor.release_initialize();
  Fixture fixture(executor);
  auto input = std::make_shared<AcceptanceInput>();
  std::weak_ptr<const PreparedInput> active_input = input;
  auto active = fixture.runner.accepts_async(std::move(input));
  EXPECT_EQ(checking.wait_for(kTimeout), std::future_status::ready);
  auto queued_input = std::make_shared<AcceptanceInput>();
  std::weak_ptr<const PreparedInput> queued_retained = queued_input;
  std::future<AcceptanceResult> queued;
  queued_input->on_destroy = [&] {
    EXPECT_EQ(
        queued.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
    auto refused = fixture.runner.accepts_async(nullptr);
    EXPECT_EQ(refused.get(), AcceptanceResult{AcceptanceError::Unavailable});
  };
  queued = fixture.runner.accepts_async(std::move(queued_input));
  std::thread stopping([&] { fixture.runner.shutdown(); });
  bool stopped_admission = false;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (std::chrono::steady_clock::now() < deadline) {
    auto probe = fixture.runner.accepts_async(nullptr);
    if (probe.wait_for(std::chrono::milliseconds(1)) ==
        std::future_status::ready) {
      stopped_admission =
          probe.get() == AcceptanceResult{AcceptanceError::Unavailable};
      break;
    }
  }
  release.set_value();
  stopping.join();
  EXPECT_TRUE(stopped_admission);
  ASSERT_EQ(active.wait_for(kTimeout), std::future_status::ready);
  ASSERT_EQ(queued.wait_for(kTimeout), std::future_status::ready);
  EXPECT_EQ(active.get(), AcceptanceResult{AcceptanceError::Unavailable});
  EXPECT_EQ(queued.get(), AcceptanceResult{AcceptanceError::Unavailable});
  EXPECT_TRUE(active_input.expired());
  EXPECT_TRUE(queued_retained.expired());
  EXPECT_EQ(executor.accept_calls.load(), 1);
  EXPECT_TRUE(executor.opened().empty());
}

TEST(AcceptanceTest, ShutdownDuringInputReleaseWinsBeforePublication) {
  AcceptanceExecutor executor;
  Fixture fixture(executor);
  EXPECT_TRUE(executor.wait_for_initialize());
  auto input = std::make_shared<AcceptanceInput>();
  input->on_destroy = [&] { fixture.runner.shutdown(); };
  auto future = fixture.runner.accepts_async(std::move(input));
  executor.release_initialize();
  ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
  EXPECT_EQ(future.get(), AcceptanceResult{AcceptanceError::Unavailable});
  EXPECT_EQ(executor.accept_calls.load(), 1);
  fixture.runner.shutdown();

  auto refused_input = std::make_shared<AcceptanceInput>();
  std::weak_ptr<const PreparedInput> retained = refused_input;
  refused_input->on_destroy = [&] {
    auto nested = fixture.runner.accepts_async(nullptr);
    EXPECT_EQ(nested.get(), AcceptanceResult{AcceptanceError::Unavailable});
  };
  auto refused = fixture.runner.accepts_async(std::move(refused_input));
  ASSERT_EQ(
      refused.wait_for(std::chrono::seconds(0)), std::future_status::ready);
  EXPECT_EQ(refused.get(), AcceptanceResult{AcceptanceError::Unavailable});
  EXPECT_TRUE(retained.expired());
  EXPECT_EQ(executor.accept_calls.load(), 1);
}

TEST_P(InitializeStateTest, PendingSettlesQueuedOpensAndRetainsResult) {
  GatedInitializeExecutor executor(GetParam());
  Fixture fixture(executor);
  // Keep assertions nonfatal until the gate is released so teardown can join.
  EXPECT_TRUE(executor.wait_for_initialize());
  EXPECT_EQ(
      fixture.runner.initialization_state(), InitializationState::Pending);

  std::vector<std::future<std::optional<Session>>> opens;
  for (int i = 0; i < 4; ++i) {
    opens.push_back(fixture.runner.open_session_async());
    EXPECT_EQ(
        opens.back().wait_for(std::chrono::seconds(0)),
        std::future_status::timeout);
  }
  EXPECT_TRUE(executor.opened().empty());
  EXPECT_EQ(
      fixture.runner.initialization_state(), InitializationState::Pending);
  executor.release_initialize();

  const bool succeeds = GetParam() == InitializeOutcome::Success;
  const auto expected =
      succeeds ? InitializationState::Ready : InitializationState::Failed;
  for (auto& opened : opens) {
    ASSERT_EQ(opened.wait_for(kTimeout), std::future_status::ready);
    auto session = opened.get();
    EXPECT_EQ(session.has_value(), succeeds);
    EXPECT_EQ(fixture.runner.initialization_state(), expected);
    if (session) {
      EXPECT_TRUE(session->valid());
    }
  }
  if (!succeeds) {
    auto refused = fixture.runner.open_session_async();
    ASSERT_EQ(
        refused.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    EXPECT_FALSE(refused.get());
  }

  fixture.runner.shutdown();
  EXPECT_EQ(fixture.runner.initialization_state(), expected);
  fixture.runner.shutdown();
  EXPECT_EQ(fixture.runner.initialization_state(), expected);
  auto refused = fixture.runner.open_session_async();
  ASSERT_EQ(
      refused.wait_for(std::chrono::seconds(0)), std::future_status::ready);
  EXPECT_FALSE(refused.get());
  EXPECT_EQ(executor.initialize_calls(), 1);
  EXPECT_FALSE(executor.called_before_initialize());
  EXPECT_EQ(executor.opened().size(), succeeds ? 4u : 0u);
  EXPECT_EQ(executor.closed().size(), executor.opened().size());
  EXPECT_EQ(executor.open_count(), 0);
  EXPECT_EQ(fixture.runner.metrics().steps, 0u);
}

TEST_P(
    InitializeStateTest,
    ShutdownWhilePendingStillRetainsInitializationResult) {
  AcceptanceExecutor executor(GetParam());
  Fixture fixture(executor);
  EXPECT_TRUE(executor.wait_for_initialize());
  auto input = std::make_shared<AcceptanceInput>();
  std::weak_ptr<const PreparedInput> retained = input;
  auto acceptance = fixture.runner.accepts_async(std::move(input));
  EXPECT_EQ(
      acceptance.wait_for(std::chrono::seconds(0)),
      std::future_status::timeout);
  std::vector<std::future<std::optional<Session>>> opens;
  opens.push_back(fixture.runner.open_session_async());
  EXPECT_EQ(
      opens.back().wait_for(std::chrono::seconds(0)),
      std::future_status::timeout);

  std::thread stopping([&] { fixture.runner.shutdown(); });
  bool stopped_admission = false;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (std::chrono::steady_clock::now() < deadline) {
    auto probe = fixture.runner.open_session_async();
    if (probe.wait_for(std::chrono::milliseconds(1)) ==
        std::future_status::ready) {
      stopped_admission = !probe.get();
      break;
    }
    opens.push_back(std::move(probe));
  }
  EXPECT_TRUE(stopped_admission);
  EXPECT_EQ(
      fixture.runner.initialization_state(), InitializationState::Pending);
  executor.release_initialize();
  stopping.join();

  ASSERT_EQ(acceptance.wait_for(kTimeout), std::future_status::ready);
  EXPECT_EQ(acceptance.get(), AcceptanceResult{AcceptanceError::Unavailable});
  EXPECT_TRUE(retained.expired());
  EXPECT_EQ(executor.accept_calls.load(), 0);
  for (auto& opened : opens) {
    ASSERT_EQ(opened.wait_for(kTimeout), std::future_status::ready);
    EXPECT_FALSE(opened.get());
  }
  EXPECT_EQ(
      fixture.runner.initialization_state(),
      GetParam() == InitializeOutcome::Success ? InitializationState::Ready
                                               : InitializationState::Failed);
  EXPECT_EQ(executor.initialize_calls(), 1);
  EXPECT_TRUE(executor.opened().empty());
  EXPECT_EQ(fixture.runner.metrics().steps, 0u);
}

INSTANTIATE_TEST_SUITE_P(
    InitializeTest,
    InitializeStateTest,
    ::testing::Values(
        InitializeOutcome::Success,
#if ET_HAS_EXCEPTIONS
        InitializeOutcome::Exception,
        InitializeOutcome::NonStandardException,
#endif
        InitializeOutcome::Failure),
    [](const ::testing::TestParamInfo<InitializeOutcome>& info) {
      switch (info.param) {
        case InitializeOutcome::Success:
          return "Success";
        case InitializeOutcome::Failure:
          return "Failure";
#if ET_HAS_EXCEPTIONS
        case InitializeOutcome::Exception:
          return "Exception";
        case InitializeOutcome::NonStandardException:
          return "NonStandardException";
#endif
      }
      return "Unknown";
    });

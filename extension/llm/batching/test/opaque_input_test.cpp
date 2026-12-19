/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/batching/runner.h>
#include <executorch/extension/llm/batching/test/fake_executor.h>

#include <gtest/gtest.h>
#include <cstdlib>
#include <future>
#include <limits>
#include <string>
#include <thread>

namespace executorch::extension::llm::batching {
namespace {
constexpr std::chrono::seconds kTimeout{5};

struct Payload final : PreparedInput {
  inline static char kKind = 0;

  explicit Payload(std::vector<Token> rows = {11, 7, 7, 7, 22})
      : values(std::make_shared<const std::vector<Token>>(std::move(rows))),
        count(values->size()) {}
  TokenInputPtr values;
  std::size_t count;
  std::size_t offset = 0;
  std::optional<Token> initial_detokenization_token() const override {
    return values->back();
  }
  PreparedInputPtr suffix(std::size_t start) const override {
    if (start >= size()) {
      return nullptr;
    }
    auto view = std::make_shared<Payload>(*this);
    view->offset += start;
    view->count -= start;
    return view;
  }
  const void* kind() const override {
    return &kKind;
  }
  std::size_t size() const override {
    return count;
  }
};

struct WrongPayload final : PreparedInput {
  inline static char kKind = 0;

  const void* kind() const override {
    return &kKind;
  }
  std::size_t size() const override {
    return 1;
  }
  PreparedInputPtr suffix(std::size_t start) const override {
    return start == 0 ? std::make_shared<WrongPayload>() : nullptr;
  }
};

// Reuse the text fake's sessions, sampling, gates and predictions. Only this
// adapter understands its opaque backing; recordings do not keep it alive.
struct RecordingExecutor : testing::FakeExecutor {
  std::vector<Input> slices;
  std::vector<std::vector<Token>> values;
  std::vector<std::weak_ptr<const void>> consumed;

  bool accepts(const PreparedInput& input) const override {
    return input.kind() == &Payload::kKind;
  }

  bool execute(const BatchInput& batch, BatchOutput& out) override {
    BatchInput raw = batch;
    for (std::size_t i = 0; i < batch.inputs.size(); ++i) {
      const auto& input = batch.inputs[i];
      auto& translated = raw.inputs[i];
      if (const auto* prepared =
              std::get_if<PreparedInputPtr>(&input.payload)) {
        if (!accepts(**prepared)) {
          ADD_FAILURE() << "unsupported input reached execute";
          return false;
        }
        const auto& view = static_cast<const Payload&>(**prepared);
        const auto& rows = *view.values;
        if (input.offset > rows.size() ||
            input.size > rows.size() - input.offset) {
          return false;
        }
        translated.payload = view.values;
        translated.offset += view.offset;
        translated.position -= static_cast<Position>(view.offset);
      }
      slices.push_back(input);
      std::visit([](auto& owner) { owner.reset(); }, slices.back().payload);
      std::visit(
          [&](const auto& owner) { consumed.emplace_back(owner); },
          input.payload);
      const auto& tokens = *std::get<TokenInputPtr>(translated.payload);
      values.emplace_back(
          tokens.begin() + translated.offset,
          tokens.begin() + translated.offset + input.size);
    }
    return FakeExecutor::execute(raw, out);
  }
};

// The Runner asks for the chunk size on the engine thread while it builds
// tasks, outside its lock, so before_chunking may reenter the Runner.
struct SchedulerHooks {
  std::function<void()> before_chunking;
  bool reject = false;
};

struct HookScheduler final : Scheduler {
  explicit HookScheduler(SchedulerHooks& source) : hooks(source) {}
  SchedulerHooks& hooks;
  std::unique_ptr<DecodeFirstScheduler> inner =
      DecodeFirstScheduler::create(3, 1, 2);

  bool submit(std::vector<Task> tasks) override {
    if (hooks.reject) {
      return false;
    }
    return inner->submit(std::move(tasks));
  }
  bool has_work() const override {
    return inner->has_work();
  }
  std::vector<Task> get_work() override {
    return inner->get_work();
  }
  std::vector<Task> cancel(SessionId sid) override {
    return inner->cancel(sid);
  }
  std::vector<Task> clear() override {
    return inner->clear();
  }
  std::size_t max_prefill_chunk_size() const override {
    if (hooks.before_chunking) {
      hooks.before_chunking();
    }
    return inner->max_prefill_chunk_size();
  }
};

struct Harness {
  RecordingExecutor executor;
  SchedulerHooks hooks;
  Runner runner{executor, std::make_unique<HookScheduler>(hooks)};
  ~Harness() {
    executor.release();
    runner.shutdown();
  }
  Session session() {
    auto future = runner.open_session_async();
    if (future.wait_for(kTimeout) != std::future_status::ready) {
      ADD_FAILURE() << "open_session_async did not settle";
      return Session{};
    }
    auto result = future.get();
    EXPECT_TRUE(result);
    return result ? std::move(*result) : Session{};
  }
  // While a step is held, only a stopping Runner answers admission inline.
  bool wait_for_stopping() {
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    while (std::chrono::steady_clock::now() < deadline) {
      auto probe = runner.accepts_async(nullptr);
      if (probe.wait_for(std::chrono::milliseconds(1)) ==
          std::future_status::ready) {
        return probe.get() == AcceptanceResult{AcceptanceError::Unavailable};
      }
    }
    return false;
  }
};

GenConfig config(int tokens = 1) {
  GenConfig result;
  result.max_new_tokens = tokens;
  return result;
}

// Turns a deadlock into a failure instead of a hung test binary.
struct Watchdog {
  std::promise<void> finished;
  std::thread thread{[done = finished.get_future()]() mutable {
    if (done.wait_for(kTimeout * 6) != std::future_status::ready) {
      ADD_FAILURE() << "test or teardown deadlocked";
      std::abort();
    }
  }};

  ~Watchdog() {
    finished.set_value();
    thread.join();
  }
};

TEST(OpaqueInputTest, DetokenizationSeedDefaultsToAbsent) {
  const WrongPayload input;
  EXPECT_EQ(input.initial_detokenization_token(), std::nullopt);
  EXPECT_EQ(input.suffix(0)->initial_detokenization_token(), std::nullopt);
}

TEST(OpaqueInputTest, WarmOpaqueChunksAndOrdinaryRawText) {
  for (bool chunked : {false, true}) {
    SCOPED_TRACE(chunked);
    Harness h;
    auto session = h.session();
    std::vector<Token> cold_output;
    std::vector<Token> warm_output;
    auto cold = session.generate_async(
        GenerationInput{std::vector<Token>{1}},
        config(),
        [&](const GenerationUpdate& update) { cold_output = update.tokens; });
    cold.wait();
    auto warm = session.generate_async(
        std::vector<Token>{2}, config(), [&](const GenerationUpdate& update) {
          warm_output = update.tokens;
        });
    warm.wait();
    PreparedInputPtr opaque = std::make_shared<Payload>(
        chunked ? std::vector<Token>{11, 7, 7, 7, 22}
                : std::vector<Token>{11, 22});
    auto generation = session.generate_async(std::move(opaque), config(), {});
    generation.wait();
    h.runner.shutdown();
    EXPECT_EQ(cold.finish_reason(), FinishReason::NewTokenLimit);
    EXPECT_EQ(warm.finish_reason(), FinishReason::NewTokenLimit);
    EXPECT_EQ(generation.finish_reason(), FinishReason::NewTokenLimit);
    ASSERT_EQ(cold_output.size(), 1u);
    ASSERT_EQ(warm_output.size(), 1u);
    std::vector<std::vector<Token>> expected{
        {1}, {cold_output[0], 2}, {warm_output[0]}};
    if (chunked) {
      expected.insert(expected.end(), {{11, 7}, {7, 7}, {22}});
    } else {
      expected.push_back({11, 22});
    }
    EXPECT_EQ(h.executor.values, expected);
    // The pending raw token shares the first opaque batch. The longer backing
    // needs another batch for its remaining chunks.
    EXPECT_EQ(
        h.executor.batch_sizes(),
        chunked ? (std::vector<int>{1, 1, 2, 2}) : (std::vector<int>{1, 1, 2}));
    ASSERT_EQ(h.executor.slices.size(), expected.size());
    Position next = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const auto& slice = h.executor.slices[i];
      EXPECT_EQ(slice.sid, h.executor.slices.front().sid);
      EXPECT_EQ(
          std::holds_alternative<PreparedInputPtr>(slice.payload), i >= 3);
      EXPECT_EQ(slice.offset, i >= 3 ? 2 * (i - 3) : 0u);
      EXPECT_EQ(slice.position, i >= 3 ? 4 : (i == 2 ? 3 : i));
      EXPECT_EQ(slice.size, expected[i].size());
      EXPECT_EQ(slice.position + static_cast<Position>(slice.offset), next);
      EXPECT_EQ(slice.produce_output, i < 2 || i + 1 == expected.size());
      next += static_cast<Position>(slice.size);
    }
    EXPECT_EQ(session.position(), chunked ? 9 : 6);
    EXPECT_EQ(generation.metrics().n_prompt_tokens, chunked ? 5 : 2);
    EXPECT_EQ(generation.metrics().n_prefilled_tokens, chunked ? 6 : 3);
  }
}

TEST(OpaqueInputTest, BreakpointsFencePendingTokenAndOpaqueSuffix) {
  for (bool cancel : {false, true}) {
    SCOPED_TRACE(cancel);
    Harness h;
    auto session = h.session();
    std::vector<Token> first_output;
    session
        .generate_async(
            std::vector<Token>{1},
            config(),
            [&](const GenerationUpdate& update) {
              first_output = update.tokens;
            })
        .wait();
    ASSERT_EQ(first_output.size(), 1u);
    auto full = std::make_shared<Payload>();
    auto view = full->suffix(1);
    std::weak_ptr<const PreparedInput> owner = view;
    full.reset();
    auto options = config();
    options.prefill_breakpoints = {2, 3, 6};
    std::vector<Position> observed;
    auto handle = session.generate_async(
        std::move(view), options, {}, {}, [&](Position position) {
          observed.push_back(position);
          if (cancel && position == 3) {
            session = Session{};
          }
        });
    handle.wait();
    h.runner.shutdown();
    EXPECT_EQ(
        handle.finish_reason(),
        cancel ? FinishReason::Cancelled : FinishReason::NewTokenLimit);
    EXPECT_EQ(
        observed,
        cancel ? (std::vector<Position>{2, 3})
               : (std::vector<Position>{2, 3, 6}));
    std::vector<std::vector<Token>> expected{{1}, {first_output[0]}, {7}};
    if (!cancel) {
      expected.insert(expected.end(), {{7, 7}, {22}});
    }
    EXPECT_EQ(h.executor.values, expected);
    ASSERT_EQ(h.executor.slices.size(), expected.size());
    Position next = 0;
    for (const auto& slice : h.executor.slices) {
      EXPECT_EQ(slice.position + slice.offset, next);
      next += slice.size;
    }
    EXPECT_EQ(next, cancel ? 3 : 6);
    EXPECT_TRUE(owner.expired());
  }
}

// Serving marks a request done from on_settled, and GenerationHandle::wait()
// can return as soon as the outcome is published, so every way a generation
// ends must release the input before publication. The final on_update runs
// just before publication and on_settled just after it.
TEST(OpaqueInputTest, InputReleasedBeforeOnSettled) {
  for (const std::string end :
       {"finish",
        "execute fails",
        "cancel in execute",
        "cancel in one batch",
        "stop in execute",
        "close at breakpoint",
        "stop at breakpoint",
        "stop before submit",
        "scheduler rejects",
        "executor rejects",
        "destructor stops runner",
        "default session",
        "closed session"}) {
    SCOPED_TRACE(end);
    Watchdog watchdog;
    Harness h;
    auto session = h.session();
    const bool at_breakpoint =
        end == "close at breakpoint" || end == "stop at breakpoint";
    const bool in_execute = end == "cancel in execute" ||
        end == "cancel in one batch" || end == "stop in execute";
    // Admission takes the Runner lock, so a release under that lock deadlocks.
    const auto reenter = [&](const PreparedInput* backing) {
      delete backing;
      if (end == "destructor stops runner") {
        h.runner.shutdown();
      } else {
        (void)h.runner.accepts_async(nullptr);
      }
    };
    PreparedInputPtr input;
    if (end == "executor rejects") {
      input = PreparedInputPtr(new WrongPayload(), reenter);
    } else if (
        at_breakpoint || end == "cancel in execute" ||
        end == "stop in execute") {
      // 5 tokens leave later chunks staged or queued.
      input = PreparedInputPtr(new Payload(), reenter);
    } else if (end == "cancel in one batch") {
      // 3 tokens make 2 chunks that share one batch.
      input =
          PreparedInputPtr(new Payload(std::vector<Token>{11, 7, 22}), reenter);
    } else {
      input =
          PreparedInputPtr(new Payload(std::vector<Token>{11, 22}), reenter);
    }
    std::weak_ptr<const PreparedInput> owner = input;
    auto options = config();
    if (at_breakpoint) {
      options.prefill_breakpoints = {2};
    }
    if (end == "execute fails") {
      h.executor.fail_batches_from = 0;
    } else if (in_execute) {
      h.executor.hold();
    } else if (end == "stop before submit") {
      h.hooks.before_chunking = [&] { h.runner.shutdown(); };
    } else if (end == "scheduler rejects") {
      h.hooks.reject = true;
    } else if (end == "default session") {
      session = Session{};
    } else if (end == "closed session") {
      h.runner.shutdown();
    }
    bool released_by_final_update = false;
    std::promise<bool> released;
    auto settled = released.get_future();
    std::vector<Position> observed;
    auto handle = session.generate_async(
        std::move(input),
        options,
        [&](const GenerationUpdate& update) {
          if (update.finish_reason) {
            released_by_final_update = owner.expired();
          }
        },
        [&] { released.set_value(owner.expired()); },
        [&](Position position) {
          observed.push_back(position);
          if (end == "close at breakpoint") {
            session = Session{};
          } else if (end == "stop at breakpoint") {
            h.runner.shutdown();
          }
        });
    if (in_execute) {
      const auto deadline = std::chrono::steady_clock::now() + kTimeout;
      while (!h.executor.in_execute() &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      EXPECT_TRUE(h.executor.in_execute());
      if (end == "stop in execute") {
        std::thread stopping([&] { h.runner.shutdown(); });
        EXPECT_TRUE(h.wait_for_stopping());
        h.executor.release();
        stopping.join();
      } else {
        handle.cancel();
        h.executor.release();
      }
    }
    // The callbacks reference locals, so stop the engine before reading them.
    EXPECT_EQ(settled.wait_for(kTimeout), std::future_status::ready);
    h.runner.shutdown();
    FinishReason expected = FinishReason::Cancelled;
    if (end == "finish") {
      expected = FinishReason::NewTokenLimit;
    } else if (
        end == "execute fails" || end == "scheduler rejects" ||
        end == "executor rejects" || end == "default session") {
      expected = FinishReason::Failed;
    }
    EXPECT_EQ(handle.finish_reason(), expected);
    EXPECT_EQ(handle.metrics().n_generated_tokens, end == "finish" ? 1 : 0);
    EXPECT_EQ(
        observed,
        at_breakpoint ? std::vector<Position>{2} : std::vector<Position>{});
    if (end == "cancel in one batch") {
      EXPECT_EQ(h.executor.batch_sizes(), std::vector<int>{2});
    } else if (end == "stop in execute") {
      // The later chunks were still queued when shutdown ended the generation.
      EXPECT_EQ(h.executor.batch_sizes(), std::vector<int>{1});
    }
    EXPECT_TRUE(released_by_final_update);
    if (settled.wait_for(std::chrono::seconds(0)) ==
        std::future_status::ready) {
      EXPECT_TRUE(settled.get());
    }
  }
}

// Other release tests run one session per batch and miss a late release there.
TEST(OpaqueInputTest, SharedBatchReleasesInputBeforeOnSettled) {
  Watchdog watchdog;
  Harness h;
  auto decoding = h.session();
  auto prefilling = h.session();
  h.executor.hold();
  decoding.generate_async(std::vector<Token>{1}, config(2), {});
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!h.executor.in_execute() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_TRUE(h.executor.in_execute());
  PreparedInputPtr input(
      new Payload(std::vector<Token>{11, 22}),
      [&](const PreparedInput* backing) {
        delete backing;
        (void)h.runner.accepts_async(nullptr);
      });
  std::weak_ptr<const PreparedInput> owner = input;
  bool released_by_final_update = false;
  std::promise<bool> released;
  auto settled = released.get_future();
  auto second = prefilling.generate_async(
      std::move(input),
      config(),
      [&](const GenerationUpdate& update) {
        if (update.finish_reason) {
          released_by_final_update = owner.expired();
        }
      },
      [&] { released.set_value(owner.expired()); });
  h.executor.release();
  EXPECT_EQ(settled.wait_for(kTimeout), std::future_status::ready);
  h.runner.shutdown();
  // The other session's decode shares the second batch with this prefill.
  EXPECT_EQ(h.executor.batch_sizes(), (std::vector<int>{1, 2}));
  EXPECT_EQ(second.finish_reason(), FinishReason::NewTokenLimit);
  EXPECT_TRUE(released_by_final_update);
  if (settled.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    EXPECT_TRUE(settled.get());
  }
}

// While shutdown waits for a step to finish, a Session that is still open
// rejects a new generation on the caller's thread.
TEST(OpaqueInputTest, RejectionWhileStoppingReleasesInputOnCallerThread) {
  Watchdog watchdog;
  Harness h;
  auto blocked = h.session();
  auto target = h.session();
  h.executor.hold();
  blocked.generate_async(std::vector<Token>{1}, config(), {});
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!h.executor.in_execute() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_TRUE(h.executor.in_execute());
  std::thread stopping([&] { h.runner.shutdown(); });
  EXPECT_TRUE(h.wait_for_stopping());
  EXPECT_TRUE(target.valid());
  PreparedInputPtr input(new Payload(), [&](const PreparedInput* backing) {
    delete backing;
    (void)h.runner.accepts_async(nullptr);
  });
  std::weak_ptr<const PreparedInput> owner = input;
  const auto caller = std::this_thread::get_id();
  bool released_by_final_update = false;
  bool released_by_settled = false;
  bool callbacks_on_caller = true;
  auto rejected = target.generate_async(
      std::move(input),
      config(),
      [&](const GenerationUpdate& update) {
        EXPECT_TRUE(update.finish_reason.has_value());
        released_by_final_update = owner.expired();
        callbacks_on_caller &= std::this_thread::get_id() == caller;
      },
      [&] {
        released_by_settled = owner.expired();
        callbacks_on_caller &= std::this_thread::get_id() == caller;
      });
  EXPECT_TRUE(rejected.done());
  EXPECT_EQ(rejected.finish_reason(), FinishReason::Cancelled);
  EXPECT_TRUE(callbacks_on_caller);
  EXPECT_TRUE(released_by_final_update);
  EXPECT_TRUE(released_by_settled);
  h.executor.release();
  stopping.join();
}

#if ET_HAS_EXCEPTIONS
// A throwing non-final on_update fails the generation without another update,
// so only on_settled can check the input.
TEST(OpaqueInputTest, ThrowingUpdateReleasesInputBeforeOnSettled) {
  Watchdog watchdog;
  Harness h;
  auto session = h.session();
  PreparedInputPtr input(new Payload(), [&](const PreparedInput* backing) {
    delete backing;
    (void)h.runner.accepts_async(nullptr);
  });
  std::weak_ptr<const PreparedInput> owner = input;
  std::promise<bool> released;
  auto settled = released.get_future();
  auto handle = session.generate_async(
      std::move(input),
      config(2),
      [](const GenerationUpdate&) { throw 7; },
      [&] { released.set_value(owner.expired()); });
  EXPECT_EQ(settled.wait_for(kTimeout), std::future_status::ready);
  h.runner.shutdown();
  EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
  if (settled.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    EXPECT_TRUE(settled.get());
  }
}
#endif

// Destroying staged input delays the outcome, so the end time includes it.
TEST(OpaqueInputTest, EndTimeIncludesStagedInputRelease) {
  Harness h;
  auto session = h.session();
  MetricsTime destroyed{};
  PreparedInputPtr input(new Payload(), [&](const PreparedInput* backing) {
    delete backing;
    destroyed = MetricsClock::now();
  });
  auto options = config();
  options.prefill_breakpoints = {2};
  auto handle =
      session.generate_async(std::move(input), options, {}, {}, [&](Position) {
        session = Session{};
      });
  handle.wait();
  h.runner.shutdown();
  EXPECT_EQ(handle.finish_reason(), FinishReason::Cancelled);
  EXPECT_TRUE(stamped(destroyed));
  EXPECT_TRUE(destroyed <= handle.metrics().t_end);
}

TEST(OpaqueInputTest, SuffixSharesBackingAndUsesViewRelativeOffsets) {
  Harness h;
  auto session = h.session();
  auto full = std::make_shared<Payload>();
  const auto view = full->suffix(2);
  ASSERT_TRUE(view);
  EXPECT_EQ(view->kind(), full->kind());
  EXPECT_EQ(
      view->initial_detokenization_token(),
      full->initial_detokenization_token());
  EXPECT_EQ(static_cast<const Payload&>(*view).values, full->values);
  EXPECT_FALSE(full->suffix(full->size()));
  EXPECT_FALSE(full->suffix(std::numeric_limits<std::size_t>::max()));
  full.reset();
  auto handle = session.generate_async(view, config(), {});
  handle.wait();
  h.runner.shutdown();
  EXPECT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
  EXPECT_EQ(h.executor.values, (std::vector<std::vector<Token>>{{7, 7}, {22}}));
  ASSERT_EQ(h.executor.slices.size(), 2u);
  EXPECT_EQ(h.executor.slices[0].offset, 0u);
  EXPECT_EQ(h.executor.slices[1].offset, 2u);
  EXPECT_EQ(session.position(), 3);
}

TEST(OpaqueInputTest, SharedOpaqueChunksKeepOwnershipAndUseRawFeedback) {
  Harness h;
  auto session = h.session();
  PreparedInputPtr opaque = std::make_shared<Payload>();
  std::weak_ptr<const PreparedInput> owner = opaque;
  std::vector<Token> output;
  auto handle = session.generate_async(
      std::move(opaque), config(2), [&](const GenerationUpdate& update) {
        output.insert(output.end(), update.tokens.begin(), update.tokens.end());
      });
  handle.wait();
  h.runner.shutdown();
  EXPECT_EQ(handle.finish_reason(), FinishReason::NewTokenLimit);
  ASSERT_EQ(output.size(), 2u);
  EXPECT_EQ(
      h.executor.values,
      (std::vector<std::vector<Token>>{{11, 7}, {7, 7}, {22}, {output[0]}}));
  EXPECT_EQ(h.executor.batch_sizes(), (std::vector<int>{1, 2, 1}));
  ASSERT_EQ(h.executor.slices.size(), 4u);
  ASSERT_EQ(h.executor.consumed.size(), 4u);
  for (std::size_t i = 0; i < 3; ++i) {
    const auto& slice = h.executor.slices[i];
    EXPECT_TRUE(std::holds_alternative<PreparedInputPtr>(slice.payload));
    EXPECT_EQ(slice.position, 0);
    EXPECT_EQ(slice.offset, 2 * i);
    EXPECT_EQ(slice.produce_output, i == 2);
    // Compare control blocks even when only weak owners remain.
    EXPECT_FALSE(h.executor.consumed[i].owner_before(owner));
    EXPECT_FALSE(owner.owner_before(h.executor.consumed[i]));
  }
  const auto& feedback = h.executor.slices.back();
  EXPECT_TRUE(std::holds_alternative<TokenInputPtr>(feedback.payload));
  EXPECT_EQ(feedback.position, 5);
  EXPECT_EQ(feedback.offset, 0u);
  EXPECT_TRUE(feedback.produce_output);
  EXPECT_EQ(session.position(), 6);
  EXPECT_EQ(handle.metrics().n_prefilled_tokens, 5);
  EXPECT_EQ(handle.metrics().n_prefill_steps, 2);
  EXPECT_EQ(handle.metrics().n_decode_steps, 1);
}

TEST(OpaqueInputTest, DefaultExecutorRejectsOpaqueWithoutPoisoningSession) {
  testing::FakeExecutor executor;
  Runner runner{executor, DecodeFirstScheduler::create(3, 1, 2)};
  auto future = runner.open_session_async();
  ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
  auto session = future.get();
  ASSERT_TRUE(session);

  auto rejected = session->generate_async(
      PreparedInputPtr{std::make_shared<Payload>()}, config(), {});
  rejected.wait();
  EXPECT_EQ(rejected.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(session->position(), 0);
  EXPECT_TRUE(executor.seen().empty());
  EXPECT_FALSE(executor.has_sampling_state(executor.opened().front()));

  auto raw = session->generate_async(std::vector<Token>{1}, config(), {});
  raw.wait();
  runner.shutdown();
  EXPECT_EQ(raw.finish_reason(), FinishReason::NewTokenLimit);
  EXPECT_EQ(session->position(), 1);
}

TEST(OpaqueInputTest, WrongKindDoesNotFailConcurrentRawGeneration) {
  Harness h;
  auto raw_session = h.session();
  auto bad_session = h.session();
  ASSERT_TRUE(raw_session.valid());
  ASSERT_TRUE(bad_session.valid());
  const auto raw_sid = h.executor.opened().front();

  h.executor.hold();
  auto raw =
      raw_session.generate_async(std::vector<Token>{1, 2}, config(2), {});
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!h.executor.in_execute() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  ASSERT_TRUE(h.executor.in_execute());
  EXPECT_FALSE(raw.done());
  auto rejected = bad_session.generate_async(
      PreparedInputPtr{std::make_shared<WrongPayload>()}, config(), {});
  h.executor.release();
  rejected.wait();
  raw.wait();
  h.runner.shutdown();

  EXPECT_EQ(rejected.finish_reason(), FinishReason::Failed);
  EXPECT_EQ(bad_session.position(), 0);
  EXPECT_EQ(raw.finish_reason(), FinishReason::NewTokenLimit);
  EXPECT_EQ(raw.metrics().n_generated_tokens, 2);
  EXPECT_EQ(raw_session.position(), 3);
  EXPECT_EQ(h.executor.batch_sizes(), (std::vector<int>{1, 1}));
  ASSERT_EQ(h.executor.slices.size(), 2u);
  for (const auto& slice : h.executor.slices) {
    EXPECT_EQ(slice.sid, raw_sid);
    EXPECT_TRUE(std::holds_alternative<TokenInputPtr>(slice.payload));
  }
}

TEST(OpaqueInputTest, InvalidOpaqueMetadata) {
  auto empty = std::make_shared<Payload>(std::vector<Token>{});
  auto oversized = std::make_shared<Payload>();
  oversized->count = std::size_t{1} + std::numeric_limits<Position>::max();
  for (PreparedInputPtr input :
       {PreparedInputPtr{},
        PreparedInputPtr{empty},
        PreparedInputPtr{oversized}}) {
    SCOPED_TRACE(input ? std::to_string(input->size()) : "null");
    // This executor accepts Payload, so rejection must be due to its metadata.
    RecordingExecutor executor;
    Runner runner{executor, DecodeFirstScheduler::create(3, 1, 2)};
    auto future = runner.open_session_async();
    ASSERT_EQ(future.wait_for(kTimeout), std::future_status::ready);
    auto session = future.get();
    ASSERT_TRUE(session);
    auto handle = session->generate_async(std::move(input), config(), {});
    handle.wait();
    runner.shutdown();
    EXPECT_EQ(handle.finish_reason(), FinishReason::Failed);
    EXPECT_EQ(session->position(), 0);
    EXPECT_TRUE(executor.batch_sizes().empty());
    EXPECT_TRUE(executor.seen().empty());
  }
}
} // namespace
} // namespace executorch::extension::llm::batching

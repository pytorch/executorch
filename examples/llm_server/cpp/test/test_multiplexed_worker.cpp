/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Cppcheck's default model cannot expand GoogleTest registration macros.
// The CMake test target checks their C++ syntax and executes the tests.

// cppcheck-suppress-file syntaxError

#include <executorch/examples/llm_server/cpp/multiplexed_worker.h>
#include <executorch/examples/llm_server/cpp/multiplexed_worker_test.h>

#include <poll.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <pytorch/tokenizers/tokenizer.h>

#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/batching/test/fake_executor.h>
#include <executorch/extension/llm/batching/token_constraint.h>

namespace {
namespace batching = executorch::extension::llm::batching;
namespace serving = executorch::extension::llm::serving;
using executorch::examples::llm_server::GenerationConstraintProvider;
using executorch::examples::llm_server::GenerationOutputProof;
using executorch::examples::llm_server::MultiplexedWorkerConfig;
using executorch::examples::llm_server::PreparedGenerationConstraint;
using executorch::examples::llm_server::testing::Checkpoint;
using executorch::examples::llm_server::testing::run_multiplexed_worker;
using executorch::examples::llm_server::testing::WorkerTestHooks;
using Json = nlohmann::json;
using namespace std::chrono_literals;

class Tokenizer : public tokenizers::Tokenizer {
 public:
  std::string piece = "x\n\"";
  std::function<void()> before_decode;
  tokenizers::Error load(const std::string&) override {
    return tokenizers::Error::Ok;
  }
  tokenizers::Result<std::string> decode(uint64_t, uint64_t, bool)
      const override {
    if (before_decode)
      before_decode();
    return piece;
  }
  tokenizers::Result<std::vector<uint64_t>>
  encode(const std::string& text, int8_t, int8_t) const override {
    return std::vector<uint64_t>(text.begin(), text.end());
  }
  tokenizers::Result<std::string> id_to_piece(uint64_t) const override {
    return piece;
  }
  tokenizers::Result<uint64_t> piece_to_id(const std::string&) const override {
    return uint64_t{1};
  }
};

class Executor : public batching::testing::FakeExecutor {
 public:
  bool supports_token_constraints() const override {
    return true;
  }
  std::atomic<size_t> constrained_generations{0};
  void set_sampling(
      batching::SessionId session,
      const batching::SamplingParams& params,
      std::optional<uint64_t> seed) override {
    if (params.constraint) {
      ++constrained_generations;
    }
    FakeExecutor::set_sampling(session, params, seed);
  }

  // Installed before start(); invoked only on the engine thread.
  std::function<void(std::size_t)> before_execute;

  bool execute(const batching::BatchInput& batch, batching::BatchOutput& out)
      override {
    if (before_execute)
      before_execute(++execute_count_);
    std::this_thread::sleep_for(2ms);
    return FakeExecutor::execute(batch, out);
  }

 private:
  std::size_t execute_count_ = 0;
};

class CheckpointGate {
 public:
  void signal() {
    std::lock_guard<std::mutex> lock(mutex_);
    reached_ = true;
    cv_.notify_all();
  }

  void pause() {
    signal();
    std::unique_lock<std::mutex> lock(mutex_);
    EXPECT_TRUE(cv_.wait_for(lock, 5s, [this] { return released_; }));
  }

  bool wait(std::chrono::milliseconds timeout = 5s) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [this] { return reached_; });
  }

  void release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool reached_ = false;
  bool released_ = false;
};

class ProtocolTest : public ::testing::Test {
 protected:
  void start(
      MultiplexedWorkerConfig config = {},
      std::size_t max_sessions = 4,
      std::size_t max_requests = 8,
      std::size_t max_pending_operations = 64,
      std::vector<batching::Token> default_stop_tokens = {}) {
    signal(SIGPIPE, SIG_IGN);
    ASSERT_EQ(pipe(input_), 0);
    ASSERT_EQ(pipe(output_), 0);
    serving::ServingRuntimeConfig runtime_config;
    runtime_config.max_sessions = max_sessions;
    runtime_config.max_context_length = 8192;
    runtime_config.max_requests = max_requests;
    runtime_config.max_pending_operations = max_pending_operations;
    runtime_config.max_events_per_request = 128;
    runtime_config.max_tokens_per_request = 8192;
    const Json decoded_stops = default_stop_tokens.empty() ? Json::array()
        : tokenizer_.piece.empty()                         ? Json(nullptr)
                                   : Json::array({tokenizer_.piece});
    runtime_config.default_stop_tokens = std::move(default_stop_tokens);
    runtime_ = std::make_unique<serving::ServingRuntime>(
        executor_,
        batching::DecodeFirstScheduler::create(16, 8, 8),
        tokenizer_,
        runtime_config);
    launch(config);
    auto ready = receive();
    ASSERT_TRUE(ready.value("ready", false));
    ASSERT_TRUE(ready.value("multiplexed", false));
    ASSERT_TRUE(ready.value("supports_ignore_eos", false));
    ASSERT_EQ(
        ready.value("supports_fixture_constraint", false),
        config.constraint_provider.has_value());
    ASSERT_FALSE(ready.contains("request_id"));
    ASSERT_EQ(ready.at("max_named_sessions"), max_sessions);
    ASSERT_EQ(ready.at("max_inflight_requests"), config.max_inflight_requests);
    EXPECT_EQ(ready.at("default_stop_strings"), decoded_stops);
  }

  void launch(MultiplexedWorkerConfig config) {
    result_ = std::async(std::launch::async, [&, config] {
      return run_multiplexed_worker(
          *runtime_, input_[0], output_[1], config, hooks_);
    });
  }

  // Starts a worker whose runtime never becomes ready, and returns how long
  // the worker took to exit with status 1.
  std::chrono::milliseconds exit_before_ready(
      std::chrono::milliseconds startup_timeout) {
    signal(SIGPIPE, SIG_IGN);
    EXPECT_EQ(pipe(input_), 0);
    EXPECT_EQ(pipe(output_), 0);
    serving::ServingRuntimeConfig runtime_config;
    runtime_config.max_sessions = 4;
    runtime_config.max_context_length = 8192;
    runtime_config.max_requests = 8;
    runtime_ = std::make_unique<serving::ServingRuntime>(
        executor_,
        batching::DecodeFirstScheduler::create(16, 8, 8),
        tokenizer_,
        runtime_config);
    const auto begin = std::chrono::steady_clock::now();
    MultiplexedWorkerConfig config;
    config.startup_timeout = startup_timeout;
    launch(config);
    if (result_.wait_for(10s) != std::future_status::ready) {
      // get() and teardown would wait out the startup timeout.
      ADD_FAILURE() << "the worker is still waiting for its runtime";
      std::abort();
    }
    EXPECT_EQ(result_.get(), 1);
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - begin);
  }

  std::shared_ptr<CheckpointGate> gate() {
    auto result = std::make_shared<CheckpointGate>();
    gates_.push_back(result);
    return result;
  }

  void TearDown() override {
    for (const auto& checkpoint : gates_)
      checkpoint->release();
    executor_.release();
    if (input_[1] >= 0) {
      close(input_[1]);
      input_[1] = -1;
    }
    // Unblock a stalled writer even after an assertion fails.
    if (output_[0] >= 0) {
      close(output_[0]);
      output_[0] = -1;
    }
    if (result_.valid())
      (void)result_.get();
    runtime_.reset();
    for (int fd : {input_[0], input_[1], output_[0], output_[1]})
      if (fd >= 0)
        close(fd);
    EXPECT_EQ(executor_.open_count(), 0);
    EXPECT_EQ(executor_.opened().size(), executor_.closed().size());
  }

  void send_raw(const std::string& bytes) {
    std::size_t offset = 0;
    while (offset < bytes.size()) {
      auto count =
          write(input_[1], bytes.data() + offset, bytes.size() - offset);
      ASSERT_GT(count, 0);
      offset += count;
    }
  }
  void send(Json message) {
    send_raw(message.dump() + "\n");
  }
  Json generate(uint64_t id, int count = 3) {
    return {
        {"op", "generate"},
        {"request_id", id},
        {"prompt", "hi"},
        {"max_new_tokens", count}};
  }
  Json receive() {
    std::string frame;
    auto deadline = std::chrono::steady_clock::now() + 5s;
    while (std::chrono::steady_clock::now() < deadline) {
      pollfd fd{output_[0], POLLIN, 0};
      if (poll(&fd, 1, 20) <= 0)
        continue;
      char c;
      if (read(output_[0], &c, 1) != 1)
        break;
      if (c == '\n')
        return Json::parse(frame);
      frame += c;
    }
    ADD_FAILURE() << "timed out waiting for complete JSONL record: " << frame;
    return Json::object();
  }
  bool wait_execute() {
    auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!executor_.in_execute() &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    return executor_.in_execute();
  }
  int finish() {
    close(input_[1]);
    input_[1] = -1;
    if (result_.wait_for(5s) != std::future_status::ready) {
      ADD_FAILURE() << "worker failed to stop";
      return -1;
    }
    return result_.get();
  }

  WorkerTestHooks hooks_;
  std::vector<std::shared_ptr<CheckpointGate>> gates_;
  Tokenizer tokenizer_;
  Executor executor_;
  std::unique_ptr<serving::ServingRuntime> runtime_;
  std::future<int> result_;
  int input_[2]{-1, -1}, output_[2]{-1, -1};
};

TEST_F(ProtocolTest, DeferredAdapterAcceptsImageEnvelopeOffReaderAndCancels) {
  auto preparing = gate();
  auto calls = std::make_shared<std::atomic<int>>(0);
  MultiplexedWorkerConfig config;
  config.prompt_preparer = [preparing, calls](
                               const Json& prompt,
                               const serving::PromptPreparationContext& context)
      -> serving::PromptPreparationResult {
    ++*calls;
    EXPECT_EQ(prompt.size(), 1u);
    EXPECT_EQ(prompt.at("prompt_segments").at(0).at("text"), "before");
    EXPECT_EQ(
        prompt.at("prompt_segments").at(1).at("image").at("data"),
        "inline data");
    EXPECT_EQ(prompt.at("prompt_segments").at(2).at("text"), "after");
    EXPECT_EQ(context.max_prompt_positions, 8192u);
    preparing->pause();
    EXPECT_TRUE(context.cancelled());
    return serving::PromptInput{
        {executorch::extension::llm::make_token_input({1, 2})}};
  };
  start(config, 4, 1);
  auto image = generate(1);
  image.erase("prompt");
  image["prompt_segments"] = Json::array({
      {{"text", "before"}},
      {{"image",
        {{"encoding", "base64"},
         {"mime_type", "image/png"},
         {"data", "inline data"}}}},
      {{"text", "after"}},
  });
  send(image);
  ASSERT_TRUE(preparing->wait());
  send(generate(2));
  auto rejected = receive();
  EXPECT_EQ(rejected.at("request_id"), 2);
  EXPECT_EQ(rejected.at("code"), "capacity_exhausted");
  send({{"op", "cancel"}, {"request_id", 3}, {"target_request_id", 1}});
  const auto ack = receive();
  EXPECT_EQ(ack.at("request_id"), 3);
  EXPECT_TRUE(ack.value("cancelled", false));
  EXPECT_EQ(calls->load(), 1);
  preparing->release();
  auto done = receive();
  EXPECT_EQ(done.at("request_id"), 1);
  EXPECT_TRUE(done.value("done", false));
  EXPECT_TRUE(done.value("cancelled", false));
  EXPECT_TRUE(executor_.opened().empty());
  EXPECT_EQ(finish(), 0);
}

TEST_F(
    ProtocolTest,
    DeferredAdapterReturnsPromptAndMapsErrorsWithoutPoisoningWorker) {
  MultiplexedWorkerConfig config;
  config.prompt_preparer = [](const Json& prompt,
                              const serving::PromptPreparationContext&)
      -> serving::PromptPreparationResult {
    if (prompt.contains("prompt")) {
      throw std::runtime_error("adapter failure");
    }
    return serving::PromptInput{
        {executorch::extension::llm::make_token_input({1, 2, 3})}};
  };
  start(config);
  send(generate(1));
  auto error = receive();
  EXPECT_EQ(error.at("request_id"), 1);
  EXPECT_EQ(error.at("code"), "internal");
  auto image = generate(2, 1);
  image.erase("prompt");
  image["prompt_segments"] = Json::array({{{"image", "inline data"}}});
  send(image);
  EXPECT_EQ(receive().at("token"), tokenizer_.piece);
  auto done = receive();
  EXPECT_EQ(done.at("request_id"), 2);
  EXPECT_TRUE(done.value("done", false));
  EXPECT_EQ(done.at("prompt_tokens"), 3);
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, EofCancelsDeferredPreparationAndWaitsForItsReturn) {
  auto preparing = gate();
  auto observed = gate();
  MultiplexedWorkerConfig config;
  config.prompt_preparer = [preparing, observed](
                               const Json&,
                               const serving::PromptPreparationContext& context)
      -> serving::PromptPreparationResult {
    preparing->signal();
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!context.cancelled() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    EXPECT_TRUE(context.cancelled());
    observed->pause();
    return serving::PromptInput{};
  };
  start(config);
  send(generate(1));
  ASSERT_TRUE(preparing->wait());
  send({{"op", "close"}, {"request_id", 2}, {"session_id", "absent"}});
  close(input_[1]);
  input_[1] = -1;
  ASSERT_TRUE(observed->wait());
  EXPECT_EQ(result_.wait_for(0s), std::future_status::timeout);
  observed->release();
  ASSERT_EQ(result_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(result_.get(), 0);
  std::map<uint64_t, Json> replies;
  for (int i = 0; i < 2; ++i) {
    auto reply = receive();
    replies.emplace(reply.at("request_id").get<uint64_t>(), reply);
  }
  EXPECT_TRUE(replies.at(1).value("cancelled", false));
  EXPECT_TRUE(replies.at(2).contains("error"));
  EXPECT_TRUE(executor_.opened().empty());
}

TEST_F(
    ProtocolTest,
    IndependentInputLimitIncludesNewlineAndPreservesOutputLimit) {
  MultiplexedWorkerConfig config;
  config.max_frame_bytes = 1024;
  config.max_input_frame_bytes = 4096;
  start(config);
  auto request = generate(1, 300);
  request["prompt"] = "";
  const auto overhead = request.dump().size() + 1;
  request["prompt"] = std::string(config.max_input_frame_bytes - overhead, 'x');
  send(request);
  Json terminal;
  do {
    terminal = receive();
    EXPECT_LE(terminal.dump().size() + 1, config.max_frame_bytes);
  } while (terminal.contains("token"));
  EXPECT_EQ(terminal.at("request_id"), 1);
  EXPECT_EQ(terminal.at("code"), "frame_too_large");
  request["request_id"] = 2;
  request["prompt"] = request.at("prompt").get<std::string>() + "x";
  send(request);
  ASSERT_EQ(result_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(result_.get(), 1);
}

TEST_F(ProtocolTest, InterleavedIdsAndOutOfOrderCompletion) {
  start();
  send(generate(20, 40));
  send(generate(10, 2)); // Reserved earlier, arriving later is legal.
  std::vector<uint64_t> completed;
  std::map<uint64_t, std::string> text;
  while (completed.size() != 2) {
    auto msg = receive();
    ASSERT_TRUE(msg.contains("request_id"));
    const auto id = msg.at("request_id").get<uint64_t>();
    ASSERT_TRUE(id == 20 || id == 10);
    ASSERT_FALSE(msg.contains("error")) << msg;
    if (msg.contains("token"))
      text[id] += msg.at("token").get<std::string>();
    else {
      ASSERT_TRUE(msg.value("done", false));
      EXPECT_EQ(msg.at("finish_reason"), "length");
      EXPECT_EQ(msg.at("completion_tokens"), id == 10 ? 2 : 40);
      EXPECT_TRUE(msg.contains("generated_token_ids"));
      completed.push_back(id);
    }
  }
  EXPECT_EQ(completed, (std::vector<uint64_t>{10, 20}));
  EXPECT_EQ(text[10], tokenizer_.piece + tokenizer_.piece);
  EXPECT_EQ(text[20].size(), tokenizer_.piece.size() * 40);
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, LifecycleAndTargetedCancellationWhileGenerationActive) {
  start();
  executor_.hold();
  send(generate(1, 100));
  ASSERT_TRUE(wait_execute());
  send({{"op", "close"}, {"request_id", 2}, {"session_id", "absent"}});
  auto closed = receive();
  EXPECT_EQ(closed.at("request_id"), 2);
  EXPECT_TRUE(closed.value("closed", false));
  send({{"op", "cancel"}, {"request_id", 3}, {"target_request_id", 1}});
  auto ack = receive();
  EXPECT_EQ(ack.at("request_id"), 3);
  EXPECT_TRUE(ack.value("cancelled", false));
  send(generate(6, 2));
  executor_.release();
  int completed = 0;
  while (completed != 2) {
    auto done = receive();
    if (done.contains("token"))
      continue;
    ASSERT_TRUE(done.value("done", false)) << done;
    const bool cancelled = done.at("request_id") == 1;
    EXPECT_EQ(done.value("cancelled", false), cancelled);
    EXPECT_EQ(done.at("finish_reason"), cancelled ? "stop" : "length");
    ++completed;
  }
  send({{"op", "cancel"}, {"request_id", 4}, {"target_request_id", 1}});
  EXPECT_TRUE(receive().value("cancelled", false));
  send({{"op", "cancel"}, {"request_id", 5}, {"target_request_id", 999}});
  EXPECT_TRUE(receive().value("cancelled", false));
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, BusyAndMissingSessionErrorsKeepTheirWireCodes) {
  start();
  executor_.hold();
  auto active = generate(1, 100);
  active["session_id"] = "owned";
  send(active);
  ASSERT_TRUE(wait_execute());
  auto overlap = generate(2);
  overlap["session_id"] = "owned";
  send(overlap);
  auto busy = receive();
  EXPECT_EQ(busy.at("request_id"), 2);
  EXPECT_EQ(busy.at("code"), "session_busy");
  send({{"op", "reset"}, {"request_id", 3}, {"session_id", "absent"}});
  auto missing = receive();
  EXPECT_EQ(missing.at("request_id"), 3);
  EXPECT_EQ(missing.at("code"), "session_not_found");
  send({{"op", "cancel"}, {"request_id", 4}, {"target_request_id", 1}});
  EXPECT_TRUE(receive().value("cancelled", false));
  executor_.release();
  Json done;
  do {
    done = receive();
  } while (done.contains("token"));
  EXPECT_TRUE(done.value("cancelled", false));
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, EofSettlesOutstandingGenerationAndLifecycleCommands) {
  start();
  executor_.hold();
  send(generate(1, 100));
  ASSERT_TRUE(wait_execute());
  send({{"op", "open"}, {"request_id", 2}, {"session_id", "other"}});
  send({{"op", "reset"}, {"request_id", 3}, {"session_id", "other"}});
  send({{"op", "close"}, {"request_id", 4}, {"session_id", "other"}});
  close(input_[1]);
  input_[1] = -1;
  executor_.release();
  ASSERT_EQ(result_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(result_.get(), 0);
  std::map<uint64_t, int> terminals;
  while (terminals.size() != 4) {
    const auto message = receive();
    ASSERT_TRUE(message.contains("request_id")) << message;
    if (message.contains("token"))
      continue;
    const auto id = message.at("request_id").get<uint64_t>();
    ASSERT_GE(id, 1u);
    ASSERT_LE(id, 4u);
    EXPECT_EQ(++terminals[id], 1);
    EXPECT_TRUE(
        message.contains("error") || message.value("done", false) ||
        message.value("opened", false) || message.value("reset", false) ||
        message.value("closed", false))
        << message;
  }
  EXPECT_EQ(executor_.open_count(), 0);
}

TEST_F(ProtocolTest, IncompleteUtf8IsReplacedWithoutFailingOtherRequests) {
  tokenizer_.piece = "\xE2";
  start();
  send(generate(1, 1));
  send(generate(2, 1));
  std::map<uint64_t, std::string> text;
  int completed = 0;
  while (completed != 2) {
    auto msg = receive();
    ASSERT_TRUE(msg.contains("request_id"));
    ASSERT_FALSE(msg.contains("error")) << msg;
    const auto id = msg.at("request_id").get<uint64_t>();
    if (msg.contains("token"))
      text[id] += msg.at("token").get<std::string>();
    else {
      ASSERT_TRUE(msg.value("done", false));
      ++completed;
    }
  }
  EXPECT_EQ(text[1], "\xEF\xBF\xBD");
  EXPECT_EQ(text[2], "\xEF\xBF\xBD");
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, AdmissionFailureDoesNotPoisonOtherRequests) {
  start({}, 1);
  send({{"op", "open"}, {"request_id", 1}, {"session_id", "owned"}});
  EXPECT_TRUE(receive().value("opened", false));
  send(generate(2));
  auto error = receive();
  EXPECT_EQ(error.at("request_id"), 2);
  EXPECT_EQ(error.at("code"), "session_capacity_exhausted");
  send({{"op", "reset"}, {"request_id", 3}, {"session_id", "owned"}});
  EXPECT_TRUE(receive().value("reset", false));
  auto request = generate(4);
  request["session_id"] = "owned";
  request.erase("prompt");
  request["prompt_segments"] =
      Json::array({{{"text", "h"}}, {{"ids", {7, 8}}}});
  send(request);
  Json done;
  do {
    done = receive();
  } while (done.contains("token"));
  EXPECT_TRUE(done.value("done", false));
  EXPECT_EQ(done.at("prompt_tokens"), 3);
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, StrictFieldsAndUnsupportedModalitiesAreIsolated) {
  start();
  uint64_t id = 1;
  std::vector<Json> invalid;
  for (auto field :
       {"seed", "temperature", "top_p", "top_k", "max_new_tokens"}) {
    auto request = generate(id++);
    request[field] = true;
    invalid.push_back(request);
  }
  for (auto value :
       {Json(-2),
        Json(1.5),
        Json(uint64_t{1} << 40),
        Json(std::numeric_limits<uint64_t>::max())}) {
    auto request = generate(id++);
    request["max_new_tokens"] = value;
    invalid.push_back(request);
  }
  for (auto field : {"ignore_eos", "max_new_tokens_is_default"}) {
    for (const auto& value :
         {Json(), Json(0), Json(1), Json("true"), Json::array()}) {
      auto request = generate(id++);
      request[field] = value;
      invalid.push_back(request);
    }
  }
  auto image = generate(id++);
  image["image"] = "ignored?";
  invalid.push_back(image);
  image = generate(id++);
  image.erase("prompt");
  image["prompt_segments"] =
      Json::array({{{"type", "image"}, {"image", "data"}}});
  invalid.push_back(image);
  auto both = generate(id++);
  both["prompt_segments"] = Json::array();
  invalid.push_back(both);
  auto bad_ids = generate(id++);
  bad_ids.erase("prompt");
  bad_ids["prompt_segments"] = Json::array({{{"ids", {1, -1}}}});
  invalid.push_back(bad_ids);
  auto ambiguous = generate(id++);
  ambiguous.erase("prompt");
  ambiguous["prompt_segments"] = Json::array({{{"text", "h"}, {"ids", {1}}}});
  invalid.push_back(ambiguous);
  auto hidden_image = generate(id++);
  hidden_image.erase("prompt");
  hidden_image["prompt_segments"] =
      Json::array({{{"text", "h"}, {"image", "data"}}});
  invalid.push_back(hidden_image);
  invalid.push_back(
      {{"op", "open"}, {"request_id", id++}, {"session_id", false}});
  invalid.push_back(
      {{"op", "cancel"}, {"request_id", id++}, {"target_request_id", 1.5}});
  for (const auto& request : invalid) {
    send(request);
    const auto error = receive();
    EXPECT_EQ(error.at("request_id"), request.at("request_id"));
    EXPECT_EQ(error.at("code"), "invalid_argument") << error;
  }
  send({{"op", "close"}, {"request_id", id}, {"session_id", "absent"}});
  EXPECT_TRUE(receive().value("closed", false));
  EXPECT_EQ(finish(), 0);
}

class AcceptAll final : public batching::TokenConstraint {
 public:
  std::unique_ptr<batching::TokenConstraint> fork() const override {
    return std::make_unique<AcceptAll>();
  }
  bool accept(batching::Token) override {
    return true;
  }
  bool terminated() const override {
    return false;
  }
  bool fill_mask(int32_t* words, size_t count) const override {
    std::fill_n(words, count, -1);
    return true;
  }
};

GenerationConstraintProvider fixture_provider() {
  GenerationConstraintProvider provider;
  provider.request_field = "fixture_constraint";
  provider.capabilities = {{"supports_fixture_constraint", true}};
  return provider;
}

class CountingProof final : public GenerationOutputProof {
 public:
  explicit CountingProof(std::string mode) : mode_(std::move(mode)) {}
  bool annotate(const std::string& text, Json& fields) override {
    if (mode_ == "reserved") {
      fields["done"] = true;
    } else {
      fields["piece_ordinal"] = pieces_++;
      fields["piece_bytes"] = text.size();
    }
    return true;
  }
  bool annotate_for_wire(
      const std::string& text,
      Json& fields,
      std::optional<std::string>& replacement) override {
    if (mode_ == "other text")
      replacement = "not the ordinary rendering";
    if (mode_ == "replace" || mode_ == "bad metadata") {
      EXPECT_EQ(text, "\xe2\x82");
      replacement = "\xef\xbf\xbd";
      fields["size"] = replacement->size();
      if (mode_ == "bad metadata")
        fields["unrelated"] = "\xff";
      return true;
    }
    return GenerationOutputProof::annotate_for_wire(text, fields, replacement);
  }
  bool finish(const std::vector<uint64_t>& ids, Json& fields) override {
    fields["receipt_size"] = ids.size();
    if (mode_ == "throw")
      throw std::runtime_error("private diagnostics");
    return true;
  }

 private:
  std::string mode_;
  size_t pieces_ = 0;
};

MultiplexedWorkerConfig proof_config() {
  MultiplexedWorkerConfig config;
  auto provider = fixture_provider();
  provider.requires_output_proof = true;
  provider.compile = [](const std::string& spec) {
    return PreparedGenerationConstraint{
        std::make_shared<AcceptAll>(),
        spec == "no proof" ? nullptr : std::make_shared<CountingProof>(spec)};
  };
  provider.lookup = [make = provider.compile](const std::string& spec) {
    return spec == "cached" ? make(spec) : PreparedGenerationConstraint{};
  };
  config.constraint_provider = std::move(provider);
  return config;
}

TEST_F(
    ProtocolTest,
    OutputProofIsBoundOnColdAndWarmPathsAndCannotOverrideProtocol) {
  start(proof_config());
  for (const char* mode : {"cold", "reserved", "cached", "throw", "no proof"}) {
    auto request = generate(1, 2);
    request["fixture_constraint"] = mode;
    send(request);
    size_t count = 0;
    Json result;
    do {
      result = receive();
      ASSERT_EQ(result.at("request_id"), 1);
      if (result.contains("token")) {
        EXPECT_EQ(result.at("piece_ordinal"), count++);
        EXPECT_EQ(result.at("piece_bytes"), tokenizer_.piece.size());
      }
    } while (result.contains("token"));
    if (std::string(mode) == "cold" || std::string(mode) == "cached") {
      EXPECT_TRUE(result.value("done", false));
      EXPECT_EQ(count, 2u);
      EXPECT_EQ(
          result.at("receipt_size"), result.at("generated_token_ids").size());
    } else {
      EXPECT_FALSE(result.contains("done"));
      EXPECT_TRUE(result.contains("error"));
      EXPECT_FALSE(result.contains("generated_token_ids"));
      EXPECT_FALSE(result.contains("receipt_size"));
      EXPECT_EQ(result.dump().find("private diagnostics"), std::string::npos);
      if (std::string(mode) != "throw")
        EXPECT_EQ(count, 0u);
    }
  }
  send(generate(1, 1));
  auto plain = receive();
  EXPECT_TRUE(plain.contains("token"));
  EXPECT_FALSE(plain.contains("piece_ordinal"));
  auto terminal = receive();
  EXPECT_TRUE(terminal.value("done", false));
  EXPECT_FALSE(terminal.contains("receipt_size"));
  EXPECT_EQ(finish(), 0);
}

TEST_F(
    ProtocolTest,
    TextRepairRequiresExplicitExactProjectionAndStrictMetadata) {
  tokenizer_.piece = "\xe2\x82";
  start(proof_config());
  for (const char* mode : {"cold", "other text", "bad metadata", "replace"}) {
    auto request = generate(1, 1);
    request["fixture_constraint"] = mode;
    send(request);
    const auto frame = receive();
    if (std::string(mode) == "replace") {
      EXPECT_EQ(frame.at("token"), "\xef\xbf\xbd");
      EXPECT_EQ(frame.at("size"), 3);
      EXPECT_TRUE(receive().value("done", false));
    } else {
      EXPECT_TRUE(frame.contains("error"));
      EXPECT_FALSE(frame.contains("token"));
      EXPECT_FALSE(frame.contains("generated_token_ids"));
    }
  }
  // No provider needed for the original ordinary serializer.
  send(generate(1, 1));
  EXPECT_EQ(receive().at("token"), "\xef\xbf\xbd");
  EXPECT_TRUE(receive().value("done", false));
  EXPECT_EQ(finish(), 0);
}

TEST_F(
    ProtocolTest,
    CancelBeforeProofDeliveryDiscardsLateReplayAndAnnotations) {
  auto decoding = gate();
  tokenizer_.before_decode = [decoding] { decoding->pause(); };
  start(proof_config());
  auto request = generate(1, 1);
  request["fixture_constraint"] = "cached";
  send(request);
  ASSERT_TRUE(decoding->wait());
  send({{"op", "cancel"}, {"request_id", 2}, {"target_request_id", 1}});
  ASSERT_EQ(receive().at("request_id"), 2);
  decoding->release();
  auto terminal = receive();
  ASSERT_EQ(terminal.at("request_id"), 1);
  EXPECT_TRUE(terminal.value("done", false));
  EXPECT_TRUE(terminal.value("cancelled", false));
  EXPECT_EQ(terminal.at("finish_reason"), "stop");
  EXPECT_TRUE(terminal.at("matched_stop").is_null());
  EXPECT_FALSE(terminal.contains("generated_token_ids"));
  EXPECT_FALSE(terminal.contains("receipt_size"));
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, ColdGrammarCompileDoesNotBlockWireCancellation) {
  auto compiling = gate();
  MultiplexedWorkerConfig config;
  config.constraint_provider = fixture_provider();
  config.constraint_provider->compile = [compiling](const std::string&) {
    compiling->pause();
    return PreparedGenerationConstraint{std::make_shared<AcceptAll>(), nullptr};
  };
  start(config);
  auto request = generate(1, 1);
  request["fixture_constraint"] = "fixture";
  send(request);
  ASSERT_TRUE(compiling->wait());
  send({{"op", "cancel"}, {"request_id", 2}, {"target_request_id", 1}});
  const auto ack = receive();
  EXPECT_EQ(ack.at("request_id"), 2);
  EXPECT_TRUE(ack.value("cancelled", false));
  compiling->release();
  const auto done = receive();
  EXPECT_EQ(done.at("request_id"), 1);
  EXPECT_TRUE(done.value("cancelled", false));
  EXPECT_TRUE(executor_.seen().empty());
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, ColdGrammarDoesNotBlockPlainOrCachedPeersOrOvertakeFence) {
  auto compiling = gate();
  MultiplexedWorkerConfig config;
  config.constraint_provider = fixture_provider();
  config.constraint_provider->lookup = [](const std::string& tag) {
    return PreparedGenerationConstraint{
        tag == "warm" ? std::make_shared<AcceptAll>() : nullptr, nullptr};
  };
  config.constraint_provider->compile = [compiling](const std::string& tag) {
    EXPECT_EQ(tag, "cold");
    compiling->pause();
    return PreparedGenerationConstraint{std::make_shared<AcceptAll>(), nullptr};
  };
  start(config);
  auto cold = generate(1, 1);
  cold["session_id"] = "busy";
  cold["fixture_constraint"] = "cold";
  send(cold);
  ASSERT_TRUE(compiling->wait());
  send({{"op", "close"}, {"request_id", 2}, {"session_id", "busy"}});
  auto successor = generate(3, 1);
  successor["session_id"] = "busy";
  send(successor);
  for (uint64_t id : {4, 5}) {
    auto peer = generate(id, 1);
    if (id == 5)
      peer["fixture_constraint"] = "warm";
    send(peer);
    Json event;
    do {
      event = receive();
      ASSERT_EQ(event.at("request_id"), id);
    } while (event.contains("token"));
    ASSERT_TRUE(event.value("done", false)) << event;
  }
  EXPECT_EQ(executor_.constrained_generations.load(), 1u);
  compiling->release();
  auto terminal = receive();
  EXPECT_EQ(terminal.at("request_id"), 1);
  EXPECT_TRUE(terminal.value("cancelled", false));
  auto closed = receive();
  EXPECT_EQ(closed.at("request_id"), 2);
  EXPECT_TRUE(closed.value("closed", false));
  Json next;
  do {
    next = receive();
    ASSERT_EQ(next.at("request_id"), 3);
  } while (next.contains("token"));
  EXPECT_TRUE(next.value("done", false));
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, ColdGrammarQueueUsesAdmissionAndShutdownJoinsCompiler) {
  auto compiling = gate();
  auto calls = std::make_shared<std::atomic<int>>(0);
  MultiplexedWorkerConfig config;
  config.constraint_provider = fixture_provider();
  config.constraint_provider->compile = [compiling, calls](const std::string&) {
    ++*calls;
    compiling->pause();
    return PreparedGenerationConstraint{std::make_shared<AcceptAll>(), nullptr};
  };
  start(config, 4, /*max_requests=*/2);
  auto cold = generate(1, 1);
  cold["fixture_constraint"] = "cold";
  send(cold);
  ASSERT_TRUE(compiling->wait());
  cold["request_id"] = 2;
  send(cold);
  send(generate(3, 1));
  auto full = receive();
  ASSERT_EQ(full.at("request_id"), 3);
  EXPECT_EQ(full.at("code"), "capacity_exhausted");
  // A queued miss can be cancelled and release its slot even though the
  // compiler is still busy with another request.
  send({{"op", "cancel"}, {"request_id", 4}, {"target_request_id", 2}});
  std::set<uint64_t> cancelled;
  for (int i = 0; i < 2; ++i) {
    auto event = receive();
    ASSERT_TRUE(event.value("cancelled", false)) << event;
    cancelled.insert(event.at("request_id").get<uint64_t>());
  }
  EXPECT_EQ(cancelled, (std::set<uint64_t>{2, 4}));
  close(input_[1]);
  input_[1] = -1;
  // EOF calls shutdown. Even a cancelled active compile owns its callback
  // until it returns. No detached work may outlive the worker.
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (runtime_->info().ready && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  ASSERT_FALSE(runtime_->info().ready);
  EXPECT_EQ(result_.wait_for(0ms), std::future_status::timeout);
  compiling->release();
  ASSERT_EQ(result_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(result_.get(), 0);
  EXPECT_EQ(calls->load(), 1);
  EXPECT_TRUE(executor_.seen().empty());
}

TEST_F(ProtocolTest, ConfiguredConstraintRejectedOnUnconfiguredWorker) {
  start();
  auto request = generate(1);
  request["fixture_constraint"] = "{}";
  send(request);
  auto error = receive();
  EXPECT_EQ(error.at("request_id"), 1);
  EXPECT_EQ(error.at("code"), "invalid_argument");
  EXPECT_TRUE(executor_.seen().empty());
}

TEST_F(ProtocolTest, ConfiguredConstraintIsRequestLocalAndFailsClosed) {
  MultiplexedWorkerConfig config;
  config.constraint_provider = fixture_provider();
  config.constraint_provider->compile =
      [](const std::string& spec) -> PreparedGenerationConstraint {
    if (spec == "null matcher")
      return {};
    if (spec != "fixture")
      throw std::invalid_argument("invalid structural tag");
    return PreparedGenerationConstraint{std::make_shared<AcceptAll>(), nullptr};
  };
  start(config);
  uint64_t id = 0;
  for (auto invalid : std::vector<Json>{
           nullptr,
           Json::object(),
           "",
           "bad spec",
           "null matcher",
           std::string(65537, 'x')}) {
    auto request = generate(++id, 1);
    request["fixture_constraint"] = invalid;
    send(request);
    auto error = receive();
    EXPECT_EQ(error.at("request_id"), id);
    EXPECT_EQ(error.at("code"), "invalid_argument");
  }
  auto ignore = generate(++id, 1);
  ignore["fixture_constraint"] = "fixture";
  ignore["ignore_eos"] = true;
  send(ignore);
  EXPECT_EQ(receive().at("code"), "invalid_argument");
  EXPECT_TRUE(executor_.seen().empty());
  for (bool constrained : {true, false}) {
    auto request = generate(++id, 1);
    if (constrained)
      request["fixture_constraint"] = "fixture";
    send(request);
    Json event;
    do {
      event = receive();
    } while (event.contains("token"));
    ASSERT_TRUE(event.value("done", false)) << event;
    EXPECT_EQ(executor_.constrained_generations.load(), 1u);
  }
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, ZeroSeedRemainsUnsetAndPositiveSeedIsPreserved) {
  start();
  uint64_t request_id = 1;
  for (uint64_t seed : {uint64_t{0}, std::numeric_limits<uint64_t>::max()}) {
    auto request = generate(request_id++, 1);
    request["seed"] = seed;
    send(request);
    Json done;
    do {
      done = receive();
    } while (done.contains("token"));
    ASSERT_TRUE(done.value("done", false)) << done;
    const auto seen = executor_.seen();
    ASSERT_FALSE(seen.empty());
    EXPECT_EQ(
        seen.back().sampling_seed,
        seed == 0 ? std::nullopt : std::optional<uint64_t>(seed));
  }
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, OversizedInputFailsBoundedly) {
  MultiplexedWorkerConfig config;
  config.max_frame_bytes = 1024;
  start(config);
  send_raw(std::string(1025, 'x') + "\n");
  ASSERT_EQ(result_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(result_.get(), 1);
}

class InvalidIdTest : public ProtocolTest,
                      public ::testing::WithParamInterface<const char*> {};

TEST_P(InvalidIdTest, RejectsUncorrelatableFrame) {
  start();
  send_raw(
      std::string("{\"request_id\":") + GetParam() + ",\"op\":\"close\"}\n");
  ASSERT_EQ(result_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(result_.get(), 1);
}

INSTANTIATE_TEST_SUITE_P(
    StrictIds,
    InvalidIdTest,
    ::testing::Values(
        "true",
        "0",
        "-1",
        "1.5",
        "18446744073709551616",
        "null",
        "\"1\""));

TEST_F(ProtocolTest, IncompleteInputFailsAtEof) {
  start();
  send_raw("{\"request_id\":1");
  EXPECT_EQ(finish(), 1);
}

TEST_F(ProtocolTest, MaxUint64IdAndAutoBudgetAreAccepted) {
  start();
  auto request = generate(std::numeric_limits<uint64_t>::max(), -1);
  request["stop"] = Json::array({"x"});
  send(request);
  auto done = receive();
  EXPECT_EQ(done.at("request_id"), std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(done.at("matched_stop"), "x");
  EXPECT_TRUE(done.value("done", false));
  EXPECT_EQ(done.at("finish_reason"), "stop");
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, OversizedTerminalIsAnExplicitError) {
  MultiplexedWorkerConfig config;
  config.max_frame_bytes = 1024;
  start(config);
  send(generate(1, 300));
  Json terminal;
  do {
    terminal = receive();
  } while (terminal.contains("token"));
  EXPECT_EQ(terminal.at("request_id"), 1);
  EXPECT_EQ(terminal.at("code"), "frame_too_large");
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, DuplicateInflightIdIsRejectedWithoutAnotherAdmission) {
  start();
  executor_.hold();
  send(generate(1));
  ASSERT_TRUE(wait_execute());
  send(generate(1));
  executor_.release();
  ASSERT_EQ(result_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(result_.get(), 1);
  EXPECT_EQ(executor_.opened().size(), 1u);
}

TEST_F(ProtocolTest, BacklogCancelsOnlyAffectedRequestAndKeepsTerminalBudget) {
  MultiplexedWorkerConfig config;
  config.token_bytes_per_request = 1;
  start(config);
  send(generate(1, 100));
  send({{"op", "close"}, {"request_id", 2}, {"session_id", "absent"}});
  bool failed = false, closed = false;
  for (int i = 0; i < 2; ++i) {
    const auto msg = receive();
    if (msg.at("request_id") == 1) {
      EXPECT_EQ(msg.at("code"), "slow_consumer");
      failed = true;
    } else {
      EXPECT_TRUE(msg.value("closed", false));
      closed = true;
    }
  }
  EXPECT_TRUE(failed && closed);
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, OverflowBeforeBindReplaysCancellationAndWaitsForTerminal) {
  auto binding = gate();
  auto overflow = gate();
  auto engine = gate();
  auto terminal = gate();
  executor_.before_execute = [engine](std::size_t call) {
    if (call == 2)
      engine->pause();
  };
  hooks_.checkpoint = [binding, overflow, terminal](
                          Checkpoint point, uint64_t id) {
    if (id != 1)
      return;
    if (point == Checkpoint::BeforeBind)
      binding->pause();
    if (point == Checkpoint::OverflowLatched)
      overflow->signal();
    if (point == Checkpoint::TerminalEnqueued)
      terminal->signal();
  };
  MultiplexedWorkerConfig config;
  config.max_inflight_requests = 1;
  config.token_bytes_per_request = 1;
  start(config, 1, 1);
  auto request = generate(1, 100);
  request["session_id"] = "owned";
  send(request);
  ASSERT_TRUE(binding->wait());
  ASSERT_TRUE(engine->wait());
  ASSERT_TRUE(overflow->wait());
  EXPECT_FALSE(terminal->wait(0ms));
  EXPECT_EQ(executor_.seen().size(), 1u);
  EXPECT_EQ(executor_.open_count(), 1);
  EXPECT_TRUE(executor_.closed().empty());
  pollfd descriptor{output_[0], POLLIN, 0};
  EXPECT_EQ(poll(&descriptor, 1, 0), 0);

  binding->release();
  send({{"op", "cancel"}, {"request_id", 2}, {"target_request_id", 99}});
  // Reaching the next input proves handle assignment and latch replay returned.
  const auto fence = receive();
  ASSERT_EQ(fence.at("request_id"), 2);
  ASSERT_TRUE(fence.value("cancelled", false));
  send(generate(3, 1));
  const auto overload = receive();
  ASSERT_EQ(overload.at("request_id"), 3);
  EXPECT_EQ(overload.at("code"), "capacity_exhausted");
  EXPECT_EQ(overload.at("error"), "worker operation capacity exhausted");
  EXPECT_FALSE(terminal->wait(0ms));
  engine->release();
  ASSERT_TRUE(terminal->wait());
  const auto failed = receive();
  EXPECT_EQ(failed.at("request_id"), 1);
  EXPECT_EQ(failed.at("code"), "slow_consumer");
  // Without replay, the invalid pre-bind handle silently loses cancellation
  // and all 100 forwards run, even though the wire still reports overflow.
  EXPECT_LE(executor_.seen().size(), 2u);
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, LateOverflowPreservesCommittedNamedSessionHistory) {
  auto binding = gate();
  auto overflow = gate();
  auto terminal = gate();
  // Deterministic output ID, not a runtime stop token. Set before engine start.
  executor_.stop_token = 1000;
  hooks_.checkpoint = [binding, overflow, terminal](
                          Checkpoint point, uint64_t id) {
    if (id != 1)
      return;
    if (point == Checkpoint::BeforeBind)
      binding->pause();
    if (point == Checkpoint::OverflowLatched)
      overflow->signal();
    if (point == Checkpoint::TerminalEnqueued)
      terminal->signal();
  };
  MultiplexedWorkerConfig config;
  config.max_inflight_requests = 1;
  config.token_bytes_per_request = 1;
  start(config, 1, 1);
  auto request = generate(1, 1);
  request["session_id"] = "owned";
  send(request);
  ASSERT_TRUE(binding->wait());
  ASSERT_TRUE(overflow->wait());
  ASSERT_TRUE(terminal->wait());
  const auto failed = receive();
  ASSERT_EQ(failed.at("request_id"), 1);
  ASSERT_EQ(failed.at("code"), "slow_consumer");
  EXPECT_EQ(executor_.opened().size(), 1u);
  EXPECT_TRUE(executor_.closed().empty());

  auto continuation = generate(2, 1);
  continuation["session_id"] = "owned";
  continuation.erase("prompt");
  continuation["prompt_segments"] =
      Json::array({{{"ids", {104, 105, 1000, 106}}}});
  // Suppress text for this request so its tiny transport budget does not fail.
  continuation["stop"] = Json::array({"x"});
  send(continuation);
  binding->release();
  const auto done = receive();
  ASSERT_EQ(done.at("request_id"), 2);
  ASSERT_TRUE(done.value("done", false)) << done;
  EXPECT_EQ(done.at("session_reset_reason"), "exact_prefix");
  EXPECT_EQ(done.at("reused_prompt_tokens"), 2);
  EXPECT_EQ(executor_.opened().size(), 1u);
  EXPECT_TRUE(executor_.closed().empty());
  const auto seen = executor_.seen();
  ASSERT_GE(seen.size(), 2u);
  EXPECT_EQ(seen[1].session, seen[0].session);
  EXPECT_EQ(seen[1].effective_position(), 2);
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, PermanentlyUnreadOutputExpiresAndCleansUp) {
  MultiplexedWorkerConfig config;
  config.write_timeout = 100ms;
  config.token_frames_per_request = 128;
  config.token_bytes_per_request = 1024 * 1024;
  tokenizer_.piece = std::string(128 * 1024, 'x');
  start(config);
  send(generate(1, 100));
  ASSERT_EQ(result_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(result_.get(), 1);
  EXPECT_EQ(executor_.open_count(), 0);
}

TEST_F(ProtocolTest, PublishedControlReleasesCapacityBeforeWriterContinues) {
  auto published = gate();
  auto admitted = gate();
  hooks_.checkpoint = [published, admitted](Checkpoint point, uint64_t id) {
    if (point == Checkpoint::TerminalPublished && id == 1)
      published->pause();
    if (point == Checkpoint::Admitted && id == 2)
      admitted->signal();
  };
  MultiplexedWorkerConfig config;
  config.max_inflight_requests = 1;
  start(config, 4, 1);
  send({{"op", "cancel"}, {"request_id", 1}, {"target_request_id", 99}});
  const auto first = receive();
  ASSERT_EQ(first.at("request_id"), 1);
  ASSERT_TRUE(first.value("cancelled", false));
  ASSERT_TRUE(published->wait());
  send({{"op", "cancel"}, {"request_id", 2}, {"target_request_id", 99}});
  ASSERT_TRUE(admitted->wait());
  published->release();
  const auto second = receive();
  EXPECT_EQ(second.at("request_id"), 2);
  EXPECT_TRUE(second.value("cancelled", false));
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, PublishedGenerationReusesWireIdBeforeCallbackReturns) {
  auto sink = gate();
  auto terminals = std::make_shared<std::atomic<int>>(0);
  auto first_handle = std::make_shared<std::promise<serving::RequestHandle>>();
  auto next_handle = std::make_shared<std::promise<serving::RequestHandle>>();
  auto first_bound = first_handle->get_future();
  auto next_bound = next_handle->get_future();
  hooks_.handle_bound = [first_handle, next_handle, bindings = 0](
                            uint64_t id,
                            const serving::RequestHandle& handle) mutable {
    if (id == 1) {
      if (++bindings == 1)
        first_handle->set_value(handle);
      else if (bindings == 2)
        next_handle->set_value(handle);
    }
  };
  hooks_.checkpoint = [sink, terminals](Checkpoint point, uint64_t id) {
    if (point == Checkpoint::TerminalEnqueued && id == 1 && ++*terminals == 1)
      sink->pause();
  };
  MultiplexedWorkerConfig config;
  config.max_inflight_requests = 1;
  start(config, 1, 1);
  auto request = generate(1, 1);
  request["session_id"] = "owned";
  send(request);
  ASSERT_TRUE(sink->wait());
  ASSERT_EQ(first_bound.wait_for(5s), std::future_status::ready);
  const auto handle = first_bound.get();
  ASSERT_NE(handle.id(), 0u);
  EXPECT_FALSE(handle.done());
  ASSERT_EQ(receive().at("token"), tokenizer_.piece);
  const auto done = receive();
  ASSERT_EQ(done.at("request_id"), 1);
  ASSERT_TRUE(done.value("done", false));

  // Both transport admission and runtime admission are reusable, even though
  // the old callback still owns its operation and done() is false.
  send(request);
  ASSERT_EQ(next_bound.wait_for(5s), std::future_status::ready);
  const auto replacement = next_bound.get();
  ASSERT_NE(replacement.id(), 0u);
  EXPECT_NE(replacement.id(), handle.id());
  EXPECT_FALSE(handle.done());
  send({{"op", "cancel"}, {"request_id", 2}, {"target_request_id", 99}});
  const auto ack = receive();
  ASSERT_EQ(ack.at("request_id"), 2);
  ASSERT_TRUE(ack.value("cancelled", false));
  EXPECT_FALSE(handle.done());
  sink->release();
  EXPECT_EQ(receive().at("token"), tokenizer_.piece);
  const auto next = receive();
  EXPECT_EQ(next.at("request_id"), 1);
  EXPECT_TRUE(next.value("done", false)) << next;
  EXPECT_EQ(finish(), 0);
  EXPECT_TRUE(handle.done());
  EXPECT_TRUE(replacement.done());
}

class LifecycleOrderingTest : public ProtocolTest,
                              public ::testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    watchdog_ = std::thread([finished = finished_.get_future()] {
      if (finished.wait_for(30s) != std::future_status::ready) {
        ADD_FAILURE() << "lifecycle ordering test or teardown deadlocked";
        std::abort();
      }
    });
  }

  void TearDown() override {
    // Release every gate before joining the worker, including on ASSERT exit.
    // Keep the watchdog alive through the base fixture's runtime shutdown.
    ProtocolTest::TearDown();
    finished_.set_value();
    watchdog_.join();
  }

 private:
  std::promise<void> finished_;
  std::thread watchdog_;
};

TEST_P(
    LifecycleOrderingTest,
    CallbackFenceAndWriterFifoOrderPrequeuedReplacementAndHistory) {
  auto old_callback = gate();
  auto ack_enqueued = gate();
  auto ack_newline = gate();
  auto ack_published = gate();
  auto open_enqueued = gate();
  auto replacement_enqueued = gate();
  auto old_handle = std::make_shared<std::promise<serving::RequestHandle>>();
  auto next_handle = std::make_shared<std::promise<serving::RequestHandle>>();
  auto old_bound = old_handle->get_future();
  auto next_bound = next_handle->get_future();
  hooks_.handle_bound = [old_handle, next_handle](
                            uint64_t id, const serving::RequestHandle& handle) {
    if (id == 1)
      old_handle->set_value(handle);
    if (id == 4)
      next_handle->set_value(handle);
  };
  hooks_.checkpoint = [old_callback,
                       ack_enqueued,
                       ack_published,
                       open_enqueued,
                       replacement_enqueued](Checkpoint point, uint64_t id) {
    if (point == Checkpoint::TerminalEnqueued) {
      if (id == 1)
        old_callback->pause();
      if (id == 2)
        ack_enqueued->signal();
      if (id == 3)
        open_enqueued->signal();
      if (id == 4)
        replacement_enqueued->signal();
    }
    if (point == Checkpoint::TerminalPublished && id == 2)
      ack_published->signal();
  };
  hooks_.terminal_write_error = [ack_newline](uint64_t id) {
    // This hook runs before the final-byte write acquires the worker mutex.
    // Blocking here leaves both the reader and runtime callbacks runnable.
    if (id == 2)
      ack_newline->pause();
    return 0;
  };
  executor_.stop_token =
      1000; // Deterministic output, not a runtime stop token.
  start();
  auto first = generate(1, 1);
  first["session_id"] = "owned";
  send(first);
  ASSERT_TRUE(old_callback->wait());
  ASSERT_EQ(old_bound.wait_for(5s), std::future_status::ready);
  const auto old = old_bound.get();
  ASSERT_NE(old.id(), 0u);

  const auto old_text = receive();
  ASSERT_EQ(old_text.at("request_id"), 1);
  ASSERT_EQ(old_text.at("token"), tokenizer_.piece);
  const auto old_terminal = receive();
  ASSERT_EQ(old_terminal.at("request_id"), 1);
  ASSERT_TRUE(old_terminal.value("done", false)) << old_terminal;
  EXPECT_EQ(old_terminal.at("finish_reason"), "length");
  EXPECT_EQ(old_terminal.at("generated_token_ids"), Json::array({1000}));
  EXPECT_FALSE(
      old.done()); // Complete JSONL publication is not callback return.

  send(
      {{"op", GetParam() ? "reset" : "close"},
       {"request_id", 2},
       {"session_id", "owned"}});
  send({{"op", "open"}, {"request_id", 3}, {"session_id", "owned"}});
  auto replacement = generate(4, 1);
  replacement["session_id"] = "owned";
  replacement.erase("prompt");
  // An extension of the old committed history must nevertheless start cold.
  replacement["prompt_segments"] =
      Json::array({{{"ids", {104, 105, 1000, 106}}}});
  send(replacement);
  ASSERT_EQ(next_bound.wait_for(5s), std::future_status::ready);
  const auto next = next_bound.get();
  ASSERT_NE(next.id(), 0u);
  EXPECT_NE(next.id(), old.id());
  EXPECT_FALSE(old.done());

  // Unlike a cancel reply, this ACK witnesses runtime control-thread progress
  // past the deferred fence and both later same-key submissions. Successful
  // handle assignment above proves runtime acceptance, not just reader input.
  send({{"op", "close"}, {"request_id", 5}, {"session_id", "unrelated"}});
  const auto control = receive();
  ASSERT_EQ(control.at("request_id"), 5);
  ASSERT_TRUE(control.value("closed", false)) << control;
  EXPECT_FALSE(old.done());
  EXPECT_FALSE(next.done());
  EXPECT_FALSE(ack_enqueued->wait(0ms));
  EXPECT_FALSE(open_enqueued->wait(0ms));
  EXPECT_FALSE(replacement_enqueued->wait(0ms));
  EXPECT_EQ(executor_.seen().size(), 1u);

  old_callback->release();
  ASSERT_TRUE(ack_newline->wait());
  ASSERT_TRUE(ack_enqueued->wait());
  EXPECT_TRUE(old.done());
  // The fence covers callback cleanup, not pipe I/O: later accepted work can
  // finish enqueueing while the ACK still lacks its JSONL delimiter. FIFO must
  // keep that work behind the ACK on the actual wire.
  ASSERT_TRUE(open_enqueued->wait());
  ASSERT_TRUE(replacement_enqueued->wait());
  EXPECT_FALSE(ack_published->wait(0ms));
  ack_newline->release();
  const auto ack = receive();
  ASSERT_EQ(ack.at("request_id"), 2);
  ASSERT_TRUE(ack.value(GetParam() ? "reset" : "closed", false)) << ack;
  const auto opened = receive();
  ASSERT_EQ(opened.at("request_id"), 3);
  ASSERT_TRUE(opened.value("opened", false)) << opened;
  const auto next_text = receive();
  ASSERT_EQ(next_text.at("request_id"), 4);
  ASSERT_EQ(next_text.at("token"), tokenizer_.piece);
  const auto next_terminal = receive();
  ASSERT_EQ(next_terminal.at("request_id"), 4);
  ASSERT_TRUE(next_terminal.value("done", false)) << next_terminal;
  EXPECT_EQ(next_terminal.at("finish_reason"), "length");
  EXPECT_FALSE(next_terminal.value("cancelled", false));
  EXPECT_EQ(next_terminal.at("completion_tokens"), 1);
  EXPECT_EQ(next_terminal.at("generated_token_ids"), Json::array({1000}));
  EXPECT_EQ(next_terminal.at("session_reset_reason"), "new");
  EXPECT_EQ(next_terminal.at("prompt_tokens"), 4);
  EXPECT_EQ(next_terminal.at("reused_prompt_tokens"), 0);
  EXPECT_EQ(next_terminal.at("prefilled_prompt_tokens"), 4);
  const auto cold = executor_.seen();
  ASSERT_EQ(cold.size(), 2u);
  EXPECT_NE(cold[1].session, cold[0].session);
  EXPECT_EQ(cold[1].effective_position(), 0);
  EXPECT_EQ(cold[1].size, 4u);
  EXPECT_EQ(executor_.opened().size(), 2u);
  EXPECT_EQ(
      executor_.closed(), (std::vector<batching::SessionId>{cold[0].session}));

  // Also submit after observing the ACK: replacement history, including its
  // pending generated token, must survive the old callback's late cleanup.
  auto continuation = replacement;
  continuation["request_id"] = 6;
  continuation["prompt_segments"] =
      Json::array({{{"ids", {104, 105, 1000, 106, 1000, 107}}}});
  send(continuation);
  const auto continued_text = receive();
  ASSERT_EQ(continued_text.at("request_id"), 6);
  ASSERT_EQ(continued_text.at("token"), tokenizer_.piece);
  const auto continued = receive();
  ASSERT_EQ(continued.at("request_id"), 6);
  ASSERT_TRUE(continued.value("done", false)) << continued;
  EXPECT_EQ(continued.at("finish_reason"), "length");
  EXPECT_EQ(continued.at("session_reset_reason"), "exact_prefix");
  EXPECT_EQ(continued.at("prompt_tokens"), 6);
  EXPECT_EQ(continued.at("reused_prompt_tokens"), 4);
  EXPECT_EQ(continued.at("prefilled_prompt_tokens"), 2);
  const auto warm = executor_.seen();
  ASSERT_GE(warm.size(), 3u);
  EXPECT_EQ(warm[2].session, cold[1].session);
  EXPECT_EQ(warm[2].effective_position(), 4);
  EXPECT_EQ(executor_.opened().size(), 2u);
  EXPECT_EQ(executor_.closed().size(), 1u);

  send({{"op", "close"}, {"request_id", 7}, {"session_id", "unrelated"}});
  const auto drained = receive();
  ASSERT_EQ(drained.at("request_id"), 7);
  ASSERT_TRUE(drained.value("closed", false)) << drained;
  EXPECT_EQ(finish(), 0);
  EXPECT_TRUE(old.done());
  EXPECT_TRUE(next.done());
}

INSTANTIATE_TEST_SUITE_P(
    CloseAndReset,
    LifecycleOrderingTest,
    ::testing::Bool(),
    [](const ::testing::TestParamInfo<bool>& info) {
      return info.param ? "Reset" : "Close";
    });

TEST_F(ProtocolTest, TerminalPublishesBeforeBindButReaderWaitsForAssignment) {
  auto binding = gate();
  auto sink = gate();
  auto next_admitted = gate();
  auto admissions = std::make_shared<std::atomic<int>>(0);
  auto bindings = std::make_shared<std::atomic<int>>(0);
  auto bound = std::make_shared<std::atomic<bool>>(false);
  auto terminals = std::make_shared<std::atomic<int>>(0);
  hooks_.checkpoint =
      [binding, sink, next_admitted, admissions, bindings, bound, terminals](
          Checkpoint point, uint64_t id) {
        if (id != 1)
          return;
        if (point == Checkpoint::BeforeBind && ++*bindings == 1)
          binding->pause();
        if (point == Checkpoint::Bound)
          bound->store(true);
        if (point == Checkpoint::TerminalEnqueued && ++*terminals == 1)
          sink->pause();
        if (point == Checkpoint::Admitted && ++*admissions == 2) {
          EXPECT_TRUE(bound->load());
          next_admitted->signal();
        }
      };
  MultiplexedWorkerConfig config;
  config.max_inflight_requests = 1;
  start(config, 4, 1);
  send(generate(1, 1));
  ASSERT_TRUE(binding->wait());
  ASSERT_TRUE(sink->wait());
  ASSERT_EQ(receive().at("token"), tokenizer_.piece);
  const auto done = receive();
  ASSERT_EQ(done.at("request_id"), 1);
  ASSERT_TRUE(done.value("done", false));
  EXPECT_FALSE(bound->load());
  send(generate(1, 1));
  EXPECT_FALSE(next_admitted->wait(50ms));
  EXPECT_EQ(admissions->load(), 1);

  // Only the original assignment is gated. Publication already retired its
  // wire identity, but the serial reader cannot consume the next command yet.
  binding->release();
  ASSERT_TRUE(next_admitted->wait());
  sink->release();
  EXPECT_EQ(receive().at("token"), tokenizer_.piece);
  const auto next = receive();
  EXPECT_EQ(next.at("request_id"), 1);
  EXPECT_TRUE(next.value("done", false));
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, PublishedLifecycleAckReentersWithOnePendingPermit) {
  auto callback = gate();
  auto terminals = std::make_shared<std::atomic<int>>(0);
  hooks_.checkpoint = [callback, terminals](Checkpoint point, uint64_t id) {
    if (point == Checkpoint::TerminalEnqueued && id == 1 && ++*terminals == 1)
      callback->pause();
  };
  MultiplexedWorkerConfig config;
  config.max_inflight_requests = 1;
  start(config, 1, 1, 1);
  send({{"op", "close"}, {"request_id", 1}, {"session_id", "absent"}});
  ASSERT_TRUE(callback->wait());
  const auto first = receive();
  ASSERT_EQ(first.at("request_id"), 1);
  ASSERT_TRUE(first.value("closed", false));
  send({{"op", "open"}, {"request_id", 1}, {"session_id", "owned"}});
  send({{"op", "cancel"}, {"request_id", 2}, {"target_request_id", 99}});
  // This reader fence follows submission. A retained runtime permit would
  // instead put an inline capacity error ahead of this ACK in the writer FIFO.
  const auto fence = receive();
  ASSERT_EQ(fence.at("request_id"), 2);
  ASSERT_TRUE(fence.value("cancelled", false));
  callback->release();
  const auto next = receive();
  EXPECT_EQ(next.at("request_id"), 1);
  EXPECT_TRUE(next.value("opened", false)) << next;
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, EofWaitsForPublishedLifecycleCallbackToReturn) {
  auto callback = gate();
  hooks_.checkpoint = [callback](Checkpoint point, uint64_t id) {
    if (point == Checkpoint::TerminalEnqueued && id == 1)
      callback->pause();
  };
  start({}, 1, 1, 1);
  send({{"op", "close"}, {"request_id", 1}, {"session_id", "absent"}});
  ASSERT_TRUE(callback->wait());
  const auto ack = receive();
  ASSERT_EQ(ack.at("request_id"), 1);
  ASSERT_TRUE(ack.value("closed", false));
  close(input_[1]);
  input_[1] = -1;
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (runtime_->info().ready && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  ASSERT_FALSE(runtime_->info().ready);
  EXPECT_EQ(result_.wait_for(50ms), std::future_status::timeout);
  callback->release();
  ASSERT_EQ(result_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(result_.get(), 0);
}

TEST_F(ProtocolTest, TerminalNewlineRetriesKeepAdmissionReserved) {
  auto retry = gate();
  auto admitted = gate();
  auto attempts = std::make_shared<std::atomic<int>>(0);
  hooks_.terminal_write_error = [retry, attempts](uint64_t id) {
    if (id != 1)
      return 0;
    const auto attempt = ++*attempts;
    if (attempt == 1)
      return EAGAIN;
    if (attempt == 2)
      return EINTR;
    retry->pause();
    return 0;
  };
  hooks_.checkpoint = [admitted](Checkpoint point, uint64_t id) {
    if (point == Checkpoint::Admitted && id == 2)
      admitted->signal();
  };
  MultiplexedWorkerConfig config;
  config.max_inflight_requests = 1;
  start(config, 4, 1);
  send(generate(1, 1));
  ASSERT_TRUE(retry->wait());
  // The terminal payload is written, but its LF has not been published.
  // This must still take the transport's overload path, not reach runtime.
  send(generate(2, 1));
  ASSERT_TRUE(admitted->wait());
  retry->release();
  EXPECT_EQ(receive().at("token"), tokenizer_.piece);
  const auto done = receive();
  EXPECT_EQ(done.at("request_id"), 1);
  EXPECT_TRUE(done.value("done", false));
  const auto overload = receive();
  EXPECT_EQ(overload.at("request_id"), 2);
  EXPECT_EQ(overload.at("code"), "capacity_exhausted");
  EXPECT_EQ(overload.at("error"), "worker operation capacity exhausted");
  EXPECT_EQ(attempts->load(), 3);
  send(generate(3, 1));
  EXPECT_EQ(receive().at("token"), tokenizer_.piece);
  EXPECT_TRUE(receive().value("done", false));
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, IdempotentCloseReportsWhetherSessionExisted) {
  start();
  send({{"op", "open"}, {"request_id", 1}, {"session_id", "s"}});
  ASSERT_TRUE(receive().at("opened"));
  for (uint64_t id = 2; id <= 3; ++id) {
    send({{"op", "close"}, {"request_id", id}, {"session_id", "s"}});
    auto response = receive();
    EXPECT_TRUE(response.at("closed"));
    EXPECT_EQ(response.at("existed"), id == 2);
  }
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, RuntimeAdmissionRejectionReportsNotAdmitted) {
  // Keep transport capacity available while filling the runtime request limit.
  start({}, 4, 1);
  executor_.hold();
  send(generate(1, 1));
  ASSERT_TRUE(wait_execute());
  send(generate(2, 1));
  auto refused = receive();
  EXPECT_EQ(refused.at("request_id"), 2);
  EXPECT_EQ(refused.at("code"), "capacity_exhausted");
  EXPECT_EQ(refused.at("admitted"), false);
  EXPECT_NE(refused.at("error"), "worker operation capacity exhausted");
  executor_.release();
  EXPECT_EQ(receive().at("token"), tokenizer_.piece);
  EXPECT_TRUE(receive().value("done", false));
  send(generate(3, 1));
  EXPECT_EQ(receive().at("token"), tokenizer_.piece);
  EXPECT_TRUE(receive().value("done", false));
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, OperationCapacityReservesCancellationResponses) {
  MultiplexedWorkerConfig config;
  config.max_inflight_requests = 1;
  start(config);
  executor_.hold();
  send(generate(1, 100));
  ASSERT_TRUE(wait_execute());
  send(generate(2));
  auto refused = receive();
  EXPECT_EQ(refused.at("code"), "capacity_exhausted");
  EXPECT_EQ(refused.at("admitted"), false);
  send({{"op", "cancel"}, {"request_id", 3}, {"target_request_id", 1}});
  EXPECT_TRUE(receive().value("cancelled", false));
  executor_.release();
  Json done;
  do {
    done = receive();
  } while (done.contains("token"));
  EXPECT_TRUE(done.value("cancelled", false));
  EXPECT_EQ(finish(), 0);
}
TEST_F(ProtocolTest, SessionControlsPassAFullRequestBudget) {
  MultiplexedWorkerConfig config;
  config.max_inflight_requests = 1;
  start(config);
  executor_.hold();
  send(generate(1, 100));
  ASSERT_TRUE(wait_execute());
  send(generate(2));
  EXPECT_EQ(receive().at("code"), "capacity_exhausted");
  send({{"op", "close"}, {"request_id", 3}, {"session_id", "idle"}});
  auto closed = receive();
  EXPECT_TRUE(closed.contains("closed")) << closed;
  send({{"op", "reset"}, {"request_id", 4}, {"session_id", "idle"}});
  auto reset = receive();
  EXPECT_NE(reset.value("code", ""), "capacity_exhausted") << reset;
  send({{"op", "cancel"}, {"request_id", 5}, {"target_request_id", 1}});
  EXPECT_TRUE(receive().value("cancelled", false));
  executor_.release();
  Json done;
  do {
    done = receive();
  } while (done.contains("token"));
  EXPECT_TRUE(done.value("cancelled", false));
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, AcceptsBothIgnoreEosValues) {
  executor_.stop_token = 999;
  executor_.emit_before_stop = 1;
  start({}, 4, 8, 64, {999});
  for (uint64_t id = 1; id <= 2; ++id) {
    auto request = generate(id, 4);
    request["ignore_eos"] = id == 2;
    send(request);
    Json done;
    do {
      done = receive();
      ASSERT_FALSE(done.contains("error")) << done;
    } while (done.contains("token"));
    EXPECT_TRUE(done.value("done", false));
    EXPECT_EQ(done.at("completion_tokens"), id == 1 ? 1 : 4);
    EXPECT_EQ(done.at("finish_reason"), id == 1 ? "stop" : "length");
  }
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, AcceptsBothDefaultBudgetMarks) {
  start();
  for (uint64_t id = 1; id <= 2; ++id) {
    auto request = generate(id, 2);
    request["max_new_tokens_is_default"] = id == 2;
    send(request);
    Json done;
    do {
      done = receive();
      ASSERT_FALSE(done.contains("error")) << done;
    } while (done.contains("token"));
    EXPECT_TRUE(done.value("done", false));
  }
  EXPECT_EQ(finish(), 0);
}

TEST_F(ProtocolTest, UndecodableDefaultStopsAdvertiseNull) {
  tokenizer_.piece.clear();
  start({}, 4, 8, 64, {999});
  EXPECT_EQ(finish(), 0);
}

// Subprocess mode for Python validation regressions. The inherited socket is
// separate from JSONL: 'A' witnesses active execution, and 'R' releases it.
int run_validation_worker(int gate_fd) {
  signal(SIGPIPE, SIG_IGN);
  Tokenizer tokenizer;
  Executor executor;
  executor.before_execute = [gate_fd](std::size_t call) {
    if (call != 1)
      return;
    pollfd gate{gate_fd, POLLIN, 0};
    char release = 0;
    if (write(gate_fd, "A", 1) != 1 || poll(&gate, 1, 10000) <= 0 ||
        read(gate_fd, &release, 1) != 1 || release != 'R') {
      std::_Exit(2);
    }
  };
  serving::ServingRuntimeConfig config;
  config.max_sessions = 4;
  config.max_context_length = 128;
  serving::ServingRuntime runtime(
      executor,
      batching::DecodeFirstScheduler::create(16, 8, 8),
      tokenizer,
      config);
  return executorch::examples::llm_server::run_multiplexed_worker(
      runtime, STDIN_FILENO, STDOUT_FILENO);
}
} // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--validation-worker") {
    return run_validation_worker(std::stoi(argv[2]));
  }
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

TEST_F(ProtocolTest, StartupTimesOutWhileTheExecutorInitializes) {
  executor_.initialize_delay = 500ms;
  exit_before_ready(50ms);
}

TEST_F(ProtocolTest, FailedInitializationExitsBeforeTheStartupTimeout) {
  executor_.fail_initialize = true;
  EXPECT_LT(exit_before_ready(10min), 5s);
}

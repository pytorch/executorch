/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 * @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
 */

#include <executorch/extension/llm/runner/io_manager/io_manager.h>
#include <executorch/extension/llm/runner/irunner.h>
#include <executorch/extension/llm/runner/stop_control.h>
#include <executorch/extension/llm/runner/test/runner_test_helpers.h>
#include <executorch/extension/llm/runner/text_llm_runner.h>
#include <executorch/extension/llm/runner/text_prefiller.h>
#include <executorch/extension/llm/runner/text_token_generator.h>
#include <executorch/extension/llm/sampler/logit_processor.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/platform/runtime.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <chrono>
#include <future>
#include <limits>
#include <mutex>
#include <thread>

using namespace ::testing;
using executorch::extension::llm::GenerationConfig;
using executorch::extension::llm::LogitProcessor;
using executorch::extension::llm::Stats;
using executorch::extension::llm::StopControl;
using executorch::extension::llm::TextDecoderRunner;
using executorch::extension::llm::TextLLMRunner;
using executorch::extension::llm::TextPrefiller;
using executorch::extension::llm::TextTokenGenerator;
using executorch::extension::llm::runner_test::CallbackCounter;
using executorch::extension::llm::runner_test::MockModule;
using executorch::extension::llm::runner_test::MockTextDecoderRunner;
using executorch::extension::llm::runner_test::MockTextPrefiller;
using executorch::extension::llm::runner_test::MockTokenizer;
using executorch::extension::llm::runner_test::RunnerTest;
using executorch::runtime::Error;
using executorch::runtime::Result;
using executorch::runtime::testing::TensorFactory;

namespace {
class MaskTokenProcessor : public LogitProcessor {
 public:
  explicit MaskTokenProcessor(int32_t banned_token)
      : banned_token_(banned_token) {}

  ::executorch::runtime::Error process(
      ::executorch::aten::Tensor logits) override {
    const int32_t vocab_size = logits.size(logits.dim() - 1);
    int32_t offset = 0;
    if (logits.dim() == 3) {
      offset = (logits.size(1) - 1) * vocab_size;
    }
    float* data = logits.mutable_data_ptr<float>();
    if (banned_token_ >= 0 && banned_token_ < vocab_size) {
      data[offset + banned_token_] = -std::numeric_limits<float>::infinity();
    }
    return ::executorch::runtime::Error::Ok;
  }

 private:
  int32_t banned_token_;
};

// Test that generate() calls the token callback exactly max_new_tokens times
TEST_F(RunnerTest, GenerateCallsCallbackExactlyMaxNewTokensTimes) {
  // Create mock instances using helper functions
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());

  // Set up expectations for the tokenizer encode method
  ON_CALL(*tokenizer, encode(_, _, _))
      .WillByDefault([&](const std::string&, int8_t, int8_t) {
        return ::tokenizers::Result<std::vector<uint64_t>>(
            std::vector<uint64_t>{1, 2, 3});
      });

  // Set up expectations for the text prefiller
  ON_CALL(*text_prefiller, prefill(_, _))
      .WillByDefault([&](std::vector<uint64_t>&, int64_t&) {
        return (Result<uint64_t>(4));
      });

  // Set up expectations for load methods
  ON_CALL(*text_prefiller, is_loaded()).WillByDefault(Return(true));

  std::unique_ptr<executorch::llm::Stats> stats =
      std::make_unique<executorch::llm::Stats>();
  // Create a real TextTokenGenerator
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());

  // Create a Runner with our mocked components
  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));

  // Load
  runner.load();

  // Set up the generation config with a specific max_new_tokens value
  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = false;

  // Create a callback counter
  CallbackCounter counter;

  // Call generate with our callback
  Error err = runner.generate(
      "test prompt", config, [&counter](const std::string& token) {
        counter.callback(token);
      });

  // Verify the callback was called exactly max_new_tokens times
  // The first token is generated by prefill, and the rest by the token
  // generator
  EXPECT_EQ(counter.getCount(), config.max_new_tokens);
  EXPECT_EQ(err, Error::Ok);
}

// Builds a TextLLMRunner around mocks the test can still reach.
class TextRunnerStopTest : public RunnerTest {
 protected:
  void SetUp() override {
    RunnerTest::SetUp();
    tokenizer_owner_ = createMockTokenizer();
    tokenizer_ = tokenizer_owner_.get();
    decoder_owner_ = createMockTextDecoderRunner();
    decoder_ = decoder_owner_.get();
    prefiller_owner_ = createMockTextPrefiller(decoder_);
    prefiller_ = prefiller_owner_.get();
  }

  std::unique_ptr<TextLLMRunner> build() {
    auto stats = std::make_unique<executorch::llm::Stats>();
    auto generator =
        createTextTokenGenerator(tokenizer_, decoder_, stats.get());
    auto module = std::make_unique<MockModule>();
    auto io_manager =
        std::make_unique<executorch::extension::llm::IOManager>(*module);
    auto runner = std::make_unique<TextLLMRunner>(
        createDefaultMetadata(),
        std::move(tokenizer_owner_),
        std::move(module),
        std::move(decoder_owner_),
        std::move(prefiller_owner_),
        std::move(io_manager),
        std::move(generator),
        std::move(stats));
    runner->load();
    return runner;
  }

  // Runs generate() with up to 10 new tokens; returns how many were emitted.
  int generate(TextLLMRunner& runner, const std::string& prompt) {
    GenerationConfig config;
    config.max_new_tokens = 10;
    config.echo = false;
    CallbackCounter counter;
    EXPECT_EQ(
        runner.generate(
            prompt,
            config,
            [&counter](const std::string& token) { counter.callback(token); }),
        Error::Ok);
    return counter.getCount();
  }

  std::unique_ptr<MockTokenizer> tokenizer_owner_;
  std::unique_ptr<MockTextDecoderRunner> decoder_owner_;
  std::unique_ptr<MockTextPrefiller> prefiller_owner_;
  MockTokenizer* tokenizer_ = nullptr;
  MockTextDecoderRunner* decoder_ = nullptr;
  MockTextPrefiller* prefiller_ = nullptr;
};

// stop() called while the prompt is being prefilled must end the generation:
// no token is emitted, and the decoder never runs.
TEST_F(RunnerTest, StopDuringPrefillEndsGeneration) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  EXPECT_CALL(*text_decoder_runner, step(_, _)).Times(0);
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());

  TextLLMRunner* runner_ptr = nullptr;
  ON_CALL(*text_prefiller, prefill(_, _))
      .WillByDefault([&](std::vector<uint64_t>&, int64_t&) {
        runner_ptr->stop(); // e.g. the user cancels while the prompt runs
        return Result<uint64_t>(4);
      });

  auto stats = std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());
  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));
  runner_ptr = &runner;
  runner.load();

  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = false;
  CallbackCounter counter;
  Error err = runner.generate(
      "test prompt", config, [&counter](const std::string& token) {
        counter.callback(token);
      });

  EXPECT_EQ(err, Error::Ok);
  EXPECT_EQ(counter.getCount(), 0);
}

// A stop() while nothing runs does nothing.
TEST_F(RunnerTest, StopWhileIdleDoesNothing) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());
  auto stats = std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());
  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));
  runner.load();
  runner.stop();

  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = false;
  CallbackCounter counter;
  Error err = runner.generate(
      "test prompt", config, [&counter](const std::string& token) {
        counter.callback(token);
      });

  EXPECT_EQ(err, Error::Ok);
  EXPECT_EQ(counter.getCount(), config.max_new_tokens);
}

// A stop() that ended one generation does not carry into the next.
TEST_F(RunnerTest, StopThatEndedAGenerationDoesNotCarryIntoTheNext) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());
  auto stats = std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());
  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));
  runner.load();

  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = false;
  int first_tokens = 0;
  EXPECT_EQ(
      runner.generate(
          "first",
          config,
          [&](const std::string&) {
            ++first_tokens;
            runner.stop();
          }),
      Error::Ok);
  EXPECT_EQ(first_tokens, 1); // the stop() ended the first generation

  CallbackCounter counter;
  Error err =
      runner.generate("second", config, [&counter](const std::string& token) {
        counter.callback(token);
      });

  EXPECT_EQ(err, Error::Ok);
  EXPECT_EQ(counter.getCount(), config.max_new_tokens);
}

// A stop() during the lazy load() inside generate() ends that generation.
TEST_F(RunnerTest, StopDuringLazyLoadEndsGeneration) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  EXPECT_CALL(*text_decoder_runner, step(_, _)).Times(0);
  bool loaded = false;
  ON_CALL(*text_decoder_runner, is_method_loaded()).WillByDefault([&] {
    return loaded;
  });
  TextLLMRunner* runner_ptr = nullptr;
  // load() runs once per component; cancel during the first, while the
  // runner still reports itself unloaded.
  ON_CALL(*text_decoder_runner, load()).WillByDefault([&] {
    if (!loaded) {
      runner_ptr->stop(); // the user cancels while the model loads
    }
    loaded = true;
    return Error::Ok;
  });
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());
  auto stats = std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());
  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));
  runner_ptr = &runner;

  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = false;
  CallbackCounter counter;
  Error err = runner.generate(
      "test prompt", config, [&counter](const std::string& token) {
        counter.callback(token);
      });

  EXPECT_EQ(err, Error::Ok);
  EXPECT_EQ(counter.getCount(), 0);
}

// A stop() during a prefill() call ends the generate() that continues it,
// even when another prefill() comes in between.
TEST_F(RunnerTest, StopDuringPrefillCallEndsTheGenerateThatFollows) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  EXPECT_CALL(*text_decoder_runner, step(_, _)).Times(0);
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());

  TextLLMRunner* runner_ptr = nullptr;
  int prefill_calls = 0;
  ON_CALL(*text_prefiller, prefill(_, _))
      .WillByDefault([&](std::vector<uint64_t>& tokens, int64_t& pos) {
        if (++prefill_calls == 1) {
          runner_ptr->stop(); // the user cancels during the first prefill
        }
        pos += tokens.size();
        return Result<uint64_t>(4);
      });

  auto stats = std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());
  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));
  runner_ptr = &runner;
  runner.load();

  ASSERT_TRUE(runner.prefill("system prompt", 1, 0).ok());
  ASSERT_TRUE(runner.prefill("more context", 0, 0).ok());

  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = false;
  CallbackCounter counter;
  Error err = runner.generate("", config, [&counter](const std::string& token) {
    counter.callback(token);
  });

  EXPECT_EQ(err, Error::Ok);
  EXPECT_EQ(prefill_calls, 2);
  EXPECT_EQ(counter.getCount(), 0);
}

// A stop() left over from an earlier generation is cleared when a prefill()
// starts a new turn.
TEST_F(RunnerTest, StopBeforePrefillCallDoesNotCarryOver) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());
  auto stats = std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());
  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));
  runner.load();

  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = false;
  int first_tokens = 0;
  EXPECT_EQ(
      runner.generate(
          "first",
          config,
          [&](const std::string&) {
            ++first_tokens;
            runner.stop();
          }),
      Error::Ok);
  EXPECT_EQ(first_tokens, 1); // the stop() ended the first generation

  ASSERT_TRUE(runner.prefill("system prompt", 1, 0).ok());
  CallbackCounter counter;
  Error err = runner.generate("", config, [&counter](const std::string& token) {
    counter.callback(token);
  });

  EXPECT_EQ(err, Error::Ok);
  EXPECT_EQ(counter.getCount(), config.max_new_tokens);
}

// A stop() between prefill() and the generate() that continues it ends that
// generate().
TEST_F(TextRunnerStopTest, StopBetweenPrefillAndGenerateEndsTheGenerate) {
  auto runner = build();
  EXPECT_CALL(*decoder_, step(_, _)).Times(0);

  ASSERT_TRUE(runner->prefill("system prompt", 1, 0).ok());
  runner->stop();

  EXPECT_EQ(generate(*runner, ""), 0);
}

// A generate() that starts already stopped does not echo its prompt either.
TEST_F(TextRunnerStopTest, StoppedTurnDoesNotEchoThePrompt) {
  auto runner = build();
  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = true;
  std::vector<std::string> emitted;
  auto record = [&](const std::string& piece) { emitted.push_back(piece); };

  ASSERT_TRUE(runner->prefill("system prompt", 1, 0).ok());
  runner->stop();
  EXPECT_EQ(runner->generate("question", config, record), Error::Ok);
  EXPECT_THAT(emitted, IsEmpty());

  // The next turn echoes as usual.
  EXPECT_EQ(runner->generate("question", config, record), Error::Ok);
  ASSERT_EQ(emitted.size(), 11);
  EXPECT_EQ(emitted[0], "question");
}

// A stop() during a decode step lets that step emit its token, and nothing
// after it.
TEST_F(TextRunnerStopTest, StopDuringADecodeStepEmitsOnlyThatStepsToken) {
  auto runner = build();
  EXPECT_CALL(*decoder_, step(_, _))
      .WillOnce([&](executorch::extension::TensorPtr&, int64_t) {
        runner->stop();
        return Result<executorch::aten::Tensor>(tensor);
      });

  // The token from prefill, and the one from the step.
  EXPECT_EQ(generate(*runner, "test prompt"), 2);
}

// StopControl passes a stop() on only during a turn: from its first call until
// the call that leaves no prefill pending, or a reset.
TEST_F(TextRunnerStopTest, StopControlPassesOnAStopOnlyDuringATurn) {
  auto generator = createTextTokenGenerator(tokenizer_, decoder_, &stats_);
  StopControl control;
  std::optional<uint64_t> pending;

  control.stop(*generator);
  EXPECT_FALSE(generator->stop_requested()) << "before any call";
  { StopControl::Call generate(control, *generator, pending); }
  control.stop(*generator);
  EXPECT_FALSE(generator->stop_requested()) << "after the turn";
  {
    StopControl::Call prefill(control, *generator, pending);
    pending = 4;
  }
  control.reset();
  control.stop(*generator);
  EXPECT_FALSE(generator->stop_requested()) << "after a reset";
  pending.reset();
  {
    StopControl::Call prefill(control, *generator, pending);
    pending = 4;
  }
  control.stop(*generator);
  EXPECT_TRUE(generator->stop_requested()) << "with a prefill pending";
  {
    StopControl::Call generate(control, *generator, pending);
    EXPECT_TRUE(generator->stop_requested()) << "in the call that continues it";
    pending.reset();
  }
  {
    StopControl::Call generate(control, *generator, pending);
    EXPECT_FALSE(generator->stop_requested()) << "in the next turn";
    control.stop(*generator);
    EXPECT_TRUE(generator->stop_requested()) << "during a call";
  }
}

// reset() drops the pending prefill, so a stop() after it does nothing.
TEST_F(TextRunnerStopTest, StopAfterResetDoesNothing) {
  auto runner = build();

  ASSERT_TRUE(runner->prefill("system prompt", 1, 0).ok());
  runner->reset();
  runner->stop();

  EXPECT_EQ(generate(*runner, "test prompt"), 10);
}

// A generate() that fails still consumes the pending prefill, so a stop()
// made during that prefill does not carry into the generate() after it.
TEST_F(TextRunnerStopTest, FailedGenerateDropsThePendingPrefill) {
  ON_CALL(*tokenizer_, encode)
      .WillByDefault([](const std::string& text, int8_t, int8_t) {
        // Longer than the 128-token context for "too long".
        return ::tokenizers::Result<std::vector<uint64_t>>(
            std::vector<uint64_t>(text == "too long" ? 200 : 3, 1));
      });
  auto runner = build();
  int prefill_calls = 0;
  ON_CALL(*prefiller_, prefill(_, _))
      .WillByDefault([&](std::vector<uint64_t>& tokens, int64_t& pos) {
        if (++prefill_calls == 1) {
          runner->stop(); // the user cancels during the first prefill
        }
        pos += tokens.size();
        return Result<uint64_t>(4);
      });

  ASSERT_TRUE(runner->prefill("system prompt", 1, 0).ok());
  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = false;
  EXPECT_NE(runner->generate("too long", config), Error::Ok);

  EXPECT_EQ(generate(*runner, "test prompt"), 10);
}

// A stop() from another thread while prefill runs ends the generation.
TEST_F(TextRunnerStopTest, StopFromAnotherThreadDuringPrefillEndsGeneration) {
  auto runner = build();
  EXPECT_CALL(*decoder_, step(_, _)).Times(0);
  std::promise<void> in_prefill;
  std::promise<void> stopped;
  std::future<void> in_prefill_future = in_prefill.get_future();
  std::future<void> stopped_future = stopped.get_future();
  std::once_flag entered;
  ON_CALL(*prefiller_, prefill(_, _))
      .WillByDefault([&](std::vector<uint64_t>& tokens, int64_t& pos) {
        std::call_once(entered, [&] { in_prefill.set_value(); });
        // prefill runs until the stop() returns
        EXPECT_EQ(
            stopped_future.wait_for(std::chrono::seconds(10)),
            std::future_status::ready);
        pos += tokens.size();
        return Result<uint64_t>(4);
      });
  std::thread stopper([&] {
    // Stop only once prefill runs; never wait forever if it does not.
    if (in_prefill_future.wait_for(std::chrono::seconds(10)) ==
        std::future_status::ready) {
      runner->stop();
    }
    stopped.set_value();
  });

  EXPECT_EQ(generate(*runner, "test prompt"), 0);
  stopper.join();
}

// Test that warmup() calls generate with the warming flag set
TEST_F(RunnerTest, WarmupCallsGenerateWithWarmingFlag) {
  // Create mock instances using helper functions
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());

  // Set up expectations for the tokenizer encode method
  ON_CALL(*tokenizer, encode(_, _, _))
      .WillByDefault([&](const std::string&, int8_t, int8_t) {
        return ::tokenizers::Result<std::vector<uint64_t>>(
            std::vector<uint64_t>{1, 2, 3});
      });

  // Set up expectations for the text prefiller
  ON_CALL(*text_prefiller, prefill(_, _))
      .WillByDefault([&](std::vector<uint64_t>&, int64_t&) {
        return (Result<uint64_t>(4));
      });

  // Set up expectations for load methods
  ON_CALL(*text_prefiller, is_loaded()).WillByDefault(Return(true));

  std::unique_ptr<executorch::llm::Stats> stats =
      std::make_unique<executorch::llm::Stats>();
  // Create a TextTokenGenerator
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());

  // Create a Runner with our mocked components
  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::move(tokenizer),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));

  // Load
  runner.load();

  // Call warmup
  Error err = runner.warmup("test prompt", 5);

  // Verify the result
  EXPECT_EQ(err, Error::Ok);
}

// Test that is_loaded() returns true when components are initialized
TEST_F(RunnerTest, IsLoadedReturnsTrueWhenComponentsInitialized) {
  // Create mock instances using helper functions
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());

  std::unique_ptr<executorch::llm::Stats> stats =
      std::make_unique<executorch::llm::Stats>();
  // Create a real TextTokenGenerator
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());

  // Create a Runner with our mocked components
  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));

  // Load
  runner.load();

  // Verify is_loaded returns true
  EXPECT_TRUE(runner.is_loaded());
}

// Test that prefill() returns the predicted next token
TEST_F(RunnerTest, PrefillReturnsNextToken) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());

  ON_CALL(*tokenizer, encode(_, _, _))
      .WillByDefault([&](const std::string&, int8_t, int8_t) {
        return ::tokenizers::Result<std::vector<uint64_t>>(
            std::vector<uint64_t>{1, 2, 3});
      });

  ON_CALL(*text_prefiller, prefill(_, _))
      .WillByDefault([&](std::vector<uint64_t>& tokens, int64_t& pos) {
        pos += tokens.size();
        return Result<uint64_t>(42);
      });

  ON_CALL(*text_prefiller, is_loaded()).WillByDefault(Return(true));

  std::unique_ptr<executorch::llm::Stats> stats =
      std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());

  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));

  runner.load();

  auto result = runner.prefill("system prompt", 1, 0);
  EXPECT_TRUE(result.ok());
  EXPECT_EQ(result.get(), 42);
}

// Test the prefill() → generate("") workflow
TEST_F(RunnerTest, PrefillThenGenerateEmpty) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());

  ON_CALL(*tokenizer, encode(_, _, _))
      .WillByDefault([&](const std::string&, int8_t, int8_t) {
        return ::tokenizers::Result<std::vector<uint64_t>>(
            std::vector<uint64_t>{1, 2, 3});
      });

  ON_CALL(*text_prefiller, prefill(_, _))
      .WillByDefault([&](std::vector<uint64_t>& tokens, int64_t& pos) {
        pos += tokens.size();
        return Result<uint64_t>(4);
      });

  ON_CALL(*text_prefiller, is_loaded()).WillByDefault(Return(true));

  std::unique_ptr<executorch::llm::Stats> stats =
      std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());

  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));

  runner.load();

  // Prefill first
  auto prefill_result = runner.prefill("system prompt", 1, 0);
  EXPECT_TRUE(prefill_result.ok());

  // Generate with empty prompt — should consume prefill_next_token_
  GenerationConfig config;
  config.max_new_tokens = 5;
  config.echo = false;

  CallbackCounter counter;
  Error err = runner.generate("", config, [&counter](const std::string& token) {
    counter.callback(token);
  });

  EXPECT_EQ(err, Error::Ok);
  // First token from prefill + remaining from decode loop
  EXPECT_EQ(counter.getCount(), config.max_new_tokens);
}

// Test that generate("") without prior prefill() returns an error
TEST_F(RunnerTest, GenerateEmptyWithoutPrefillFails) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());

  ON_CALL(*text_prefiller, is_loaded()).WillByDefault(Return(true));

  std::unique_ptr<executorch::llm::Stats> stats =
      std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());

  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(),
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));

  runner.load();

  GenerationConfig config;
  Error err = runner.generate("", config);
  EXPECT_EQ(err, Error::InvalidState);
}

// Test that TextTokenGenerator works correctly in non-kv-cache mode.
// Exercises the code path fixed by reserving capacity before from_blob:
// without reserve(), vector reallocation would invalidate the data pointer.
TEST_F(RunnerTest, NonKvCacheGenerateCompletesSuccessfully) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();

  // In non-kv-cache mode, the input tensor should grow by 1 token each step.
  // Verify data is readable each time (catches dangling pointers under ASan).
  int step_count = 0;
  ON_CALL(*text_decoder_runner, step)
      .WillByDefault(
          [&](executorch::extension::TensorPtr& tokens_tensor, int64_t) {
            // Initial tokens = 4 (prompt 1,2,3 + prefill token 4).
            // Each step appends one token before the next call.
            int64_t expected_size = 4 + step_count;
            EXPECT_EQ(tokens_tensor->size(1), expected_size);

            // Read data to verify the pointer is still valid.
            auto* data = tokens_tensor->const_data_ptr<int64_t>();
            EXPECT_EQ(data[0], 1); // first prompt token
            EXPECT_EQ(data[1], 2);
            EXPECT_EQ(data[2], 3);
            EXPECT_EQ(data[3], 4); // prefill token

            step_count++;
            return Result<executorch::aten::Tensor>(tensor);
          });

  Stats stats;
  auto eos_ids = std::make_unique<std::unordered_set<uint64_t>>(
      std::unordered_set<uint64_t>{100});
  TextTokenGenerator generator(
      tokenizer.get(),
      text_decoder_runner.get(),
      false, // use_kv_cache = false
      std::move(eos_ids),
      &stats);

  // 4 tokens: prompt (1,2,3) + prefill token (4)
  std::vector<uint64_t> tokens = {1, 2, 3, 4};
  // Generate enough tokens that the vector would reallocate without reserve.
  int32_t max_new_tokens = 20;

  auto result = generator.generate(
      tokens, 4, max_new_tokens, 0.0f, [](const std::string&) {});

  EXPECT_TRUE(result.ok());
  EXPECT_EQ(result.get(), max_new_tokens);
  EXPECT_EQ(step_count, max_new_tokens);
}

TEST_F(RunnerTest, Int32TokenInputsPreserveValuesAndStorage) {
  for (bool use_kv_cache : {false, true}) {
    SCOPED_TRACE(use_kv_cache);
    auto tokenizer = createMockTokenizer();
    auto decoder = createMockTextDecoderRunner();
    EXPECT_CALL(*decoder, token_input_scalar_type()).WillOnce([]() {
      return Result<executorch::aten::ScalarType>(
          executorch::aten::ScalarType::Int);
    });
    int step_count = 0;
    const int32_t* storage = nullptr;
    EXPECT_CALL(*decoder, step(_, _))
        .Times(20)
        .WillRepeatedly([&](executorch::extension::TensorPtr& tokens,
                            int64_t pos) {
          EXPECT_EQ(tokens->scalar_type(), executorch::aten::ScalarType::Int);
          EXPECT_EQ(tokens->size(1), use_kv_cache ? 1 : 4 + step_count);
          EXPECT_EQ(pos, 4 + step_count);
          const auto* data = tokens->const_data_ptr<int32_t>();
          if (storage == nullptr) {
            storage = data;
          }
          EXPECT_EQ(storage, data);
          if (use_kv_cache) {
            EXPECT_EQ(data[0], step_count == 0 ? 4 : 3);
          } else {
            for (int index = 0; index < 4; ++index) {
              EXPECT_EQ(data[index], index + 1);
            }
            for (int index = 4; index < tokens->size(1); ++index) {
              EXPECT_EQ(data[index], 3);
            }
          }
          ++step_count;
          return Result<executorch::aten::Tensor>(tensor);
        });
    auto eos_ids = std::make_unique<std::unordered_set<uint64_t>>();
    TextTokenGenerator generator(
        tokenizer.get(),
        decoder.get(),
        use_kv_cache,
        std::move(eos_ids),
        &stats_);
    auto result = generator.generate(
        {1, 2, 3, 4}, 4, 20, 0.0f, [](const std::string&) {});
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.get(), 20);
    EXPECT_EQ(step_count, 20);
  }
}

TEST_F(RunnerTest, TokenInputMetadataErrorsPreventExecution) {
  for (bool metadata_failure : {false, true}) {
    SCOPED_TRACE(metadata_failure);
    auto tokenizer = createMockTokenizer();
    auto decoder = createMockTextDecoderRunner();
    EXPECT_CALL(*decoder, token_input_scalar_type())
        .WillOnce([metadata_failure]() {
          return metadata_failure
              ? Result<executorch::aten::ScalarType>(Error::InvalidState)
              : Result<executorch::aten::ScalarType>(
                    executorch::aten::ScalarType::Float);
        });
    EXPECT_CALL(*decoder, step(_, _)).Times(0);
    auto generator =
        createTextTokenGenerator(tokenizer.get(), decoder.get(), &stats_);
    auto result = generator->generate({4}, 4, 1);
    EXPECT_EQ(
        result.error(),
        metadata_failure ? Error::InvalidState : Error::InvalidArgument);
  }
}

TEST_F(RunnerTest, Int32TokenInputRejectsOverflow) {
  auto tokenizer = createMockTokenizer();
  auto decoder = createMockTextDecoderRunner();
  EXPECT_CALL(*decoder, token_input_scalar_type()).WillOnce([]() {
    return Result<executorch::aten::ScalarType>(
        executorch::aten::ScalarType::Int);
  });
  EXPECT_CALL(*decoder, step(_, _)).Times(0);
  auto generator =
      createTextTokenGenerator(tokenizer.get(), decoder.get(), &stats_);
  auto result = generator->generate(
      {static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1}, 4, 1);
  EXPECT_EQ(result.error(), Error::InvalidArgument);
}

TEST_F(RunnerTest, Int64TokenInputsPreserveValuesAboveInt32) {
  const uint64_t token =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1;
  for (bool use_kv_cache : {false, true}) {
    SCOPED_TRACE(use_kv_cache);
    auto tokenizer = createMockTokenizer();
    auto decoder = createMockTextDecoderRunner();
    EXPECT_CALL(*decoder, token_input_scalar_type()).WillOnce([]() {
      return Result<executorch::aten::ScalarType>(
          executorch::aten::ScalarType::Long);
    });
    EXPECT_CALL(*decoder, step(_, _))
        .WillOnce([&](executorch::extension::TensorPtr& tokens, int64_t) {
          EXPECT_EQ(tokens->scalar_type(), executorch::aten::ScalarType::Long);
          EXPECT_EQ(tokens->const_data_ptr<int64_t>()[0], token);
          return Result<executorch::aten::Tensor>(tensor);
        });
    TextTokenGenerator generator(
        tokenizer.get(),
        decoder.get(),
        use_kv_cache,
        std::make_unique<std::unordered_set<uint64_t>>(),
        &stats_);
    auto result =
        generator.generate({token}, 4, 1, 0.0f, [](const std::string&) {});
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.get(), 1);
  }
}

// Test that multi-turn generation with seq_len correctly accounts for pos_.
// Regression test for a bug where max_context_len was pre-adjusted by pos_,
// causing resolve_max_new_tokens to under-count occupied positions when
// seq_len is set.
TEST_F(RunnerTest, MultiTurnWithSeqLenRespectsPos) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  auto text_prefiller = createMockTextPrefiller(text_decoder_runner.get());

  ON_CALL(*tokenizer, encode(_, _, _))
      .WillByDefault([&](const std::string&, int8_t, int8_t) {
        return ::tokenizers::Result<std::vector<uint64_t>>(
            std::vector<uint64_t>{1, 2, 3});
      });

  ON_CALL(*text_prefiller, prefill(_, _))
      .WillByDefault([&](std::vector<uint64_t>& tokens, int64_t& pos) {
        pos += tokens.size();
        return Result<uint64_t>(4);
      });

  ON_CALL(*text_prefiller, is_loaded()).WillByDefault(Return(true));

  std::unique_ptr<executorch::llm::Stats> stats =
      std::make_unique<executorch::llm::Stats>();
  auto text_token_generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), stats.get());

  auto module = std::make_unique<MockModule>();
  auto io_manager =
      std::make_unique<executorch::extension::llm::IOManager>(*module);
  TextLLMRunner runner(
      createDefaultMetadata(), // kMaxContextLen = 128
      std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
      std::move(module),
      std::move(text_decoder_runner),
      std::unique_ptr<::executorch::extension::llm::TextPrefiller>(
          text_prefiller.release()),
      std::move(io_manager),
      std::move(text_token_generator),
      std::move(stats));

  runner.load();

  // First turn: advance pos_ to 7 (3 prompt + 4 generated)
  GenerationConfig config1;
  config1.max_new_tokens = 5; // prefill generates 1, loop generates 4
  config1.echo = false;
  Error err1 = runner.generate("first turn", config1);
  EXPECT_EQ(err1, Error::Ok);

  // Second turn with seq_len=20: pos_ is now 7, prompt adds 3 more → pos_=10
  // Correct max_new_tokens = min(20, 128) - 10 = 10
  // Bug would give: min(20, 128-7) - 3 = 17
  GenerationConfig config2;
  config2.seq_len = 20;
  config2.echo = false;

  CallbackCounter counter;
  Error err2 = runner.generate(
      "second turn", config2, [&counter](const std::string& token) {
        counter.callback(token);
      });

  EXPECT_EQ(err2, Error::Ok);
  // With correct pos_ accounting: min(20, 128) - 10 = 10 new tokens
  EXPECT_EQ(counter.getCount(), 10);
}

// Verify that a LogitProcessor injected into TextTokenGenerator actually
// affects token selection. Without the processor, greedy argmax of
// {0.1, 0.2, 0.3, 0.4} picks token 3. Masking token 3 should pick token 2.
TEST_F(RunnerTest, TextTokenGeneratorWithProcessorMasksToken) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  Stats stats;
  auto generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), &stats);

  generator->add_logit_processor(
      std::make_shared<MaskTokenProcessor>(/*banned_token=*/3));

  std::vector<uint64_t> generated_tokens;
  ON_CALL(*tokenizer, decode)
      .WillByDefault(
          [&](uint64_t,
              uint64_t cur,
              bool) -> ::tokenizers::Result<std::string> {
            generated_tokens.push_back(cur);
            return ::tokenizers::Result<std::string>(std::string("token"));
          });

  std::vector<uint64_t> tokens = {1, 2, 3};
  auto result =
      generator->generate(tokens, 3, 3, 0.0f, [](const std::string&) {});

  EXPECT_TRUE(result.ok());
  const std::vector<uint64_t> expected(3, 2);
  EXPECT_EQ(generated_tokens, expected);
}

// Multiple processors in chain should all take effect.
TEST_F(RunnerTest, TextTokenGeneratorProcessorChainMasksMultipleTokens) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  Stats stats;
  auto generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), &stats);

  generator->add_logit_processor(
      std::make_shared<MaskTokenProcessor>(/*banned_token=*/3));
  generator->add_logit_processor(
      std::make_shared<MaskTokenProcessor>(/*banned_token=*/2));

  std::vector<uint64_t> generated_tokens;
  ON_CALL(*tokenizer, decode)
      .WillByDefault(
          [&](uint64_t,
              uint64_t cur,
              bool) -> ::tokenizers::Result<std::string> {
            generated_tokens.push_back(cur);
            return ::tokenizers::Result<std::string>(std::string("token"));
          });

  std::vector<uint64_t> tokens = {1, 2, 3};
  auto result =
      generator->generate(tokens, 3, 3, 0.0f, [](const std::string&) {});

  EXPECT_TRUE(result.ok());
  const std::vector<uint64_t> expected(3, 1);
  EXPECT_EQ(generated_tokens, expected);
}

TEST_F(RunnerTest, TextTokenGeneratorRejectsTemperatureOutOfRange) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  Stats stats;
  auto generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), &stats);

  std::vector<uint64_t> tokens = {1, 2, 3};
  EXPECT_CALL(*text_decoder_runner, step(_, _)).Times(0);

  EXPECT_EQ(
      generator->generate(tokens, 3, 3, -0.1f, [](const std::string&) {})
          .error(),
      Error::InvalidArgument);
  EXPECT_EQ(
      generator->generate(tokens, 3, 3, 1.1f, [](const std::string&) {})
          .error(),
      Error::InvalidArgument);
}

// Without any processors, greedy argmax picks token 3 (zero-overhead path).
TEST_F(RunnerTest, TextTokenGeneratorWithoutProcessorPicksArgmax) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  Stats stats;
  auto generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), &stats);

  std::vector<uint64_t> generated_tokens;
  ON_CALL(*tokenizer, decode)
      .WillByDefault(
          [&](uint64_t,
              uint64_t cur,
              bool) -> ::tokenizers::Result<std::string> {
            generated_tokens.push_back(cur);
            return ::tokenizers::Result<std::string>(std::string("token"));
          });

  std::vector<uint64_t> tokens = {1, 2, 3};
  auto result =
      generator->generate(tokens, 3, 3, 0.0f, [](const std::string&) {});

  EXPECT_TRUE(result.ok());
  const std::vector<uint64_t> expected(3, 3);
  EXPECT_EQ(generated_tokens, expected);
}

// TextTokenGenerator::generate() clears an earlier stop() by default, so code
// that calls the generator directly keeps decoding as before.
TEST_F(RunnerTest, TextTokenGeneratorClearsEarlierStopByDefault) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  EXPECT_CALL(*text_decoder_runner, step(_, _)).Times(3);
  Stats stats;
  auto generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), &stats);

  generator->stop();
  std::vector<uint64_t> tokens = {1, 2, 3};
  auto result =
      generator->generate(tokens, 3, 3, 0.0f, [](const std::string&) {});

  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.get(), 3);
}

// With clear_pending_stop = false, an earlier stop() ends generate() before
// the decoder runs.
TEST_F(RunnerTest, TextTokenGeneratorKeepsPendingStopWhenAsked) {
  auto tokenizer = createMockTokenizer();
  auto text_decoder_runner = createMockTextDecoderRunner();
  EXPECT_CALL(*text_decoder_runner, step(_, _)).Times(0);
  Stats stats;
  auto generator = createTextTokenGenerator(
      tokenizer.get(), text_decoder_runner.get(), &stats);

  generator->stop();
  std::vector<uint64_t> tokens = {1, 2, 3};
  auto result = generator->generate(
      tokens,
      3,
      3,
      0.0f,
      [](const std::string&) {},
      /*clear_pending_stop=*/false);

  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.get(), 0);
}

} // namespace

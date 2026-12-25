/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 * @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
 */

#include <executorch/extension/llm/runner/io_manager/io_manager.h>
#include <executorch/extension/llm/runner/multimodal_decoder_runner.h>
#include <executorch/extension/llm/runner/multimodal_input.h>
#include <executorch/extension/llm/runner/multimodal_prefiller.h>
#include <executorch/extension/llm/runner/multimodal_runner.h>
#include <executorch/extension/llm/runner/test/runner_test_helpers.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

using namespace ::testing;
using executorch::extension::llm::GenerationConfig;
using executorch::extension::llm::MultimodalDecoderRunner;
using executorch::extension::llm::MultimodalInput;
using executorch::extension::llm::MultimodalPrefiller;
using executorch::extension::llm::MultimodalRunner;
using executorch::extension::llm::runner_test::CallbackCounter;
using executorch::extension::llm::runner_test::MockModule;
using executorch::extension::llm::runner_test::MockTextDecoderRunner;
using executorch::extension::llm::runner_test::RunnerTest;
using executorch::runtime::Error;
using executorch::runtime::Result;

namespace {
class MockMultimodalPrefiller : public MultimodalPrefiller {
 public:
  MockMultimodalPrefiller()
      : MultimodalPrefiller(nullptr, nullptr, nullptr, nullptr) {}
  MOCK_METHOD(
      Result<uint64_t>,
      prefill,
      (const MultimodalInput&, int64_t&, int32_t, int32_t),
      (override));
  MOCK_METHOD(::executorch::runtime::Error, load, (), (override));
  MOCK_METHOD(bool, is_method_loaded, (), (override));
};

// Builds a MultimodalRunner around a mocked prefiller and the mocked text
// decoder that the token generator steps.
class MultimodalRunnerTest : public RunnerTest {
 protected:
  void SetUp() override {
    RunnerTest::SetUp();
    auto tokenizer = createMockTokenizer();
    auto text_decoder_runner = createMockTextDecoderRunner();
    decoder_ = text_decoder_runner.get();
    auto prefiller = std::make_unique<NiceMock<MockMultimodalPrefiller>>();
    prefiller_ = prefiller.get();
    ON_CALL(*prefiller_, is_method_loaded()).WillByDefault([this] {
      return loaded_;
    });
    ON_CALL(*prefiller_, load()).WillByDefault([this] {
      loaded_ = true;
      return Error::Ok;
    });
    ON_CALL(*prefiller_, prefill(_, _, _, _))
        .WillByDefault(
            [](const MultimodalInput&, int64_t& pos, int32_t, int32_t) {
              pos += 3;
              return Result<uint64_t>(4);
            });
    auto stats = std::make_unique<executorch::llm::Stats>();
    auto generator = createTextTokenGenerator(
        tokenizer.get(), text_decoder_runner.get(), stats.get());
    auto module = std::make_unique<MockModule>();
    auto io_manager =
        std::make_unique<executorch::extension::llm::IOManager>(*module);
    // Owned by the runner but never stepped: the generator steps the mock.
    auto multimodal_decoder = std::make_unique<MultimodalDecoderRunner>(
        module.get(), io_manager.get());
    runner_ = std::make_unique<MultimodalRunner>(
        createDefaultMetadata(),
        std::unique_ptr<::tokenizers::Tokenizer>(tokenizer.release()),
        std::move(module),
        std::move(multimodal_decoder),
        std::move(prefiller),
        std::move(io_manager),
        std::move(generator),
        std::move(stats));
    // The generator holds a raw pointer to the mock decoder; keep it alive.
    decoder_owner_ = std::move(text_decoder_runner);
  }

  int generate(const std::string& prompt) {
    GenerationConfig config;
    config.max_new_tokens = 10;
    config.echo = false;
    CallbackCounter counter;
    EXPECT_EQ(
        runner_->generate(
            prompt,
            config,
            [&counter](const std::string& token) { counter.callback(token); }),
        Error::Ok);
    return counter.getCount();
  }

  bool loaded_ = true;
  MockTextDecoderRunner* decoder_ = nullptr;
  NiceMock<MockMultimodalPrefiller>* prefiller_ = nullptr;
  std::unique_ptr<MockTextDecoderRunner> decoder_owner_;
  std::unique_ptr<MultimodalRunner> runner_;
};

// A stop() during prefill() ends the generate() that follows it.
TEST_F(MultimodalRunnerTest, StopDuringPrefillCallEndsTheGenerateThatFollows) {
  EXPECT_CALL(*decoder_, step(_, _)).Times(0);
  int prefill_calls = 0;
  ON_CALL(*prefiller_, prefill(_, _, _, _))
      .WillByDefault(
          [&](const MultimodalInput&, int64_t& pos, int32_t, int32_t) {
            if (++prefill_calls == 1) {
              runner_->stop(); // the user cancels during the image prefill
            }
            pos += 3;
            return Result<uint64_t>(4);
          });

  std::vector<MultimodalInput> image;
  image.emplace_back(MultimodalInput(std::string("image stand-in")));
  ASSERT_TRUE(runner_->prefill(image).ok());

  EXPECT_EQ(generate("describe it"), 0);
}

// A stop() between prefill() and the generate() that continues it ends that
// generate().
TEST_F(MultimodalRunnerTest, StopBetweenPrefillAndGenerateEndsTheGenerate) {
  EXPECT_CALL(*decoder_, step(_, _)).Times(0);
  std::vector<MultimodalInput> image;
  image.emplace_back(MultimodalInput(std::string("image stand-in")));
  ASSERT_TRUE(runner_->prefill(image).ok());
  runner_->stop();

  EXPECT_EQ(generate("describe it"), 0);
}

// A generate() that starts already stopped does not echo its prompt either.
TEST_F(MultimodalRunnerTest, StoppedTurnDoesNotEchoThePrompt) {
  std::vector<MultimodalInput> image;
  image.emplace_back(MultimodalInput(std::string("image stand-in")));
  GenerationConfig config;
  config.max_new_tokens = 10;
  config.echo = true;
  std::vector<std::string> emitted;
  auto record = [&](const std::string& piece) { emitted.push_back(piece); };

  ASSERT_TRUE(runner_->prefill(image).ok());
  runner_->stop();
  EXPECT_EQ(runner_->generate("describe it", config, record), Error::Ok);
  EXPECT_THAT(emitted, IsEmpty());

  // The next turn echoes as usual.
  EXPECT_EQ(runner_->generate("describe it", config, record), Error::Ok);
  ASSERT_EQ(emitted.size(), 11);
  EXPECT_EQ(emitted[0], "describe it");
}

// reset() drops the pending prefill, so a stop() after it does nothing.
TEST_F(MultimodalRunnerTest, StopAfterResetDoesNothing) {
  std::vector<MultimodalInput> image;
  image.emplace_back(MultimodalInput(std::string("image stand-in")));
  ASSERT_TRUE(runner_->prefill(image).ok());
  runner_->reset();
  runner_->stop();

  EXPECT_EQ(generate("describe it"), 10);
}

// A generate() that fails still consumes the pending prefill, so a stop()
// made during that prefill does not carry into the generate() after it.
TEST_F(MultimodalRunnerTest, FailedGenerateDropsThePendingPrefill) {
  int prefill_calls = 0;
  ON_CALL(*prefiller_, prefill(_, _, _, _))
      .WillByDefault(
          [&](const MultimodalInput&, int64_t& pos, int32_t, int32_t) {
            ++prefill_calls;
            if (prefill_calls == 1) {
              runner_->stop(); // the user cancels during the image prefill
            }
            if (prefill_calls == 2) {
              return Result<uint64_t>(Error::Internal); // generate() fails
            }
            pos += 3;
            return Result<uint64_t>(4);
          });
  std::vector<MultimodalInput> image;
  image.emplace_back(MultimodalInput(std::string("image stand-in")));
  ASSERT_TRUE(runner_->prefill(image).ok());
  GenerationConfig config;
  config.max_new_tokens = 10;
  EXPECT_EQ(runner_->generate("describe it", config), Error::Internal);

  EXPECT_EQ(generate("describe it"), 10);
}

// A stop() that ended one generation does not carry into the next.
TEST_F(MultimodalRunnerTest, StopThatEndedAGenerationDoesNotCarryIntoTheNext) {
  int prefill_calls = 0;
  ON_CALL(*prefiller_, prefill(_, _, _, _))
      .WillByDefault(
          [&](const MultimodalInput&, int64_t& pos, int32_t, int32_t) {
            if (++prefill_calls == 1) {
              runner_->stop();
            }
            pos += 3;
            return Result<uint64_t>(4);
          });

  EXPECT_EQ(generate("first"), 0);
  EXPECT_EQ(generate("second"), 10);
}

// A stop() left over from an earlier generation is cleared when a prefill()
// starts a new turn.
TEST_F(MultimodalRunnerTest, StopBeforePrefillCallDoesNotCarryOver) {
  int prefill_calls = 0;
  ON_CALL(*prefiller_, prefill(_, _, _, _))
      .WillByDefault(
          [&](const MultimodalInput&, int64_t& pos, int32_t, int32_t) {
            if (++prefill_calls == 1) {
              runner_->stop();
            }
            pos += 3;
            return Result<uint64_t>(4);
          });
  EXPECT_EQ(generate("first"), 0);

  std::vector<MultimodalInput> image;
  image.emplace_back(MultimodalInput(std::string("image stand-in")));
  ASSERT_TRUE(runner_->prefill(image).ok());

  EXPECT_EQ(generate("describe it"), 10);
}

// generate() consumes the pending prefill, so a stop() that ended it does not
// carry into the next generate().
TEST_F(MultimodalRunnerTest, StopAfterGenerateDoesNotCarryIntoTheNext) {
  int prefill_calls = 0;
  ON_CALL(*prefiller_, prefill(_, _, _, _))
      .WillByDefault(
          [&](const MultimodalInput&, int64_t& pos, int32_t, int32_t) {
            if (++prefill_calls == 1) {
              runner_->stop();
            }
            pos += 3;
            return Result<uint64_t>(4);
          });
  std::vector<MultimodalInput> image;
  image.emplace_back(MultimodalInput(std::string("image stand-in")));
  ASSERT_TRUE(runner_->prefill(image).ok());
  EXPECT_EQ(generate("describe it"), 0);

  EXPECT_EQ(generate("and again"), 10);
}

// A generate() rejected for empty input still ends the turn, so a stop()
// after it does nothing.
TEST_F(MultimodalRunnerTest, RejectedEmptyGenerateEndsTheTurn) {
  std::vector<MultimodalInput> image;
  image.emplace_back(MultimodalInput(std::string("image stand-in")));
  ASSERT_TRUE(runner_->prefill(image).ok());
  GenerationConfig config;
  config.max_new_tokens = 10;
  EXPECT_EQ(runner_->generate("", config), Error::InvalidArgument);
  runner_->stop();

  EXPECT_EQ(generate("describe it"), 10);
}

// An empty prefill() is rejected and starts no turn, so a stop() after it does
// nothing.
TEST_F(MultimodalRunnerTest, EmptyPrefillStartsNoTurn) {
  EXPECT_EQ(
      runner_->prefill(std::vector<MultimodalInput>{}).error(),
      Error::InvalidArgument);
  runner_->stop();

  EXPECT_EQ(generate("describe it"), 10);
}

// A stop() during the lazy load() in generate() ends that generation.
TEST_F(MultimodalRunnerTest, StopDuringLazyLoadEndsGeneration) {
  EXPECT_CALL(*decoder_, step(_, _)).Times(0);
  loaded_ = false;
  ON_CALL(*prefiller_, load()).WillByDefault([this] {
    runner_->stop(); // the user cancels while the model loads
    loaded_ = true;
    return Error::Ok;
  });

  EXPECT_EQ(generate("describe it"), 0);
}

} // namespace

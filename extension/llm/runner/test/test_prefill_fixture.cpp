/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 * @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
 */

#include <executorch/extension/llm/runner/llm_runner_helper.h>
#include <executorch/extension/llm/runner/text_llm_runner.h>
#include <executorch/extension/module/module.h>
#include <executorch/runtime/platform/runtime.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdlib>

using namespace ::testing;
using executorch::extension::Module;
using executorch::extension::llm::create_text_llm_runner;
using executorch::runtime::Error;

namespace {
class MockTokenizer : public ::tokenizers::Tokenizer {
 public:
  MockTokenizer() {
    initialized_ = true;
    vocab_size_ = 32;
  }

  MOCK_METHOD(::tokenizers::Error, load, (const std::string&), (override));
  MOCK_METHOD(
      ::tokenizers::Result<std::vector<uint64_t>>,
      encode,
      (const std::string&, int8_t, int8_t),
      (const, override));
  MOCK_METHOD(
      ::tokenizers::Result<std::string>,
      decode,
      (uint64_t, uint64_t, bool),
      (const, override));
  MOCK_METHOD(
      ::tokenizers::Result<std::string>,
      id_to_piece,
      (uint64_t),
      (const, override));
  MOCK_METHOD(
      ::tokenizers::Result<uint64_t>,
      piece_to_id,
      (const std::string&),
      (const, override));
};

struct Fixture {
  const char* env;
  int64_t input_bound;
  uint64_t next_token;
};

class PrefillFixtureTest : public TestWithParam<Fixture> {};

TEST_P(PrefillFixtureTest, FactoryPrefillsEightTokensWithinMethodBound) {
  executorch::runtime::runtime_init();
  const auto fixture = GetParam();
  const char* model_path = std::getenv(fixture.env);
  ASSERT_NE(model_path, nullptr) << "Missing fixture: " << fixture.env;
  Module module(model_path, Module::LoadMode::File);
  auto meta = module.method_meta("forward");
  ASSERT_TRUE(meta.ok());
  ASSERT_EQ(meta->num_inputs(), 2);
  auto tokens = meta->input_tensor_meta(0);
  ASSERT_TRUE(tokens.ok());
  ASSERT_EQ(tokens->sizes().size(), 2);
  EXPECT_EQ(tokens->sizes()[0], 1);
  EXPECT_EQ(tokens->sizes()[1], fixture.input_bound);
  auto seq_len = module.get("get_max_seq_len");
  auto context_len = module.get("get_max_context_len");
  ASSERT_TRUE(seq_len.ok());
  ASSERT_TRUE(context_len.ok());
  EXPECT_EQ(seq_len->toInt(), 8);
  EXPECT_EQ(context_len->toInt(), 16);

  auto tokenizer = std::make_unique<StrictMock<MockTokenizer>>();
  EXPECT_CALL(*tokenizer, encode("eight tokens", 0, 0))
      .WillOnce([](const std::string&, int8_t, int8_t) {
        return ::tokenizers::Result<std::vector<uint64_t>>(
            std::vector<uint64_t>(8, 1));
      });
  auto runner = create_text_llm_runner(
      model_path,
      std::move(tokenizer),
      std::vector<std::string>{},
      0.0f,
      nullptr,
      "forward",
      Module::LoadMode::File);
  ASSERT_NE(runner, nullptr);
  ASSERT_EQ(runner->load(), Error::Ok);
  auto result = runner->prefill("eight tokens", 0, 0);
  ASSERT_TRUE(result.ok()) << static_cast<int>(result.error());
  // The model's peak is calls + 2 * sum(tokens) + start_pos. A 7+1
  // prefill ends at 2+2+7; eight single-token calls end at 8+2+7.
  EXPECT_EQ(result.get(), fixture.next_token);
}

INSTANTIATE_TEST_SUITE_P(
    BoundedInputs,
    PrefillFixtureTest,
    Values(
        Fixture{"ET_PREFILL_DYNAMIC_PATH", 7, 11},
        Fixture{"ET_PREFILL_STATIC_PATH", 1, 17}));

TEST(NonKVPrefillFixtureTest, FactoryKeepsEntireNonKVPrompt) {
  executorch::runtime::runtime_init();
  const char* model_path = std::getenv("ET_PREFILL_NON_KV_PATH");
  ASSERT_NE(model_path, nullptr);
  Module module(model_path, Module::LoadMode::File);
  auto meta = module.method_meta("forward");
  ASSERT_TRUE(meta.ok());
  ASSERT_EQ(meta->num_inputs(), 1);
  auto tokens = meta->input_tensor_meta(0);
  ASSERT_TRUE(tokens.ok());
  EXPECT_EQ(tokens->sizes()[1], 4);
  auto seq_len = module.get("get_max_seq_len");
  ASSERT_TRUE(seq_len.ok());
  EXPECT_EQ(seq_len->toInt(), 8);

  auto tokenizer = std::make_unique<StrictMock<MockTokenizer>>();
  EXPECT_CALL(*tokenizer, encode(_, 0, 0))
      .WillRepeatedly([](const std::string& prompt, int8_t, int8_t) {
        return ::tokenizers::Result<std::vector<uint64_t>>(
            std::vector<uint64_t>(prompt.size(), 1));
      });
  auto runner = create_text_llm_runner(
      model_path,
      std::move(tokenizer),
      std::vector<std::string>{},
      0.0f,
      nullptr,
      "forward",
      Module::LoadMode::File);
  ASSERT_NE(runner, nullptr);
  ASSERT_EQ(runner->load(), Error::Ok);

  auto full = runner->prefill("xxxx", 0, 0);
  ASSERT_TRUE(full.ok());
  EXPECT_EQ(full.get(), 9); // One call + twice the full prompt's sum.
  auto oversized = runner->prefill("xxxxx", 0, 0);
  ASSERT_FALSE(oversized.ok());
  EXPECT_EQ(oversized.error(), Error::InvalidArgument);
  auto short_prompt = runner->prefill("xx", 0, 0);
  ASSERT_TRUE(short_prompt.ok());
  // The rejected prompt must not execute a partial chunk; padding must not
  // change the last real token's logits.
  EXPECT_EQ(short_prompt.get(), 6); // Second call + twice the short sum.
}

struct ContextFixture {
  const char* env;
  bool has_ring_only_metadata;
  bool is_ring_only;
  int64_t max_seq_len;
};

class ContextFixtureTest : public TestWithParam<ContextFixture> {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
    const auto fixture = GetParam();
    const char* model_path = std::getenv(fixture.env);
    ASSERT_NE(model_path, nullptr) << "Missing fixture: " << fixture.env;
    Module module(model_path, Module::LoadMode::File);
    auto methods = module.method_names();
    ASSERT_TRUE(methods.ok());
    EXPECT_EQ(
        methods->count("get_is_ring_only"), fixture.has_ring_only_metadata);
    if (fixture.has_ring_only_metadata) {
      auto ring_only = module.get("get_is_ring_only");
      ASSERT_TRUE(ring_only.ok());
      ASSERT_TRUE(ring_only->isBool());
      EXPECT_EQ(ring_only->toBool(), fixture.is_ring_only);
    }
    auto max_seq_len = module.get("get_max_seq_len");
    ASSERT_TRUE(max_seq_len.ok());
    EXPECT_EQ(max_seq_len->toInt(), fixture.max_seq_len);

    auto tokenizer = std::make_unique<StrictMock<MockTokenizer>>();
    tokenizer_ = tokenizer.get();
    EXPECT_CALL(*tokenizer, encode(_, 0, 0))
        .WillRepeatedly([](const std::string& prompt, int8_t, int8_t) {
          return ::tokenizers::Result<std::vector<uint64_t>>(
              std::vector<uint64_t>(prompt.size(), 0));
        });
    EXPECT_CALL(*tokenizer, decode(_, _, _))
        .WillRepeatedly([](uint64_t, uint64_t, bool) {
          return ::tokenizers::Result<std::string>("token");
        });
    runner_ = create_text_llm_runner(
        model_path,
        std::move(tokenizer),
        std::vector<std::string>{},
        0.0f,
        nullptr,
        "forward",
        Module::LoadMode::File);
    ASSERT_NE(runner_, nullptr);
    ASSERT_EQ(runner_->load(), Error::Ok);
    config_.echo = false;
    config_.ignore_eos = true;
  }

  std::vector<std::string> output_;
  StrictMock<MockTokenizer>* tokenizer_ = nullptr;
  std::unique_ptr<executorch::extension::llm::TextLLMRunner> runner_;
  executorch::extension::llm::GenerationConfig config_;
};

TEST_P(ContextFixtureTest, MaxNewTokensUsesRemainingContext) {
  config_.max_new_tokens = 12;
  ASSERT_EQ(
      runner_->generate(
          std::string(8, 'x'),
          config_,
          [this](const auto& piece) { output_.push_back(piece); }),
      Error::Ok);
  // Full caches have 16 - 8 positions remaining; ring caches recycle them.
  const std::vector<std::string> expected(
      GetParam().is_ring_only ? 12 : 8, "token");
  EXPECT_EQ(output_, expected);
}

TEST_P(ContextFixtureTest, SeqLenBudgetIncludesPrompt) {
  config_.seq_len = 12;
  config_.max_new_tokens = 6;
  ASSERT_EQ(
      runner_->generate(
          std::string(8, 'x'),
          config_,
          [this](const auto& piece) { output_.push_back(piece); }),
      Error::Ok);
  const std::vector<std::string> expected(
      GetParam().is_ring_only ? 6 : 4, "token");
  EXPECT_EQ(output_, expected);
}

TEST_P(ContextFixtureTest, SecondTurnChecksCapacityBeforePrefill) {
  config_.max_new_tokens = 8;
  ASSERT_EQ(
      runner_->generate(
          std::string(8, 'x'),
          config_,
          [this](const auto& piece) { output_.push_back(piece); }),
      Error::Ok);
  EXPECT_EQ(output_, std::vector<std::string>(8, "token"));

  // Eight prompt tokens + seven decoded tokens leave pos_ at 15.
  config_.max_new_tokens = 2;
  config_.echo = true;
  for (const auto prompt_size : {1, 2}) {
    output_.clear();
    const std::string prompt(prompt_size, 'x');
    const auto error =
        runner_->generate(prompt, config_, [this](const auto& piece) {
          output_.push_back(piece);
        });
    if (GetParam().is_ring_only) {
      ASSERT_EQ(error, Error::Ok);
      const std::vector<std::string> expected{prompt, "token", "token"};
      EXPECT_EQ(output_, expected);
    } else {
      ASSERT_EQ(error, Error::InvalidArgument);
      EXPECT_TRUE(output_.empty());
    }
  }

  if (!GetParam().is_ring_only) {
    runner_->reset();
    config_.max_new_tokens = 1;
    config_.echo = false;
    // Two prefill calls + seven decode calls + this probe = 10. reset()
    // resets runner position, not the PTE's counter; rejected turns must not
    // execute the model or alter its mutable state.
    EXPECT_CALL(*tokenizer_, decode(10, 10, _))
        .WillOnce(Return(::tokenizers::Result<std::string>("token")));
    ASSERT_EQ(runner_->generate("x", config_), Error::Ok);
  }
}

INSTANTIATE_TEST_SUITE_P(
    CachePolicies,
    ContextFixtureTest,
    Values(
        ContextFixture{"ET_PREFILL_RING_ONLY_PATH", true, true, 16},
        ContextFixture{"ET_PREFILL_HYBRID_PATH", true, false, 8},
        ContextFixture{"ET_PREFILL_DYNAMIC_PATH", false, true, 8},
        ContextFixture{"ET_PREFILL_LEGACY_FULL_PATH", false, false, 16}));
} // namespace

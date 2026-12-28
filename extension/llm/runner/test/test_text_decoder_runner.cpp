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
#include <executorch/extension/llm/runner/llm_runner_helper.h>
#include <executorch/extension/llm/runner/multimodal_decoder_runner.h>
#include <executorch/extension/llm/runner/multimodal_prefiller.h>
#include <executorch/extension/llm/runner/multimodal_runner.h>
#include <executorch/extension/llm/runner/text_decoder_runner.h>
#include <executorch/extension/llm/runner/text_llm_runner.h>
#include <executorch/extension/llm/runner/text_prefiller.h>
#include <executorch/extension/llm/runner/text_token_generator.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cstdlib>
#include <limits>
#include <set>
#include <tuple>

using namespace ::testing;
using executorch::extension::Module;
using executorch::extension::llm::IOManager;
using executorch::extension::llm::TextDecoderRunner;
using executorch::runtime::Error;
using executorch::runtime::testing::TensorFactory;

namespace executorch::extension::llm {
struct RunnerFactoryTestAccess {
  static std::vector<const TextDecoderRunner*> decoders(
      const TextLLMRunner& runner) {
    std::vector<const TextDecoderRunner*> result{
        runner.text_decoder_runner_.get()};
    if (runner.decode_text_decoder_runner_) {
      result.push_back(runner.decode_text_decoder_runner_.get());
    }
    return result;
  }

  static std::vector<const TextDecoderRunner*> decoders(
      const MultimodalRunner& runner) {
    return {runner.text_decoder_runner_.get()};
  }
};
} // namespace executorch::extension::llm

namespace {
class MockModule : public Module {
 public:
  MockModule() : Module("") {}
};

class TokenInputModule : public Module {
 public:
  explicit TokenInputModule(const std::string& path) : Module(path) {}
  MOCK_METHOD(
      executorch::runtime::Result<std::vector<executorch::runtime::EValue>>,
      execute,
      (const std::string&, const std::vector<executorch::runtime::EValue>&),
      (override));
};

class LegacyTokenRunner : public TextDecoderRunner {
 public:
  using TextDecoderRunner::TextDecoderRunner;
  MOCK_METHOD(
      executorch::runtime::Result<executorch::aten::Tensor>,
      step,
      (executorch::extension::TensorPtr&, int64_t),
      (override));
};

class ModelTypedTokenRunner : public TextDecoderRunner {
 public:
  using TextDecoderRunner::TextDecoderRunner;

  executorch::runtime::Result<executorch::aten::ScalarType>
  token_input_scalar_type() const override {
    return executorch::aten::ScalarType::Int;
  }
};

class LegacyMetadataRunner : public LegacyTokenRunner {
 public:
  using LegacyTokenRunner::LegacyTokenRunner;
  bool is_method_loaded() override {
    return true;
  }
};

class DelegatingTokenRunner : public TextDecoderRunner {
 public:
  using TextDecoderRunner::TextDecoderRunner;

  executorch::runtime::Result<executorch::aten::ScalarType>
  token_input_scalar_type() const override {
    return model_token_input_scalar_type();
  }
};

class LegacyMultimodalTokenRunner
    : public executorch::extension::llm::MultimodalDecoderRunner {
 public:
  using MultimodalDecoderRunner::MultimodalDecoderRunner;
  MOCK_METHOD(
      executorch::runtime::Result<executorch::aten::Tensor>,
      step,
      (executorch::extension::TensorPtr&, int64_t),
      (override));
};

class RemappedMultimodalTokenRunner
    : public executorch::extension::llm::MultimodalDecoderRunner {
 public:
  using MultimodalDecoderRunner::MultimodalDecoderRunner;
  executorch::runtime::Result<executorch::aten::ScalarType>
  model_token_input_scalar_type() const override {
    return executorch::aten::ScalarType::Long;
  }
};

class MockMultimodalStorageRunner
    : public executorch::extension::llm::MultimodalDecoderRunner {
 public:
  using MultimodalDecoderRunner::MultimodalDecoderRunner;
  MOCK_METHOD(
      executorch::runtime::Result<executorch::aten::ScalarType>,
      token_input_scalar_type,
      (),
      (const, override));
};

class FixtureTokenizer : public tokenizers::Tokenizer {
 public:
  FixtureTokenizer() {
    initialized_ = true;
    vocab_size_ = 3;
    eos_tok_ = 99;
  }

  tokenizers::Error load(const std::string&) override {
    return tokenizers::Error::Ok;
  }

  tokenizers::Result<std::vector<uint64_t>>
  encode(const std::string&, int8_t, int8_t) const override {
    return std::vector<uint64_t>{7, 21};
  }

  tokenizers::Result<std::string> decode(uint64_t, uint64_t token, bool)
      const override {
    return std::to_string(token);
  }

  tokenizers::Result<std::string> id_to_piece(uint64_t token) const override {
    return std::to_string(token);
  }

  tokenizers::Result<uint64_t> piece_to_id(const std::string&) const override {
    return uint64_t{0};
  }
};

class TextDecoderRunnerTest : public Test {
 protected:
  void SetUp() override {
    mock_module_ = std::make_unique<MockModule>();
    io_manager_ =
        std::make_unique<executorch::extension::llm::IOManager>(*mock_module_);
    runner_ = std::make_unique<TextDecoderRunner>(
        mock_module_.get(), io_manager_.get());
  }

  std::unique_ptr<MockModule> mock_module_;
  std::unique_ptr<TextDecoderRunner> runner_;
  std::unique_ptr<IOManager> io_manager_;
};

class MultimodalTokenInputTest
    : public TextDecoderRunnerTest,
      public WithParamInterface<std::tuple<bool, bool>> {};

INSTANTIATE_TEST_SUITE_P(
    InputTypes,
    MultimodalTokenInputTest,
    Combine(Bool(), Bool()));

class CachePositionInputTest : public TextDecoderRunnerTest,
                               public WithParamInterface<bool> {};

INSTANTIATE_TEST_SUITE_P(InputTypes, CachePositionInputTest, Bool());

struct RunnerFactoryFixture {
  const char* env;
  bool multimodal;
  const char* expected_text;
};

class RunnerFactoryTest : public TextDecoderRunnerTest,
                          public WithParamInterface<RunnerFactoryFixture> {};

INSTANTIATE_TEST_SUITE_P(
    InputTypes,
    RunnerFactoryTest,
    Values(
        RunnerFactoryFixture{"ET_STATIC_INT32_PATH", false, "22"},
        RunnerFactoryFixture{"ET_STATIC_INT64_PATH", false, "22"},
        RunnerFactoryFixture{"ET_KV_INT32_PATH", false, "22"},
        RunnerFactoryFixture{"ET_KV_INT64_PATH", false, "22"},
        RunnerFactoryFixture{
            "ET_FACTORY_PREFILL_DECODE_INT32_PATH",
            false,
            "01"},
        RunnerFactoryFixture{"ET_MULTIMODAL_INT32_PATH", true, "01"},
        RunnerFactoryFixture{"ET_MULTIMODAL_INT64_PATH", true, "01"}));

// Test that method_name defaults to "forward"
TEST_F(TextDecoderRunnerTest, MethodNameDefaultsToForward) {
  EXPECT_EQ(runner_->method_name(), "forward");
}

TEST_F(TextDecoderRunnerTest, LegacyCustomRunnerDefaultsToInt64Tokens) {
  TextDecoderRunner runner(nullptr, nullptr);
  auto dtype = runner.token_input_scalar_type();
  ASSERT_TRUE(dtype.ok());
  EXPECT_EQ(*dtype, executorch::aten::ScalarType::Long);
}

TEST_F(TextDecoderRunnerTest, ModelDtypeFallbackDoesNotCallStorageOverride) {
  DelegatingTokenRunner runner(nullptr, nullptr);
  auto dtype = runner.token_input_scalar_type();
  ASSERT_TRUE(dtype.ok());
  EXPECT_EQ(*dtype, executorch::aten::ScalarType::Long);
  TextDecoderRunner typed(
      nullptr, nullptr, "forward", nullptr, nullptr, true, true);
  EXPECT_EQ(typed.model_token_input_scalar_type().error(), Error::InvalidState);
}

TEST_F(
    TextDecoderRunnerTest,
    NonIntegerMetadataUsesLegacyFallbackOrStrictError) {
  const char* path = std::getenv("ET_MULTIMODAL_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  Module model(path);
  IOManager io(model);
  for (bool use_model_dtype : {false, true}) {
    TextDecoderRunner runner(
        &model, &io, "text_decoder", nullptr, nullptr, true, use_model_dtype);
    auto dtype = runner.model_token_input_scalar_type();
    if (use_model_dtype) {
      EXPECT_EQ(dtype.error(), Error::InvalidArgument);
    } else {
      ASSERT_TRUE(dtype.ok());
      EXPECT_EQ(*dtype, executorch::aten::ScalarType::Long);
    }
  }
}

TEST_F(TextDecoderRunnerTest, LegacyPrefillWorksWithoutUsableTokenMetadata) {
  const char* path = std::getenv("ET_MULTIMODAL_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  Module model(path);
  IOManager io(model);
  auto logits = executorch::extension::make_tensor_ptr(
      {1, 3}, std::vector<float>{1, 2, 3});
  for (const char* method : {"text_decoder", "missing"}) {
    SCOPED_TRACE(method);
    TextDecoderRunner strict(&model, &io, method, nullptr, nullptr, true, true);
    EXPECT_FALSE(strict.model_token_input_scalar_type().ok());
    for (int chunk_size : {1, 8}) {
      for (bool parallel : {false, true}) {
        SCOPED_TRACE(chunk_size);
        SCOPED_TRACE(parallel);
        LegacyMetadataRunner runner(&model, &io, method);
        EXPECT_CALL(runner, step(_, _))
            .Times(parallel && chunk_size == 8 ? 1 : 2)
            .WillRepeatedly([&](executorch::extension::TensorPtr& tokens,
                                int64_t) {
              EXPECT_EQ(
                  tokens->scalar_type(), executorch::aten::ScalarType::Long);
              return executorch::runtime::Result<executorch::aten::Tensor>(
                  *logits);
            });
        executorch::extension::llm::TextPrefiller prefiller(
            &runner, true, parallel, chunk_size);
        std::vector<uint64_t> prompt{7, 11};
        int64_t position = 0;
        auto result = prefiller.prefill(prompt, position);
        ASSERT_TRUE(result.ok());
        EXPECT_EQ(*result, 2);
        EXPECT_EQ(position, 2);
      }
    }
  }
}

TEST_F(TextDecoderRunnerTest, LegacyMultimodalSubclassReceivesInt64Tokens) {
  const char* path = std::getenv("ET_MULTIMODAL_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  Module model(path);
  IOManager io(model);
  LegacyMultimodalTokenRunner runner(&model, &io);
  EXPECT_CALL(runner, step(_, _))
      .WillOnce([](executorch::extension::TensorPtr& tokens, int64_t) {
        EXPECT_EQ(tokens->scalar_type(), executorch::aten::ScalarType::Long);
        return executorch::runtime::Result<executorch::aten::Tensor>(
            Error::Internal);
      });
  executorch::extension::llm::TextTokenGenerator generator(
      nullptr,
      &runner,
      true,
      std::make_unique<std::unordered_set<uint64_t>>(),
      nullptr);
  EXPECT_EQ(generator.generate({7}, 0, 1).error(), Error::Internal);
}

TEST_F(TextDecoderRunnerTest, ModelTypedStorageDoesNotRestrictStepInputs) {
  const char* path = std::getenv("ET_KV_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  Module module(path);
  IOManager io(module);
  LegacyTokenRunner legacy(&module, &io);
  auto legacy_type = legacy.token_input_scalar_type();
  ASSERT_TRUE(legacy_type.ok());
  EXPECT_EQ(*legacy_type, executorch::aten::ScalarType::Long);

  TextDecoderRunner typed(
      &module,
      &io,
      "forward",
      nullptr,
      nullptr,
      true,
      /*use_model_token_dtype=*/true);
  auto model_type = typed.token_input_scalar_type();
  ASSERT_TRUE(model_type.ok());
  EXPECT_EQ(*model_type, executorch::aten::ScalarType::Int);
  auto tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int64_t>{7});
  TextDecoderRunner default_runner(&module, &io);
  EXPECT_TRUE(default_runner.step(tokens, 0).ok());
  EXPECT_TRUE(typed.step(tokens, 0).ok());
  ModelTypedTokenRunner overridden(&module, &io);
  EXPECT_TRUE(overridden.step(tokens, 0).ok());

  EXPECT_CALL(legacy, step(_, _))
      .Times(2)
      .WillRepeatedly([](executorch::extension::TensorPtr& tokens, int64_t) {
        EXPECT_EQ(tokens->scalar_type(), executorch::aten::ScalarType::Long);
        if (tokens->scalar_type() == executorch::aten::ScalarType::Long) {
          EXPECT_EQ(tokens->const_data_ptr<int64_t>()[0], 7);
        }
        return executorch::runtime::Result<executorch::aten::Tensor>(
            Error::Internal);
      });
  executorch::extension::llm::TextPrefiller prefiller(&legacy, true, true);
  std::vector<uint64_t> prompt{7};
  int64_t start_pos = 0;
  EXPECT_EQ(prefiller.prefill(prompt, start_pos).error(), Error::Internal);
  EXPECT_EQ(start_pos, 0);
  executorch::extension::llm::TextTokenGenerator generator(
      nullptr,
      &legacy,
      true,
      std::make_unique<std::unordered_set<uint64_t>>(),
      nullptr);
  EXPECT_EQ(generator.generate({7}, 0, 1).error(), Error::Internal);
}

TEST_F(TextDecoderRunnerTest, DefaultStorageValidatesModelRangeBeforePrefill) {
  const char* path = std::getenv("ET_KV_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  StrictMock<TokenInputModule> model(path);
  IOManager io(model);
  TextDecoderRunner runner(&model, &io);
  EXPECT_CALL(model, execute(_, _)).Times(0);
  executorch::extension::llm::TextPrefiller prefiller(&runner, true, false, 1);
  std::vector<uint64_t> prompt{
      7, static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1};
  int64_t position = 0;
  EXPECT_EQ(
      prefiller.prefill(prompt, position).error(), Error::InvalidArgument);
  EXPECT_EQ(position, 0);
  EXPECT_EQ(
      prefiller.prefill_chunk(prompt, position).error(),
      Error::InvalidArgument);
  EXPECT_EQ(position, 0);
}

TEST_F(TextDecoderRunnerTest, DefaultStorageChecksModelRangeBeforeGeneration) {
  const char* path = std::getenv("ET_KV_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  Module model(path);
  IOManager io(model);
  LegacyTokenRunner runner(&model, &io);
  EXPECT_CALL(runner, step(_, _)).Times(0);
  executorch::extension::llm::TextTokenGenerator generator(
      nullptr,
      &runner,
      true,
      std::make_unique<std::unordered_set<uint64_t>>(),
      nullptr);
  EXPECT_EQ(
      generator
          .generate(
              {static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1},
              0,
              1)
          .error(),
      Error::InvalidArgument);
}

TEST_F(TextDecoderRunnerTest, GeneratorRejectsEmptyInputWithoutExecution) {
  LegacyTokenRunner runner(nullptr, nullptr);
  EXPECT_CALL(runner, step(_, _)).Times(0);
  executorch::extension::llm::TextTokenGenerator generator(
      nullptr,
      &runner,
      true,
      std::make_unique<std::unordered_set<uint64_t>>(),
      nullptr);
  EXPECT_EQ(generator.generate({}, 0, 1).error(), Error::InvalidArgument);
}

TEST_F(
    TextDecoderRunnerTest,
    MultimodalPrefillRejectsEmptyInputWithoutExecution) {
  StrictMock<TokenInputModule> model("");
  RemappedMultimodalTokenRunner runner(&model, nullptr);
  executorch::extension::llm::MultimodalPrefiller prefiller(
      &model, &runner, nullptr, nullptr);
  EXPECT_CALL(model, execute(_, _)).Times(0);
  int64_t position = 4;
  EXPECT_EQ(
      prefiller
          .prefill(
              executorch::extension::llm::make_token_input(
                  std::vector<uint64_t>{}),
              position)
          .error(),
      Error::InvalidArgument);
  EXPECT_EQ(position, 4);
}

TEST_F(TextDecoderRunnerTest, MultimodalPrefillHonoursStoragePreference) {
  const char* path = std::getenv("ET_MULTIMODAL_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  for (bool model_typed : {false, true}) {
    SCOPED_TRACE(model_typed);
    Module model(path);
    MockMultimodalStorageRunner runner(
        &model, nullptr, "forward", nullptr, model_typed);
    EXPECT_CALL(runner, token_input_scalar_type())
        .WillOnce([&runner, model_typed]() {
          auto dtype =
              runner.MultimodalDecoderRunner::token_input_scalar_type();
          EXPECT_TRUE(dtype.ok());
          if (dtype.ok()) {
            EXPECT_EQ(
                *dtype,
                model_typed ? executorch::aten::ScalarType::Int
                            : executorch::aten::ScalarType::Long);
          }
          return dtype;
        });
    executorch::extension::llm::MultimodalPrefiller prefiller(
        &model, &runner, nullptr, nullptr);
    int64_t position = 4;
    auto result = prefiller.prefill(
        executorch::extension::llm::make_token_input(std::vector<uint64_t>{7}),
        position);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(*result, 1);
    EXPECT_EQ(position, 5);
  }
}

TEST_F(TextDecoderRunnerTest, MultimodalDtypeOverrideStillUsesModelInputType) {
  const char* path = std::getenv("ET_MULTIMODAL_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  Module model(path);
  RemappedMultimodalTokenRunner runner(
      &model, nullptr, "forward", nullptr, /*use_model_token_dtype=*/true);
  executorch::extension::llm::MultimodalPrefiller prefiller(
      &model, &runner, nullptr, nullptr);
  int64_t position = 4;
  auto first = prefiller.prefill(
      executorch::extension::llm::make_token_input(std::vector<uint64_t>{7}),
      position);
  ASSERT_TRUE(first.ok());
  EXPECT_EQ(*first, 1);
  EXPECT_EQ(position, 5);
  auto tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int64_t>{11});
  const void* storage = tokens->const_data_ptr();
  auto logits = runner.step(tokens, position);
  ASSERT_TRUE(logits.ok());
  EXPECT_EQ(logits->const_data_ptr<float>()[0], 16.0f);
  EXPECT_EQ(logits->const_data_ptr<float>()[1], 24.0f);
  EXPECT_EQ(logits->const_data_ptr<float>()[2], 5.0f);
  EXPECT_EQ(tokens->scalar_type(), executorch::aten::ScalarType::Long);
  EXPECT_EQ(tokens->const_data_ptr(), storage);
}

TEST_F(TextDecoderRunnerTest, MultimodalDtypeOverrideCannotBypassModelRange) {
  const char* path = std::getenv("ET_MULTIMODAL_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  StrictMock<TokenInputModule> model(path);
  RemappedMultimodalTokenRunner runner(
      &model, nullptr, "forward", nullptr, /*use_model_token_dtype=*/true);
  executorch::extension::llm::MultimodalPrefiller prefiller(
      &model, &runner, nullptr, nullptr);
  EXPECT_CALL(model, execute(_, _)).Times(0);
  const auto overflow =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
  int64_t position = 4;
  EXPECT_EQ(
      prefiller
          .prefill(
              executorch::extension::llm::make_token_input(
                  std::vector<uint64_t>{static_cast<uint64_t>(overflow)}),
              position)
          .error(),
      Error::InvalidArgument);
  EXPECT_EQ(position, 4);
  EXPECT_EQ(
      prefiller
          .prefill(
              executorch::extension::llm::make_token_input(
                  std::vector<uint64_t>{std::numeric_limits<uint64_t>::max()}),
              position)
          .error(),
      Error::InvalidArgument);
  EXPECT_EQ(position, 4);
  auto tokens = executorch::extension::make_tensor_ptr(
      {1, 1}, std::vector<int64_t>{overflow});
  EXPECT_EQ(runner.step(tokens, position).error(), Error::InvalidArgument);
}

TEST_F(TextDecoderRunnerTest, MultimodalMetadataUsesTheLegacyFallback) {
  const char* path = std::getenv("ET_KV_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  Module model(path);
  executorch::extension::llm::MultimodalDecoderRunner legacy(&model, nullptr);
  auto dtype = legacy.model_token_input_scalar_type();
  ASSERT_TRUE(dtype.ok());
  EXPECT_EQ(*dtype, executorch::aten::ScalarType::Long);
  executorch::extension::llm::MultimodalDecoderRunner typed(
      &model, nullptr, "forward", nullptr, true);
  EXPECT_FALSE(typed.model_token_input_scalar_type().ok());
}

TEST_F(TextDecoderRunnerTest, NarrowStorageValidatesRangeBeforePrefill) {
  const char* path = std::getenv("ET_KV_INT64_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  StrictMock<TokenInputModule> model(path);
  IOManager io(model);
  ModelTypedTokenRunner runner(&model, &io);
  EXPECT_CALL(model, execute(_, _)).Times(0);
  executorch::extension::llm::TextPrefiller prefiller(&runner, true, false, 1);
  std::vector<uint64_t> prompt{
      7, static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1};
  int64_t position = 0;
  EXPECT_EQ(
      prefiller.prefill(prompt, position).error(), Error::InvalidArgument);
  EXPECT_EQ(position, 0);
}

TEST_F(TextDecoderRunnerTest, DirectStepRejectsNegativeTokenIds) {
  const char* path = std::getenv("ET_STATIC_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  StrictMock<TokenInputModule> model(path);
  IOManager io(model);
  TextDecoderRunner runner(&model, &io);
  EXPECT_CALL(model, execute(_, _)).Times(0);
  auto tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int64_t>{-1});
  EXPECT_EQ(runner.step(tokens, 0).error(), Error::InvalidArgument);
  tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int32_t>{-1});
  EXPECT_EQ(runner.step(tokens, 0).error(), Error::InvalidArgument);
}

TEST_F(TextDecoderRunnerTest, StaticInt32AcceptsTypedPrefixes) {
  const char* path = std::getenv("ET_STATIC_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Set ET_STATIC_INT32_PATH to the generated test fixture";
  }
  Module module(path);
  IOManager io(module);
  TextDecoderRunner runner(
      &module,
      &io,
      "forward",
      nullptr,
      nullptr,
      false,
      /*use_model_token_dtype=*/true);
  auto dtype = runner.token_input_scalar_type();
  ASSERT_TRUE(dtype.ok());
  EXPECT_EQ(dtype.get(), executorch::aten::ScalarType::Int);
  for (int size : {1, 2, 4}) {
    std::vector<int32_t> values{7, 11, 17, 23};
    values.resize(size);
    auto tokens = executorch::extension::make_tensor_ptr({1, size}, values);
    auto result = runner.step(tokens, 0);
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result->dim(), 2);
    ASSERT_EQ(result->size(1), 3);
    const auto* data = result->const_data_ptr<float>();
    EXPECT_EQ(data[0], values.back());
    EXPECT_EQ(data[1], values.back() + 1);
    EXPECT_EQ(data[2], values.back() + 2);
  }
  auto legacy_tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int64_t>{11});
  auto legacy_result = runner.step(legacy_tokens, 0);
  ASSERT_TRUE(legacy_result.ok());
  EXPECT_EQ(legacy_result->const_data_ptr<float>()[0], 11.0f);
  EXPECT_EQ(legacy_tokens->scalar_type(), executorch::aten::ScalarType::Long);
  auto wrong_type =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<float>{11});
  EXPECT_EQ(runner.step(wrong_type, 0).error(), Error::InvalidArgument);
  auto too_long = executorch::extension::make_tensor_ptr(
      {1, 5}, std::vector<int32_t>(5, 11));
  EXPECT_EQ(runner.step(too_long, 0).error(), Error::InvalidArgument);
}

TEST_F(TextDecoderRunnerTest, StaticInt64AcceptsTypedPrefixes) {
  const char* path = std::getenv("ET_STATIC_INT64_PATH");
  if (!path) {
    GTEST_SKIP() << "Set ET_STATIC_INT64_PATH to the generated test fixture";
  }
  Module module(path);
  IOManager io(module);
  TextDecoderRunner runner(&module, &io, "forward", nullptr, nullptr, false);
  auto dtype = runner.token_input_scalar_type();
  ASSERT_TRUE(dtype.ok());
  EXPECT_EQ(dtype.get(), executorch::aten::ScalarType::Long);
  for (int size : {1, 2, 4}) {
    std::vector<int64_t> values{7, 11, 17, 23};
    values.resize(size);
    auto tokens = executorch::extension::make_tensor_ptr({1, size}, values);
    auto result = runner.step(tokens, 0);
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result->dim(), 2);
    ASSERT_EQ(result->size(1), 3);
    const auto* data = result->const_data_ptr<float>();
    EXPECT_EQ(data[0], values.back());
    EXPECT_EQ(data[1], values.back() + 1);
    EXPECT_EQ(data[2], values.back() + 2);
  }
  auto wrong_type =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<float>{11});
  EXPECT_EQ(runner.step(wrong_type, 0).error(), Error::InvalidArgument);
}

TEST_F(TextDecoderRunnerTest, Int32KvAcceptsTypedTokensAndPositions) {
  const char* path = std::getenv("ET_KV_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Set ET_KV_INT32_PATH to the generated test fixture";
  }
  Module module(path);
  IOManager io(module);
  TextDecoderRunner runner(
      &module,
      &io,
      "forward",
      nullptr,
      nullptr,
      true,
      /*use_model_token_dtype=*/true);
  auto tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int32_t>{11});
  auto result = runner.step(tokens, 3);
  ASSERT_TRUE(result.ok());
  const auto* data = result->const_data_ptr<float>();
  EXPECT_EQ(data[0], 11.0f);
  EXPECT_EQ(data[1], 3.0f);
  EXPECT_EQ(data[2], 14.0f);
  auto legacy_tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int64_t>{12});
  auto legacy_result = runner.step(legacy_tokens, 4);
  ASSERT_TRUE(legacy_result.ok());
  data = legacy_result->const_data_ptr<float>();
  EXPECT_EQ(data[0], 12.0f);
  EXPECT_EQ(data[1], 4.0f);
  EXPECT_EQ(data[2], 16.0f);
  EXPECT_EQ(
      runner
          .step(
              tokens,
              static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1)
          .error(),
      Error::InvalidArgument);
  tokens = executorch::extension::make_tensor_ptr(
      {1, 1},
      std::vector<int64_t>{
          static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1});
  EXPECT_EQ(runner.step(tokens, 0).error(), Error::InvalidArgument);
}

TEST_F(TextDecoderRunnerTest, Int64KvAcceptsTypedTokensAndPositions) {
  const char* path = std::getenv("ET_KV_INT64_PATH");
  if (!path) {
    GTEST_SKIP() << "Set ET_KV_INT64_PATH to the generated test fixture";
  }
  Module module(path);
  IOManager io(module);
  TextDecoderRunner runner(&module, &io);
  auto tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int64_t>{11});
  auto result = runner.step(tokens, 3);
  ASSERT_TRUE(result.ok());
  const auto* data = result->const_data_ptr<float>();
  EXPECT_EQ(data[0], 11.0f);
  EXPECT_EQ(data[1], 3.0f);
  EXPECT_EQ(data[2], 14.0f);
  auto wrong_type =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<float>{11});
  EXPECT_EQ(runner.step(wrong_type, 0).error(), Error::InvalidArgument);
}

TEST_P(MultimodalTokenInputTest, PrefillAndDecodeUseModelInputTypes) {
  const bool use_int32 = std::get<0>(GetParam());
  const bool vector_positions = std::get<1>(GetParam());
  const char* path = std::getenv(
      vector_positions ? (use_int32 ? "ET_MULTIMODAL_VECTOR_INT32_PATH"
                                    : "ET_MULTIMODAL_VECTOR_INT64_PATH")
                       : (use_int32 ? "ET_MULTIMODAL_INT32_PATH"
                                    : "ET_MULTIMODAL_INT64_PATH"));
  if (!path) {
    GTEST_SKIP() << "Generate the multimodal token fixtures";
  }
  NiceMock<TokenInputModule> module(path);
  ON_CALL(module, execute(_, _))
      .WillByDefault(
          [&](const std::string& name,
              const std::vector<executorch::runtime::EValue>& inputs) {
            return module.Module::execute(name, inputs);
          });
  IOManager io(module);
  executorch::extension::llm::MultimodalDecoderRunner runner(
      &module, &io, "forward", nullptr, /*use_model_token_dtype=*/true);
  executorch::extension::llm::MultimodalPrefiller prefiller(
      &module, &runner, nullptr, &io);
  ASSERT_EQ(runner.load(), Error::Ok);
  auto dtype = runner.token_input_scalar_type();
  ASSERT_TRUE(dtype.ok());
  EXPECT_EQ(
      dtype.get(),
      use_int32 ? executorch::aten::ScalarType::Int
                : executorch::aten::ScalarType::Long);
  EXPECT_CALL(module, execute(_, _)).Times(AnyNumber());
  EXPECT_CALL(module, execute("text_decoder", _))
      .WillOnce([&](const std::string& name,
                    const std::vector<executorch::runtime::EValue>& inputs) {
        const auto& position = inputs[1].toTensor();
        EXPECT_EQ(position.numel(), vector_positions ? 2 : 1);
        EXPECT_EQ(
            use_int32 ? position.const_data_ptr<int32_t>()[0]
                      : position.const_data_ptr<int64_t>()[0],
            5);
        auto outputs = module.Module::execute(name, inputs);
        EXPECT_TRUE(outputs.ok());
        if (outputs.ok()) {
          const auto& logits = (*outputs)[0].toTensor();
          EXPECT_EQ(logits.size(1), 2);
          const auto* values = logits.const_data_ptr<float>();
          EXPECT_EQ(values[0], 12.0f);
          EXPECT_EQ(values[1], 28.0f);
          EXPECT_EQ(values[2], 5.0f);
          EXPECT_EQ(values[3], vector_positions ? 27.0f : 26.0f);
          EXPECT_EQ(values[4], vector_positions ? 15.0f : 14.0f);
          EXPECT_EQ(values[5], vector_positions ? 6.0f : 5.0f);
        }
        return outputs;
      });
  int64_t start_pos = 5;
  auto first_token = prefiller.prefill(
      executorch::extension::llm::make_token_input(
          std::vector<uint64_t>{7, 21}),
      start_pos);
  ASSERT_TRUE(first_token.ok());
  EXPECT_EQ(*first_token, 0);
  EXPECT_EQ(start_pos, 7);
  Mock::VerifyAndClearExpectations(&module);
  auto tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int64_t>{11});
  auto result = runner.step(tokens, start_pos);
  ASSERT_TRUE(result.ok());
  const auto* data = result->const_data_ptr<float>();
  EXPECT_EQ(data[0], 18.0f);
  EXPECT_EQ(data[1], 26.0f);
  EXPECT_EQ(data[2], 7.0f);
  auto chunk = executorch::extension::make_tensor_ptr(
      {1, 2}, std::vector<int64_t>{11, 17});
  auto chunk_result = runner.step(chunk, start_pos);
  ASSERT_TRUE(chunk_result.ok());
  ASSERT_EQ(chunk_result->numel(), 6);
  const auto* chunk_data = chunk_result->const_data_ptr<float>();
  EXPECT_EQ(chunk_data[0], 18.0f);
  EXPECT_EQ(chunk_data[3], vector_positions ? 25.0f : 24.0f);
  EXPECT_EQ(chunk_data[4], vector_positions ? 21.0f : 20.0f);
  EXPECT_EQ(chunk_data[5], vector_positions ? 8.0f : 7.0f);
  executorch::extension::llm::MultimodalDecoderRunner legacy(&module, &io);
  auto legacy_type = legacy.token_input_scalar_type();
  ASSERT_TRUE(legacy_type.ok());
  EXPECT_EQ(*legacy_type, executorch::aten::ScalarType::Long);
  auto legacy_result = legacy.step(tokens, start_pos);
  EXPECT_TRUE(legacy_result.ok());
  EXPECT_EQ(
      legacy.decode(executorch::runtime::EValue(int64_t{7}), 0).error(),
      Error::InvalidArgument);
  auto rank_one =
      executorch::extension::make_tensor_ptr({3}, std::vector<float>{1, 2, 3});
  EXPECT_EQ(legacy.decode(rank_one, 0).error(), Error::InvalidArgument);
  executorch::extension::llm::MultimodalPrefiller legacy_prefiller(
      &module, &legacy, nullptr, &io);
  const auto previous_pos = start_pos;
  auto legacy_prefill = legacy_prefiller.prefill(
      executorch::extension::llm::make_token_input(
          std::vector<uint64_t>{7, 21}),
      start_pos);
  EXPECT_TRUE(legacy_prefill.ok());
  EXPECT_EQ(start_pos, previous_pos + 2);
  executorch::extension::llm::MultimodalDecoderRunner int64_storage(
      &module, &io, "forward", nullptr, /*use_model_token_dtype=*/false);
  auto storage_type = int64_storage.token_input_scalar_type();
  ASSERT_TRUE(storage_type.ok());
  EXPECT_EQ(*storage_type, executorch::aten::ScalarType::Long);
  EXPECT_TRUE(int64_storage.step(tokens, previous_pos).ok());
}

TEST_P(CachePositionInputTest, VectorPositionsPreserveTypeAndCheckOverflow) {
  const bool use_int32 = GetParam();
  const char* path = std::getenv(
      use_int32 ? "ET_CACHE_POSITION_INT32_PATH"
                : "ET_CACHE_POSITION_INT64_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the vector cache-position fixtures";
  }
  Module module(path);
  std::vector<int64_t> storage;
  std::vector<int32_t> int32_storage;
  int64_t start_pos = use_int32 ? std::numeric_limits<int32_t>::max() - 3 : 7;
  auto result =
      executorch::extension::llm::populate_start_pos_or_cache_position(
          &module, start_pos, storage, 4, "forward", &int32_storage);
  ASSERT_TRUE(result.ok());
  ASSERT_EQ((*result)->numel(), 4);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(
        use_int32 ? (*result)->const_data_ptr<int32_t>()[i]
                  : (*result)->const_data_ptr<int64_t>()[i],
        start_pos + i);
  }
  if (use_int32) {
    EXPECT_EQ((*result)->scalar_type(), executorch::aten::ScalarType::Int);
    const auto* data = (*result)->const_data_ptr<int32_t>();
    EXPECT_EQ(data, int32_storage.data());
    auto replay =
        executorch::extension::llm::populate_start_pos_or_cache_position(
            &module, start_pos, storage, 4, "forward", &int32_storage);
    ASSERT_TRUE(replay.ok());
    EXPECT_EQ((*replay)->const_data_ptr<int32_t>(), data);
    ++start_pos;
    EXPECT_EQ(
        executorch::extension::llm::populate_start_pos_or_cache_position(
            &module, start_pos, storage, 4, "forward", &int32_storage)
            .error(),
        Error::InvalidArgument);
  } else {
    EXPECT_EQ((*result)->scalar_type(), executorch::aten::ScalarType::Long);
  }
}

TEST_P(CachePositionInputTest, ScalarPositionStorageIsReused) {
  const bool use_int32 = GetParam();
  const char* path =
      std::getenv(use_int32 ? "ET_KV_INT32_PATH" : "ET_KV_INT64_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  Module model(path);
  std::vector<int64_t> storage;
  std::vector<int32_t> int32_storage;
  int64_t position = 5;
  auto first = executorch::extension::llm::populate_start_pos_or_cache_position(
      &model, position, storage, 1, "forward", &int32_storage);
  ASSERT_TRUE(first.ok());
  const auto* data = (*first)->const_data_ptr();
  ++position;
  auto second =
      executorch::extension::llm::populate_start_pos_or_cache_position(
          &model, position, storage, 1, "forward", &int32_storage);
  ASSERT_TRUE(second.ok());
  EXPECT_EQ((*second)->const_data_ptr(), data);
  EXPECT_EQ(
      use_int32 ? (*second)->const_data_ptr<int32_t>()[0]
                : (*second)->const_data_ptr<int64_t>()[0],
      position);
}

TEST_P(RunnerFactoryTest, StorageDtypeMatchesModelDtype) {
  const auto fixture = GetParam();
  const char* path = std::getenv(fixture.env);
  if (!path) {
    GTEST_SKIP() << "Generate fixture " << fixture.env;
  }
  std::unique_ptr<executorch::extension::llm::TextLLMRunner> text_runner;
  std::unique_ptr<executorch::extension::llm::MultimodalRunner>
      multimodal_runner;
  std::vector<const TextDecoderRunner*> decoders;
  if (fixture.multimodal) {
    multimodal_runner = executorch::extension::llm::create_multimodal_runner(
        path, std::make_unique<FixtureTokenizer>());
    ASSERT_NE(multimodal_runner, nullptr);
    decoders = executorch::extension::llm::RunnerFactoryTestAccess::decoders(
        *multimodal_runner);
  } else {
    text_runner = executorch::extension::llm::create_text_llm_runner(
        path, std::make_unique<FixtureTokenizer>());
    ASSERT_NE(text_runner, nullptr);
    decoders = executorch::extension::llm::RunnerFactoryTestAccess::decoders(
        *text_runner);
  }
  for (const auto* decoder : decoders) {
    SCOPED_TRACE(decoder->method_name());
    auto storage_type = decoder->token_input_scalar_type();
    auto model_type = decoder->model_token_input_scalar_type();
    ASSERT_TRUE(storage_type.ok());
    ASSERT_TRUE(model_type.ok());
    EXPECT_EQ(*storage_type, *model_type);
  }
}

TEST_P(RunnerFactoryTest, GeneratesExpectedTokens) {
  const auto fixture = GetParam();
  const char* path = std::getenv(fixture.env);
  if (!path) {
    GTEST_SKIP() << "Generate fixture " << fixture.env;
  }
  executorch::extension::llm::GenerationConfig config;
  config.max_new_tokens = 2;
  config.temperature = 0.0f;
  config.echo = false;
  std::string generated;
  auto collect = [&](const std::string& token) { generated += token; };
  if (!fixture.multimodal) {
    auto runner = executorch::extension::llm::create_text_llm_runner(
        path, std::make_unique<FixtureTokenizer>());
    ASSERT_NE(runner, nullptr);
    EXPECT_EQ(runner->generate("prompt", config, collect), Error::Ok);
  } else {
    auto runner = executorch::extension::llm::create_multimodal_runner(
        path, std::make_unique<FixtureTokenizer>());
    ASSERT_NE(runner, nullptr);
    EXPECT_EQ(runner->generate("prompt", config, collect), Error::Ok);
  }
  EXPECT_EQ(generated, fixture.expected_text);
}

TEST_F(TextDecoderRunnerTest, PrefillAndDecodeSamplersDrawDifferently) {
  const char* path = std::getenv("ET_FACTORY_PREFILL_DECODE_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  // Two runners, most likely created in the same second.
  std::set<std::vector<int32_t>> draws;
  for (int run = 0; run < 2; ++run) {
    auto runner = executorch::extension::llm::create_text_llm_runner(
        path, std::make_unique<FixtureTokenizer>());
    ASSERT_NE(runner, nullptr);
    for (auto* decoder :
         executorch::extension::llm::RunnerFactoryTestAccess::decoders(
             *runner)) {
      std::vector<int32_t> tokens;
      for (int i = 0; i < 64; ++i) {
        auto logits = executorch::extension::zeros({1, 3});
        tokens.push_back(
            const_cast<TextDecoderRunner*>(decoder)->logits_to_token(
                *logits, 1.0f));
      }
      draws.insert(tokens);
    }
  }
  EXPECT_EQ(draws.size(), 4);
}

class BanTokenZero : public executorch::extension::llm::LogitProcessor {
 public:
  Error process(executorch::aten::Tensor logits) override {
    auto* data = logits.mutable_data_ptr<float>();
    data[logits.numel() - logits.size(logits.dim() - 1)] =
        -std::numeric_limits<float>::infinity();
    return Error::Ok;
  }
};

// With this seed, the first draw picks token 0 and the second one does not.
std::unique_ptr<executorch::extension::llm::Sampler> make_seeded_sampler() {
  return std::make_unique<executorch::extension::llm::Sampler>(
      /*vocab_size=*/3, /*temperature=*/0.0f, /*topp=*/1.0f, /*rng_seed=*/16);
}

TEST_F(TextDecoderRunnerTest, TextRunnerSamplesFirstTokenWithTemperature) {
  const char* path = std::getenv("ET_KV_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  struct Case {
    float config_temperature;
    float runner_temperature; // Deprecated, -1 means unset.
    bool ban_token_zero;
    const char* first_token;
  };
  // The logits after the prompt {7, 21} are {21, 1, 22}.
  for (const auto& test_case :
       {Case{0.0f, -1.0f, false, "2"},
        Case{1.0f, -1.0f, false, "0"},
        Case{0.0f, 1.0f, false, "0"},
        Case{1.0f, 0.0f, false, "2"},
        Case{1.0f, -1.0f, true, "2"}}) {
    SCOPED_TRACE(test_case.config_temperature);
    SCOPED_TRACE(test_case.runner_temperature);
    SCOPED_TRACE(test_case.ban_token_zero);
    auto module = std::make_unique<Module>(path);
    auto io_manager = std::make_unique<IOManager>(*module);
    auto tokenizer = std::make_unique<FixtureTokenizer>();
    auto stats = std::make_unique<executorch::extension::llm::Stats>();
    auto decoder = std::make_unique<TextDecoderRunner>(
        module.get(), io_manager.get(), "forward", make_seeded_sampler());
    auto prefiller =
        std::make_unique<executorch::extension::llm::TextPrefiller>(
            decoder.get(),
            /*use_kv_cache=*/true,
            /*enable_parallel_prefill=*/false);
    auto generator =
        std::make_unique<executorch::extension::llm::TextTokenGenerator>(
            tokenizer.get(),
            decoder.get(),
            /*use_kv_cache=*/true,
            std::make_unique<std::unordered_set<uint64_t>>(),
            stats.get());
    if (test_case.ban_token_zero) {
      generator->add_logit_processor(std::make_shared<BanTokenZero>());
    }
    executorch::extension::llm::TextLLMRunner runner(
        {{"get_max_seq_len", 4}, {"get_max_context_len", 32}},
        std::move(tokenizer),
        std::move(module),
        std::move(decoder),
        std::move(prefiller),
        std::move(io_manager),
        std::move(generator),
        std::move(stats),
        test_case.runner_temperature);

    executorch::extension::llm::GenerationConfig config;
    config.echo = false;
    config.max_new_tokens = 1;
    config.temperature = test_case.config_temperature;
    std::string generated;
    ASSERT_EQ(
        runner.generate(
            "prompt",
            config,
            [&](const std::string& token) { generated += token; }),
        Error::Ok);
    EXPECT_EQ(generated, test_case.first_token);
  }
}

TEST_F(TextDecoderRunnerTest, MultimodalRunnerSamplesOnlyLastInput) {
  const char* path = std::getenv("ET_MULTIMODAL_INT32_PATH");
  if (!path) {
    GTEST_SKIP() << "Generate the typed token fixtures";
  }
  // The logits after the last input are {15, 17, 1}.
  for (const auto& [temperature, ban_token_zero, first_token] :
       {std::tuple{0.0f, false, "1"},
        std::tuple{1.0f, false, "0"},
        std::tuple{1.0f, true, "1"}}) {
    SCOPED_TRACE(temperature);
    SCOPED_TRACE(ban_token_zero);
    auto module = std::make_unique<Module>(path);
    auto io_manager = std::make_unique<IOManager>(*module);
    auto tokenizer = std::make_unique<FixtureTokenizer>();
    auto stats = std::make_unique<executorch::extension::llm::Stats>();
    auto decoder =
        std::make_unique<executorch::extension::llm::MultimodalDecoderRunner>(
            module.get(), io_manager.get(), "forward", make_seeded_sampler());
    auto prefiller =
        std::make_unique<executorch::extension::llm::MultimodalPrefiller>(
            module.get(), decoder.get(), tokenizer.get(), io_manager.get());
    auto generator =
        std::make_unique<executorch::extension::llm::TextTokenGenerator>(
            tokenizer.get(),
            decoder.get(),
            /*use_kv_cache=*/true,
            std::make_unique<std::unordered_set<uint64_t>>(
                std::unordered_set<uint64_t>{0, 1}),
            stats.get());
    if (ban_token_zero) {
      generator->add_logit_processor(std::make_shared<BanTokenZero>());
    }
    executorch::extension::llm::MultimodalRunner runner(
        {{"get_max_context_len", 32}},
        std::move(tokenizer),
        std::move(module),
        std::move(decoder),
        std::move(prefiller),
        std::move(io_manager),
        std::move(generator),
        std::move(stats));

    const std::vector<executorch::extension::llm::MultimodalInput> inputs{
        executorch::extension::llm::make_token_input(std::vector<uint64_t>{7}),
        executorch::extension::llm::make_token_input(
            std::vector<uint64_t>{14})};
    // prefill() takes no temperature and stays greedy.
    auto prefill_token = runner.prefill(inputs);
    ASSERT_TRUE(prefill_token.ok());
    EXPECT_EQ(*prefill_token, 1);
    runner.reset();

    executorch::extension::llm::GenerationConfig config;
    config.echo = false;
    config.max_new_tokens = 1;
    config.temperature = temperature;
    std::string generated;
    ASSERT_EQ(
        runner.generate(
            inputs,
            config,
            [&](const std::string& token) { generated += token; }),
        Error::Ok);
    EXPECT_EQ(generated, first_token);

    // Both first tokens are end tokens. Only warming or ignore_eos goes on.
    config.max_new_tokens = 2;
    for (const auto& [warming, ignore_eos] :
         {std::pair{false, false},
          std::pair{true, false},
          std::pair{false, true}}) {
      runner.reset();
      config.warming = warming;
      config.ignore_eos = ignore_eos;
      int num_tokens = 0;
      ASSERT_EQ(
          runner.generate(
              inputs, config, [&](const std::string&) { ++num_tokens; }),
          Error::Ok);
      EXPECT_EQ(num_tokens, warming || ignore_eos ? 2 : 1);
    }

    // An invalid temperature is an error before the first token.
    config.temperature = 1.5f;
    EXPECT_EQ(
        runner.generate(
            inputs, config, [](const std::string&) { ADD_FAILURE(); }),
        Error::InvalidArgument);
  }
}

TEST_F(TextDecoderRunnerTest, UnpaddedTokenInputsAreNotCopied) {
  for (const char* fixture : {"ET_STATIC_INT32_PATH", "ET_STATIC_INT64_PATH"}) {
    const char* path = std::getenv(fixture);
    if (!path) {
      GTEST_SKIP() << "Generate the typed token fixtures";
    }
    for (bool dynamic : {false, true}) {
      SCOPED_TRACE(fixture);
      SCOPED_TRACE(dynamic);
      TokenInputModule module(path);
      IOManager io(module);
      TextDecoderRunner runner(
          &module, &io, "forward", nullptr, nullptr, dynamic);
      auto meta = module.method_meta("forward");
      ASSERT_TRUE(meta.ok());
      auto input = meta->input_tensor_meta(0);
      ASSERT_TRUE(input.ok());
      auto length = input->sizes()[1];
      auto tokens = input->scalar_type() == executorch::aten::ScalarType::Int
          ? executorch::extension::make_tensor_ptr(
                {1, length}, std::vector<int32_t>(length, 11))
          : executorch::extension::make_tensor_ptr(
                {1, length}, std::vector<int64_t>(length, 11));
      EXPECT_CALL(module, execute("forward", _))
          .WillOnce(
              [&](const std::string& name,
                  const std::vector<executorch::runtime::EValue>& inputs) {
                EXPECT_EQ(
                    inputs[0].toTensor().const_data_ptr(),
                    tokens->const_data_ptr());
                return module.Module::execute(name, inputs);
              });
      ASSERT_TRUE(runner.step(tokens, 0).ok());
    }
  }
}

// Test that method_name can be set to a custom value
TEST_F(TextDecoderRunnerTest, MethodNameCustomValue) {
  auto custom_runner = std::make_unique<TextDecoderRunner>(
      mock_module_.get(), io_manager_.get(), "encode");
  EXPECT_EQ(custom_runner->method_name(), "encode");
}

// Test that load() uses method_name (not hardcoded "forward")
TEST_F(TextDecoderRunnerTest, LoadUsesMethodName) {
  // Get an available model
  const char* model_path = std::getenv("KVCACHE_CACHE_POS");
  if (!model_path) {
    GTEST_SKIP() << "No PTE model environment variable set";
  }
  auto module = std::make_unique<Module>(model_path);
  auto load_result = module->load();
  if (load_result != Error::Ok) {
    GTEST_SKIP() << "Failed to load model";
  }

  auto io_mgr = std::make_unique<IOManager>(*module);

  // Create runner with a method name that doesn't exist
  TextDecoderRunner runner(module.get(), io_mgr.get(), "nonexistent_method");

  // load() should fail because "nonexistent_method" doesn't exist
  auto result = runner.load();
  EXPECT_NE(result, Error::Ok);
}

// Test logits_to_token() method with Float tensor
TEST_F(TextDecoderRunnerTest, LogitsToTokenFloat) {
  TensorFactory<executorch::aten::ScalarType::Float> tf_float;
  auto logits = tf_float.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});

  // Call logits_to_token with temperature 0 (deterministic)
  int32_t token = runner_->logits_to_token(logits, 0.0f);

  // With temperature 0, should return the argmax (index 2)
  EXPECT_EQ(token, 2);
}

// Test logits_to_token() method with 3D tensor (batch, seq_length, vocab_size)
TEST_F(TextDecoderRunnerTest, LogitsToToken3D) {
  TensorFactory<executorch::aten::ScalarType::Float> tf_float;
  // Shape: [1, 2, 4] - batch=1, seq_length=2, vocab_size=4
  auto logits = tf_float.make(
      {1, 2, 4},
      {
          0.1f,
          0.2f,
          0.3f,
          0.4f, // First sequence position
          0.5f,
          0.6f,
          0.9f,
          0.8f // Second sequence position (last)
      });

  // Call logits_to_token with temperature 0 (deterministic)
  int32_t token = runner_->logits_to_token(logits, 0.0f);

  // Should use the last sequence position and return argmax (index 2)
  EXPECT_EQ(token, 2);
}

// Test logits_to_token() method with Half tensor
TEST_F(TextDecoderRunnerTest, LogitsToTokenHalf) {
  TensorFactory<executorch::aten::ScalarType::Half> tf_half;
  auto logits = tf_half.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});

  // Call logits_to_token with temperature 0 (deterministic)
  int32_t token = runner_->logits_to_token(logits, 0.0f);

  // With temperature 0, should return the argmax (index 2)
  EXPECT_EQ(token, 2);
}

// Test logits_to_token() method with BFloat16 tensor
TEST_F(TextDecoderRunnerTest, LogitsToTokenBFloat16) {
  TensorFactory<executorch::aten::ScalarType::BFloat16> tf_bfloat16;
  auto logits = tf_bfloat16.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});

  // Call logits_to_token with temperature 0 (deterministic)
  int32_t token = runner_->logits_to_token(logits, 0.0f);

  // With temperature 0, should return the argmax (index 2)
  EXPECT_EQ(token, 2);
}

// Test logits_to_token() method with non-zero temperature
TEST_F(TextDecoderRunnerTest, LogitsToTokenWithTemperature) {
  TensorFactory<executorch::aten::ScalarType::Float> tf_float;
  auto logits = tf_float.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});

  // Call logits_to_token with temperature > 0 (stochastic)
  int32_t token = runner_->logits_to_token(logits, 1.0f);

  // With temperature > 0, result should be within valid range
  EXPECT_GE(token, 0);
  EXPECT_LT(token, 4);
}

// Test logits_to_token() with an injected Sampler (greedy, temp=0)
TEST_F(TextDecoderRunnerTest, LogitsToTokenWithInjectedSampler) {
  TensorFactory<executorch::aten::ScalarType::Float> tf_float;
  auto logits = tf_float.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});

  auto sampler = std::make_unique<executorch::extension::llm::Sampler>(4, 0.0f);
  auto runner = std::make_unique<TextDecoderRunner>(
      nullptr, nullptr, "forward", std::move(sampler));

  int32_t token = runner->logits_to_token(logits, 0.0f);
  EXPECT_EQ(token, 2);

  auto logits2 = tf_float.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});
  token = runner->logits_to_token(logits2, 0.0f);
  EXPECT_EQ(token, 2);
}

// Test that set_temperature works on an injected Sampler
TEST_F(TextDecoderRunnerTest, LogitsToTokenInjectedSamplerTemperatureSwitch) {
  auto sampler = std::make_unique<executorch::extension::llm::Sampler>(4, 0.0f);
  auto runner = std::make_unique<TextDecoderRunner>(
      nullptr, nullptr, "forward", std::move(sampler));

  TensorFactory<executorch::aten::ScalarType::Float> tf_float;

  // temp=0 → argmax
  auto logits1 = tf_float.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});
  EXPECT_EQ(runner->logits_to_token(logits1, 0.0f), 2);

  // temp=1.0 → stochastic, result must be in valid range
  auto logits2 = tf_float.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});
  int32_t token = runner->logits_to_token(logits2, 1.0f);
  EXPECT_GE(token, 0);
  EXPECT_LT(token, 4);

  // temp=0 again → back to argmax
  auto logits3 = tf_float.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});
  EXPECT_EQ(runner->logits_to_token(logits3, 0.0f), 2);
}

// Test logits_to_token() with an injected Sampler on a 3D tensor
TEST_F(TextDecoderRunnerTest, LogitsToTokenWithInjectedSampler3D) {
  TensorFactory<executorch::aten::ScalarType::Float> tf_float;
  auto logits = tf_float.make(
      {1, 2, 4},
      {
          0.1f,
          0.2f,
          0.3f,
          0.4f, // first position
          0.5f,
          0.6f,
          0.9f,
          0.8f // last position (used for sampling)
      });

  auto sampler = std::make_unique<executorch::extension::llm::Sampler>(4, 0.0f);
  auto runner = std::make_unique<TextDecoderRunner>(
      nullptr, nullptr, "forward", std::move(sampler));

  int32_t token = runner->logits_to_token(logits, 0.0f);
  EXPECT_EQ(token, 2);
}

// Test logits_to_token() without an injected Sampler (fallback path)
TEST_F(TextDecoderRunnerTest, LogitsToTokenWithoutInjectedSampler) {
  TensorFactory<executorch::aten::ScalarType::Float> tf_float;
  auto logits = tf_float.make({1, 4}, {0.1f, 0.2f, 0.8f, 0.4f});

  // No sampler injected — uses the legacy per-call Sampler path
  auto runner =
      std::make_unique<TextDecoderRunner>(nullptr, nullptr, "forward");

  int32_t token = runner->logits_to_token(logits, 0.0f);
  EXPECT_EQ(token, 2); // greedy argmax → index 2 (value 0.8)
}

// Test step() method with all available PTE models
TEST_F(TextDecoderRunnerTest, StepWithAllModels) {
  // List of all environment variables for PTE models
  std::vector<std::pair<std::string, const char*>> env_vars = {
      {"KVCACHE_CACHE_POS", "KVCACHE_CACHE_POS"},
      {"KVCACHE_INPUT_POS", "KVCACHE_INPUT_POS"},
      {"NO_KVCACHE", "NO_KVCACHE"}};

  // Check if any environment variables are set up front
  bool any_env_set = false;
  for (const auto& [model_name, env_var] : env_vars) {
    if (std::getenv(env_var)) {
      any_env_set = true;
      break;
    }
  }

  // Skip test if no environment variables are set
  if (!any_env_set) {
    GTEST_SKIP() << "No PTE model environment variables were set";
  }

  bool any_model_tested = false;

  // Loop through all available models
  for (const auto& [model_name, env_var] : env_vars) {
    const char* model_path = std::getenv(env_var);
    if (!model_path) {
      continue; // Skip if environment variable not set
    }

    SCOPED_TRACE(
        "Testing model: " + model_name + " from " + std::string(model_path));

    // Load the model
    auto module = std::make_unique<Module>(model_path);

    auto load_result = module->load();
    if (load_result != Error::Ok) {
      ADD_FAILURE() << "Failed to load model " << model_name << " from "
                    << model_path << " with error: " << (int)load_result;
      continue;
    }
    auto io_manager =
        std::make_unique<executorch::extension::llm::IOManager>(*module);
    // Create TextDecoderRunner
    TextDecoderRunner runner(module.get(), io_manager.get());
    auto runner_load_result = runner.load();
    ASSERT_EQ(runner_load_result, Error::Ok)
        << "Failed to load runner for " << model_name;

    // Verify method is loaded
    EXPECT_TRUE(runner.is_method_loaded())
        << "Method not loaded for " << model_name;

    // Create input tensor pointer

    TensorFactory<executorch::aten::ScalarType::Long> tf_long;
    auto input_tokens_ =
        tf_long.make({1, 3}, {50, 7, 11}); // Single token input

    auto input_ptr = std::make_shared<executorch::aten::Tensor>(input_tokens_);
    int64_t start_pos = 0;

    // Call step() and verify result is ok
    auto result = runner.step(input_ptr, start_pos);
    ASSERT_TRUE(result.ok()) << "step() failed for " << model_name
                             << " with error: " << (int)result.error();

    // Verify output tensor is valid
    auto output_tensor = result.get();
    EXPECT_GT(output_tensor.numel(), 0)
        << "Output tensor empty for " << model_name;

    // Test logits_to_token works
    int32_t token = runner.logits_to_token(output_tensor, 0.0f);
    EXPECT_GE(token, 0) << "Invalid token for " << model_name;

    any_model_tested = true;
  }

  // This should not happen since we checked environment variables up front
  ASSERT_TRUE(any_model_tested)
      << "No models were tested despite environment variables being set";
}

TEST_F(TextDecoderRunnerTest, StaticNonKVShortPrompt) {
  const char* model_path = std::getenv("STATIC_NO_KVCACHE");
  if (!model_path) {
    GTEST_SKIP() << "No static non-KV PTE model environment variable set";
  }

  Module module(model_path);
  IOManager io_manager(module);
  TextDecoderRunner runner(
      &module, &io_manager, "forward", nullptr, nullptr, false);
  ASSERT_EQ(runner.load(), Error::Ok);

  auto tokens = executorch::extension::make_tensor_ptr(
      {1, 2}, std::vector<int64_t>{7, 8});
  auto result = runner.step(tokens, 0);
  ASSERT_TRUE(result.ok()) << static_cast<int>(result.error());
  ASSERT_EQ(result->dim(), 2);
  ASSERT_EQ(result->size(0), 1);
  ASSERT_EQ(result->size(1), 2);
  EXPECT_FLOAT_EQ(result->const_data_ptr<float>()[0], 8.0f);
  EXPECT_FLOAT_EQ(result->const_data_ptr<float>()[1], 1.0f);
}

TEST_F(TextDecoderRunnerTest, StaticNonKVRequiresFullLogits) {
  const char* model_path = std::getenv("NO_KVCACHE");
  if (!model_path) {
    GTEST_SKIP() << "No non-KV PTE model environment variable set";
  }

  Module module(model_path);
  IOManager io_manager(module);
  TextDecoderRunner runner(
      &module, &io_manager, "forward", nullptr, nullptr, false);
  EXPECT_EQ(runner.load(), Error::InvalidProgram);
}

} // namespace

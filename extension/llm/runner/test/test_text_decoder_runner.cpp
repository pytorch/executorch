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
#include <executorch/extension/llm/runner/multimodal_decoder_runner.h>
#include <executorch/extension/llm/runner/text_decoder_runner.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cstdlib>
#include <limits>

using namespace ::testing;
using executorch::extension::Module;
using executorch::extension::llm::IOManager;
using executorch::extension::llm::TextDecoderRunner;
using executorch::runtime::Error;
using executorch::runtime::testing::TensorFactory;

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

// Test that method_name defaults to "forward"
TEST_F(TextDecoderRunnerTest, MethodNameDefaultsToForward) {
  EXPECT_EQ(runner_->method_name(), "forward");
}

TEST_F(TextDecoderRunnerTest, StaticInt32AcceptsTypedPrefixes) {
  const char* path = std::getenv("ET_STATIC_INT32_MODEL");
  if (!path) {
    GTEST_SKIP() << "Set ET_STATIC_INT32_MODEL to the generated test fixture";
  }
  Module module(path);
  IOManager io(module);
  TextDecoderRunner runner(&module, &io, "forward", nullptr, nullptr, false);
  auto dtype = runner.token_input_scalar_type();
  ASSERT_TRUE(dtype.ok());
  EXPECT_EQ(dtype.get(), executorch::aten::ScalarType::Int);
  for (int size : {1, 2, 4}) {
    auto tokens = executorch::extension::make_tensor_ptr(
        {1, size}, std::vector<int32_t>(size, 11));
    auto result = runner.step(tokens, 0);
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result->dim(), 2);
    ASSERT_EQ(result->size(1), 3);
    const auto* data = result->const_data_ptr<float>();
    EXPECT_EQ(data[0], 11.0f);
    EXPECT_EQ(data[1], 12.0f);
    EXPECT_EQ(data[2], 13.0f);
  }
  auto wrong_type =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int64_t>{11});
  EXPECT_EQ(runner.step(wrong_type, 0).error(), Error::InvalidArgument);
  auto too_long = executorch::extension::make_tensor_ptr(
      {1, 5}, std::vector<int32_t>(5, 11));
  EXPECT_EQ(runner.step(too_long, 0).error(), Error::InvalidArgument);
}

TEST_F(TextDecoderRunnerTest, StaticInt64AcceptsTypedPrefixes) {
  const char* path = std::getenv("ET_STATIC_INT64_MODEL");
  if (!path) {
    GTEST_SKIP() << "Set ET_STATIC_INT64_MODEL to the generated test fixture";
  }
  Module module(path);
  IOManager io(module);
  TextDecoderRunner runner(&module, &io, "forward", nullptr, nullptr, false);
  auto dtype = runner.token_input_scalar_type();
  ASSERT_TRUE(dtype.ok());
  EXPECT_EQ(dtype.get(), executorch::aten::ScalarType::Long);
  for (int size : {1, 2, 4}) {
    auto tokens = executorch::extension::make_tensor_ptr(
        {1, size}, std::vector<int64_t>(size, 11));
    auto result = runner.step(tokens, 0);
    ASSERT_TRUE(result.ok());
    ASSERT_EQ(result->dim(), 2);
    ASSERT_EQ(result->size(1), 3);
    const auto* data = result->const_data_ptr<float>();
    EXPECT_EQ(data[0], 11.0f);
    EXPECT_EQ(data[1], 12.0f);
    EXPECT_EQ(data[2], 13.0f);
  }
  auto wrong_type =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int32_t>{11});
  EXPECT_EQ(runner.step(wrong_type, 0).error(), Error::InvalidArgument);
}

TEST_F(TextDecoderRunnerTest, Int32KvAcceptsTypedTokensAndPositions) {
  const char* path = std::getenv("ET_KV_INT32_MODEL");
  if (!path) {
    GTEST_SKIP() << "Set ET_KV_INT32_MODEL to the generated test fixture";
  }
  Module module(path);
  IOManager io(module);
  TextDecoderRunner runner(&module, &io);
  auto tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int32_t>{11});
  auto result = runner.step(tokens, 3);
  ASSERT_TRUE(result.ok());
  const auto* data = result->const_data_ptr<float>();
  EXPECT_EQ(data[0], 11.0f);
  EXPECT_EQ(data[1], 3.0f);
  EXPECT_EQ(data[2], 14.0f);
  auto int32_tokens =
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int32_t>{12});
  auto int32_result = runner.step(int32_tokens, 4);
  ASSERT_TRUE(int32_result.ok());
  data = int32_result->const_data_ptr<float>();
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
  const char* path = std::getenv("ET_KV_INT64_MODEL");
  if (!path) {
    GTEST_SKIP() << "Set ET_KV_INT64_MODEL to the generated test fixture";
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
      executorch::extension::make_tensor_ptr({1, 1}, std::vector<int32_t>{11});
  EXPECT_EQ(runner.step(wrong_type, 0).error(), Error::InvalidArgument);
}

TEST_F(TextDecoderRunnerTest, MultimodalReadsTokenEmbeddingInputType) {
  for (bool use_int32 : {false, true}) {
    const char* path = std::getenv(
        use_int32 ? "ET_MULTIMODAL_INT32_MODEL" : "ET_MULTIMODAL_INT64_MODEL");
    if (!path) {
      GTEST_SKIP() << "Generate the multimodal token fixtures";
    }
    Module module(path);
    IOManager io(module);
    executorch::extension::llm::MultimodalDecoderRunner runner(&module, &io);
    auto methods = module.method_names();
    ASSERT_TRUE(methods.ok());
    EXPECT_EQ(methods->count("forward"), 0);
    auto dtype = runner.token_input_scalar_type();
    ASSERT_TRUE(dtype.ok());
    EXPECT_EQ(
        dtype.get(),
        use_int32 ? executorch::aten::ScalarType::Int
                  : executorch::aten::ScalarType::Long);
  }
}

TEST_F(TextDecoderRunnerTest, UnpaddedTokenInputsAreNotCopied) {
  for (const char* fixture :
       {"ET_KV_INT32_MODEL",
        "ET_KV_INT64_MODEL",
        "ET_STATIC_INT32_MODEL",
        "ET_STATIC_INT64_MODEL"}) {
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
      {1, 2}, std::vector<int32_t>{7, 8});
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

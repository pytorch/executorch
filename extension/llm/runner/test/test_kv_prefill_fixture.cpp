/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/runner/io_manager/io_manager.h>
#include <executorch/extension/llm/runner/text_decoder_runner.h>
#include <executorch/extension/llm/runner/text_prefiller.h>
#include <executorch/extension/module/module.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>
#include <cstdlib>

using executorch::extension::Module;
using executorch::extension::llm::IOManager;
using executorch::extension::llm::TextDecoderRunner;
using executorch::extension::llm::TextPrefiller;

namespace {
struct ContextFixture {
  const char* env;
  int64_t context;
};
class KVPrefillContextTest : public ::testing::TestWithParam<ContextFixture> {};

TEST_P(KVPrefillContextTest, FullDeclaredChunkRunsInPortableRuntime) {
  executorch::runtime::runtime_init();
  const auto fixture = GetParam();
  const char* path = std::getenv(fixture.env);
  ASSERT_NE(path, nullptr);
  Module module(path, Module::LoadMode::File);
  auto meta = module.method_meta("forward");
  ASSERT_TRUE(meta.ok());
  auto tokens = meta->input_tensor_meta(0);
  ASSERT_TRUE(tokens.ok());
  auto chunk = module.get("get_max_seq_len");
  auto context = module.get("get_max_context_len");
  ASSERT_TRUE(chunk.ok());
  ASSERT_TRUE(context.ok());
  ASSERT_EQ(chunk->toInt(), 8);
  EXPECT_EQ(context->toInt(), fixture.context);
  EXPECT_EQ(tokens->sizes()[1], chunk->toInt());
  IOManager io_manager(module);
  TextDecoderRunner decoder(&module, &io_manager);
  TextPrefiller prefiller(&decoder, true, true, chunk->toInt());
  std::vector<uint64_t> prompt(chunk->toInt(), 1);
  int64_t position = 0;
  auto result = prefiller.prefill(prompt, position);
  ASSERT_TRUE(result.ok()) << static_cast<int>(result.error());
  EXPECT_EQ(position, chunk->toInt());
  EXPECT_LT(result.get(), 97);
}

TEST(KVPrefillScheduleTest, MetadataOnlyPrefillerChunksLongPrompt) {
  executorch::runtime::runtime_init();
  const char* path = std::getenv("ET_KV_SCHEDULE_PATH");
  ASSERT_NE(path, nullptr);
  Module module(path, Module::LoadMode::File);
  auto chunk = module.get("get_max_seq_len");
  ASSERT_TRUE(chunk.ok());
  ASSERT_EQ(chunk->toInt(), 8);
  IOManager io_manager(module);
  TextDecoderRunner decoder(&module, &io_manager);
  TextPrefiller prefiller(&decoder, true, true, chunk->toInt());
  std::vector<uint64_t> prompt(9, 1);
  int64_t position = 0;
  auto result = prefiller.prefill(prompt, position);
  ASSERT_TRUE(result.ok()) << static_cast<int>(result.error());
  EXPECT_EQ(position, 9);
  EXPECT_EQ(result.get(), 12);
}

INSTANTIATE_TEST_SUITE_P(
    DynamicContexts,
    KVPrefillContextTest,
    ::testing::Values(
        ContextFixture{"ET_KV_EQUAL_CONTEXT_PATH", 8},
        ContextFixture{"ET_KV_LARGER_CONTEXT_PATH", 16}));
} // namespace

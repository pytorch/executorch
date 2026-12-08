/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests for the buffer cache limit (kCacheLimitBytesKey).
//
// MLXBackend::init applies the limit only once the load has succeeded, so
// these tests hand it the smallest payload it accepts: an MLX header followed
// by a graph with one empty instruction chain.
//
// Must run on Apple Silicon: MLX needs the Metal backend.

#include <executorch/backends/mlx/runtime/backend_options.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/core/freeable_buffer.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/platform/runtime.h>

#include <mlx/mlx.h>

#include <gtest/gtest.h>

#include "schema_generated.h"

#include <cstdint>
#include <cstring>
#include <vector>

using namespace ::executorch::backends::mlx;
using ::executorch::runtime::BackendInitContext;
using ::executorch::runtime::BackendInterface;
using ::executorch::runtime::BackendOption;
using ::executorch::runtime::BackendOptions;
using ::executorch::runtime::Error;
using ::executorch::runtime::FreeableBuffer;
using ::executorch::runtime::MemoryAllocator;
using ::executorch::runtime::Span;

namespace {

constexpr size_t kInitialLimit = size_t{123} << 20;

std::vector<uint8_t> empty_program_payload() {
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<flatbuffers::Offset<mlx_delegate::Instruction>>
      no_instructions;
  const auto chain =
      mlx_delegate::CreateInstructionChainDirect(builder, &no_instructions);
  const auto chains = builder.CreateVector(&chain, 1);
  mlx_delegate::FinishMLXGraphBuffer(
      builder,
      mlx_delegate::CreateMLXGraph(builder, 0, 0, 0, 0, 0, 0, 0, chains));

  // Header layout: padding, magic "MLX0", offset past the graph, data size.
  constexpr size_t kHeaderSize = 24;
  const uint32_t magic = 0x30584C4D;
  const uint64_t data_offset = kHeaderSize + builder.GetSize();
  std::vector<uint8_t> payload(data_offset, 0);
  std::memcpy(payload.data() + 4, &magic, sizeof(magic));
  std::memcpy(payload.data() + 8, &data_offset, sizeof(data_offset));
  std::memcpy(
      payload.data() + kHeaderSize,
      builder.GetBufferPointer(),
      builder.GetSize());
  return payload;
}

size_t cache_limit() {
  const size_t limit = ::mlx::core::set_cache_limit(0);
  ::mlx::core::set_cache_limit(limit);
  return limit;
}

class MLXCacheLimitTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ::executorch::runtime::runtime_init();
    saved_limit_ = ::mlx::core::set_cache_limit(kInitialLimit);
  }

  void TearDown() override {
    ::mlx::core::set_cache_limit(saved_limit_);
  }

  Error init_backend(
      Span<const BackendOption> runtime_specs,
      bool with_payload = true) {
    BackendInterface* backend =
        ::executorch::runtime::get_backend_class(kMLXBackendId);
    EXPECT_NE(backend, nullptr);
    if (backend == nullptr) {
      return Error::NotFound;
    }
    std::vector<uint8_t> pool(size_t{1} << 20);
    MemoryAllocator allocator(static_cast<uint32_t>(pool.size()), pool.data());
    BackendInitContext context(
        &allocator, nullptr, "forward", nullptr, runtime_specs);
    const std::vector<uint8_t> payload = empty_program_payload();
    FreeableBuffer processed(payload.data(), payload.size(), nullptr);
    auto handle =
        backend->init(context, with_payload ? &processed : nullptr, {});
    if (handle.ok()) {
      backend->destroy(handle.get());
    }
    return handle.error();
  }

  Error init_backend_with_limit(int bytes, bool with_payload = true) {
    BackendOptions<1> options;
    EXPECT_EQ(options.set_option(kCacheLimitBytesKey, bytes), Error::Ok);
    const auto view = options.view();
    return init_backend({view.data(), view.size()}, with_payload);
  }

 private:
  size_t saved_limit_ = 0;
};

TEST_F(MLXCacheLimitTest, UnsetKeepsTheLimit) {
  EXPECT_EQ(init_backend({}), Error::Ok);
  EXPECT_EQ(cache_limit(), kInitialLimit);
}

TEST_F(MLXCacheLimitTest, SetsTheProcessLimit) {
  constexpr int kBytes = 64 << 20;
  EXPECT_EQ(init_backend_with_limit(kBytes), Error::Ok);
  EXPECT_EQ(cache_limit(), static_cast<size_t>(kBytes));
}

TEST_F(MLXCacheLimitTest, ZeroDisablesTheCache) {
  EXPECT_EQ(init_backend_with_limit(0), Error::Ok);
  EXPECT_EQ(cache_limit(), 0u);
}

TEST_F(MLXCacheLimitTest, NegativeIsRejected) {
  EXPECT_EQ(init_backend_with_limit(-1), Error::InvalidProgram);
  EXPECT_EQ(cache_limit(), kInitialLimit);
}

TEST_F(MLXCacheLimitTest, FailedInitKeepsTheLimit) {
  EXPECT_EQ(
      init_backend_with_limit(64 << 20, /*with_payload=*/false),
      Error::InvalidProgram);
  EXPECT_EQ(cache_limit(), kInitialLimit);
}

} // namespace

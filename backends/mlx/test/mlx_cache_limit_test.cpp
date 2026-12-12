/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests for the buffer cache limit (kCacheLimitBytesKey).
//
// MLXBackend::init reads its runtime specs before it looks at the delegate
// payload, so these tests call it with no payload: init fails, and what the
// key did to MLX's process-wide cache limit is still observable.
//
// Must run on Apple Silicon: MLX needs the Metal backend.

#include <executorch/backends/mlx/runtime/backend_options.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/platform/runtime.h>

#include <mlx/mlx.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace ::executorch::backends::mlx;
using ::executorch::runtime::BackendInitContext;
using ::executorch::runtime::BackendInterface;
using ::executorch::runtime::BackendOption;
using ::executorch::runtime::BackendOptions;
using ::executorch::runtime::Error;
using ::executorch::runtime::MemoryAllocator;
using ::executorch::runtime::Span;

namespace {

constexpr size_t kInitialLimit = size_t{123} << 20;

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

  Error init_backend(Span<const BackendOption> runtime_specs) {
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
    return backend->init(context, nullptr, {}).error();
  }

  Error init_backend_with_limit(int bytes) {
    BackendOptions<1> options;
    EXPECT_EQ(options.set_option(kCacheLimitBytesKey, bytes), Error::Ok);
    const auto view = options.view();
    return init_backend({view.data(), view.size()});
  }

 private:
  size_t saved_limit_ = 0;
};

TEST_F(MLXCacheLimitTest, UnsetKeepsTheLimit) {
  EXPECT_EQ(init_backend({}), Error::InvalidProgram);
  EXPECT_EQ(cache_limit(), kInitialLimit);
}

TEST_F(MLXCacheLimitTest, SetsTheProcessLimit) {
  constexpr int kBytes = 64 << 20;
  EXPECT_EQ(init_backend_with_limit(kBytes), Error::InvalidProgram);
  EXPECT_EQ(cache_limit(), static_cast<size_t>(kBytes));
}

TEST_F(MLXCacheLimitTest, ZeroDisablesTheCache) {
  EXPECT_EQ(init_backend_with_limit(0), Error::InvalidProgram);
  EXPECT_EQ(cache_limit(), 0u);
}

TEST_F(MLXCacheLimitTest, NegativeIsRejected) {
  EXPECT_EQ(init_backend_with_limit(-1), Error::InvalidProgram);
  EXPECT_EQ(cache_limit(), kInitialLimit);
}

} // namespace

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests for the buffer cache limit (kCacheLimitBytesKey), a backend option set
// through executorch::runtime::set_option.
//
// Must run on Apple Silicon: MLX needs the Metal backend.

#include <executorch/backends/mlx/runtime/backend_options.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/platform/runtime.h>

#include <mlx/mlx.h>

#include <gtest/gtest.h>

#include <variant>

using namespace ::executorch::backends::mlx;
using ::executorch::runtime::BackendOptions;
using ::executorch::runtime::Error;

namespace {

constexpr size_t kInitialLimit = size_t{123} << 20;

size_t cache_limit() {
  const size_t limit = ::mlx::core::set_cache_limit(0);
  ::mlx::core::set_cache_limit(limit);
  return limit;
}

template <typename T>
Error set_limit(T value) {
  BackendOptions<1> options;
  EXPECT_EQ(options.set_option(kCacheLimitBytesKey, value), Error::Ok);
  return ::executorch::runtime::set_option(kMLXBackendId, options.view());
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

 private:
  size_t saved_limit_ = 0;
};

TEST_F(MLXCacheLimitTest, SetsTheProcessLimit) {
  constexpr int kBytes = 64 << 20;
  EXPECT_EQ(set_limit(kBytes), Error::Ok);
  EXPECT_EQ(cache_limit(), static_cast<size_t>(kBytes));
}

TEST_F(MLXCacheLimitTest, ZeroIsAccepted) {
  EXPECT_EQ(set_limit(0), Error::Ok);
  EXPECT_EQ(cache_limit(), 0u);
}

TEST_F(MLXCacheLimitTest, NegativeIsRejected) {
  EXPECT_EQ(set_limit(-1), Error::InvalidArgument);
  EXPECT_EQ(cache_limit(), kInitialLimit);
}

TEST_F(MLXCacheLimitTest, NonIntIsRejected) {
  EXPECT_EQ(set_limit(true), Error::InvalidArgument);
  EXPECT_EQ(cache_limit(), kInitialLimit);
}

TEST_F(MLXCacheLimitTest, OtherKeysAreIgnored) {
  BackendOptions<1> options;
  EXPECT_EQ(options.set_option("some_other_key", 1), Error::Ok);
  EXPECT_EQ(
      ::executorch::runtime::set_option(kMLXBackendId, options.view()),
      Error::Ok);
  EXPECT_EQ(cache_limit(), kInitialLimit);
}

TEST_F(MLXCacheLimitTest, GetReturnsTheLastValueSet) {
  constexpr int kBytes = 32 << 20;
  EXPECT_EQ(set_limit(kBytes), Error::Ok);

  BackendOptions<1> query;
  EXPECT_EQ(query.set_option(kCacheLimitBytesKey, 0), Error::Ok);
  EXPECT_EQ(
      ::executorch::runtime::get_option(kMLXBackendId, query.view()),
      Error::Ok);
  const int* value = std::get_if<int>(&query.view()[0].value);
  ASSERT_NE(value, nullptr);
  EXPECT_EQ(*value, kBytes);
}

} // namespace

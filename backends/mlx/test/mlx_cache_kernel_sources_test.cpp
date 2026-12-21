/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The generated cache kernel sources ET_MLX_TEST_CACHE_KERNEL_SOURCES names,
// compiled into this test: each registers one target's chains, every launch
// with its Metal source and a shape per output.

#include "MLXCacheKernels.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <string>

namespace {

using ::executorch::backends::mlx::cache_kernel_sets;

TEST(MLXCacheKernelSourcesTest, EachSourceRegistersItsChains) {
  const auto& sets = cache_kernel_sets();
  ASSERT_GE(
      sets.size(), static_cast<size_t>(ET_MLX_TEST_CACHE_KERNEL_SOURCE_COUNT));
  for (const auto& set : sets) {
    SCOPED_TRACE(std::string(set.target));
    EXPECT_FALSE(set.chip.empty());
    ASSERT_FALSE(set.chains.empty());
    for (const auto& chain : set.chains) {
      ASSERT_GE(chain.result_launch, 0);
      ASSERT_LT(
          static_cast<size_t>(chain.result_launch), chain.launches.size());
      for (const auto& launch : chain.launches) {
        EXPECT_FALSE(launch.source.empty()) << launch.name;
        EXPECT_EQ(launch.output_names.size(), launch.output_shapes.size())
            << launch.name;
      }
    }
  }
}

} // namespace

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/platform/runtime.h>

#include <algorithm>
#include <vector>

namespace {

using namespace vkcompute;

template <typename T>
void check_cache_update(
    const utils::StorageType storage,
    const vkapi::ScalarType dtype) {
  constexpr int capacity = 16;
  constexpr int heads = 2;
  constexpr int dim = 8;
  for (const int sequence : {1, 3, 5}) {
    for (const int position : {0, 4}) {
      SCOPED_TRACE(sequence);
      SCOPED_TRACE(position);
      ComputeGraph graph(GraphConfig{});
      const auto projected =
          graph.add_input_tensor({1, sequence, heads, dim}, dtype, storage);
      const auto cache =
          graph.add_input_tensor({1, capacity, heads, dim}, dtype, storage);
      const auto local = graph.create_lwg(
          GlobalWorkGrid({dim / 4, uint32_t(sequence), heads}, kTiledWorkGrid));
      if (sequence > 1) {
        ASSERT_GT(
            utils::div_up(uint32_t(sequence), local.y()) * local.y(),
            uint32_t(sequence));
      }
      VK_GET_OP_FN("update_cache.default")
      (graph,
       {projected.value,
        cache.value,
        graph.add_symint(position),
        kDummyValueRef});
      const auto output = graph.set_output_tensor(cache.value);
      graph.prepare();
      graph.prepack();

      std::vector<T> initial(capacity * heads * dim);
      for (size_t i = 0; i < initial.size(); ++i) {
        initial[i] = T(float(i % 31) / 16);
      }
      const std::vector<T> values(sequence * heads * dim, T(-0.5f));
      auto expected = initial;
      std::copy(
          values.begin(),
          values.end(),
          expected.begin() + position * heads * dim);
      graph.maybe_cast_and_copy_into_staging(
          cache.staging, initial.data(), initial.size(), dtype);
      graph.maybe_cast_and_copy_into_staging(
          projected.staging, values.data(), values.size(), dtype);
      graph.execute();
      std::vector<T> actual(initial.size());
      graph.maybe_cast_and_copy_from_staging(
          output, actual.data(), actual.size(), dtype);
      EXPECT_EQ(actual, expected);
    }
  }
}

TEST(VulkanSDPACacheUpdateTest, PreservesRowsOutsideUpdate) {
  executorch::runtime::runtime_init();
  for (const auto storage : {utils::kBuffer, utils::kTexture3D}) {
    SCOPED_TRACE(storage);
    check_cache_update<float>(storage, vkapi::kFloat);
    check_cache_update<executorch::aten::Half>(storage, vkapi::kHalf);
  }
}

} // namespace

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <numeric>
#include <vector>

#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>

namespace {
using namespace vkcompute;

TEST(VulkanCatTest, RejectsMixedInputStorageOrDtype) {
  for (const auto storage : {utils::kTexture3D, utils::kBuffer}) {
    SCOPED_TRACE(storage);
    ComputeGraph graph{GraphConfig{}};
    const auto other =
        storage == utils::kBuffer ? utils::kTexture3D : utils::kBuffer;
    const auto in =
        graph.add_tensor({1}, vkapi::kFloat, storage, utils::kWidthPacked);
    const auto mixed =
        graph.add_tensor({1}, vkapi::kFloat, other, utils::kWidthPacked);
    const auto out =
        graph.add_tensor({4}, vkapi::kFloat, storage, utils::kWidthPacked);
    const auto integer =
        graph.add_tensor({1}, vkapi::kInt, storage, utils::kWidthPacked);
    const auto dim = graph.add_scalar<int64_t>(0);
    for (const auto invalid : {mixed, integer}) {
      const auto inputs = graph.add_value_list({in, in, in, invalid});
      EXPECT_THROW(
          VK_GET_OP_FN("aten.cat.default")(graph, {inputs, dim, out}),
          vkapi::Error);
      EXPECT_TRUE(graph.execute_nodes().empty());
    }
  }
}

TEST(VulkanCatTest, ConcatenatesTexturesWithDifferentPackedDimensions) {
  for (const int64_t width : {4, 5}) {
    SCOPED_TRACE(width);
    ComputeGraph graph{GraphConfig{}};
    const auto first = graph.add_tensor(
        {1, 4, 2, width},
        vkapi::kFloat,
        utils::kTexture3D,
        utils::kChannelsPacked);
    const auto second = graph.add_tensor(
        {1, 4, 2, width},
        vkapi::kFloat,
        utils::kTexture3D,
        utils::kChannelsPacked);
    const auto output = graph.add_tensor(
        {2, 4, 2, width},
        vkapi::kFloat,
        utils::kTexture3D,
        utils::kWidthPacked);
    const auto first_staging = graph.set_input_tensor(first, vkapi::kFloat);
    const auto second_staging = graph.set_input_tensor(second, vkapi::kFloat);
    const auto list = graph.add_value_list({first, second});
    const auto dim = graph.add_scalar<int64_t>(0);
    VK_GET_OP_FN("aten.cat.default")(graph, {list, dim, output});
    const auto output_staging = graph.set_output_tensor(output, vkapi::kFloat);
    graph.prepare();
    graph.prepack();
    const auto count = graph.numel_of(first);
    std::vector<float> expected(graph.numel_of(output));
    std::iota(expected.begin(), expected.end(), 0.0f);
    graph.maybe_cast_and_copy_into_staging(
        first_staging, expected.data(), count, vkapi::kFloat);
    graph.maybe_cast_and_copy_into_staging(
        second_staging, expected.data() + count, count, vkapi::kFloat);
    graph.execute();
    std::vector<float> result(graph.numel_of(output));
    graph.maybe_cast_and_copy_from_staging(
        output_staging, result.data(), result.size(), vkapi::kFloat);
    EXPECT_EQ(result, expected);
  }
}

} // namespace

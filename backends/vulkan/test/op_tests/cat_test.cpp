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

TEST(VulkanCatTest, RejectsMixedInputStorage) {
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
    const auto inputs = graph.add_value_list({in, in, in, mixed});
    const auto dim = graph.add_scalar<int64_t>(0);
    EXPECT_THROW(
        VK_GET_OP_FN("aten.cat.default")(graph, {inputs, dim, out}),
        vkapi::Error);
    EXPECT_TRUE(graph.execute_nodes().empty());
  }
}

TEST(VulkanCatTest, ConcatenatesTexturesWithDifferentPackedDimensions) {
  ComputeGraph graph{GraphConfig{}};
  const auto input = graph.add_tensor(
      {1, 4, 2, 4}, vkapi::kFloat, utils::kTexture3D, utils::kChannelsPacked);
  const auto output = graph.add_tensor(
      {2, 4, 2, 4}, vkapi::kFloat, utils::kTexture3D, utils::kWidthPacked);
  const auto input_staging = graph.set_input_tensor(input, vkapi::kFloat);
  const auto list = graph.add_value_list({input, input});
  const auto dim = graph.add_scalar<int64_t>(0);
  VK_GET_OP_FN("aten.cat.default")(graph, {list, dim, output});
  const auto output_staging = graph.set_output_tensor(output, vkapi::kFloat);
  graph.prepare();
  graph.prepack();
  std::vector<float> values(graph.numel_of(input));
  std::iota(values.begin(), values.end(), 0.0f);
  graph.maybe_cast_and_copy_into_staging(
      input_staging, values.data(), values.size(), vkapi::kFloat);
  graph.execute();
  std::vector<float> result(graph.numel_of(output));
  graph.maybe_cast_and_copy_from_staging(
      output_staging, result.data(), result.size(), vkapi::kFloat);
  std::vector<float> expected = values;
  expected.insert(expected.end(), values.begin(), values.end());
  EXPECT_EQ(result, expected);
}

} // namespace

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

} // namespace

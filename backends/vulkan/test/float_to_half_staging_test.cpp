/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include <executorch/backends/vulkan/runtime/api/containers/StagingBuffer.h>
#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/vk_api/Exception.h>
#include <executorch/backends/vulkan/runtime/vk_api/Runtime.h>

namespace vkcompute {
namespace {

const std::array<float, 8> kInput = {
    -2.5f,
    1.0f + 0x1p-11f,
    1.0f + 0x3p-11f,
    -0x1p-24f,
    -0.0f,
    65504.0f,
    65520.0f,
    std::numeric_limits<float>::quiet_NaN()};

void check_half_bits(const std::array<uint16_t, 8>& bits) {
  const std::array<uint16_t, 7> expected = {
      0xc100, 0x3c00, 0x3c02, 0x8001, 0x8000, 0x7bff, 0x7c00};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(bits[i], expected[i]) << kInput[i];
  }
  EXPECT_EQ(bits.back() & 0x7c00, 0x7c00);
  EXPECT_NE(bits.back() & 0x03ff, 0);
}

TEST(VulkanStagingBufferTest, FloatToHalfRoundsToNearestEven) {
  std::array<uint16_t, 8> bits{};
  for (size_t i = 0; i < bits.size(); ++i) {
    bits[i] = api::float_to_half(kInput[i]);
  }
  check_half_bits(bits);
}

TEST(VulkanComputeGraphTest, test_float_data_into_half_staging) {
  const char* require_fp16 = std::getenv("ETVK_REQUIRE_FP16_BUFFERS");
  vkapi::Adapter* adapter;
  try {
    adapter = vkapi::runtime()->get_adapter_p();
  } catch (const vkapi::Error& error) {
    ASSERT_STRNE(require_fp16, "1") << error.what();
    GTEST_SKIP() << error.what();
  }
  if (!adapter->has_full_float16_buffers_support()) {
    ASSERT_STRNE(require_fp16, "1")
        << "The selected Vulkan device must support FP16 buffers";
    GTEST_SKIP() << "kHalf staging uses float32 on this device";
  }

  GraphConfig config;
  ComputeGraph graph(config);
  const ValueRef staging = graph.add_staging(
      vkapi::kHalf, kInput.size(), vkapi::CopyDirection::HOST_TO_DEVICE);
  graph.maybe_cast_and_copy_into_staging(
      staging, kInput.data(), kInput.size(), vkapi::kFloat);
  std::array<uint16_t, 8> bits{};
  graph.maybe_cast_and_copy_from_staging(
      staging, bits.data(), bits.size(), vkapi::kHalf);

  check_half_bits(bits);
}

} // namespace
} // namespace vkcompute

/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/arm/runtime/VGFSetup.h>
#include <executorch/runtime/platform/runtime.h>

#include <vgf/encoder.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace executorch::backends::vgf {
namespace {

TEST(VgfProcessValidationTest, RejectsInvalidConstantMrtBeforeVulkanSetup) {
  executorch::runtime::runtime_init();
  auto encoder = mlsdk::vgflib::CreateEncoder(123);
  encoder->AddConstantResource(0, {1}, {});
  const uint8_t value = 1;
  const auto constant = encoder->AddConstant(
      mlsdk::vgflib::ResourceRef{1024}, &value, sizeof(value));
  const auto module =
      encoder->AddModule(mlsdk::vgflib::ModuleType::GRAPH, "module", "main");
  const std::vector<mlsdk::vgflib::ConstantRef> constants{constant};
  encoder->AddSegmentInfo(module, "segment", {}, {}, {}, constants);
  encoder->Finish();
  std::stringstream output;
  ASSERT_TRUE(encoder->WriteTo(output));
  const std::string vgf = output.str();

  VgfRepr repr(
      VK_NULL_HANDLE,
      VK_NULL_HANDLE,
      VK_NULL_HANDLE,
      VK_NULL_HANDLE,
      VK_NULL_HANDLE);
  EXPECT_FALSE(repr.process_vgf(vgf.data(), vgf.size(), {}));
}

} // namespace
} // namespace executorch::backends::vgf

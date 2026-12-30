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

// cppcheck-suppress syntaxError
TEST(VgfProcessValidationTest, DescribesApplicationSlotsBeforeAllocation) {
  runtime::runtime_init();
  using namespace mlsdk::vgflib;
  enum class Variant { Valid, Eliminated, Repeated, Ambiguous };
  for (auto variant :
       {Variant::Valid,
        Variant::Eliminated,
        Variant::Repeated,
        Variant::Ambiguous}) {
    auto encoder = CreateEncoder(123);
    const auto tensor = VK_DESCRIPTOR_TYPE_TENSOR_ARM;
    const auto format = VK_FORMAT_R8_SINT;
    const std::vector<int64_t> shape{1, 2, 3, 4};
    const auto second = encoder->AddOutputResource(tensor, format, shape, {});
    const auto temp =
        encoder->AddIntermediateResource(tensor, format, shape, {});
    const auto input = encoder->AddInputResource(tensor, format, shape, {});
    const auto first = encoder->AddOutputResource(tensor, format, shape, {});
    const auto in = encoder->AddBindingSlot(0, input);
    const auto out0 = encoder->AddBindingSlot(8, first);
    const auto out1 = encoder->AddBindingSlot(4, second);
    const auto internal =
        encoder->AddBindingSlot(variant == Variant::Ambiguous ? 8 : 3, temp);
    const auto set = encoder->AddDescriptorSetInfo({in, internal, out0, out1});
    const auto module = encoder->AddModule(ModuleType::GRAPH, "module", "main");
    encoder->AddSegmentInfo(module, "segment", {set}, {in}, {out0, out1});
    if (variant == Variant::Eliminated) {
      encoder->AddModelSequenceInputsOutputs({in}, {"in"}, {out0}, {"a"});
    } else {
      encoder->AddModelSequenceInputsOutputs(
          {in},
          {"in"},
          {out0, variant == Variant::Repeated ? out0 : out1},
          {"a", "b"});
    }
    encoder->Finish();
    std::stringstream output;
    ASSERT_TRUE(encoder->WriteTo(output));
    const auto blob = output.str();

    // Null Vulkan handles are intentional. This stage must only decode.
    VgfExternalIoPlan plan;
    VgfRepr repr(
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE);
    const bool valid =
        repr.process_vgf(blob.data(), blob.size(), {}, nullptr, &plan);
    EXPECT_TRUE(repr.IOs.empty());
    EXPECT_TRUE(repr.extra_allocs.empty());
    if (variant != Variant::Valid) {
      EXPECT_FALSE(valid);
      continue;
    }
    ASSERT_TRUE(valid);
    const auto& metadata = plan.metadata;
    ASSERT_EQ(metadata.size(), 4u);
    EXPECT_EQ(metadata[2].executorch_argument_index, 0);
    EXPECT_EQ(metadata[3].executorch_argument_index, 1);
    EXPECT_EQ(metadata[0].executorch_argument_index, 2);
    EXPECT_FALSE(metadata[1].mapped_to_model_boundary);
    ASSERT_EQ(metadata[3].bindings.size(), 1u);
    EXPECT_EQ(metadata[3].bindings.front().binding, 8u);
  }
}

} // namespace
} // namespace executorch::backends::vgf

/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/arm/runtime/VGFValidation.h>
#include <executorch/runtime/platform/runtime.h>

#include <vgf/decoder.hpp>
#include <vgf/encoder.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace executorch::backends::vgf {
namespace {

using namespace mlsdk::vgflib;

class VgfValidationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

std::string make_vgf(
    uint32_t constant_mrt,
    uint32_t binding_mrt,
    uint32_t segment_constant_index = 0,
    ModuleType module_type = ModuleType::GRAPH) {
  auto encoder = CreateEncoder(123);
  encoder->AddConstantResource(0, {1}, {});
  const uint8_t value = 1;
  encoder->AddConstant(ResourceRef{constant_mrt}, &value, sizeof(value));
  const auto binding = encoder->AddBindingSlot(0, ResourceRef{binding_mrt});
  const auto set = encoder->AddDescriptorSetInfo({binding});
  const auto module = encoder->AddModule(module_type, "module", "main");
  // The runtime consumes legacy segment constant indexes.
  const std::vector<ConstantRef> constants{{segment_constant_index}};
  encoder->AddSegmentInfo(module, "segment", {set}, {}, {}, constants);
  encoder->Finish();
  std::stringstream output;
  if (!encoder->WriteTo(output)) {
    ADD_FAILURE() << "Failed to encode VGF";
    return {};
  }
  return output.str();
}

bool validate(const std::string& vgf) {
  if (vgf.size() < HeaderSize()) {
    ADD_FAILURE() << "Generated VGF is too small";
    return false;
  }
  auto header = CreateHeaderDecoder(vgf.data(), HeaderSize(), vgf.size());
  if (!header || !header->IsValid() || !header->CheckVersion()) {
    ADD_FAILURE() << "Generated VGF header did not decode";
    return false;
  }
  auto sequence = CreateModelSequenceTableDecoder(
      vgf.data() + header->GetModelSequenceTableOffset(),
      header->GetModelSequenceTableSize());
  auto resources = CreateModelResourceTableDecoder(
      vgf.data() + header->GetModelResourceTableOffset(),
      header->GetModelResourceTableSize());
  auto constants = CreateConstantDecoder(
      vgf.data() + header->GetConstantsOffset(), header->GetConstantsSize());
  if (!sequence || !resources || !constants) {
    ADD_FAILURE() << "Generated VGF tables did not decode";
    return false;
  }
  if (resources->size() != 1 || constants->size() != 1) {
    ADD_FAILURE() << "Generated VGF has unexpected table sizes";
    return false;
  }
  return validate_vgf_cross_table_references(*sequence, *resources, *constants);
}

// cppcheck-suppress syntaxError
TEST_F(VgfValidationTest, AcceptsValidReferences) {
  EXPECT_TRUE(validate(make_vgf(0, 0)));
}

TEST_F(VgfValidationTest, RejectsConstantMrtOutsideResourceTable) {
  EXPECT_FALSE(validate(make_vgf(1, 0)));
  EXPECT_FALSE(validate(make_vgf(1024, 0)));
}

TEST_F(VgfValidationTest, RejectsConstantOutsideConstantTable) {
  EXPECT_FALSE(validate(make_vgf(0, 0, 1)));
}

TEST_F(VgfValidationTest, RejectsDescriptorMrtOutsideResourceTable) {
  EXPECT_FALSE(validate(make_vgf(0, 1)));
  EXPECT_FALSE(validate(make_vgf(0, 1024)));
}

TEST_F(VgfValidationTest, RejectsConstantsInComputeSegments) {
  EXPECT_FALSE(validate(make_vgf(0, 0, 0, ModuleType::COMPUTE)));
}

} // namespace
} // namespace executorch::backends::vgf

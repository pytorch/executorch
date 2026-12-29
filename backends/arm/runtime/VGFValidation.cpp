/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/arm/runtime/VGFValidation.h>

#include <executorch/runtime/platform/log.h>

#include <vgf/decoder.hpp>

#include <cstddef>
#include <cstdint>

namespace executorch::backends::vgf {

bool validate_vgf_cross_table_references(
    const mlsdk::vgflib::ModelSequenceTableDecoder& sequence_decoder,
    const mlsdk::vgflib::ModelResourceTableDecoder& resource_decoder,
    const mlsdk::vgflib::ConstantDecoder& constant_decoder) {
  const size_t resource_count = resource_decoder.size();
  const size_t constant_count = constant_decoder.size();
  const size_t segment_count = sequence_decoder.modelSequenceTableSize();

  for (uint32_t segment_id = 0; segment_id < segment_count; ++segment_id) {
    const auto constant_indexes =
        sequence_decoder.getSegmentConstantIndexes(segment_id);
    if (sequence_decoder.getSegmentType(segment_id) !=
            mlsdk::vgflib::ModuleType::GRAPH &&
        !constant_indexes.empty()) {
      ET_LOG(Error, "Constants are not supported with compute segments");
      return false;
    }
    for (uint32_t constant_index : constant_indexes) {
      if (constant_index >= constant_count) {
        ET_LOG(
            Error,
            "Invalid constant index %u in segment %u",
            constant_index,
            segment_id);
        return false;
      }
      const uint32_t mrt_index =
          constant_decoder.getConstantMrtIndex(constant_index);
      if (mrt_index >= resource_count) {
        ET_LOG(
            Error,
            "Invalid constant MRT index %u in segment %u",
            mrt_index,
            segment_id);
        return false;
      }
    }

    const size_t set_count =
        sequence_decoder.getSegmentDescriptorSetInfosSize(segment_id);
    for (uint32_t set_index = 0; set_index < set_count; ++set_index) {
      const auto bindings = sequence_decoder.getDescriptorBindingSlotsHandle(
          segment_id, set_index);
      const size_t binding_count = sequence_decoder.getBindingsSize(bindings);
      for (uint32_t binding_index = 0; binding_index < binding_count;
           ++binding_index) {
        const uint32_t mrt_index =
            sequence_decoder.getBindingSlotMrtIndex(bindings, binding_index);
        if (mrt_index >= resource_count) {
          ET_LOG(
              Error,
              "Invalid descriptor MRT index %u in segment %u",
              mrt_index,
              segment_id);
          return false;
        }
      }
    }
  }
  return true;
}

} // namespace executorch::backends::vgf

/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

namespace mlsdk::vgflib {
class ModelSequenceTableDecoder;
class ModelResourceTableDecoder;
class ConstantDecoder;
} // namespace mlsdk::vgflib

namespace executorch::backends::vgf {

bool validate_vgf_cross_table_references(
    const mlsdk::vgflib::ModelSequenceTableDecoder& sequence_decoder,
    const mlsdk::vgflib::ModelResourceTableDecoder& resource_decoder,
    const mlsdk::vgflib::ConstantDecoder& constant_decoder);

} // namespace executorch::backends::vgf

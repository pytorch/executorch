/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

namespace executorch::backends::webgpu {

// @generated from step_flags.wgsl - DO NOT EDIT.
// wgsl-sha256: e8ef6c3c2d77673cb65d8a568e8b19f6914ba40629454ed220bf2489982e1c67
inline constexpr const char* kStepFlagsWGSL = R"(
// lfm3.step_flags: out = [keep, freeze, 0, 0]; keep = pos[0] > 0, freeze = samp[6] > 0.5 ? 0 : done[0].
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_pos: array<i32>;
@group(0) @binding(2) var<storage, read> t_done: array<f32>;
@group(0) @binding(3) var<storage, read> t_samp: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
  t_out[0] = select(0.0, 1.0, t_pos[0] > 0);
  t_out[1] = select(t_done[0], 0.0, t_samp[6] > 0.5);
  t_out[2] = 0.0;
  t_out[3] = 0.0;
}
)";

inline constexpr uint32_t kStepFlagsWorkgroupSizeX = 1;
inline constexpr uint32_t kStepFlagsWorkgroupSizeY = 1;
inline constexpr uint32_t kStepFlagsWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

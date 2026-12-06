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

// @generated from eos_done.wgsl - DO NOT EDIT.
// wgsl-sha256: 327ac347c5c6889a7688d889bb706db49feb4e12b641eb3f8f2f889a8172bc1d
inline constexpr const char* kEosDoneWGSL = R"(
// lfm3.eos_done: out[0] = max(flags[1], token[0] in eos ? 1 : 0).
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_token: array<i32>;
@group(0) @binding(2) var<storage, read> t_flags: array<f32>;
@group(0) @binding(3) var<storage, read> t_eos: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
  let t = f32(t_token[0]);
  var hit = 0.0;
  for (var i = 0u; i < 4u; i = i + 1u) {
    if (t_eos[i] == t) {
      hit = 1.0;
    }
  }
  t_out[0] = max(t_flags[1], hit);
}
)";

inline constexpr uint32_t kEosDoneWorkgroupSizeX = 1;
inline constexpr uint32_t kEosDoneWorkgroupSizeY = 1;
inline constexpr uint32_t kEosDoneWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

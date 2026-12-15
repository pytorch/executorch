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

// @generated from sigmoid_gate.wgsl - DO NOT EDIT.
// wgsl-sha256: 4f35e637a052a33ca12ef1b089034ec654503bcf558eddb47ae58ff186905e5c
inline constexpr const char* kSigmoidGateWGSL = R"(
// out[r, h, d] = x[r, h, d] * sigmoid(g[r, h]), x [R, H, D], g [R, H].
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_x: array<f32>;
@group(0) @binding(2) var<storage, read> t_g: array<f32>;

struct Params {
  numel: u32,
  head_dim: u32,
  _pad0: u32,
  _pad1: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

override wg_size: u32 = 64u;

@compute @workgroup_size(wg_size, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>) {
  let idx = gid.x + gid.y * (num_workgroups.x * wg_size);
  if (idx >= params.numel) {
    return;
  }
  let g = t_g[idx / params.head_dim];
  t_out[idx] = t_x[idx] * (1.0 / (1.0 + exp(-g)));
}
)";

inline constexpr uint32_t kSigmoidGateWorkgroupSizeX = 64;
inline constexpr uint32_t kSigmoidGateWorkgroupSizeY = 1;
inline constexpr uint32_t kSigmoidGateWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

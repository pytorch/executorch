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

// @generated from swa_mask.wgsl - DO NOT EDIT.
// wgsl-sha256: 725341b1c799a04db55806638c1bfd8de37c9ed03d8ac8d15a88c4fdc771a872
inline constexpr const char* kSwaMaskWGSL = R"(
// lfm3.swa_mask: out[t, j] = 0 if pos[t] - W < j <= pos[t] else -inf (causal sliding window over L cache slots).
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_pos: array<i32>;

struct Params {
  T: u32,
  L: u32,
  W: u32,
  _pad: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

override wg_size: u32 = 256u;

@compute @workgroup_size(wg_size, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) ngrp: vec3<u32>) {
  let idx = gid.x + gid.y * (ngrp.x * wg_size);
  if (idx >= params.T * params.L) {
    return;
  }
  let t = idx / params.L;
  let j = i32(idx % params.L);
  let p = t_pos[t];
  let inside = j <= p && j > p - i32(params.W);
  let ninf = bitcast<f32>(params._pad | 0xff800000u);  // -inf (_pad is 0; a runtime value, not a const-expr)
  t_out[idx] = select(ninf, 0.0, inside);
}
)";

inline constexpr uint32_t kSwaMaskWorkgroupSizeX = 256;
inline constexpr uint32_t kSwaMaskWorkgroupSizeY = 1;
inline constexpr uint32_t kSwaMaskWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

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

// @generated from short_conv.wgsl - DO NOT EDIT.
// wgsl-sha256: 8c4cf68af2118c1ace90df92c1c3a33aa26de58cdc21e34ea95d101ddca06479
inline constexpr const char* kShortConvWGSL = R"(
// LFM3 gated short conv, one invocation per (t, c):
//   y[t, c] = C[t, c] * sum_k w[c, k] * xc(c, t + k),  xc(c, j) = state[c, j] (j < K-1) else B*x at row j-(K-1).
// bcx is [T, 3H] (B | C | x), state [H, K-1], w [H, K], y [T, H].
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> bcx: array<f32>;
@group(0) @binding(2) var<storage, read> state: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;

struct Params {
  T: u32,
  H: u32,
  K: u32,
  _pad: u32,
}
@group(0) @binding(4) var<uniform> params: Params;

override wg_size: u32 = 64u;

fn xc(c: u32, j: u32) -> f32 {
  let K1 = params.K - 1u;
  if (j < K1) {
    return state[c * K1 + j];
  }
  let row = (j - K1) * 3u * params.H;
  return bcx[row + c] * bcx[row + 2u * params.H + c];
}

@compute @workgroup_size(wg_size, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>) {
  let idx = gid.x + gid.y * (num_workgroups.x * wg_size);
  if (idx >= params.T * params.H) {
    return;
  }
  let t = idx / params.H;
  let c = idx % params.H;
  var acc = 0.0;
  for (var k = 0u; k < params.K; k = k + 1u) {
    acc = acc + w[c * params.K + k] * xc(c, t + k);
  }
  y[idx] = bcx[t * 3u * params.H + params.H + c] * acc;
}
)";

inline constexpr uint32_t kShortConvWorkgroupSizeX = 64;
inline constexpr uint32_t kShortConvWorkgroupSizeY = 1;
inline constexpr uint32_t kShortConvWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

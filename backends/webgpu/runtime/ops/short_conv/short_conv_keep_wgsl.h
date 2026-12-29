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

// @generated from short_conv_keep.wgsl - DO NOT EDIT.
// wgsl-sha256: f21317df410335084ca9292b6e5f6383b4d187f3dd4c0977697f38f0826090d4
inline constexpr const char* kShortConvKeepWGSL = R"(
// LFM3 gated short conv with the old state scaled by keep[0] (0 at position 0, else 1), one invocation per (t, c):
//   y[t, c] = C[t, c] * sum_k w[c, k] * xc(c, t + k),  xc(c, j) = state[c, j] (j < K-1) else B*x at row j-(K-1).
// bcx is [T, 3H] (B | C | x), state [H, K-1], w [H, K], y [T, H].
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> bcx: array<f32>;
@group(0) @binding(2) var<storage, read> state: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(5) var<storage, read> keep: array<f32>;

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
    return keep[0] * state[c * K1 + j];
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

inline constexpr uint32_t kShortConvKeepWorkgroupSizeX = 64;
inline constexpr uint32_t kShortConvKeepWorkgroupSizeY = 1;
inline constexpr uint32_t kShortConvKeepWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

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

// @generated from short_conv_state_flags.wgsl - DO NOT EDIT.
// wgsl-sha256: 205344fca00be17d8da6e82850ac0e2b9d30cdded9d3f29772a74e970590b963
inline constexpr const char* kShortConvStateFlagsWGSL = R"(
// New LFM3 short-conv state (old state scaled by flags[0]; untouched when flags[1] > 0.5: frozen after an EOS), in place: state[c, j] = xc(c, j + T) for j < K-1, one invocation per channel.
// Each invocation reads index j + T before it is overwritten (j increases), so in place is safe.
@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> bcx: array<f32>;

struct Params {
  T: u32,
  H: u32,
  K: u32,
  _pad: u32,
}
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> keep: array<f32>;  // step flags [keep, freeze, 0, 0]

override wg_size: u32 = 64u;

@compute @workgroup_size(wg_size, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= params.H || keep[1] > 0.5) {
    return;
  }
  let K1 = params.K - 1u;
  for (var j = 0u; j < K1; j = j + 1u) {
    let src = j + params.T;
    var v: f32;
    if (src < K1) {
      v = keep[0] * state[c * K1 + src];
    } else {
      let row = (src - K1) * 3u * params.H;
      v = bcx[row + c] * bcx[row + 2u * params.H + c];
    }
    state[c * K1 + j] = v;
  }
}
)";

inline constexpr uint32_t kShortConvStateFlagsWorkgroupSizeX = 64;
inline constexpr uint32_t kShortConvStateFlagsWorkgroupSizeY = 1;
inline constexpr uint32_t kShortConvStateFlagsWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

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

// @generated from short_conv_step.wgsl - DO NOT EDIT.
// wgsl-sha256: 84e41dc8ba2cc8f200ec70ed8ce6d6235cbcabec1d27aaeb9381426ab8eb464f
inline constexpr const char* kShortConvStepWGSL = R"(
// Single-token LFM3 gated short conv and its state update in one pass, one invocation per channel:
//   xc(j) = keep * state[c, j] (j < K-1), xc(K-1) = B[c] * x[c]
//   y[c] = C[c] * sum_k w[c, k] * xc(k);  state[c, j] = xc(j + 1) for j < K-1
// bcx is [1, 3H] (B | C | x), state [H, K-1], w [H, K], y [1, H]; keep = flags[0].
// With use_freeze != 0 the state is left as is when flags[1] > 0.5. K <= 16 (host-checked).
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<storage, read> bcx: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> flags: array<f32>;

struct Params {
  H: u32,
  K: u32,
  use_freeze: u32,
  _pad: u32,
}
@group(0) @binding(5) var<uniform> params: Params;

override wg_size: u32 = 64u;

@compute @workgroup_size(wg_size, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= params.H) {
    return;
  }
  let K1 = params.K - 1u;
  let keep = flags[0];
  var xc: array<f32, 16>;
  for (var j = 0u; j < K1; j = j + 1u) {
    xc[j] = keep * state[c * K1 + j];
  }
  xc[K1] = bcx[c] * bcx[2u * params.H + c];
  var acc = 0.0;
  for (var k = 0u; k < params.K; k = k + 1u) {
    acc = acc + w[c * params.K + k] * xc[k];
  }
  y[c] = bcx[params.H + c] * acc;
  if (params.use_freeze == 0u || flags[1] <= 0.5) {
    for (var j = 0u; j < K1; j = j + 1u) {
      state[c * K1 + j] = xc[j + 1u];
    }
  }
}
)";

inline constexpr uint32_t kShortConvStepWorkgroupSizeX = 64;
inline constexpr uint32_t kShortConvStepWorkgroupSizeY = 1;
inline constexpr uint32_t kShortConvStepWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

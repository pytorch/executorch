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

// @generated from rms_norm_add_norm.wgsl - DO NOT EDIT.
// wgsl-sha256: 0d600088e354ba4b09d19aed4e7c6509223e1f939c2d6fbb9a674416efaaea32
inline constexpr const char* kRmsNormAddNormWGSL = R"(
// Fused residual post-norm + next pre-norm, one workgroup per row (fp32):
//   h = residual + rms_norm(x) * w_post      (as lfm3.rms_norm_add)
//   y = rms_norm(h) * w_next                 (as et_vk.rms_norm)
// Every global read of a row happens before the row's first write, so h or y may share
// a buffer with x or residual. Row width <= WG * PER (host-checked).
@group(0) @binding(0) var<storage, read_write> t_h: array<f32>;
@group(0) @binding(1) var<storage, read_write> t_y: array<f32>;
@group(0) @binding(2) var<storage, read> t_x: array<f32>;
@group(0) @binding(3) var<storage, read> t_res: array<f32>;
@group(0) @binding(4) var<storage, read> t_w_post: array<f32>;
@group(0) @binding(5) var<storage, read> t_w_next: array<f32>;

struct Params {
  num_rows: u32,
  row_width: u32,
  eps_post: f32,
  eps_next: f32,
}
@group(0) @binding(6) var<uniform> params: Params;

const WG: u32 = 256u;
const PER: u32 = 16u;

var<workgroup> red: array<f32, 256>;

fn workgroup_sum(v: f32, t: u32) -> f32 {
  red[t] = v;
  workgroupBarrier();
  for (var s: u32 = WG / 2u; s > 0u; s = s >> 1u) {
    if (t < s) {
      red[t] = red[t] + red[t + s];
    }
    workgroupBarrier();
  }
  let total = red[0];
  workgroupBarrier();
  return total;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  let row = wid.x;
  let n = params.row_width;
  let base = row * n;
  var v: array<f32, PER>;
  var r: array<f32, PER>;
  var ss: f32 = 0.0;
  for (var j: u32 = 0u; j < PER; j = j + 1u) {
    let i = t + j * WG;
    if (i < n) {
      v[j] = t_x[base + i];
      r[j] = t_res[base + i];
      ss = ss + v[j] * v[j];
    }
  }
  let inv_post = inverseSqrt(workgroup_sum(ss, t) / f32(n) + params.eps_post);
  var ss2: f32 = 0.0;
  for (var j: u32 = 0u; j < PER; j = j + 1u) {
    let i = t + j * WG;
    if (i < n) {
      v[j] = t_w_post[i] * (v[j] * inv_post) + r[j];
      ss2 = ss2 + v[j] * v[j];
    }
  }
  let inv_next = inverseSqrt(workgroup_sum(ss2, t) / f32(n) + params.eps_next);
  for (var j: u32 = 0u; j < PER; j = j + 1u) {
    let i = t + j * WG;
    if (i < n) {
      t_h[base + i] = v[j];
      t_y[base + i] = v[j] * inv_next * t_w_next[i];
    }
  }
}
)";

inline constexpr uint32_t kRmsNormAddNormWorkgroupSizeX = 256;
inline constexpr uint32_t kRmsNormAddNormWorkgroupSizeY = 1;
inline constexpr uint32_t kRmsNormAddNormWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

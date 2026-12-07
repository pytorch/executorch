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

// @generated from rms_norm_add.wgsl - DO NOT EDIT.
// wgsl-sha256: b172fa9d4b7ed49720f4483278f50773b666802f71b7dbed6597b66903c676ab
inline constexpr const char* kRmsNormAddWGSL = R"(
// out = residual + rms_norm(x) * w, one workgroup per row (fp32).
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_x: array<f32>;
@group(0) @binding(2) var<storage, read> t_res: array<f32>;
@group(0) @binding(3) var<storage, read> t_w: array<f32>;

struct Params {
  num_rows: u32,
  row_width: u32,
  epsilon: f32,
  _pad: u32,
}
@group(0) @binding(4) var<uniform> params: Params;

// wg_size must be a power of two (tree reduction).
override wg_size: u32 = 64u;

var<workgroup> shared_sum: array<f32, wg_size>;

@compute @workgroup_size(wg_size, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let worker = lid.x;
  if (row >= params.num_rows) {
    return;
  }
  let base = row * params.row_width;
  var acc = 0.0;
  for (var i = worker; i < params.row_width; i = i + wg_size) {
    let v = t_x[base + i];
    acc = acc + v * v;
  }
  shared_sum[worker] = acc;
  workgroupBarrier();
  var stride: u32 = wg_size / 2u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (worker < stride) {
      shared_sum[worker] = shared_sum[worker] + shared_sum[worker + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv = inverseSqrt(shared_sum[0] / f32(params.row_width) + params.epsilon);
  for (var i = worker; i < params.row_width; i = i + wg_size) {
    t_out[base + i] = t_w[i] * (t_x[base + i] * inv) + t_res[base + i];
  }
}
)";

inline constexpr uint32_t kRmsNormAddWorkgroupSizeX = 64;
inline constexpr uint32_t kRmsNormAddWorkgroupSizeY = 1;
inline constexpr uint32_t kRmsNormAddWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

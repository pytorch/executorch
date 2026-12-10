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

// @generated from q4gsw_gemv_rows8.wgsl - DO NOT EDIT.
// wgsl-sha256: 81129ea92a2093c01636e749875241a190354bf989709b6964cd8083ebb20b50
inline constexpr const char* kQ4gswGemvRows8WGSL = R"(
// M == 1 int4 group-wise GEMV: 8 output rows per 256-invocation workgroup, one 32-lane group per row.
// Each lane loads whole groups (one vec4<u32> = 32 int4 weights = one quantization group when
// group_size == 32; any group_size that is a multiple of 32 works) and applies the scale once per group.
// Requires K % 32 == 0 and group_size % 32 == 0 (the host checks). Same bindings/params as the bicol GEMV.
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_weight: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> t_scales: array<f32>;
@group(0) @binding(4) var<storage, read> t_bias: array<f32>;

struct Params {
  M: u32,
  N: u32,
  K: u32,
  K_packed: u32,
  group_size: u32,
  padded_N: u32,
  has_bias: u32,
  _pad: u32,
}
@group(0) @binding(5) var<uniform> params: Params;

const ROWS: u32 = 8u;
const LANES: u32 = 32u;
var<workgroup> partial: array<f32, 256>;

fn word_dot(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
  // byte i of w holds k = 2i (low nibble) and k = 2i + 1 (high nibble); a = in[0..4), b = in[4..8)
  let lo = (vec4<u32>(w, w >> 8u, w >> 16u, w >> 24u) & vec4<u32>(0xFu)) ;
  let hi = (vec4<u32>(w >> 4u, w >> 12u, w >> 20u, w >> 28u) & vec4<u32>(0xFu));
  return dot(vec4<f32>(lo) - vec4<f32>(8.0), vec4<f32>(a.x, a.z, b.x, b.z)) +
         dot(vec4<f32>(hi) - vec4<f32>(8.0), vec4<f32>(a.y, a.w, b.y, b.w));
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) ngrp: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let lane = lid.x % LANES;
  let r = lid.x / LANES;
  let nvec = params.K >> 5u;                  // vec4<u32> (32 weights) per row
  let num_blocks = (params.N + ROWS - 1u) / ROWS;
  var blk = wid.x;
  loop {
    if (blk >= num_blocks) {
      break;
    }
    let row = blk * ROWS + r;
    var acc: f32 = 0.0;
    if (row < params.N) {
      let wbase = row * nvec;
      var j = lane;
      loop {
        if (j >= nvec) {
          break;
        }
        let wv = t_weight[wbase + j];
        let ib = j * 8u;                          // vec4<f32> index of k = 32 j
        var s = word_dot(wv.x, t_input[ib], t_input[ib + 1u]);
        s = s + word_dot(wv.y, t_input[ib + 2u], t_input[ib + 3u]);
        s = s + word_dot(wv.z, t_input[ib + 4u], t_input[ib + 5u]);
        s = s + word_dot(wv.w, t_input[ib + 6u], t_input[ib + 7u]);
        let g = (j * 32u) / params.group_size;
        acc = acc + s * t_scales[g * params.padded_N + row];
        j = j + LANES;
      }
    }
    partial[lid.x] = acc;
    workgroupBarrier();
    var stride: u32 = LANES >> 1u;
    loop {
      if (stride == 0u) {
        break;
      }
      if (lane < stride) {
        partial[lid.x] = partial[lid.x] + partial[lid.x + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    if (lane == 0u && row < params.N) {
      var o = partial[lid.x];
      if (params.has_bias != 0u) {
        o = o + t_bias[row];
      }
      t_out[row] = o;
    }
    workgroupBarrier();
    blk = blk + ngrp.x;
  }
}
)";

inline constexpr uint32_t kQ4gswGemvRows8WorkgroupSizeX = 256;
inline constexpr uint32_t kQ4gswGemvRows8WorkgroupSizeY = 1;
inline constexpr uint32_t kQ4gswGemvRows8WorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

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

// @generated from q4gsw_gemv_r16.wgsl - DO NOT EDIT.
// wgsl-sha256: 338654a33f2bd8100903d4b9151a655b4cb1dfdf26443525af593386fd178c68
inline constexpr const char* kQ4gswGemvR16WGSL = R"(
// M == 1 int4 group-wise GEMV, 16 output rows per 64-invocation workgroup.
// Lane t owns the 32-weight K chunks j = t, t + 64, ...: it loads its 32 inputs once into registers and reuses
// them for all 16 rows (one vec4<u32> weight load per row), so input traffic is 1/16 of a lane-per-row GEMV.
// Requires K % 32 == 0, group_size % 32 == 0 and K_packed == K / 2 (the host checks). Same bindings as bicol.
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

const ROWS: u32 = 16u;
const WG: u32 = 64u;
var<workgroup> red: array<f32, 1024>;  // [ROWS][WG]
var<workgroup> red2: array<f32, 64>;

struct Chunk {
  a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>, a3: vec4<f32>,
  a4: vec4<f32>, a5: vec4<f32>, a6: vec4<f32>, a7: vec4<f32>,
}

// byte i of w: low nibble -> k = 2i, high nibble -> k = 2i + 1; a = in[0..4), b = in[4..8)
fn word_dot(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
  let lo = vec4<u32>(w, w >> 8u, w >> 16u, w >> 24u) & vec4<u32>(0xFu);
  let hi = vec4<u32>(w >> 4u, w >> 12u, w >> 20u, w >> 28u) & vec4<u32>(0xFu);
  return dot(vec4<f32>(lo) - vec4<f32>(8.0), vec4<f32>(a.x, a.z, b.x, b.z)) +
         dot(vec4<f32>(hi) - vec4<f32>(8.0), vec4<f32>(a.y, a.w, b.y, b.w));
}

fn row_dot(row: u32, nvec: u32, j: u32, c: Chunk) -> f32 {
  let wv = t_weight[row * nvec + j];
  return word_dot(wv.x, c.a0, c.a1) + word_dot(wv.y, c.a2, c.a3) +
         word_dot(wv.z, c.a4, c.a5) + word_dot(wv.w, c.a6, c.a7);
}

fn quad(row0: u32, nvec: u32, j: u32, sb: u32, c: Chunk) -> vec4<f32> {
  let last = params.N - 1u;
  let r0 = min(row0, last);
  let r1 = min(row0 + 1u, last);
  let r2 = min(row0 + 2u, last);
  let r3 = min(row0 + 3u, last);
  let d = vec4<f32>(row_dot(r0, nvec, j, c), row_dot(r1, nvec, j, c),
                    row_dot(r2, nvec, j, c), row_dot(r3, nvec, j, c));
  let s = vec4<f32>(t_scales[sb + r0], t_scales[sb + r1], t_scales[sb + r2], t_scales[sb + r3]);
  return d * s;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) ngrp: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  let nvec = params.K >> 5u;
  let num_blocks = (params.N + ROWS - 1u) / ROWS;
  var blk = wid.x;
  loop {
    if (blk >= num_blocks) {
      break;
    }
    let row0 = blk * ROWS;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var j = t;
    loop {
      if (j >= nvec) {
        break;
      }
      let ib = j * 8u;
      let c = Chunk(t_input[ib], t_input[ib + 1u], t_input[ib + 2u], t_input[ib + 3u],
                    t_input[ib + 4u], t_input[ib + 5u], t_input[ib + 6u], t_input[ib + 7u]);
      let sb = ((j * 32u) / params.group_size) * params.padded_N;
      acc0 = acc0 + quad(row0, nvec, j, sb, c);
      acc1 = acc1 + quad(row0 + 4u, nvec, j, sb, c);
      acc2 = acc2 + quad(row0 + 8u, nvec, j, sb, c);
      acc3 = acc3 + quad(row0 + 12u, nvec, j, sb, c);
      j = j + WG;
    }
    red[0u * WG + t] = acc0.x;  red[1u * WG + t] = acc0.y;
    red[2u * WG + t] = acc0.z;  red[3u * WG + t] = acc0.w;
    red[4u * WG + t] = acc1.x;  red[5u * WG + t] = acc1.y;
    red[6u * WG + t] = acc1.z;  red[7u * WG + t] = acc1.w;
    red[8u * WG + t] = acc2.x;  red[9u * WG + t] = acc2.y;
    red[10u * WG + t] = acc2.z; red[11u * WG + t] = acc2.w;
    red[12u * WG + t] = acc3.x; red[13u * WG + t] = acc3.y;
    red[14u * WG + t] = acc3.z; red[15u * WG + t] = acc3.w;
    workgroupBarrier();
    // lane t sums a quarter (16 lanes' partials) of row t / 4
    let base = (t >> 2u) * WG + (t & 3u) * 16u;
    var s: f32 = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
      s = s + red[base + ((i + t) & 15u)];
    }
    red2[t] = s;
    workgroupBarrier();
    if (t < ROWS) {
      let row = row0 + t;
      if (row < params.N) {
        var o = red2[4u * t] + red2[4u * t + 1u] + red2[4u * t + 2u] + red2[4u * t + 3u];
        if (params.has_bias != 0u) {
          o = o + t_bias[row];
        }
        t_out[row] = o;
      }
    }
    workgroupBarrier();
    blk = blk + ngrp.x;
  }
}
)";

inline constexpr uint32_t kQ4gswGemvR16WorkgroupSizeX = 64;
inline constexpr uint32_t kQ4gswGemvR16WorkgroupSizeY = 1;
inline constexpr uint32_t kQ4gswGemvR16WorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

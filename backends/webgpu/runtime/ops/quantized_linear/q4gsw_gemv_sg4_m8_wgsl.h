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

// @generated from q4gsw_gemv_sg4_m8.wgsl - DO NOT EDIT.
// wgsl-sha256: 783c0f3b0f6c7e6e5454b195cc13cb7cbfb18e13680f7a5c908657cca1d1d4fc
inline constexpr const char* kQ4gswGemvSg4M8WGSL = R"(
enable subgroups;
// int4 group-wise linear for small M: the subgroup GEMV (4 output rows per thread) applied
// to MT = 8 tokens at once. Workgroup row y covers tokens 8y .. 8y + 7, so each weight
// vec4 is loaded once per 8 tokens; workgroups of different token tiles share weights through
// the cache. Same row-group layout, nibble decoding and host requirements as
// q4gsw_gemv_sg4; input [M, K], output [M, N].
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_weight: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> t_scales: array<vec4<f32>>;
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

override RG: u32 = 64u;
const WG: u32 = 256u;
const RPT: u32 = 4u;
const MT: u32 = 8u;

// [row group * (RG / 4) + subgroup within the row group][token]; subgroup size >= 4
var<workgroup> partial: array<array<vec4<f32>, 8>, 64>;

fn word_dot(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
  let m = vec4<u32>(0x00780000u);
  let one = vec4<u32>(0x3F800000u);
  let lo = bitcast<vec4<f32>>((vec4<u32>(w << 19u, w << 11u, w << 3u, w >> 5u) & m) | one);
  let hi = bitcast<vec4<f32>>((vec4<u32>(w << 15u, w << 7u, w >> 1u, w >> 9u) & m) | one);
  return dot(lo, vec4<f32>(a.x, a.z, b.x, b.z)) + dot(hi, vec4<f32>(a.y, a.w, b.y, b.w));
}

fn chunk_dot(w: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
             x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>) -> f32 {
  return word_dot(w.x, x0, x1) + word_dot(w.y, x2, x3) + word_dot(w.z, x4, x5) +
         word_dot(w.w, x6, x7);
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) ngrp: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32) {
  let t = lid.x;
  let rg = t / RG;
  let lane = t % RG;
  let rows_per_wg = (WG / RG) * RPT;
  let nvec = params.K >> 5u;
  let chunks_per_group = params.group_size >> 5u;
  let s_stride = params.padded_N >> 2u;
  let num_blocks = (params.N + rows_per_wg - 1u) / rows_per_wg;
  let last = params.N - 1u;
  let m0 = wid.y * MT;
  let xb0 = min(m0 + 0u, params.M - 1u) * (params.K >> 2u);
  let xb1 = min(m0 + 1u, params.M - 1u) * (params.K >> 2u);
  let xb2 = min(m0 + 2u, params.M - 1u) * (params.K >> 2u);
  let xb3 = min(m0 + 3u, params.M - 1u) * (params.K >> 2u);
  let xb4 = min(m0 + 4u, params.M - 1u) * (params.K >> 2u);
  let xb5 = min(m0 + 5u, params.M - 1u) * (params.K >> 2u);
  let xb6 = min(m0 + 6u, params.M - 1u) * (params.K >> 2u);
  let xb7 = min(m0 + 7u, params.M - 1u) * (params.K >> 2u);
  for (var blk = wid.x; blk < num_blocks; blk = blk + ngrp.x) {
    let row0 = blk * rows_per_wg + rg * RPT;
    let wb0 = min(row0 + 0u, last) * nvec;
    let wb1 = min(row0 + 1u, last) * nvec;
    let wb2 = min(row0 + 2u, last) * nvec;
    let wb3 = min(row0 + 3u, last) * nvec;
    let sb = min(row0, last & ~3u) >> 2u;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    var a4 = vec4<f32>(0.0);
    var a5 = vec4<f32>(0.0);
    var a6 = vec4<f32>(0.0);
    var a7 = vec4<f32>(0.0);
    for (var c = lane; c < nvec; c = c + RG) {
      let s = t_scales[(c / chunks_per_group) * s_stride + sb];
      let w0 = t_weight[wb0 + c];
      let w1 = t_weight[wb1 + c];
      let w2 = t_weight[wb2 + c];
      let w3 = t_weight[wb3 + c];
      {
        let ib = xb0 + c * 8u;
        let x0 = t_input[ib + 0u];
        let x1 = t_input[ib + 1u];
        let x2 = t_input[ib + 2u];
        let x3 = t_input[ib + 3u];
        let x4 = t_input[ib + 4u];
        let x5 = t_input[ib + 5u];
        let x6 = t_input[ib + 6u];
        let x7 = t_input[ib + 7u];
        let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
        a0 = a0 + s * (vec4<f32>(
            chunk_dot(w0, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w1, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w2, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w3, x0, x1, x2, x3, x4, x5, x6, x7)) - vec4<f32>(xs));
      }
      {
        let ib = xb1 + c * 8u;
        let x0 = t_input[ib + 0u];
        let x1 = t_input[ib + 1u];
        let x2 = t_input[ib + 2u];
        let x3 = t_input[ib + 3u];
        let x4 = t_input[ib + 4u];
        let x5 = t_input[ib + 5u];
        let x6 = t_input[ib + 6u];
        let x7 = t_input[ib + 7u];
        let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
        a1 = a1 + s * (vec4<f32>(
            chunk_dot(w0, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w1, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w2, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w3, x0, x1, x2, x3, x4, x5, x6, x7)) - vec4<f32>(xs));
      }
      {
        let ib = xb2 + c * 8u;
        let x0 = t_input[ib + 0u];
        let x1 = t_input[ib + 1u];
        let x2 = t_input[ib + 2u];
        let x3 = t_input[ib + 3u];
        let x4 = t_input[ib + 4u];
        let x5 = t_input[ib + 5u];
        let x6 = t_input[ib + 6u];
        let x7 = t_input[ib + 7u];
        let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
        a2 = a2 + s * (vec4<f32>(
            chunk_dot(w0, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w1, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w2, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w3, x0, x1, x2, x3, x4, x5, x6, x7)) - vec4<f32>(xs));
      }
      {
        let ib = xb3 + c * 8u;
        let x0 = t_input[ib + 0u];
        let x1 = t_input[ib + 1u];
        let x2 = t_input[ib + 2u];
        let x3 = t_input[ib + 3u];
        let x4 = t_input[ib + 4u];
        let x5 = t_input[ib + 5u];
        let x6 = t_input[ib + 6u];
        let x7 = t_input[ib + 7u];
        let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
        a3 = a3 + s * (vec4<f32>(
            chunk_dot(w0, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w1, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w2, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w3, x0, x1, x2, x3, x4, x5, x6, x7)) - vec4<f32>(xs));
      }
      {
        let ib = xb4 + c * 8u;
        let x0 = t_input[ib + 0u];
        let x1 = t_input[ib + 1u];
        let x2 = t_input[ib + 2u];
        let x3 = t_input[ib + 3u];
        let x4 = t_input[ib + 4u];
        let x5 = t_input[ib + 5u];
        let x6 = t_input[ib + 6u];
        let x7 = t_input[ib + 7u];
        let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
        a4 = a4 + s * (vec4<f32>(
            chunk_dot(w0, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w1, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w2, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w3, x0, x1, x2, x3, x4, x5, x6, x7)) - vec4<f32>(xs));
      }
      {
        let ib = xb5 + c * 8u;
        let x0 = t_input[ib + 0u];
        let x1 = t_input[ib + 1u];
        let x2 = t_input[ib + 2u];
        let x3 = t_input[ib + 3u];
        let x4 = t_input[ib + 4u];
        let x5 = t_input[ib + 5u];
        let x6 = t_input[ib + 6u];
        let x7 = t_input[ib + 7u];
        let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
        a5 = a5 + s * (vec4<f32>(
            chunk_dot(w0, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w1, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w2, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w3, x0, x1, x2, x3, x4, x5, x6, x7)) - vec4<f32>(xs));
      }
      {
        let ib = xb6 + c * 8u;
        let x0 = t_input[ib + 0u];
        let x1 = t_input[ib + 1u];
        let x2 = t_input[ib + 2u];
        let x3 = t_input[ib + 3u];
        let x4 = t_input[ib + 4u];
        let x5 = t_input[ib + 5u];
        let x6 = t_input[ib + 6u];
        let x7 = t_input[ib + 7u];
        let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
        a6 = a6 + s * (vec4<f32>(
            chunk_dot(w0, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w1, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w2, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w3, x0, x1, x2, x3, x4, x5, x6, x7)) - vec4<f32>(xs));
      }
      {
        let ib = xb7 + c * 8u;
        let x0 = t_input[ib + 0u];
        let x1 = t_input[ib + 1u];
        let x2 = t_input[ib + 2u];
        let x3 = t_input[ib + 3u];
        let x4 = t_input[ib + 4u];
        let x5 = t_input[ib + 5u];
        let x6 = t_input[ib + 6u];
        let x7 = t_input[ib + 7u];
        let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
        a7 = a7 + s * (vec4<f32>(
            chunk_dot(w0, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w1, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w2, x0, x1, x2, x3, x4, x5, x6, x7),
            chunk_dot(w3, x0, x1, x2, x3, x4, x5, x6, x7)) - vec4<f32>(xs));
      }
    }
    let slot = rg * (RG / 4u) + lane / sg_size;
    let t0 = subgroupAdd(a0);
    let t1 = subgroupAdd(a1);
    let t2 = subgroupAdd(a2);
    let t3 = subgroupAdd(a3);
    let t4 = subgroupAdd(a4);
    let t5 = subgroupAdd(a5);
    let t6 = subgroupAdd(a6);
    let t7 = subgroupAdd(a7);
    if (sg_lane == 0u) {
      partial[slot][0] = t0;
      partial[slot][1] = t1;
      partial[slot][2] = t2;
      partial[slot][3] = t3;
      partial[slot][4] = t4;
      partial[slot][5] = t5;
      partial[slot][6] = t6;
      partial[slot][7] = t7;
    }
    workgroupBarrier();
    let r = lane % RPT;
    let j = lane / RPT;
    let row = row0 + r;
    let m = m0 + j;
    if (lane < RPT * MT && row < params.N && m < params.M) {
      var o: f32 = 0.0;
      for (var i = 0u; i < RG / sg_size; i = i + 1u) {
        o = o + partial[rg * (RG / 4u) + i][j][r];
      }
      o = 16.0 * o;
      if (params.has_bias != 0u) {
        o = o + t_bias[row];
      }
      t_out[m * params.N + row] = o;
    }
    workgroupBarrier();
  }
}
)";

inline constexpr uint32_t kQ4gswGemvSg4M8WorkgroupSizeX = 256;
inline constexpr uint32_t kQ4gswGemvSg4M8WorkgroupSizeY = 1;
inline constexpr uint32_t kQ4gswGemvSg4M8WorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

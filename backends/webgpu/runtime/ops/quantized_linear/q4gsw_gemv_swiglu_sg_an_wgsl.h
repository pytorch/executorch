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

// @generated from q4gsw_gemv_swiglu_sg_an.wgsl - DO NOT EDIT.
// wgsl-sha256: c3e496dede4fb029069e02ffe7ae4e9d7e25ae4b6b16ec62c0aff1b9ce01e0fd
inline constexpr const char* kQ4gswGemvSwigluSgAnWGSL = R"(
enable subgroups;
// M == 1 fused gate/up projection + SwiGLU: out[n] = silu(W1[n] . x) * (W3[n] . x), with
// silu(g) = g * sigmoid(g) as et_vk.swiglu computes it. W1 and W3 are int4 group-wise
// (q4gsw) with the same shape and scale layout. Same scheme as q4gsw_gemv_sg4: 256 threads
// in row groups of RG (override), 4 rows of each matrix per thread, subgroup reductions,
// convert-free nibble dequant. Requires K % 32 == 0, group_size % 32 == 0,
// K_packed == K / 2, padded_N % 4 == 0 and a fixed subgroup size >= 4 (host-checked).
// Prologue (every workgroup, K <= 2048): h = res + w_post * rms_norm(x) and y = w_next * rms_norm(h)
// (as lfm3.rms_norm_add followed by et_vk.rms_norm), y staged in workgroup memory as the input.
// Workgroup 0 also writes h. t_norm_w holds w_post (K values) then w_next (K values).
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read_write> t_h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> t_res: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> t_norm_w: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> t_weight1: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> t_scales1: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> t_weight3: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read> t_scales3: array<vec4<f32>>;


@group(0) @binding(9) var<uniform> params: Params;

struct Params {
  M: u32,
  N: u32,
  K: u32,
  K_packed: u32,
  group_size: u32,
  padded_N: u32,
  eps_post: f32,
  eps_next: f32,
}

var<workgroup> ys: array<vec4<f32>, 512>;
var<workgroup> red: array<f32, 64>;

fn wg_sum(v: f32, t: u32, sg_size: u32, sg_lane: u32) -> f32 {
  let s = subgroupAdd(v);
  if (sg_lane == 0u) {
    red[t / sg_size] = s;
  }
  workgroupBarrier();
  var total: f32 = 0.0;
  for (var i: u32 = 0u; i < 256u / sg_size; i = i + 1u) {
    total = total + red[i];
  }
  workgroupBarrier();
  return total;
}

// ys holds vec4 i of the input at (i % 8) * (K / 32) + i / 8: lane c of the GEMV reads the
// 8 vec4s of its 32-element chunk c as ys[k * (K / 32) + c], so a subgroup's loads are
// consecutive (no bank conflicts).
fn swz(i: u32) -> u32 {
  return (i & 7u) * (params.K >> 5u) + (i >> 3u);
}

fn addnorm_prologue(t: u32, first: bool, sg_size: u32, sg_lane: u32) {
  let K4 = params.K >> 2u;
  var ss: f32 = 0.0;
  for (var i: u32 = t; i < K4; i = i + 256u) {
    let v = t_x[i];
    ys[swz(i)] = v;
    ss = ss + dot(v, v);
  }
  let inv_post = inverseSqrt(wg_sum(ss, t, sg_size, sg_lane) / f32(params.K) + params.eps_post);
  var ss2: f32 = 0.0;
  for (var i: u32 = t; i < K4; i = i + 256u) {
    let h = t_norm_w[i] * (ys[swz(i)] * inv_post) + t_res[i];
    ys[swz(i)] = h;
    ss2 = ss2 + dot(h, h);
    if (first) {
      t_h[i] = h;
    }
  }
  let inv_next = inverseSqrt(wg_sum(ss2, t, sg_size, sg_lane) / f32(params.K) + params.eps_next);
  for (var i: u32 = t; i < K4; i = i + 256u) {
    ys[swz(i)] = ys[swz(i)] * inv_next * t_norm_w[K4 + i];
  }
  workgroupBarrier();
}

override RG: u32 = 64u;
const WG: u32 = 256u;
const RPT: u32 = 4u;

// [row group * (RG / 4) + subgroup within the row group][row, gate then up]
var<workgroup> partial: array<array<f32, 8>, 64>;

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
  addnorm_prologue(t, wid.x == 0u, sg_size, sg_lane);
  for (var blk = wid.x; blk < num_blocks; blk = blk + ngrp.x) {
    let row0 = blk * rows_per_wg + rg * RPT;
    let wb0 = min(row0 + 0u, last) * nvec;
    let wb1 = min(row0 + 1u, last) * nvec;
    let wb2 = min(row0 + 2u, last) * nvec;
    let wb3 = min(row0 + 3u, last) * nvec;
    let sb = min(row0, last & ~3u) >> 2u;
    var g0: f32 = 0.0;
    var u0: f32 = 0.0;
    var g1: f32 = 0.0;
    var u1: f32 = 0.0;
    var g2: f32 = 0.0;
    var u2: f32 = 0.0;
    var g3: f32 = 0.0;
    var u3: f32 = 0.0;
    for (var c = lane; c < nvec; c = c + RG) {
      let x0 = ys[c];
      let x1 = ys[1u * nvec + c];
      let x2 = ys[2u * nvec + c];
      let x3 = ys[3u * nvec + c];
      let x4 = ys[4u * nvec + c];
      let x5 = ys[5u * nvec + c];
      let x6 = ys[6u * nvec + c];
      let x7 = ys[7u * nvec + c];
      let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
      let srow = (c / chunks_per_group) * s_stride;
      let s1 = t_scales1[srow + sb];
      let s3 = t_scales3[srow + sb];
      g0 = g0 + s1.x * (chunk_dot(t_weight1[wb0 + c], x0, x1, x2, x3, x4, x5, x6, x7) - xs);
      u0 = u0 + s3.x * (chunk_dot(t_weight3[wb0 + c], x0, x1, x2, x3, x4, x5, x6, x7) - xs);
      g1 = g1 + s1.y * (chunk_dot(t_weight1[wb1 + c], x0, x1, x2, x3, x4, x5, x6, x7) - xs);
      u1 = u1 + s3.y * (chunk_dot(t_weight3[wb1 + c], x0, x1, x2, x3, x4, x5, x6, x7) - xs);
      g2 = g2 + s1.z * (chunk_dot(t_weight1[wb2 + c], x0, x1, x2, x3, x4, x5, x6, x7) - xs);
      u2 = u2 + s3.z * (chunk_dot(t_weight3[wb2 + c], x0, x1, x2, x3, x4, x5, x6, x7) - xs);
      g3 = g3 + s1.w * (chunk_dot(t_weight1[wb3 + c], x0, x1, x2, x3, x4, x5, x6, x7) - xs);
      u3 = u3 + s3.w * (chunk_dot(t_weight3[wb3 + c], x0, x1, x2, x3, x4, x5, x6, x7) - xs);
    }
    let slot = rg * (RG / 4u) + lane / sg_size;
    let tg0 = subgroupAdd(g0);
    let tu0 = subgroupAdd(u0);
    let tg1 = subgroupAdd(g1);
    let tu1 = subgroupAdd(u1);
    let tg2 = subgroupAdd(g2);
    let tu2 = subgroupAdd(u2);
    let tg3 = subgroupAdd(g3);
    let tu3 = subgroupAdd(u3);
    if (sg_lane == 0u) {
      partial[slot][0] = tg0;
      partial[slot][4] = tu0;
      partial[slot][1] = tg1;
      partial[slot][5] = tu1;
      partial[slot][2] = tg2;
      partial[slot][6] = tu2;
      partial[slot][3] = tg3;
      partial[slot][7] = tu3;
    }
    workgroupBarrier();
    if (lane < RPT && row0 + lane < params.N) {
      var gate: f32 = 0.0;
      var up: f32 = 0.0;
      for (var i = 0u; i < RG / sg_size; i = i + 1u) {
        gate = gate + partial[rg * (RG / 4u) + i][lane];
        up = up + partial[rg * (RG / 4u) + i][lane + 4u];
      }
      gate = 16.0 * gate;
      up = 16.0 * up;
      let sig = 1.0 / (1.0 + exp(-gate));
      t_out[row0 + lane] = (gate * sig) * up;
    }
    workgroupBarrier();
  }
}
)";

inline constexpr uint32_t kQ4gswGemvSwigluSgAnWorkgroupSizeX = 256;
inline constexpr uint32_t kQ4gswGemvSwigluSgAnWorkgroupSizeY = 1;
inline constexpr uint32_t kQ4gswGemvSwigluSgAnWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

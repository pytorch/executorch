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

// @generated from sdpa_decode_sg.wgsl - DO NOT EDIT.
// wgsl-sha256: 6679bc472f20f4016470acff48a2d69c7a4fabd8a08895ad8d33ec9869070f3f
inline constexpr const char* kSdpaDecodeSgBiasGateWGSL = R"(
enable subgroups;
// Single-token attention over the whole cache in one pass, one 256-invocation workgroup per
// query head (no split partials, no reduce pass):
//   out[h, :] = softmax(scale * q[h] . K[0:ctx, kv] (+ mask row 0)) @ V[0:ctx, kv]
//   then scaled by sigmoid(gate[h])
// Positions are processed in blocks of BLOCK with an online softmax. Scores: invocation t
// takes positions t, t + 256, ... of the block and forms the whole dot product (q staged in
// workgroup memory), so each invocation streams its own K rows. Weights then go through
// workgroup memory, and V is accumulated as vec4s: invocation t owns dims 4 (t % D4) .. + 3
// for the positions j with j % (256 / D4) == t / D4; the partial sums are combined at the
// end. Requires a subgroup size of exactly 32 (for the max / sum reductions), D <= 128,
// D % 8 == 0 and fp32 caches (host-checked).
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> t_v_cache: array<vec4<f32>>;
// Row 0 of the [S, L] additive attention mask (decode: S == 1).
@group(0) @binding(4) var<storage, read> t_bias: array<f32>;
@group(0) @binding(5) var<storage, read> t_gate: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;

struct Params {
  Hkv: u32,
  D: u32,
  context_len: u32,
  g: u32,
  scale: f32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

const WG: u32 = 256u;
const SG: u32 = 32u;
const NSG: u32 = WG / SG;
const BLOCK: u32 = 512u;
const MAX_D4: u32 = 32u;
const NEG_INF: f32 = -1.0e30;

var<workgroup> sh_q: array<vec4<f32>, MAX_D4>;
var<workgroup> sh_s: array<f32, BLOCK>;
var<workgroup> sh_red: array<f32, NSG>;
var<workgroup> sh_o: array<vec4<f32>, WG>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) lane: u32) {
  let h = wid.x;
  let t = lid.x;
  let sgi = t / SG;
  let D4 = params.D >> 2u;
  let kv = h / params.g;
  let row4 = params.Hkv * D4;
  let base4 = kv * D4;
  let ctx = params.context_len;
  if (t < D4) {
    sh_q[t] = t_q[h * D4 + t];
  }
  // V layout: dims group dg (4 dims) and position group pg.
  let groups = WG / D4;
  let dg = t % D4;
  let pg = t / D4;
  let v_active = pg < groups;
  workgroupBarrier();

  var m: f32 = NEG_INF;
  var l: f32 = 0.0;
  var acc = vec4<f32>(0.0);
  for (var b0: u32 = 0u; b0 < ctx; b0 = b0 + BLOCK) {
    let n = min(BLOCK, ctx - b0);
    for (var j: u32 = t; j < n; j = j + WG) {
      let kb = (b0 + j) * row4 + base4;
      var a0 = vec4<f32>(0.0);
      var a1 = vec4<f32>(0.0);
      for (var i: u32 = 0u; i < D4; i = i + 2u) {
        a0 = a0 + sh_q[i] * t_k_cache[kb + i];
        a1 = a1 + sh_q[i + 1u] * t_k_cache[kb + i + 1u];
      }
      let s = dot(a0 + a1, vec4<f32>(1.0)) * params.scale;
      sh_s[j] = s + max(t_bias[b0 + j], NEG_INF);
    }
    workgroupBarrier();
    var lm: f32 = NEG_INF;
    for (var j: u32 = t; j < n; j = j + WG) {
      lm = max(lm, sh_s[j]);
    }
    lm = subgroupMax(lm);
    if (lane == 0u) {
      sh_red[sgi] = lm;
    }
    workgroupBarrier();
    var bm: f32 = NEG_INF;
    for (var i: u32 = 0u; i < NSG; i = i + 1u) {
      bm = max(bm, sh_red[i]);
    }
    let m_new = max(m, bm);
    let rescale = exp(m - m_new);
    workgroupBarrier();
    var ls: f32 = 0.0;
    for (var j: u32 = t; j < n; j = j + WG) {
      let e = exp(sh_s[j] - m_new);
      sh_s[j] = e;
      ls = ls + e;
    }
    ls = subgroupAdd(ls);
    if (lane == 0u) {
      sh_red[sgi] = ls;
    }
    workgroupBarrier();
    var bs: f32 = 0.0;
    for (var i: u32 = 0u; i < NSG; i = i + 1u) {
      bs = bs + sh_red[i];
    }
    l = l * rescale + bs;
    var a0 = acc * rescale;
    var a1 = vec4<f32>(0.0);
    if (v_active) {
      var j: u32 = pg;
      for (; j + groups < n; j = j + 2u * groups) {
        a0 = a0 + sh_s[j] * t_v_cache[(b0 + j) * row4 + base4 + dg];
        a1 = a1 + sh_s[j + groups] * t_v_cache[(b0 + j + groups) * row4 + base4 + dg];
      }
      if (j < n) {
        a0 = a0 + sh_s[j] * t_v_cache[(b0 + j) * row4 + base4 + dg];
      }
    }
    acc = a0 + a1;
    m = m_new;
    workgroupBarrier();
  }
  sh_o[t] = select(vec4<f32>(0.0), acc, v_active);
  workgroupBarrier();
  if (t < D4) {
    var o = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < groups; i = i + 1u) {
      o = o + sh_o[i * D4 + t];
    }
    let gate = 1.0 / (1.0 + exp(-t_gate[h]));
    o = o / l * gate;
    let ob = (h * D4 + t) * 4u;
    t_out[ob] = o.x;
    t_out[ob + 1u] = o.y;
    t_out[ob + 2u] = o.z;
    t_out[ob + 3u] = o.w;
  }
}
)";

inline constexpr uint32_t kSdpaDecodeSgBiasGateWorkgroupSizeX = 256;
inline constexpr uint32_t kSdpaDecodeSgBiasGateWorkgroupSizeY = 1;
inline constexpr uint32_t kSdpaDecodeSgBiasGateWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

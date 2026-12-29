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

// @generated from qk_norm_rope_split.wgsl - DO NOT EDIT.
// wgsl-sha256: 00589de1bb6c0843a6f6e300ddf94c68a77e9f196c5f48fbe88e156c661fbdf1
inline constexpr const char* kQkNormRopeSplitWGSL = R"(
// Fused attention-input prep from a merged q|k|v|gate projection row [T, stride]:
//   q[t, h]  = rope(rms_norm(qkvg[t, q_off + h*D : +D]) * q_w)     (h < n_q)
//   k[t, h]  = rope(rms_norm(qkvg[t, k_off + h*D : +D]) * k_w)     (h < n_kv)
//   v[t, h]  = qkvg[t, v_off + h*D : +D]                            (h < n_kv)
//   g[t, :]  = qkvg[t, g_off : g_off + n_q]
// With kv_to_cache != 0, k and v are KV caches [C, n_kv, D] and token t goes to
// row start_pos + t.
// rms_norm as et_vk.rms_norm (x * rsqrt(mean(x^2) + eps) * w) and rope as
// et_vk.apply_rotary_emb_hf (rotate-half, freqs rows start_pos + t, rotary_dim == D).
// One 64-invocation workgroup per (token, unit): units are the n_q + n_kv rotated heads,
// the n_kv value heads, then one gate unit. Invocation i owns elements i and i + D/2.
// D == 128 (host-checked).
@group(0) @binding(0) var<storage, read_write> t_q: array<f32>;
@group(0) @binding(1) var<storage, read_write> t_k: array<f32>;
@group(0) @binding(2) var<storage, read_write> t_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> t_g: array<f32>;
@group(0) @binding(4) var<storage, read> t_qkvg: array<f32>;
@group(0) @binding(5) var<storage, read> t_norm_w: array<f32>;  // q_w[D] then k_w[D]
@group(0) @binding(6) var<storage, read> t_cos: array<f32>;
@group(0) @binding(7) var<storage, read> t_sin: array<f32>;

struct Params {
  tokens: u32,
  n_q: u32,
  n_kv: u32,
  start_pos: u32,
  stride: u32,
  k_off: u32,
  v_off: u32,
  g_off: u32,
  eps_q: f32,
  eps_k: f32,
  kv_to_cache: u32,
  _pad0: u32,
}
@group(0) @binding(8) var<uniform> params: Params;

const D: u32 = 128u;
const HALF: u32 = 64u;

var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  let units = params.n_q + 2u * params.n_kv + 1u;
  let t = wid.x / units;
  let unit = wid.x % units;
  if (t >= params.tokens) {
    return;
  }
  let row = t * params.stride;
  let rotated = params.n_q + params.n_kv;
  let kv_row = select(t, params.start_pos + t, params.kv_to_cache != 0u);
  if (unit < rotated) {
    let is_q = unit < params.n_q;
    let h = select(unit - params.n_q, unit, is_q);
    let src = row + select(params.k_off, 0u, is_q) + h * D;
    let xa = t_qkvg[src + i];
    let xb = t_qkvg[src + i + HALF];
    red[i] = xa * xa + xb * xb;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
      if (i < s) {
        red[i] = red[i] + red[i + s];
      }
      workgroupBarrier();
    }
    let eps = select(params.eps_k, params.eps_q, is_q);
    let rstd = inverseSqrt(red[0] / f32(D) + eps);
    let wb = select(D, 0u, is_q);
    let na = xa * rstd * t_norm_w[wb + i];
    let nb = xb * rstd * t_norm_w[wb + i + HALF];
    let f = (params.start_pos + t) * D;
    let oa = na * t_cos[f + i] - nb * t_sin[f + i];
    let ob = nb * t_cos[f + i + HALF] + na * t_sin[f + i + HALF];
    if (is_q) {
      let dst = (t * params.n_q + h) * D;
      t_q[dst + i] = oa;
      t_q[dst + i + HALF] = ob;
    } else {
      let dst = (kv_row * params.n_kv + h) * D;
      t_k[dst + i] = oa;
      t_k[dst + i + HALF] = ob;
    }
  } else if (unit < rotated + params.n_kv) {
    let h = unit - rotated;
    let src = row + params.v_off + h * D;
    let dst = (kv_row * params.n_kv + h) * D;
    t_v[dst + i] = t_qkvg[src + i];
    t_v[dst + i + HALF] = t_qkvg[src + i + HALF];
  } else {
    for (var j = i; j < params.n_q; j = j + 64u) {
      t_g[t * params.n_q + j] = t_qkvg[row + params.g_off + j];
    }
  }
}
)";

inline constexpr uint32_t kQkNormRopeSplitWorkgroupSizeX = 64;
inline constexpr uint32_t kQkNormRopeSplitWorkgroupSizeY = 1;
inline constexpr uint32_t kQkNormRopeSplitWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

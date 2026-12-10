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

// @generated from lfm3_sample_scan.wgsl - DO NOT EDIT.
// wgsl-sha256: 3692844a2dcc93dabcb1f548c40250ccf23de62e61f049cd3b145a237dd44974
inline constexpr const char* kLfm3SampleScanWGSL = R"(
// GPU token sampler, pass 1 of 3. Each workgroup takes CHUNK logits, applies the
// repetition penalty to the distinct history ids in its chunk, and writes
//   t_keys[i]  = order key of the penalised logit (a u32 that sorts like the float;
//                0 for a non-finite value),
//   t_wgmax[w] = the largest key of the chunk.
// Workgroup 0 also clears the candidate counter used by pass 2.
@group(0) @binding(0) var<storage, read_write> t_keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> t_wgmax: array<u32>;
@group(0) @binding(2) var<storage, read_write> t_state: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> t_logits: array<f32>;
@group(0) @binding(4) var<storage, read> t_hist: array<f32>;
@group(0) @binding(5) var<storage, read> t_samp: array<f32>;

struct Params {
  vocab: u32,
  window: u32,
  num_chunks: u32,
  _pad: u32,
}
@group(0) @binding(6) var<uniform> params: Params;

const WG: u32 = 256u;
const CHUNK: u32 = 1024u;
const NO_OWNER: u32 = 0xFFFFFFFFu;

var<workgroup> s_val: array<f32, 1024>;
var<workgroup> s_max: array<u32, 256>;
var<workgroup> s_owner: array<atomic<u32>, 1024>;  // CHUNK

fn order_key(v: f32) -> u32 {
  let bits = bitcast<u32>(v);
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    return 0u;
  }
  if ((bits & 0x80000000u) != 0u) {
    return ~bits;
  }
  return bits | 0x80000000u;
}

fn hist_id(slot: u32) -> i32 {
  let h = t_hist[slot];
  if (!(h >= 0.0)) {
    return -1;
  }
  return i32(h + 0.5);
}

// x / p, refined to (nearly always) the correctly rounded quotient.
fn div_refined(x: f32, p: f32) -> f32 {
  let q = x / p;
  return q + fma(-q, p, x) / p;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  let base = wid.x * CHUNK;
  if (wid.x == 0u && t == 0u) {
    atomicStore(&t_state[0], 0u);
  }
  for (var q: u32 = 0u; q < CHUNK / WG; q = q + 1u) {
    let g = base + t + q * WG;
    s_val[t + q * WG] = select(0.0, t_logits[min(g, params.vocab - 1u)], g < params.vocab);
  }
  workgroupBarrier();
  let penalty = t_samp[3];
  if (penalty != 1.0) {
    // Each distinct id of the window that falls in this chunk is penalised once: the
    // lowest slot holding it claims it.
    for (var q: u32 = 0u; q < CHUNK / WG; q = q + 1u) {
      atomicStore(&s_owner[t + q * WG], NO_OWNER);
    }
    workgroupBarrier();
    for (var slot: u32 = t; slot < params.window; slot = slot + WG) {
      let id = hist_id(slot);
      if (id >= 0 && u32(id) >= base && u32(id) < min(base + CHUNK, params.vocab)) {
        atomicMin(&s_owner[u32(id) - base], slot);
      }
    }
    workgroupBarrier();
    for (var q: u32 = 0u; q < CHUNK / WG; q = q + 1u) {
      let i = t + q * WG;
      if (atomicLoad(&s_owner[i]) != NO_OWNER) {
        let v = s_val[i];
        var pv = v * penalty;
        if (v > 0.0) {
          pv = div_refined(v, penalty);
        }
        s_val[i] = pv;
      }
    }
  }
  workgroupBarrier();
  var m: u32 = 0u;
  for (var q: u32 = 0u; q < CHUNK / WG; q = q + 1u) {
    let g = base + t + q * WG;
    if (g < params.vocab) {
      let k = order_key(s_val[t + q * WG]);
      t_keys[g] = k;
      m = max(m, k);
    }
  }
  s_max[t] = m;
  workgroupBarrier();
  for (var s: u32 = WG / 2u; s > 0u; s = s >> 1u) {
    if (t < s) {
      s_max[t] = max(s_max[t], s_max[t + s]);
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    t_wgmax[wid.x] = s_max[0];
  }
}
)";

inline constexpr uint32_t kLfm3SampleScanWorkgroupSizeX = 256;
inline constexpr uint32_t kLfm3SampleScanWorkgroupSizeY = 1;
inline constexpr uint32_t kLfm3SampleScanWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

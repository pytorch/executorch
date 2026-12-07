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

// @generated from lfm3_sample_select.wgsl - DO NOT EDIT.
// wgsl-sha256: 055742d5a788e2b2875e8b043ef30536710b0dbcd64cb1be12836445142b5b15
inline constexpr const char* kLfm3SampleSelectWGSL = R"(
// GPU token sampler, pass 3 of 3 (one workgroup). temperature <= 0: the argmax comes from
// the chunk maxima of pass 1 and one scan of the winning chunk. Otherwise keeps the top KMAX
// candidates by (value desc, index asc), then draws the token. Writes it as an i32 to
// t_token[0]:
//   samp = [temperature, top_k, top_p, repetition_penalty, u, ...] (slots 5.. unused here).
//   temperature <= 0: the top entry (argmax, lowest index on ties).
//   else p_i = exp((v_i - v_0) / temperature) over the first top_k entries,
//   cut = the shortest prefix whose share of the sum reaches top_p, and the token is
//   the first i < cut with u * share * sum - (p_0 + ... + p_i) <= 0, else entry cut - 1.
//   -1 when no logit is finite.
@group(0) @binding(0) var<storage, read_write> t_token: array<i32>;
@group(0) @binding(1) var<storage, read> t_cand: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> t_state: array<u32>;
@group(0) @binding(3) var<storage, read> t_samp: array<f32>;
@group(0) @binding(4) var<storage, read> t_keys: array<u32>;
@group(0) @binding(5) var<storage, read> t_wgmax: array<u32>;

struct Params {
  vocab: u32,
  window: u32,
  num_chunks: u32,
  _pad: u32,
}
@group(0) @binding(6) var<uniform> params: Params;

const WG: u32 = 256u;
const KMAX: u32 = 64u;
const BLOCK: u32 = 960u;  // new candidates merged per round, + KMAX kept
const CHUNK: u32 = 1024u;  // pass 1 chunk

// Scalar arrays: every entry is written by one invocation (no shared vector writes).
var<workgroup> s_key: array<u32, 1024>;
var<workgroup> s_id: array<u32, 1024>;
var<workgroup> s_red: array<u32, 256>;
var<workgroup> s_pick: atomic<u32>;
var<workgroup> s_temp: f32;
var<workgroup> s_top_key: array<u32, 64>;
var<workgroup> s_top_id: array<u32, 64>;
var<workgroup> s_count: u32;
var<workgroup> s_prob: array<f32, 64>;

fn key_value(k: u32) -> f32 {
  if ((k & 0x80000000u) != 0u) {
    return bitcast<f32>(k & 0x7FFFFFFFu);
  }
  return bitcast<f32>(~k);
}

fn draw() -> i32 {
  let temperature = t_samp[0];
  let top_k = u32(clamp(t_samp[1], 1.0, f32(KMAX)));
  let top_p = t_samp[2];
  let u = t_samp[4];
  var n: u32 = 0u;
  loop {
    if (n >= top_k || s_top_key[n] == 0u) {
      break;
    }
    n = n + 1u;
  }
  if (n == 0u) {
    return -1;
  }
  if (!(temperature > 0.0)) {
    return i32(s_top_id[0]);
  }
  let vmax = key_value(s_top_key[0]);
  var sum: f32 = 0.0;
  for (var i: u32 = 0u; i < n; i = i + 1u) {
    let p = exp((key_value(s_top_key[i]) - vmax) / temperature);
    s_prob[i] = p;
    sum = sum + p;
  }
  var cut: u32 = 0u;
  var acc: f32 = 0.0;
  loop {
    if (cut >= n) {
      break;
    }
    acc = acc + s_prob[cut] / sum;
    cut = cut + 1u;
    if (acc >= top_p) {
      break;
    }
  }
  var r = u * acc * sum;
  for (var i: u32 = 0u; i < cut; i = i + 1u) {
    r = r - s_prob[i];
    if (r <= 0.0) {
      return i32(s_top_id[i]);
    }
  }
  return i32(s_top_id[cut - 1u]);
}

// Argmax over the penalised keys, lowest index on ties; -1 if no key is finite (all 0).
fn greedy(t: u32) {
  let n = params.num_chunks;  // <= WG (host-checked)
  let mine = select(0u, t_wgmax[min(t, n - 1u)], t < n);
  s_red[t] = mine;
  if (t == 0u) {
    atomicStore(&s_pick, 0xFFFFFFFFu);
  }
  workgroupBarrier();
  for (var s: u32 = WG / 2u; s > 0u; s = s >> 1u) {
    if (t < s) {
      s_red[t] = max(s_red[t], s_red[t + s]);
    }
    workgroupBarrier();
  }
  let best = s_red[0];
  if (t < n && mine == best) {
    atomicMin(&s_pick, t);
  }
  workgroupBarrier();
  let chunk = atomicLoad(&s_pick);
  workgroupBarrier();
  if (t == 0u) {
    atomicStore(&s_pick, 0xFFFFFFFFu);
  }
  workgroupBarrier();
  if (best != 0u) {
    for (var q: u32 = 0u; q < CHUNK / WG; q = q + 1u) {
      let g = chunk * CHUNK + t + q * WG;
      if (g < params.vocab && t_keys[g] == best) {
        atomicMin(&s_pick, g);
      }
    }
  }
  workgroupBarrier();
  if (t == 0u) {
    t_token[0] = select(-1, i32(atomicLoad(&s_pick)), best != 0u);
  }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  if (t == 0u) {
    s_temp = t_samp[0];
  }
  if (!(workgroupUniformLoad(&s_temp) > 0.0)) {
    greedy(t);
    return;
  }
  if (t == 0u) {
    s_count = t_state[0];
  }
  if (t < KMAX) {
    s_top_key[t] = 0u;
    s_top_id[t] = 0xFFFFFFFFu;
  }
  let count = workgroupUniformLoad(&s_count);
  for (var start: u32 = 0u; start < count; start = start + BLOCK) {
    let nb = min(BLOCK, count - start);
    let total = KMAX + nb;
    let total4 = (total + 3u) / 4u;
    // entries [0, KMAX) = current top list, [KMAX, total) = this block, then padding
    for (var i: u32 = t; i < total4 * 4u; i = i + WG) {
      var e = vec2<u32>(0u, 0xFFFFFFFFu);
      if (i < KMAX) {
        e = vec2<u32>(s_top_key[i], s_top_id[i]);
      } else if (i < total) {
        e = t_cand[start + i - KMAX];
      }
      s_key[i] = e.x;
      s_id[i] = e.y;
    }
    workgroupBarrier();
    for (var i: u32 = t; i < total; i = i + WG) {
      let k = s_key[i];
      let id = s_id[i];
      if (k != 0u) {
        let kv = vec4<u32>(k);
        let iv = vec4<u32>(id);
        var r4 = vec4<u32>(0u);
        for (var j: u32 = 0u; j < total4; j = j + 1u) {
          let ok = vec4<u32>(s_key[4u * j], s_key[4u * j + 1u], s_key[4u * j + 2u], s_key[4u * j + 3u]);
          let oi = vec4<u32>(s_id[4u * j], s_id[4u * j + 1u], s_id[4u * j + 2u], s_id[4u * j + 3u]);
          r4 = r4 + select(vec4<u32>(0u), vec4<u32>(1u), ok > kv) +
              select(vec4<u32>(0u), vec4<u32>(1u), (ok == kv) & (oi < iv));
        }
        let rank = r4.x + r4.y + r4.z + r4.w;
        if (rank < KMAX) {
          s_top_key[rank] = k;
          s_top_id[rank] = id;
        }
      }
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    t_token[0] = draw();
  }
}
)";

inline constexpr uint32_t kLfm3SampleSelectWorkgroupSizeX = 256;
inline constexpr uint32_t kLfm3SampleSelectWorkgroupSizeY = 1;
inline constexpr uint32_t kLfm3SampleSelectWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

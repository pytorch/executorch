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

// @generated from lfm3_sample_compact.wgsl - DO NOT EDIT.
// wgsl-sha256: 8e1a8f97702ab74f423b2dbc1cd166b1db0f39306a030e2c13861ea0ab2ab2c8
inline constexpr const char* kLfm3SampleCompactWGSL = R"(
// GPU token sampler, pass 2 of 3. theta = the KMAX-th largest chunk maximum is a lower
// bound on the KMAX-th largest key overall (KMAX chunks hold a value >= theta), so every
// key that can be in the top KMAX is >= theta. Appends each finite key >= theta with
// its index to t_cand and counts them in t_state[0]. Does nothing when temperature <= 0
// (pass 3 takes the argmax from the chunk maxima).
@group(0) @binding(0) var<storage, read_write> t_cand: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> t_state: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> t_keys: array<u32>;
@group(0) @binding(3) var<storage, read> t_wgmax: array<u32>;
@group(0) @binding(4) var<storage, read> t_samp: array<f32>;

struct Params {
  vocab: u32,
  window: u32,
  num_chunks: u32,
  _pad: u32,
}
@group(0) @binding(5) var<uniform> params: Params;

const WG: u32 = 256u;
const CHUNK: u32 = 1024u;
const KMAX: u32 = 64u;

var<workgroup> s_max: array<u32, 256>;
var<workgroup> s_theta: u32;
var<workgroup> s_count: atomic<u32>;
var<workgroup> s_base: u32;
var<workgroup> s_temp: f32;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  if (t == 0u) {
    s_temp = t_samp[0];
  }
  if (!(workgroupUniformLoad(&s_temp) > 0.0)) {
    return;
  }
  let n = params.num_chunks;  // <= WG (host-checked)
  if (t == 0u) {
    s_theta = 1u;
    atomicStore(&s_count, 0u);
  }
  s_max[t] = select(0u, t_wgmax[min(t, n - 1u)], t < n);
  workgroupBarrier();
  if (n > KMAX && t < n) {
    let mine = s_max[t];
    let mv = vec4<u32>(mine);
    var r4 = vec4<u32>(0u);
    for (var j: u32 = 0u; j < (n + 3u) / 4u; j = j + 1u) {
      // entries >= n are 0 and never outrank a chunk maximum (keys are >= 0)
      let o = vec4<u32>(s_max[4u * j], s_max[4u * j + 1u], s_max[4u * j + 2u], s_max[4u * j + 3u]);
      let idx = vec4<u32>(4u * j) + vec4<u32>(0u, 1u, 2u, 3u);
      r4 = r4 + select(vec4<u32>(0u), vec4<u32>(1u), o > mv) +
          select(vec4<u32>(0u), vec4<u32>(1u), (o == mv) & (idx < vec4<u32>(t)));
    }
    let rank = r4.x + r4.y + r4.z + r4.w;
    if (rank == KMAX - 1u) {
      s_theta = max(mine, 1u);
    }
  }
  workgroupBarrier();
  let theta = s_theta;
  let base = wid.x * CHUNK;
  var keys: array<u32, 4>;
  var slots: array<u32, 4>;
  for (var q: u32 = 0u; q < CHUNK / WG; q = q + 1u) {
    let g = base + t + q * WG;
    keys[q] = 0u;
    if (g < params.vocab) {
      let k = t_keys[g];
      if (k >= theta) {
        keys[q] = k;
        slots[q] = atomicAdd(&s_count, 1u);
      }
    }
  }
  workgroupBarrier();
  if (t == 0u) {
    let n_here = atomicLoad(&s_count);
    s_base = select(0u, atomicAdd(&t_state[0], n_here), n_here > 0u);
  }
  let first = workgroupUniformLoad(&s_base);
  for (var q: u32 = 0u; q < CHUNK / WG; q = q + 1u) {
    if (keys[q] != 0u) {
      t_cand[first + slots[q]] = vec2<u32>(keys[q], base + t + q * WG);
    }
  }
}
)";

inline constexpr uint32_t kLfm3SampleCompactWorkgroupSizeX = 256;
inline constexpr uint32_t kLfm3SampleCompactWorkgroupSizeY = 1;
inline constexpr uint32_t kLfm3SampleCompactWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

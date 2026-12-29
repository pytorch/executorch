# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Writes q4gsw_gemv_sg4_m<MT>.wgsl: int4 group-wise linear for small M (a few tokens).
# usage: gen_gemv_small_m.py <out dir> [MT (4 or 8)]
import sys

MT = int(sys.argv[2]) if len(sys.argv) > 2 else 4
L = [
    (
        """enable subgroups;
// int4 group-wise linear for small M: the subgroup GEMV (4 output rows per thread) applied
// to MT = @MT@ tokens at once. Workgroup row y covers tokens @MT@y .. @MT@y + @MT1@, so each weight
// vec4 is loaded once per @MT@ tokens; workgroups of different token tiles share weights through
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
const MT: u32 = @MT@u;

// [row group * (RG / 4) + subgroup within the row group][token]; subgroup size >= 4
var<workgroup> partial: array<array<vec4<f32>, @MT@>, 64>;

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
  let m0 = wid.y * MT;"""
    )
    .replace("@MT@", str(MT))
    .replace("@MT1@", str(MT - 1))
]
for j in range(MT):
    L.append(f"  let xb{j} = min(m0 + {j}u, params.M - 1u) * (params.K >> 2u);")
L.append(
    """  for (var blk = wid.x; blk < num_blocks; blk = blk + ngrp.x) {
    let row0 = blk * rows_per_wg + rg * RPT;"""
)
for r in range(4):
    L.append(f"    let wb{r} = min(row0 + {r}u, last) * nvec;")
L.append("    let sb = min(row0, last & ~3u) >> 2u;")
for j in range(MT):
    L.append(f"    var a{j} = vec4<f32>(0.0);")
L.append(
    """    for (var c = lane; c < nvec; c = c + RG) {
      let s = t_scales[(c / chunks_per_group) * s_stride + sb];"""
)
for r in range(4):
    L.append(f"      let w{r} = t_weight[wb{r} + c];")
for j in range(MT):
    L.append(f"      {{\n        let ib = xb{j} + c * 8u;")
    for k in range(8):
        L.append(f"        let x{k} = t_input[ib + {k}u];")
    L.append(
        "        let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));"
    )
    L.append(f"        a{j} = a{j} + s * (vec4<f32>(")
    L.append("            chunk_dot(w0, x0, x1, x2, x3, x4, x5, x6, x7),")
    L.append("            chunk_dot(w1, x0, x1, x2, x3, x4, x5, x6, x7),")
    L.append("            chunk_dot(w2, x0, x1, x2, x3, x4, x5, x6, x7),")
    L.append(
        "            chunk_dot(w3, x0, x1, x2, x3, x4, x5, x6, x7)) - vec4<f32>(xs));"
    )
    L.append("      }")
L.append("    }")
L.append("    let slot = rg * (RG / 4u) + lane / sg_size;")
for j in range(MT):
    L.append(f"    let t{j} = subgroupAdd(a{j});")
L.append("    if (sg_lane == 0u) {")
for j in range(MT):
    L.append(f"      partial[slot][{j}] = t{j};")
L.append("    }")
L.append(
    """    workgroupBarrier();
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
}"""
)
open(f"{sys.argv[1]}/q4gsw_gemv_sg4_m{MT}.wgsl", "w").write("\n".join(L) + "\n")

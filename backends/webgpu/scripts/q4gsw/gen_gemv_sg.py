# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Writes q4gsw_gemv_sg4.wgsl / q4gsw_gemv_sg8.wgsl (rows per thread 4 / 8).
# usage: gen_gemv_sg.py <out dir>
import sys

HDR = """enable subgroups;
// M == 1 int4 group-wise GEMV using subgroup reductions; {RPT} output rows per thread.
// A 256-invocation workgroup is split into row groups of RG threads (override, a multiple
// of the subgroup size, 32..256). A row group owns {RPT} consecutive rows; lane c takes the
// 32-weight K chunks c, c + RG, ...: per chunk it loads the 32 inputs once, one vec4<u32>
// of weights per row, and the rows' scales as vec4s (scales are [K / group_size][padded_N],
// so consecutive rows are contiguous). Nibbles are turned into floats without an int to
// float conversion: q placed at the top of an f32 mantissa gives 1 + q / 16, so
//   sum_k (q_k - 8) x_k = 16 * (sum_k (1 + q_k / 16) x_k - 1.5 * sum_k x_k).
// Requires K % 32 == 0, group_size % 32 == 0, K_packed == K / 2, padded_N % 4 == 0 and a
// fixed subgroup size >= 4 (host-checked). Same bindings as the other q4gsw GEMVs.
"""


def gen(RPT):
    L = [HDR.replace("{RPT}", str(RPT))]
    L.append(
        """@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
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
const WG: u32 = 256u;"""
    )
    L.append(f"const RPT: u32 = {RPT}u;")
    L.append(
        f"""
// [row group * (RG / 4) + subgroup within the row group][row]; subgroup size >= 4
var<workgroup> partial: array<array<f32, {RPT}>, 64>;

fn word_dot(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {{
  let m = vec4<u32>(0x00780000u);
  let one = vec4<u32>(0x3F800000u);
  let lo = bitcast<vec4<f32>>((vec4<u32>(w << 19u, w << 11u, w << 3u, w >> 5u) & m) | one);
  let hi = bitcast<vec4<f32>>((vec4<u32>(w << 15u, w << 7u, w >> 1u, w >> 9u) & m) | one);
  return dot(lo, vec4<f32>(a.x, a.z, b.x, b.z)) + dot(hi, vec4<f32>(a.y, a.w, b.y, b.w));
}}

fn chunk_dot(w: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
             x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>) -> f32 {{
  return word_dot(w.x, x0, x1) + word_dot(w.y, x2, x3) + word_dot(w.z, x4, x5) +
         word_dot(w.w, x6, x7);
}}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) ngrp: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32) {{
  let t = lid.x;
  let rg = t / RG;
  let lane = t % RG;
  let rows_per_wg = (WG / RG) * RPT;
  let nvec = params.K >> 5u;
  let chunks_per_group = params.group_size >> 5u;
  let s_stride = params.padded_N >> 2u;
  let num_blocks = (params.N + rows_per_wg - 1u) / rows_per_wg;
  let last = params.N - 1u;
  for (var blk = wid.x; blk < num_blocks; blk = blk + ngrp.x) {{
    let row0 = blk * rows_per_wg + rg * RPT;"""
    )
    for r in range(RPT):
        L.append(f"    let wb{r} = min(row0 + {r}u, last) * nvec;")
    for q in range(RPT // 4):
        L.append(f"    let sb{q} = min(row0 + {4 * q}u, last & ~3u) >> 2u;")
    for r in range(RPT):
        L.append(f"    var a{r}: f32 = 0.0;")
    L.append(
        """    for (var c = lane; c < nvec; c = c + RG) {
      let ib = c * 8u;
      let x0 = t_input[ib];
      let x1 = t_input[ib + 1u];
      let x2 = t_input[ib + 2u];
      let x3 = t_input[ib + 3u];
      let x4 = t_input[ib + 4u];
      let x5 = t_input[ib + 5u];
      let x6 = t_input[ib + 6u];
      let x7 = t_input[ib + 7u];
      let xs = 1.5 * dot(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, vec4<f32>(1.0));
      let srow = (c / chunks_per_group) * s_stride;"""
    )
    for q in range(RPT // 4):
        L.append(f"      let s{q} = t_scales[srow + sb{q}];")
    for r in range(RPT):
        sc = f"s{r // 4}.{'xyzw'[r % 4]}"
        L.append(
            f"      a{r} = a{r} + {sc} * (chunk_dot(t_weight[wb{r} + c], x0, x1, x2, x3, x4, x5, x6, x7) - xs);"
        )
    L.append("    }")
    L.append("    let slot = rg * (RG / 4u) + lane / sg_size;")
    for r in range(RPT):
        L.append(f"    let t{r} = subgroupAdd(a{r});")
    L.append("    if (sg_lane == 0u) {")
    for r in range(RPT):
        L.append(f"      partial[slot][{r}] = t{r};")
    L.append("    }")
    L.append(
        """    workgroupBarrier();
    if (lane < RPT && row0 + lane < params.N) {
      var o: f32 = 0.0;
      for (var i = 0u; i < RG / sg_size; i = i + 1u) {
        o = o + partial[rg * (RG / 4u) + i][lane];
      }
      o = 16.0 * o;
      if (params.has_bias != 0u) {
        o = o + t_bias[row0 + lane];
      }
      t_out[row0 + lane] = o;
    }
    workgroupBarrier();
  }
}"""
    )
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    out = sys.argv[1]
    for rpt in (4, 8):
        open(f"{out}/q4gsw_gemv_sg{rpt}.wgsl", "w").write(gen(rpt))

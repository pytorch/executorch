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

// @generated from q4gsw_linear_gemm_steel.wgsl - DO NOT EDIT.
// wgsl-sha256: 31c3cf0c041a87b1a57cfa620bc66834511734b99d0ca2da8bcc098614585ec9
inline constexpr const char* kQ4gswLinearGemmSteelHalfPwdqSplitkWGSL = R"(
enable f16;
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_weight: array<u32>;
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
  k_chunk: u32,
}
@group(0) @binding(5) var<uniform> params: Params;

// "steel" prefill GEMM (M>1): 64x64 tile, 256 threads; K%16==0 host-guarded.
// The "steel" name + register-tiled dequant-to-shared GEMM structure are
// inspired by MLX's steel GEMM kernels (github.com/ml-explore/mlx,
// mlx/backend/metal/kernels/steel). One template, four variants:
//   DTYPE=float           f32 storage/multiply, per-nibble weight staging.
//   DTYPE=half            f16 storage/multiply, per-nibble weight staging.
//   PWDQ (half only)      packed-word dequant: load each u32 weight word ONCE,
//     unpack all 16 nibbles of a column + hoist the per-column scale to one read
//     (the per-nibble path re-reads each word ~8x). Requires K%BK==0 (steel
//     route guarantees it) and group_size%BK==0 (hoisted scale across the tile).
//   ACC=half (PWDQ only)  f16 accumulate with fma(), cast to f32 in the epilogue
//     -- LOSSY, perplexity-gated, opt-in via a runtime spec. ACC=float is f32
//     accumulate -- BIT-EXACT to the per-nibble half kernel.
//   BK=64 (PWDQ + ACC=half only) stages a full quantization group at once.
//   SPLITK (BK=16 only)   workgroup row y covers K in [y * k_chunk, (y + 1) * k_chunk) and
//     writes its partial tile to t_out[y][M][N] (no bias); a reduce pass sums the slices.
const BM: u32 = 64u; const BN: u32 = 64u; const BK: u32 = 16u;
var<workgroup> As: array<f16, 1024>;   // BM*BK
var<workgroup> Bs: array<f16, 1024>;   // BK*BN
// 16x16 = 256 threads, bound to the 64x64 tile + 4x4 reg tile (not a knob).
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let nbN = (params.N + BN - 1u) / BN;
  let bx = wid.x % nbN;      // decode 2D tile id from 1D dispatch
  let by = wid.x / nbN;
  let row0 = by * BM;
  let col0 = bx * BN;
  let tid = lid.y * 16u + lid.x;
  var acc: array<array<f32, 4>, 4>;
  for (var m: u32 = 0u; m < 4u; m = m + 1u) {
    for (var n: u32 = 0u; n < 4u; n = n + 1u) { acc[m][n] = 0.0; }
  }
  // A staging coords: 256 threads load 64x16 = 1024 f32 -> 4 rows each (4 contiguous K).
  let ar = tid / 4u;          // 0..63 (row in tile)
  let ac = (tid % 4u) * 4u;   // 0,4,8,12 (K offset, 4 contiguous)

  var k0: u32 = wid.y * params.k_chunk;
  let k_end = min(params.K, k0 + params.k_chunk);
  loop {
    if (k0 >= k_end) { break; }
    // stage activations (edge-masked on M; K is a multiple of BK for our shapes)
    let arow = row0 + ar;
    if (arow < params.M) {
      let base = arow * params.K + k0 + ac;
      // vec4<f32> coalesced load; base is 4-aligned on the steel route (K%16==0, ac/k0 multiples of 4).
      let av = t_input[base >> 2u];
      As[ar * BK + ac + 0u] = f16(av.x);
      As[ar * BK + ac + 1u] = f16(av.y);
      As[ar * BK + ac + 2u] = f16(av.z);
      As[ar * BK + ac + 3u] = f16(av.w);
    } else {
      As[ar * BK + ac + 0u] = 0.0h; As[ar * BK + ac + 1u] = 0.0h;
      As[ar * BK + ac + 2u] = 0.0h; As[ar * BK + ac + 3u] = 0.0h;
    }
    // Packed-word dequant: threads [0,BN) each stage one full BK-column of Bs.
    if (tid < BN) {
      let c = tid;                 // Bs column within this tile
      let n = col0 + c;            // global output column
      if (n < params.N) {
        // Scale is constant across the BK tile (group_size % BK == 0 for all real
        // group sizes; K%BK==0 on the steel route), so hoist it to one read.
        let scale_row = (k0 / params.group_size) * params.padded_N;
        let scale = f16(t_scales[scale_row + n]);
        // Column n's BK-nibble K-slice starts at this packed word.
        // K_packed multiple of 8 => base_word stays inside column n's own region.
        let base_word = n * (params.K_packed >> 2u) + (k0 >> 3u);
        let w0 = t_weight[base_word];
        let w1 = t_weight[base_word + 1u];
        for (var br: u32 = 0u; br < BK; br = br + 1u) {
          let word = select(w1, w0, br < 8u);        // word0 holds K-slice [0,8)
          let nib = (word >> ((br & 7u) * 4u)) & 0x0Fu;
          Bs[br * BN + c] = f16(i32(nib) - 8) * scale;
        }
      } else {
        for (var br: u32 = 0u; br < BK; br = br + 1u) { Bs[br * BN + c] = 0.0h; }
      }
    }
    workgroupBarrier();
    for (var k: u32 = 0u; k < BK; k = k + 1u) {
      var a: array<f16, 4>;
      var bvec: array<f16, 4>;
      for (var m: u32 = 0u; m < 4u; m = m + 1u) { a[m] = As[(lid.y * 4u + m) * BK + k]; }
      for (var n: u32 = 0u; n < 4u; n = n + 1u) { bvec[n] = Bs[k * BN + lid.x * 4u + n]; }
      for (var m: u32 = 0u; m < 4u; m = m + 1u) {
        for (var n: u32 = 0u; n < 4u; n = n + 1u) { acc[m][n] = acc[m][n] + f32(a[m] * bvec[n]); }
      }
    }
    workgroupBarrier();
    k0 = k0 + BK;
  }
  for (var m: u32 = 0u; m < 4u; m = m + 1u) {
    for (var n: u32 = 0u; n < 4u; n = n + 1u) {
      let r = row0 + lid.y * 4u + m;
      let c = col0 + lid.x * 4u + n;
      if (r < params.M && c < params.N) {
        t_out[(wid.y * params.M + r) * params.N + c] = acc[m][n];
      }
    }
  }
}
)";

inline constexpr uint32_t kQ4gswLinearGemmSteelHalfPwdqSplitkWorkgroupSizeX =
    16;
inline constexpr uint32_t kQ4gswLinearGemmSteelHalfPwdqSplitkWorkgroupSizeY =
    16;
inline constexpr uint32_t kQ4gswLinearGemmSteelHalfPwdqSplitkWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

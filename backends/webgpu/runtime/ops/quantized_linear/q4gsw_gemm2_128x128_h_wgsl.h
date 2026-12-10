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

// @generated from q4gsw_gemm2_128x128_h.wgsl - DO NOT EDIT.
// wgsl-sha256: 3c63848102df8f54313681dd24eed8a67bbe5d3706c53e53d1088ee35c4a7da3
inline constexpr const char* kQ4gswGemm2128x128HWGSL = R"(
enable f16;
// int4 group-wise linear for prefill (M > 1): out[M, N] = x[M, K] @ dequant(W)^T, one 128x128 output
// tile per 256-invocation workgroup with a 8x8 register tile per invocation (rows ty * 4 + 0..3 and 64 + ty * 4 + 0..3, columns tx * 4 + 0..3 and 64 + tx * 4 + 0..3).
// K advances in steps of 32: activations (converted to f16, stored [k][m]) and dequantized weights
// (stored [k][n]) are staged in workgroup memory as whole vec4s, each written by one invocation;
// products accumulate in f32. The per-column scale is read once per step (group_size % 32 == 0).
// Requires K % 32 == 0, group_size % 32 == 0, K_packed == K / 2 and N % 4 == 0 (host-checked).
@group(0) @binding(0) var<storage, read_write> t_out: array<vec4<f32>>;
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
  _pad: u32,
}
@group(0) @binding(5) var<uniform> params: Params;

const BM: u32 = 128u;
const BN: u32 = 128u;
const BK: u32 = 32u;
var<workgroup> As: array<vec4<f16>, 1024>; // [k][m / 4]
var<workgroup> Bs: array<vec4<f16>, 1024>; // [k][n / 4]

fn load_x(row: u32, k: u32) -> vec4<f32> {
  if (row >= params.M) {
    return vec4<f32>(0.0);
  }
  return t_input[(row * params.K + k) >> 2u];
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  let tx = t % 16u;
  let ty = t / 16u;
  let nbN = (params.N + BN - 1u) / BN;
  let row0 = (wid.x / nbN) * BM;
  let col0 = (wid.x % nbN) * BN;
  let words_per_col = params.K_packed >> 2u;
  var k0 = 0u;
  let k_end = params.K;
  var c0 = vec4<f32>(0.0);
  var c1 = vec4<f32>(0.0);
  var c2 = vec4<f32>(0.0);
  var c3 = vec4<f32>(0.0);
  var c4 = vec4<f32>(0.0);
  var c5 = vec4<f32>(0.0);
  var c6 = vec4<f32>(0.0);
  var c7 = vec4<f32>(0.0);
  var c8 = vec4<f32>(0.0);
  var c9 = vec4<f32>(0.0);
  var c10 = vec4<f32>(0.0);
  var c11 = vec4<f32>(0.0);
  var c12 = vec4<f32>(0.0);
  var c13 = vec4<f32>(0.0);
  var c14 = vec4<f32>(0.0);
  var c15 = vec4<f32>(0.0);
  loop {
    if (k0 >= k_end) { break; }
    for (var blk = t; blk < 384u; blk = blk + 256u) {
      if (blk < 256u) {
        // 4 rows x 4 k of the activations -> 4 vec4s of As (one per k).
        let r4 = blk % 32u;
        let kq = (blk / 32u) * 4u;
        let x0 = load_x(row0 + r4 * 4u + 0u, k0 + kq);
        let x1 = load_x(row0 + r4 * 4u + 1u, k0 + kq);
        let x2 = load_x(row0 + r4 * 4u + 2u, k0 + kq);
        let x3 = load_x(row0 + r4 * 4u + 3u, k0 + kq);
        As[(kq + 0u) * 32u + r4] = vec4<f16>(f16(x0.x), f16(x1.x), f16(x2.x), f16(x3.x));
        As[(kq + 1u) * 32u + r4] = vec4<f16>(f16(x0.y), f16(x1.y), f16(x2.y), f16(x3.y));
        As[(kq + 2u) * 32u + r4] = vec4<f16>(f16(x0.z), f16(x1.z), f16(x2.z), f16(x3.z));
        As[(kq + 3u) * 32u + r4] = vec4<f16>(f16(x0.w), f16(x1.w), f16(x2.w), f16(x3.w));
      } else {
        // 4 columns x 8 k of the weights (one packed word per column) -> 8 vec4s of Bs.
        let b = blk - 256u;
        let cb = b % 32u;
        let kw = b / 32u;
        let nb = col0 + cb * 4u;
        let srow = (k0 / params.group_size) * params.padded_N;
        let nc0 = min(nb + 0u, params.N - 1u);
        let w0 = t_weight[nc0 * words_per_col + (k0 >> 3u) + kw];
        let s0 = select(0.0, t_scales[srow + nc0], nb + 0u < params.N);
        let nc1 = min(nb + 1u, params.N - 1u);
        let w1 = t_weight[nc1 * words_per_col + (k0 >> 3u) + kw];
        let s1 = select(0.0, t_scales[srow + nc1], nb + 1u < params.N);
        let nc2 = min(nb + 2u, params.N - 1u);
        let w2 = t_weight[nc2 * words_per_col + (k0 >> 3u) + kw];
        let s2 = select(0.0, t_scales[srow + nc2], nb + 2u < params.N);
        let nc3 = min(nb + 3u, params.N - 1u);
        let w3 = t_weight[nc3 * words_per_col + (k0 >> 3u) + kw];
        let s3 = select(0.0, t_scales[srow + nc3], nb + 3u < params.N);
        Bs[(kw * 8u + 0u) * 32u + cb] = vec4<f16>(f16(f32(i32((w0 >> 0u) & 0xFu) - 8) * s0), f16(f32(i32((w1 >> 0u) & 0xFu) - 8) * s1), f16(f32(i32((w2 >> 0u) & 0xFu) - 8) * s2), f16(f32(i32((w3 >> 0u) & 0xFu) - 8) * s3));
        Bs[(kw * 8u + 1u) * 32u + cb] = vec4<f16>(f16(f32(i32((w0 >> 4u) & 0xFu) - 8) * s0), f16(f32(i32((w1 >> 4u) & 0xFu) - 8) * s1), f16(f32(i32((w2 >> 4u) & 0xFu) - 8) * s2), f16(f32(i32((w3 >> 4u) & 0xFu) - 8) * s3));
        Bs[(kw * 8u + 2u) * 32u + cb] = vec4<f16>(f16(f32(i32((w0 >> 8u) & 0xFu) - 8) * s0), f16(f32(i32((w1 >> 8u) & 0xFu) - 8) * s1), f16(f32(i32((w2 >> 8u) & 0xFu) - 8) * s2), f16(f32(i32((w3 >> 8u) & 0xFu) - 8) * s3));
        Bs[(kw * 8u + 3u) * 32u + cb] = vec4<f16>(f16(f32(i32((w0 >> 12u) & 0xFu) - 8) * s0), f16(f32(i32((w1 >> 12u) & 0xFu) - 8) * s1), f16(f32(i32((w2 >> 12u) & 0xFu) - 8) * s2), f16(f32(i32((w3 >> 12u) & 0xFu) - 8) * s3));
        Bs[(kw * 8u + 4u) * 32u + cb] = vec4<f16>(f16(f32(i32((w0 >> 16u) & 0xFu) - 8) * s0), f16(f32(i32((w1 >> 16u) & 0xFu) - 8) * s1), f16(f32(i32((w2 >> 16u) & 0xFu) - 8) * s2), f16(f32(i32((w3 >> 16u) & 0xFu) - 8) * s3));
        Bs[(kw * 8u + 5u) * 32u + cb] = vec4<f16>(f16(f32(i32((w0 >> 20u) & 0xFu) - 8) * s0), f16(f32(i32((w1 >> 20u) & 0xFu) - 8) * s1), f16(f32(i32((w2 >> 20u) & 0xFu) - 8) * s2), f16(f32(i32((w3 >> 20u) & 0xFu) - 8) * s3));
        Bs[(kw * 8u + 6u) * 32u + cb] = vec4<f16>(f16(f32(i32((w0 >> 24u) & 0xFu) - 8) * s0), f16(f32(i32((w1 >> 24u) & 0xFu) - 8) * s1), f16(f32(i32((w2 >> 24u) & 0xFu) - 8) * s2), f16(f32(i32((w3 >> 24u) & 0xFu) - 8) * s3));
        Bs[(kw * 8u + 7u) * 32u + cb] = vec4<f16>(f16(f32(i32((w0 >> 28u) & 0xFu) - 8) * s0), f16(f32(i32((w1 >> 28u) & 0xFu) - 8) * s1), f16(f32(i32((w2 >> 28u) & 0xFu) - 8) * s2), f16(f32(i32((w3 >> 28u) & 0xFu) - 8) * s3));
      }
    }
    workgroupBarrier();
    for (var k = 0u; k < BK; k = k + 1u) {
      let a0 = vec4<f32>(As[k * 32u + ty]);
      let a1 = vec4<f32>(As[k * 32u + 16u + ty]);
      let b0 = vec4<f32>(Bs[k * 32u + tx]);
      let b1 = vec4<f32>(Bs[k * 32u + 16u + tx]);
      c0 = fma(vec4<f32>(a0.x), b0, c0);
      c1 = fma(vec4<f32>(a0.x), b1, c1);
      c2 = fma(vec4<f32>(a0.y), b0, c2);
      c3 = fma(vec4<f32>(a0.y), b1, c3);
      c4 = fma(vec4<f32>(a0.z), b0, c4);
      c5 = fma(vec4<f32>(a0.z), b1, c5);
      c6 = fma(vec4<f32>(a0.w), b0, c6);
      c7 = fma(vec4<f32>(a0.w), b1, c7);
      c8 = fma(vec4<f32>(a1.x), b0, c8);
      c9 = fma(vec4<f32>(a1.x), b1, c9);
      c10 = fma(vec4<f32>(a1.y), b0, c10);
      c11 = fma(vec4<f32>(a1.y), b1, c11);
      c12 = fma(vec4<f32>(a1.z), b0, c12);
      c13 = fma(vec4<f32>(a1.z), b1, c13);
      c14 = fma(vec4<f32>(a1.w), b0, c14);
      c15 = fma(vec4<f32>(a1.w), b1, c15);
    }
    workgroupBarrier();
    k0 = k0 + BK;
  }
  let N4 = params.N >> 2u;
  {
    let r = row0 + 0u + ty * 4u + 0u;
    if (r < params.M) {
      let n0 = col0 + 0u + tx * 4u;
      if (n0 < params.N) {
        var v = c0;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n0], t_bias[n0 + 1u], t_bias[n0 + 2u], t_bias[n0 + 3u]);
        }
        t_out[r * N4 + (n0 >> 2u)] = v;
      }
      let n1 = col0 + 64u + tx * 4u;
      if (n1 < params.N) {
        var v = c1;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n1], t_bias[n1 + 1u], t_bias[n1 + 2u], t_bias[n1 + 3u]);
        }
        t_out[r * N4 + (n1 >> 2u)] = v;
      }
    }
  }
  {
    let r = row0 + 0u + ty * 4u + 1u;
    if (r < params.M) {
      let n0 = col0 + 0u + tx * 4u;
      if (n0 < params.N) {
        var v = c2;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n0], t_bias[n0 + 1u], t_bias[n0 + 2u], t_bias[n0 + 3u]);
        }
        t_out[r * N4 + (n0 >> 2u)] = v;
      }
      let n1 = col0 + 64u + tx * 4u;
      if (n1 < params.N) {
        var v = c3;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n1], t_bias[n1 + 1u], t_bias[n1 + 2u], t_bias[n1 + 3u]);
        }
        t_out[r * N4 + (n1 >> 2u)] = v;
      }
    }
  }
  {
    let r = row0 + 0u + ty * 4u + 2u;
    if (r < params.M) {
      let n0 = col0 + 0u + tx * 4u;
      if (n0 < params.N) {
        var v = c4;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n0], t_bias[n0 + 1u], t_bias[n0 + 2u], t_bias[n0 + 3u]);
        }
        t_out[r * N4 + (n0 >> 2u)] = v;
      }
      let n1 = col0 + 64u + tx * 4u;
      if (n1 < params.N) {
        var v = c5;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n1], t_bias[n1 + 1u], t_bias[n1 + 2u], t_bias[n1 + 3u]);
        }
        t_out[r * N4 + (n1 >> 2u)] = v;
      }
    }
  }
  {
    let r = row0 + 0u + ty * 4u + 3u;
    if (r < params.M) {
      let n0 = col0 + 0u + tx * 4u;
      if (n0 < params.N) {
        var v = c6;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n0], t_bias[n0 + 1u], t_bias[n0 + 2u], t_bias[n0 + 3u]);
        }
        t_out[r * N4 + (n0 >> 2u)] = v;
      }
      let n1 = col0 + 64u + tx * 4u;
      if (n1 < params.N) {
        var v = c7;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n1], t_bias[n1 + 1u], t_bias[n1 + 2u], t_bias[n1 + 3u]);
        }
        t_out[r * N4 + (n1 >> 2u)] = v;
      }
    }
  }
  {
    let r = row0 + 64u + ty * 4u + 0u;
    if (r < params.M) {
      let n0 = col0 + 0u + tx * 4u;
      if (n0 < params.N) {
        var v = c8;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n0], t_bias[n0 + 1u], t_bias[n0 + 2u], t_bias[n0 + 3u]);
        }
        t_out[r * N4 + (n0 >> 2u)] = v;
      }
      let n1 = col0 + 64u + tx * 4u;
      if (n1 < params.N) {
        var v = c9;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n1], t_bias[n1 + 1u], t_bias[n1 + 2u], t_bias[n1 + 3u]);
        }
        t_out[r * N4 + (n1 >> 2u)] = v;
      }
    }
  }
  {
    let r = row0 + 64u + ty * 4u + 1u;
    if (r < params.M) {
      let n0 = col0 + 0u + tx * 4u;
      if (n0 < params.N) {
        var v = c10;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n0], t_bias[n0 + 1u], t_bias[n0 + 2u], t_bias[n0 + 3u]);
        }
        t_out[r * N4 + (n0 >> 2u)] = v;
      }
      let n1 = col0 + 64u + tx * 4u;
      if (n1 < params.N) {
        var v = c11;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n1], t_bias[n1 + 1u], t_bias[n1 + 2u], t_bias[n1 + 3u]);
        }
        t_out[r * N4 + (n1 >> 2u)] = v;
      }
    }
  }
  {
    let r = row0 + 64u + ty * 4u + 2u;
    if (r < params.M) {
      let n0 = col0 + 0u + tx * 4u;
      if (n0 < params.N) {
        var v = c12;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n0], t_bias[n0 + 1u], t_bias[n0 + 2u], t_bias[n0 + 3u]);
        }
        t_out[r * N4 + (n0 >> 2u)] = v;
      }
      let n1 = col0 + 64u + tx * 4u;
      if (n1 < params.N) {
        var v = c13;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n1], t_bias[n1 + 1u], t_bias[n1 + 2u], t_bias[n1 + 3u]);
        }
        t_out[r * N4 + (n1 >> 2u)] = v;
      }
    }
  }
  {
    let r = row0 + 64u + ty * 4u + 3u;
    if (r < params.M) {
      let n0 = col0 + 0u + tx * 4u;
      if (n0 < params.N) {
        var v = c14;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n0], t_bias[n0 + 1u], t_bias[n0 + 2u], t_bias[n0 + 3u]);
        }
        t_out[r * N4 + (n0 >> 2u)] = v;
      }
      let n1 = col0 + 64u + tx * 4u;
      if (n1 < params.N) {
        var v = c15;
        if (params.has_bias != 0u) {
          v = v + vec4<f32>(t_bias[n1], t_bias[n1 + 1u], t_bias[n1 + 2u], t_bias[n1 + 3u]);
        }
        t_out[r * N4 + (n1 >> 2u)] = v;
      }
    }
  }
}
)";

inline constexpr uint32_t kQ4gswGemm2128x128HWorkgroupSizeX = 256;
inline constexpr uint32_t kQ4gswGemm2128x128HWorkgroupSizeY = 1;
inline constexpr uint32_t kQ4gswGemm2128x128HWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

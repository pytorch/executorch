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

// @generated from q4gsw_splitk_reduce.wgsl - DO NOT EDIT.
// wgsl-sha256: 573699bdcc38803018b6b596c465afdceac853e73a4ac35210b5990870675a60
inline constexpr const char* kQ4gswSplitkReduceWGSL = R"(
// Sums the K-slice partials of the split-K steel GEMM: out[i] = sum_s part[s][i] + bias[i % N],
// over [M, N] in vec4s (N % 4 == 0, host-checked). The slice count is ceil(K / k_chunk).
@group(0) @binding(0) var<storage, read_write> t_out: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> t_part: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_bias: array<f32>;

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
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) ngrp: vec3<u32>) {
  let total = (params.M * params.N) >> 2u;
  let splits = (params.K + params.k_chunk - 1u) / params.k_chunk;
  for (var i = gid.x; i < total; i = i + ngrp.x * 256u) {
    var v = t_part[i];
    for (var s = 1u; s < splits; s = s + 1u) {
      v = v + t_part[s * total + i];
    }
    if (params.has_bias != 0u) {
      let c = (i << 2u) % params.N;
      v = v + vec4<f32>(t_bias[c], t_bias[c + 1u], t_bias[c + 2u], t_bias[c + 3u]);
    }
    t_out[i] = v;
  }
}
)";

inline constexpr uint32_t kQ4gswSplitkReduceWorkgroupSizeX = 256;
inline constexpr uint32_t kQ4gswSplitkReduceWorkgroupSizeY = 1;
inline constexpr uint32_t kQ4gswSplitkReduceWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

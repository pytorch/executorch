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

// @generated from bool_reduce.wgsl - DO NOT EDIT.
// wgsl-sha256: d126e459c2dbd075327692a65aaea465a291e38fd84c5438c4c4adf943a78bb4
inline constexpr const char* kBoolReduceWGSL = R"(
struct Params {
  outer_: u32,
  r_: u32,
  inner_: u32,
  float_out: u32,
};

// Byte-packed bool input viewed as u32 words, 4 elements per word.
@group(0) @binding(0) var<storage, read> inp: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

override wg_size: u32 = 64;

fn in_byte(i: u32) -> u32 {
  return (inp[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
}

// Number of true elements of the reduced span [outer, r, inner] for output t.
fn count_true(t: u32, stop_at_first: bool) -> u32 {
  let base = (t / params.inner_) * params.r_ * params.inner_ + t % params.inner_;
  var n: u32 = 0u;
  for (var k: u32 = 0u; k < params.r_; k = k + 1u) {
    if (in_byte(base + k * params.inner_) != 0u) {
      n = n + 1u;
      if (stop_at_first) {
        break;
      }
    }
  }
  return n;
}

// any.dim: one thread per output word packs 4 bool bytes (no write race).
@compute @workgroup_size(wg_size)
fn main_any(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>) {
  let word = gid.x + gid.y * (num_workgroups.x * wg_size);
  let outs = params.outer_ * params.inner_;
  if (word * 4u >= outs) {
    return;
  }
  var packed: u32 = 0u;
  for (var j: u32 = 0u; j < 4u; j = j + 1u) {
    let t = word * 4u + j;
    if (t < outs && count_true(t, true) != 0u) {
      packed = packed | (1u << (j * 8u));
    }
  }
  out[word] = packed;
}

// sum.dim_IntList over bool: the count as int32 (int64 outputs are downcast)
// or as fp32 when the output is float.
@compute @workgroup_size(wg_size)
fn main_sum(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>) {
  let t = gid.x + gid.y * (num_workgroups.x * wg_size);
  if (t >= params.outer_ * params.inner_) {
    return;
  }
  let n = count_true(t, false);
  out[t] = select(n, bitcast<u32>(f32(n)), params.float_out != 0u);
}
)";

inline constexpr uint32_t kBoolReduceWorkgroupSizeX = 64;
inline constexpr uint32_t kBoolReduceWorkgroupSizeY = 1;
inline constexpr uint32_t kBoolReduceWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

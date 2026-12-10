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

// @generated from trig.wgsl - DO NOT EDIT.
// wgsl-sha256: a60449214e001f191048faaf8df019099364ca1fe08a3c978bb23e798e5fa25a
inline constexpr const char* kCosWGSL = R"(
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
  num_elements: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

override wg_size: u32 = 256u;

// sin / cos within ~1e-7 for |x| up to ~1e5 (Cephes sinf/cosf): reduce by
// k * pi/2 with pi/2 split in three so k * C1 is exact, then evaluate a minimax
// polynomial on [-pi/4, pi/4]. The built-ins are only required to be accurate
// to 2^-11 on [-pi, pi], and lose more far outside it (e.g. rotary-embedding
// angles of hundreds of radians).
fn reduce_half_pi(x: f32) -> vec2<f32> {
    let k = round(x * 0.6366197723675814);
    let y = ((x - k * 1.5703125) - k * 4.837512969970703125e-4) -
        k * 7.54978995489188216e-8;
    return vec2<f32>(y, k);
}

fn sin_poly(y: f32) -> f32 {
    let z = y * y;
    return y + y * z * (-1.6666654611e-1 + z * (8.3321608736e-3 +
        z * -1.9515295891e-4));
}

fn cos_poly(y: f32) -> f32 {
    let z = y * y;
    return 1.0 - 0.5 * z + z * z * (4.166664568298827e-2 +
        z * (-1.388731625493765e-3 + z * 2.443315711809948e-5));
}

// Quadrant q of k: sin(x) = [s, c, -s, -c][q], cos(x) = sin(x + pi/2).
fn sin_quadrant(y: f32, q: u32) -> f32 {
    let v = select(sin_poly(y), cos_poly(y), (q & 1u) != 0u);
    return select(v, -v, (q & 2u) != 0u);
}

fn sin_accurate(x: f32) -> f32 {
    let r = reduce_half_pi(x);
    return sin_quadrant(r.x, u32(i32(r.y) & 3));
}

fn cos_accurate(x: f32) -> f32 {
    let r = reduce_half_pi(x);
    return sin_quadrant(r.x, u32((i32(r.y) + 1) & 3));
}

@compute @workgroup_size(wg_size)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>) {
    let idx = gid.x + gid.y * (num_workgroups.x * wg_size);
    if (idx >= params.num_elements) {
        return;
    }
    let x = input[idx];
    output[idx] = cos_accurate(x);
}
)";

inline constexpr uint32_t kCosWorkgroupSizeX = 256;
inline constexpr uint32_t kCosWorkgroupSizeY = 1;
inline constexpr uint32_t kCosWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

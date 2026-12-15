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

// @generated from expand_copy.wgsl - DO NOT EDIT.
// wgsl-sha256: 9dcc22d13370b261ce3bb7ea44777d911e0caf6bdcbb64b5ef89aa8e8af70cec
inline constexpr const char* kExpandCopyWGSL = R"(
// Words are copied as u32 so int32 bits never pass through a float register.
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

struct TensorMeta {
  ndim: u32,
  numel: u32,
  sizes: array<vec4<u32>, 2>,
  strides: array<vec4<u32>, 2>,
}
@group(0) @binding(2) var<uniform> out_meta: TensorMeta;
@group(0) @binding(3) var<uniform> in_meta: TensorMeta;

override wg_size: u32 = 64u;

// out coord -> in element index; size-1 input dims broadcast via clamp.
fn in_index(idx: u32) -> u32 {
    var rem = idx;
    var l: u32 = 0u;
    for (var d: u32 = 0u; d < out_meta.ndim; d = d + 1u) {
        let coord = rem / out_meta.strides[d >> 2u][d & 3u];
        rem = rem % out_meta.strides[d >> 2u][d & 3u];
        l = l + min(coord, in_meta.sizes[d >> 2u][d & 3u] - 1u) * in_meta.strides[d >> 2u][d & 3u];
    }
    return l;
}

// 4-byte elements (fp32 / int32): one thread per element.
@compute @workgroup_size(wg_size, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>) {
    let idx = gid.x + gid.y * (num_workgroups.x * wg_size);
    if (idx >= out_meta.numel) {
        return;
    }
    output[idx] = input[in_index(idx)];
}

// Byte-packed bool: one thread per output word packs 4 bytes (no write race).
@compute @workgroup_size(wg_size, 1, 1)
fn main_bool(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>) {
    let word = gid.x + gid.y * (num_workgroups.x * wg_size);
    if (word * 4u >= out_meta.numel) {
        return;
    }
    var packed: u32 = 0u;
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let i = word * 4u + j;
        if (i < out_meta.numel) {
            let l = in_index(i);
            let b = (input[l >> 2u] >> ((l & 3u) * 8u)) & 0xFFu;
            packed = packed | (b << (j * 8u));
        }
    }
    output[word] = packed;
}
)";

inline constexpr uint32_t kExpandCopyWorkgroupSizeX = 64;
inline constexpr uint32_t kExpandCopyWorkgroupSizeY = 1;
inline constexpr uint32_t kExpandCopyWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

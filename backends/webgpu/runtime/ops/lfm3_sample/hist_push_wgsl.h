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

// @generated from hist_push.wgsl - DO NOT EDIT.
// wgsl-sha256: e1cfc1e0a5398afedc7b017b4874b5b501ba38959c7407fe4cc9ae040d6f215f
inline constexpr const char* kHistPushWGSL = R"(
// lfm3.hist_push, in place on t_hist (the host copies hist into out first when out is not aliased onto it):
// hist = last W of [base, tokens], base = flags[0] > 0.5 ? hist : -1; unchanged if flags[1] > 0.5.
// One workgroup; every value is read before any is written.
@group(0) @binding(0) var<storage, read_write> t_hist: array<f32>;
@group(0) @binding(1) var<storage, read> t_tokens: array<i32>;
@group(0) @binding(2) var<storage, read> t_flags: array<f32>;

struct Params {
  W: u32,
  T: u32,
  _pad0: u32,
  _pad1: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  let frozen = t_flags[1] > 0.5;
  var v: f32 = 0.0;
  if (i < params.W && !frozen) {
    let j = i + params.T;  // index into [base (W), tokens (T)]
    if (j < params.W) {
      v = select(-1.0, t_hist[j], t_flags[0] > 0.5);
    } else {
      v = f32(t_tokens[j - params.W]);
    }
  }
  storageBarrier();
  workgroupBarrier();
  if (i < params.W && !frozen) {
    t_hist[i] = v;
  }
}
)";

inline constexpr uint32_t kHistPushWorkgroupSizeX = 128;
inline constexpr uint32_t kHistPushWorkgroupSizeY = 1;
inline constexpr uint32_t kHistPushWorkgroupSizeZ = 1;

} // namespace executorch::backends::webgpu

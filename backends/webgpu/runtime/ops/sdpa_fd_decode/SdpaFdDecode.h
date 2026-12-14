/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>
#include <executorch/backends/webgpu/runtime/WebGPUUtils.h>

#include <cstdint>
#include <vector>

namespace executorch::backends::webgpu {

// FlashDecoding's lane-owns-D layout covers head dims up to WG_SIZE(64) *
// MAX_D_PER_LANE(2). Decode shapes above this fall through to the materialized
// SDPA path (the FD selection predicate in Sdpa.cpp checks this).
constexpr int64_t kSdpaFdMaxHeadDim = 128;

struct SdpaFdDecodeState {
  uint32_t Hq;
  uint32_t Hkv;
  uint32_t D;
  uint32_t context_len;
  uint32_t g;
  uint32_t num_splits;
  uint32_t split_len;
  float scale;
  utils::WgCount split_grid;
  utils::WgCount reduce_grid;
};

struct SdpaFdDecodeResources {
  WGPUBuffer split_uniform;
  WGPUBuffer reduce_uniform;
  utils::DispatchRange dispatch_range;
  // One dispatch (sdpa_decode_sg: whole cache per query head, no reduce pass)
  // instead of split + reduce; split_uniform is its uniform buffer.
  bool single = false;
};

SdpaFdDecodeState make_sdpa_fd_decode_state(
    WGPUDevice device,
    int64_t Hq,
    int64_t Hkv,
    int64_t D,
    int64_t context_len,
    int64_t g,
    float scale);

// Records split + reduce with retained UBOs, or the single-pass kernel when the
// device has 32-wide subgroups and the caches are fp32 (WEBGPU_SDPA_DECODE=fd
// keeps split + reduce). Route selection is owned by the
// caller so this helper never mutates recorded dispatch counts. `attn_mask`,
// when set, is an fp32 [S, L] additive mask whose row 0 is added to the scores.
SdpaFdDecodeResources record_sdpa_fd_decode_dispatches(
    WebGPUGraph& graph,
    const WebGPUTensor& q,
    const WebGPUTensor& k_cache,
    const WebGPUTensor& v_cache,
    const WebGPUTensor& out,
    const SdpaFdDecodeState& state,
    const WebGPUTensor* attn_mask = nullptr,
    const WebGPUTensor* out_gate = nullptr);

void write_sdpa_fd_decode_uniforms(
    WebGPUGraph& graph,
    const SdpaFdDecodeResources& resources,
    const SdpaFdDecodeState& state);

// Workgroup counts of the recorded decode dispatches, in dispatch order.
std::vector<utils::WgCount> sdpa_fd_decode_grids(
    const SdpaFdDecodeResources& resources,
    const SdpaFdDecodeState& state);

} // namespace executorch::backends::webgpu

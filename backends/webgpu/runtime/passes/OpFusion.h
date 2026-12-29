/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/vulkan/serialization/schema_generated.h>
#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>

#include <unordered_map>
#include <vector>

namespace executorch::backends::webgpu::passes {

// Per-build bookkeeping shared by the fusion patterns.
struct OpFusionState {
  bool initialized = false;
  // Op-argument references per value id (ValueList members included).
  std::unordered_map<int, unsigned> uses;
  // Index of the last op that references each value id.
  std::unordered_map<int, unsigned> last_use;
  // Graph-owned scratch buffers lent to fused outputs whose planned buffer is
  // shared with one of the fused dispatch's inputs; free after `busy_until`.
  struct Scratch {
    WGPUBuffer buffer = nullptr;
    size_t nbytes = 0;
    unsigned busy_until = 0;
  };
  std::vector<Scratch> pool;
  // The rms_norm_add_norm dispatch just emitted (for the next op's GEMV to
  // absorb at M == 1): y = its normed output, h = the residual output.
  struct PendingAddNorm {
    bool valid = false;
    unsigned next_op = 0;
    int x_id = -1;
    int res_id = -1;
    int h_id = -1;
    int y_id = -1;
    int w_post_id = -1;
    int w_next_id = -1;
    WGPUBuffer norm_w = nullptr; // w_post (K) then w_next (K), built on use
    float eps_post = 0.0f;
    float eps_next = 0.0f;
    uint32_t width = 0;
    size_t dispatch = 0;
  };
  PendingAddNorm addnorm;
};

// Build-time fusion of short op sequences into single dispatches. Called for
// each op of the chain before it is built: if the ops starting at chain index
// `i` form a supported pattern, emits the fused dispatch(es) and returns the
// number of ops consumed; returns 0 to build op `i` normally.
// WEBGPU_NO_OP_FUSION=1 disables all patterns; =addnorm,swiglu disables those.
unsigned fuse_op_sequence(
    WebGPUGraph& graph,
    const vkgraph::VkGraph* fb_graph,
    unsigned i,
    OpFusionState& state);

} // namespace executorch::backends::webgpu::passes

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Cooperative-matrix prefill of a causal LLM attention: one dispatch that
// writes tile-packed copies of the K and V caches (sdpa_coopmat_pack_kv) and
// one that computes softmax(scale * Q K^T) V (sdpa_coopmat_prefill), in place
// of the attn-weights, softmax and output dispatches.

#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>

namespace vkcompute {

// Whether this graph's attention can use the kernels at all: device, storage,
// dtype and head_dim. All tensors are known at graph build time.
bool sdpa_coopmat_supported(
    ComputeGraph& graph,
    const ValueRef q,
    const ValueRef k_cache,
    const ValueRef v_cache,
    const ValueRef input_pos_symint,
    const ValueRef out);

// Whether they serve the current step of a supported attention: at least one
// full tile of rows. Decode and very short prompts keep the existing kernels.
bool sdpa_coopmat_serves_step(ComputeGraph* graph, const ValueRef q);

// Adds both nodes. They dispatch nothing for a step that they do not serve.
void add_sdpa_coopmat_nodes(
    ComputeGraph& graph,
    const ValueRef q,
    const ValueRef k_cache,
    const ValueRef v_cache,
    const ValueRef input_pos_symint,
    const float scale_val,
    const ValueRef out);

} // namespace vkcompute

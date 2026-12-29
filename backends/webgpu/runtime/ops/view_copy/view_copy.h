/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace executorch::backends::webgpu {

// Live output dims of a flat copy, computed from the graph's live state.
using FlatCopyDimsFn = std::function<std::vector<int64_t>(const WebGPUGraph&)>;

// Flat copy output[i]=input[i] of any element size; mirrors Vulkan
// add_view_copy_node (View.h). On resize the output takes `out_dims` (the
// input's live dims when empty) and the copy shrinks to the live byte count.
void add_flat_copy(
    WebGPUGraph& graph,
    int in_id,
    int out_id,
    FlatCopyDimsFn out_dims = {});

} // namespace executorch::backends::webgpu

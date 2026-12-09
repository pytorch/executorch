/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>

namespace vkcompute {

// A positive weight_tile_n4 selects the weight panel variants, which read a
// buffer weight packed into panels by prepack_fp_linear_weight with the same
// tile_n4.
void add_linear_tiled_node(
    ComputeGraph& graph,
    const ValueRef input,
    const ValueRef packed_weight,
    const ValueRef packed_bias,
    bool has_bias,
    const ValueRef out,
    int32_t weight_B = 1,
    float alpha = 1.0f,
    float beta = 1.0f,
    int32_t weight_tile_n4 = 0);

} // namespace vkcompute

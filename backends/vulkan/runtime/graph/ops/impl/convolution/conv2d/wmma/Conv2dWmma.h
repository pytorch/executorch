/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/Conv2d.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/wmma/Conv2dWmmaFamily.h>

namespace vkcompute {

// Cooperative-matrix family path of the FP16 conv2d (Conv2dWmmaFamily.h).
// `args` is the argument list of aten.convolution, conv_with_clamp or
// conv2d.with_epilogue and `epilogue` its conv2d_epilogue_from_args().

// Whether `variant` can run the convolution on the graph's device: FP16 input,
// output, constant weight and constant bias (if any), groups 1, batch 1, not
// transposed, channels-packed texture3d input and output, 16-bit storage
// buffers, and conv2d_wmma_variant_fits().
bool conv2d_wmma_variant_usable(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args,
    const Conv2dWmmaVariant& variant);

// Adds the weight, bias and scale prepack nodes and the dispatch node of
// `variant`, which must be usable.
void add_conv2d_wmma_node(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args,
    const Conv2dEpilogue& epilogue,
    const Conv2dWmmaVariant& variant);

// If the device belongs to a family, one of its rules selects a usable variant
// for the convolution's build-time shape and pick_conv2d_winograd_config()
// does not take the convolution, adds the variant's nodes and returns true;
// otherwise adds nothing and returns false, and the caller builds its usual
// nodes.
bool try_add_conv2d_wmma_node(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args,
    const Conv2dEpilogue& epilogue);

} // namespace vkcompute

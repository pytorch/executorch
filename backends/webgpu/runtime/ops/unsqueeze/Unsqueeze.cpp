/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>
#include <executorch/backends/webgpu/runtime/ops/OperatorRegistry.h>
#include <executorch/backends/webgpu/runtime/ops/view_copy/view_copy.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

// unsqueeze_copy = numel-preserving flat copy (Vulkan Unsqueeze.cpp:101-103).
void unsqueeze_copy_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  // args: [self, dim, out]; the live output inserts a 1 at dim.
  const int in_id = args.at(0);
  const int out_id = args.at(args.size() - 1);
  if (graph.get_value_type(args.at(1)) != WebGPUGraph::ValueType::Int) {
    throw std::runtime_error("unsqueeze_copy: dim is not an Int");
  }
  const int64_t out_rank =
      static_cast<int64_t>(graph.get_tensor(out_id).dims.size());
  int64_t dim = graph.get_int(args.at(1));
  if (dim < 0) {
    dim += out_rank;
  }
  if (dim < 0 || dim >= out_rank ||
      graph.get_tensor(in_id).dims.size() + 1 !=
          static_cast<size_t>(out_rank)) {
    throw std::runtime_error("unsqueeze_copy: dim out of range");
  }
  add_flat_copy(graph, in_id, out_id, [in_id, dim](const WebGPUGraph& g) {
    std::vector<int64_t> d = g.cur_dims(in_id);
    d.insert(d.begin() + dim, 1);
    return d;
  });
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(aten.unsqueeze_copy.default, unsqueeze_copy_impl);
}

} // namespace executorch::backends::webgpu

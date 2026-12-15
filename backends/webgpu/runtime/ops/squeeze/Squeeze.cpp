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

// squeeze_copy.dims = numel-preserving flat copy (Vulkan Squeeze.cpp:102-104).
void squeeze_copy_dims_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  // args: [self, dims, out]. The output rank is fixed at export, so the live
  // output drops the dims that were squeezed at build time.
  const int in_id = args.at(0);
  const int out_id = args.at(args.size() - 1);
  const auto& in_dims = graph.get_tensor(in_id).dims;
  std::vector<bool> keep(in_dims.size(), true);
  size_t kept = in_dims.size();
  if (graph.get_value_type(args.at(1)) == WebGPUGraph::ValueType::IntList) {
    const int64_t rank = static_cast<int64_t>(in_dims.size());
    for (int64_t d : graph.get_int_list(args.at(1))) {
      if (d < 0) {
        d += rank;
      }
      if (d >= 0 && d < rank && in_dims[d] == 1 && keep[d]) {
        keep[d] = false;
        kept--;
      }
    }
  }
  if (kept != graph.get_tensor(out_id).dims.size()) {
    throw std::runtime_error("squeeze_copy: output rank mismatch");
  }
  add_flat_copy(graph, in_id, out_id, [in_id, keep](const WebGPUGraph& g) {
    const auto& d = g.cur_dims(in_id);
    std::vector<int64_t> od;
    for (size_t i = 0; i < d.size(); i++) {
      if (keep[i]) {
        od.push_back(d[i]);
      }
    }
    return od;
  });
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(aten.squeeze_copy.dims, squeeze_copy_dims_impl);
}

} // namespace executorch::backends::webgpu

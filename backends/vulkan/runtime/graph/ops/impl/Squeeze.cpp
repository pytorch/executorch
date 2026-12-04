/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/Clone.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Permute.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/View.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/utils/KernelUtils.h>
#include <executorch/backends/vulkan/runtime/graph/ops/utils/ShaderNameUtils.h>

#include <algorithm>

namespace vkcompute {

// The dims squeeze_copy.dims removes, normalized and in descending order.
// They are fixed when the graph is built, as in export: a listed dim is
// squeezed only if its built size is 1. A dynamic dim's built size is its upper
// bound (at least 2), so it is never squeezed, even when it is 1 at runtime.
std::vector<int64_t> get_squeezed_dims(
    ComputeGraph& graph,
    const ValueRef in,
    const ValueRef dims_ref) {
  const int64_t in_dim = graph.dim_of(in);
  const std::vector<int64_t> in_sizes = graph.sizes_of(in);
  std::vector<int64_t> squeezed_dims;
  // A 0-dim tensor has nothing to squeeze; torch accepts dim 0 / -1 for it.
  if (in_dim == 0) {
    return squeezed_dims;
  }
  for (int64_t dim : graph.extract_int_or_symint_list(dims_ref)) {
    if (dim < 0) {
      dim += in_dim;
    }
    if (in_sizes.at(dim) == 1) {
      squeezed_dims.push_back(dim);
    }
  }
  std::sort(squeezed_dims.rbegin(), squeezed_dims.rend());
  return squeezed_dims;
}

void add_squeeze_copy_dims_node(
    ComputeGraph& graph,
    const ValueRef in,
    const ValueRef dims_ref,
    const ValueRef out) {
  const int64_t in_dim = graph.dim_of(in);
  // If no listed dim has size 1 there is nothing to squeeze: just pass input to
  // output via clone.
  //
  // Note that the outermost dim must NOT be excluded here. Routing it to
  // add_clone_node() leaves the output unresized at runtime, because
  // resize_clone_node() only propagates sizes when input and output have the
  // same dim count -- which is never true for a squeeze. Under dynamic shapes
  // the output then keeps its upper-bound extents while consumers read it at
  // the real size, silently producing wrong values. add_permute_node()'s
  // resize function handles the rank-reducing case explicitly.
  const std::vector<int64_t> squeeze_dims =
      get_squeezed_dims(graph, in, dims_ref);
  if (squeeze_dims.size() == 0) {
    add_clone_node(graph, in, out);
  } else {
    std::vector<int64_t> permute_dims(in_dim);
    for (int i = 0; i < in_dim; ++i) {
      permute_dims.at(i) = i;
    }
    for (auto& elem : squeeze_dims) {
      auto it = std::find(permute_dims.begin(), permute_dims.end(), elem);
      VK_CHECK_COND(
          it != permute_dims.end(), "Squeeze dim not found in permute_dims");
      std::rotate(permute_dims.begin(), it, it + 1);
    }

    const ValueRef permute_dims_ref =
        graph.add_scalar_list<int64_t>(std::vector<int64_t>(permute_dims));
    add_permute_node(graph, in, permute_dims_ref, out);
  }
}

void resize_squeeze_node(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& extra_args) {
  const ValueRef out = args.at(0).refs.at(0);
  const ValueRef in = args.at(1).refs.at(0);
  // From get_squeezed_dims(): normalized, descending, chosen at build time.
  const IntListPtr squeezed_dims = graph->get_int_list(extra_args.at(0));

  std::vector<int64_t> out_sizes = graph->sizes_of(in);
  for (const int64_t dim : *squeezed_dims) {
    out_sizes.erase(out_sizes.begin() + dim);
  }
  graph->virtual_resize(out, out_sizes);
}

void squeeze_copy_dims(ComputeGraph& graph, const std::vector<ValueRef>& args) {
  int idx = 0;
  const ValueRef in = args.at(idx++);
  const ValueRef dims = args.at(idx++);
  const ValueRef out = args.at(idx++);

  if (graph.is_buffer_storage(in)) {
    std::vector<ValueRef> resize_args = {
        graph.add_scalar_list<int64_t>(get_squeezed_dims(graph, in, dims))};
    return add_view_copy_node(graph, in, out, resize_args, resize_squeeze_node);
  }
  return add_squeeze_copy_dims_node(graph, in, dims, out);
}

REGISTER_OPERATORS {
  VK_REGISTER_OP(aten.squeeze_copy.dims, squeeze_copy_dims);
}

} // namespace vkcompute

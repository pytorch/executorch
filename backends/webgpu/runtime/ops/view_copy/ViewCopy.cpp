/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>
#include <executorch/backends/webgpu/runtime/WebGPUUtils.h>
#include <executorch/backends/webgpu/runtime/ops/OperatorRegistry.h>
#include <executorch/backends/webgpu/runtime/ops/to_copy/to_copy.h>
#include <executorch/backends/webgpu/runtime/ops/view_copy/view_copy.h>

#include <stdexcept>
#include <vector>

namespace executorch::backends::webgpu {

void add_flat_copy(
    WebGPUGraph& graph,
    int in_id,
    int out_id,
    FlatCopyDimsFn out_dims) {
  // get_tensor doesn't type-check; assert both args are tensors (fail loud).
  if (graph.get_value_type(in_id) != WebGPUGraph::ValueType::Tensor ||
      graph.get_value_type(out_id) != WebGPUGraph::ValueType::Tensor) {
    throw std::runtime_error("flat_copy: in/out arg is not a tensor");
  }

  const auto& in_tensor = graph.get_tensor(in_id);
  const auto& out_tensor = graph.get_tensor(out_id);
  // Contiguous reshape = flat byte copy; mirrors Vulkan view_buffer (no-remap).

  // view preserves numel and dtype; this guard also prevents an OOB copy.
  if (in_tensor.nbytes != out_tensor.nbytes ||
      in_tensor.elem_size != out_tensor.elem_size || in_tensor.elem_size == 0) {
    throw std::runtime_error("flat_copy: input/output size mismatch");
  }
  if (!out_dims && in_tensor.dims.size() != out_tensor.dims.size()) {
    throw std::runtime_error("flat_copy: rank change needs an output shape");
  }

  // Storage buffers are padded to 4 bytes, and CopyBufferToBuffer needs a
  // multiple of 4, so 1- and 2-byte tensors copy their padded byte count.
  auto padded = [](size_t nbytes) { return (nbytes + 3) & ~size_t(3); };

  // Aliased in/out already in place; CopyBufferToBuffer rejects src == dst.
  const bool aliased = in_tensor.buffer == out_tensor.buffer;
  const size_t dispatch_idx = aliased
      ? 0
      : graph.add_buffer_copy(
            in_tensor.buffer, out_tensor.buffer, padded(out_tensor.nbytes));

  const size_t elem_size = in_tensor.elem_size;
  graph.add_tensor_resize_hook(
      in_id,
      [in_id, out_id, out_dims, dispatch_idx, aliased, elem_size, padded](
          WebGPUGraph& g) {
        const std::vector<int64_t> od =
            out_dims ? out_dims(g) : g.cur_dims(in_id);
        if (utils::numel_of(od) != utils::numel_of(g.cur_dims(in_id))) {
          throw std::runtime_error(
              "flat_copy(resize): live output shape changes numel");
        }
        g.set_cur_dims(out_id, od);
        if (!aliased) {
          g.dispatch_at(dispatch_idx).copy_nbytes =
              padded(static_cast<size_t>(utils::numel_of(od)) * elem_size);
        }
      });
}

namespace {

// Live view_copy sizes: the serialized size list with SymInts read live and
// one -1 inferred from the input's live numel.
std::vector<int64_t>
view_out_dims(const WebGPUGraph& g, int in_id, int size_id) {
  std::vector<int64_t> sizes;
  if (g.get_value_type(size_id) == WebGPUGraph::ValueType::IntList) {
    sizes = g.get_int_list(size_id);
  } else {
    for (int id : g.get_value_list(size_id)) {
      sizes.push_back(
          g.get_value_type(id) == WebGPUGraph::ValueType::SymInt
              ? static_cast<int64_t>(g.read_symint(id))
              : g.get_int(id));
    }
  }
  const uint64_t numel = utils::numel_of(g.cur_dims(in_id));
  int64_t known = 1;
  int inferred = -1;
  for (size_t d = 0; d < sizes.size(); d++) {
    if (sizes[d] == -1 && inferred < 0) {
      inferred = static_cast<int>(d);
    } else {
      known *= sizes[d];
    }
  }
  if (inferred >= 0 && known > 0) {
    sizes[inferred] = static_cast<int64_t>(numel) / known;
  }
  return sizes;
}

// view_copy = contiguous reshape = flat copy (mirrors Vulkan view_buffer).
void view_copy_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  // args: [self, size, out]; size is an IntList, or a ValueList when it holds
  // SymInts.
  const int in_id = args.at(0);
  const int size_id = args.at(1);
  const auto size_type = graph.get_value_type(size_id);
  if (size_type != WebGPUGraph::ValueType::IntList &&
      size_type != WebGPUGraph::ValueType::ValueList) {
    throw std::runtime_error("view_copy: size is not an int list");
  }
  add_flat_copy(
      graph,
      in_id,
      args.at(args.size() - 1),
      [in_id, size_id](const WebGPUGraph& g) {
        return view_out_dims(g, in_id, size_id);
      });
  // A size SymInt can change while the input keeps its shape (e.g. [3, 4] then
  // [4, 3] from a flattened [12]); re-run the input's hooks so the view
  // recomputes its output shape after its producer has resized.
  if (size_type == WebGPUGraph::ValueType::ValueList) {
    for (int id : graph.get_value_list(size_id)) {
      if (graph.get_value_type(id) == WebGPUGraph::ValueType::SymInt) {
        graph.add_resize_hook(
            id, [in_id](WebGPUGraph& g) { g.mark_tensor_dirty(in_id); });
      }
    }
  }
}

// clone = flat copy; survives Vulkan RemoveRedundantOpsTransform in Llama 1B.
void clone_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  // args: [self, memory_format?, out]; out = last value-id.
  add_flat_copy(graph, args.at(0), args.at(args.size() - 1));
}

// dim_order copies may change dtype -> convert-aware add_to_copy_node.
void clone_dim_order_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  // args: [self, non_blocking?, dim_order?, out]; out = last value id.
  add_to_copy_node(graph, args.at(0), args.at(args.size() - 1));
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(aten.view_copy.default, view_copy_impl);
  WEBGPU_REGISTER_OP(aten.clone.default, clone_impl);
  WEBGPU_REGISTER_OP(aten.alias_copy.default, clone_impl);
  // dim_order_ops._clone_dim_order.default is owned by DimOrder.cpp
  // (numel-preserving flat copy); do NOT re-register it here (first-wins
  // OperatorRegistry would nondeterministically shadow that impl).
  WEBGPU_REGISTER_OP(
      dim_order_ops._to_dim_order_copy.default, clone_dim_order_impl);
}

} // namespace executorch::backends::webgpu

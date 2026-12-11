/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <deque>

#include <executorch/backends/vulkan/runtime/graph/ops/DynamicDispatchNode.h>
#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Common.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Staging.h>
#include <executorch/backends/vulkan/runtime/graph/ops/utils/ShaderNameUtils.h>

namespace ptn::vulkan {
namespace {

using namespace vkcompute;

void resize_native_rope(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>&) {
  const auto& inputs = args.at(1).refs;
  const auto x = graph->sizes_of(inputs.at(0));
  const auto positions = graph->sizes_of(inputs.at(1));
  const auto frequencies = graph->sizes_of(inputs.at(2));
  VK_CHECK_COND(
      x.size() == 4 && positions.size() == 2 && frequencies.size() == 1);
  VK_CHECK_COND(positions[0] == 1 || positions[0] == x[0]);
  VK_CHECK_COND(positions[1] == x[2] && frequencies[0] <= x[3] / 2);
  graph->virtual_resize(args.at(0).refs.at(0), x);
}

void native_rope(ComputeGraph& graph, const std::vector<ValueRef>& args) {
  const ValueRef out = args.at(5);
  const auto is_float = [](vkapi::ScalarType dtype) {
    return dtype == vkapi::kFloat || dtype == vkapi::kHalf;
  };
  const auto dtype = graph.original_dtype_of(args.at(0));
  VK_CHECK_COND(is_float(dtype) && dtype == graph.original_dtype_of(out));
  VK_CHECK_COND(graph.dtype_of(args.at(1)) == vkapi::kInt);
  VK_CHECK_COND(is_float(graph.dtype_of(args.at(2))));
  const int32_t interleaved = graph.extract_scalar<bool>(args.at(3));
  const float scale = graph.extract_scalar<float>(args.at(4));

  std::deque<TmpTensor> scratch;
  const auto tmp_buffer = [&](ValueRef value) -> ValueRef {
    return scratch.emplace_back(
        &graph,
        graph.sizes_of(value),
        graph.dtype_of(value),
        utils::kBuffer,
        utils::kWidthPacked);
  };
  const auto buffer_input = [&](ValueRef value) -> ValueRef {
    if (graph.val_is_tref(value)) {
      return prepack_standard(
          graph, value, utils::kBuffer, utils::kWidthPacked);
    }
    if (graph.is_buffer_storage(value)) {
      return value;
    }
    const ValueRef buffer = tmp_buffer(value);
    VK_GET_OP_FN("aten.clone.default")
    (graph, {value, graph.add_none(), buffer});
    return buffer;
  };
  const ValueRef x = buffer_input(args.at(0));
  const ValueRef positions = buffer_input(args.at(1));
  const ValueRef frequencies = buffer_input(args.at(2));
  const ValueRef out_buffer =
      graph.is_buffer_storage(out) ? out : tmp_buffer(out);
  std::string kernel_name = "native_rope";
  for (const ValueRef input : {x, positions, frequencies}) {
    add_dtype_suffix(kernel_name, graph.dtype_of(input));
  }
  const std::vector<ArgGroup> bindings = {
      {out_buffer, vkapi::kWrite}, {{x, positions, frequencies}, vkapi::kRead}};
  resize_native_rope(&graph, bindings, {});
  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      VK_KERNEL_FROM_STR(kernel_name),
      default_pick_gwg,
      default_pick_lwg,
      bindings,
      {graph.meta_ubo(out_buffer),
       graph.meta_ubo(x),
       graph.meta_ubo(positions),
       graph.meta_ubo(frequencies)},
      {PushConstantDataInfo(&scale, sizeof(scale))},
      {interleaved},
      {},
      resize_native_rope));
  if (out_buffer != out) {
    VK_GET_OP_FN("aten.clone.default")
    (graph, {out_buffer, graph.add_none(), out});
  }
}

REGISTER_OPERATORS {
  VK_REGISTER_OP(native.rope.default, native_rope);
}

} // namespace
} // namespace ptn::vulkan

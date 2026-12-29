// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/vulkan/passes/InsertPrepack.h>

#include <algorithm>
#include <array>
#include <string_view>
#include <vector>

#include <executorch/backends/native/runtime/graph/Argument.h>
#include <executorch/backends/native/runtime/graph/Node.h>
#include <executorch/backends/native/runtime/graph/utils/GraphUtils.h>

namespace ptn::vulkan {

bool uses_unary_kernel(std::string_view key) {
  constexpr std::array<std::string_view, 25> kOps{
      "aten.abs.default",         "aten.bitwise_not.default",
      "aten.clamp.default",       "aten.cos.default",
      "aten.elu.default",         "aten.exp.default",
      "aten.gelu.default",        "aten.hardshrink.default",
      "aten.hardsigmoid.default", "aten.hardswish.default",
      "aten.hardtanh.default",    "aten.leaky_relu.default",
      "aten.log10.default",       "aten.logical_not.default",
      "aten.neg.default",         "aten.relu.default",
      "aten.relu6.default",       "aten.round.default",
      "aten.rsqrt.default",       "aten.sigmoid.default",
      "aten.silu.default",        "aten.sin.default",
      "aten.sqrt.default",        "aten.tan.default",
      "aten.tanh.default"};
  return std::ranges::find(kOps, key) != kOps.end();
}

namespace {

bool needs_prepack(const Graph& graph, const Node& node, ValueId constant_id) {
  if (!node.is_call()) {
    return false;
  }
  constexpr std::string_view kPrefix = "torch.ops.";
  std::string_view key = node.target;
  if (key.starts_with(kPrefix)) {
    key.remove_prefix(kPrefix.size());
  }
  if (key == "native.rope.default") {
    return true;
  }
  constexpr std::array<std::string_view, 11> kOps{
      "aten._to_copy.default",
      "aten.add.Tensor",
      "aten.cat.default",
      "aten.clone.default",
      "aten.index.Tensor",
      "aten.mul.Tensor",
      "aten.repeat.default",
      "aten.slice_copy.Tensor",
      "aten.view_copy.default",
      "aten.where.self",
      "et_vk.sdpa.default",
  };
  // ET-VK builds tensor views over device tensors.
  return std::ranges::find(kOps, key) != kOps.end() || uses_unary_kernel(key) ||
      std::ranges::any_of(node.output_value_ids(), [&](ValueId output) {
           return graph.value(output).alias_id == constant_id;
         });
}

Node make_prepack_node(ValueId input, ValueId output, const std::string& name) {
  return Node{
      .name = name,
      .target = "torch.ops.et_vk.prepack.default",
      .inputs = {{.name = "self", .arg = TensorArg{input}}},
      .outputs = {{.value_id = output}},
  };
}

} // namespace

// cppcheck-suppress unusedFunction
size_t insert_prepack_nodes(Method& method) {
  Graph& graph = method.graph;
  size_t count = 0;
  for (const DataBinding& binding : method.data_bindings) {
    if (!binding.has_data || binding.mutated || !valid(binding.value_id)) {
      continue;
    }

    const Value& source = graph.value(binding.value_id);
    if (!source.is_tensor()) {
      continue;
    }
    std::vector<NodeId> consumers;
    for (const NodeId consumer_id : source.consumer_ids) {
      if (needs_prepack(graph, graph.node(consumer_id), binding.value_id)) {
        consumers.push_back(consumer_id);
      }
    }
    if (consumers.empty()) {
      continue;
    }

    const std::string source_name = source.name;
    Value prepacked(source_name + "_vulkan_prepacked", source.tensor_meta());
    prepacked.role = ValueRole::ConstantTensor;
    const ValueId prepacked_id = graph.append_value(std::move(prepacked));
    graph.insert_node_before(
        consumers.front(),
        make_prepack_node(
            binding.value_id, prepacked_id, source_name + "_vulkan_prepack"));
    for (const NodeId consumer_id : consumers) {
      graph.replace_input(consumer_id, binding.value_id, prepacked_id);
    }
    ++count;
  }
  if (count > 0) {
    stable_topological_sort(graph);
    validate_graph(graph);
  }
  return count;
}

} // namespace ptn::vulkan

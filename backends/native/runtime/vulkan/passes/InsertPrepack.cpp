// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/vulkan/passes/InsertPrepack.h>

#include <algorithm>
#include <iterator>
#include <string_view>
#include <vector>

#include <executorch/backends/native/runtime/graph/Argument.h>
#include <executorch/backends/native/runtime/graph/Node.h>
#include <executorch/backends/native/runtime/graph/utils/GraphUtils.h>

namespace ptn::vulkan {

namespace {

bool needs_prepack(const Node& node, ValueId constant_id) {
  if (!node.is_call()) {
    return false;
  }
  constexpr std::string_view kPrefix = "torch.ops.";
  std::string_view key = node.target;
  if (key.starts_with(kPrefix)) {
    key.remove_prefix(kPrefix.size());
  }
  if (key == "et_vk.prepack.default") {
    return false;
  }

  // Mirror handles_own_prepacking in the Vulkan delegate registry.
  constexpr std::string_view kSelfPrepackingOps[] = {
      "aten._native_batch_norm_legit.no_stats",
      "aten._native_batch_norm_legit_no_training.default",
      "aten._weight_int8pack_mm.default",
      "aten.addmm.default",
      "aten.bmm.default",
      "aten.convolution.default",
      "aten.embedding.default",
      "aten.linear.default",
      "aten.mm.default",
      "aten.native_group_norm.default",
      "aten.native_layer_norm.default",
      "et_vk.conv2d.with_epilogue",
      "et_vk.conv_with_clamp.default",
      "et_vk.embedding_q4gsw.default",
      "et_vk.linear_dW.default",
      "et_vk.linear_dq8ca_q4gsw.default",
      "et_vk.linear_q4gsw.default",
      "et_vk.linear_q4gsw_backward.default",
      "et_vk.linear_q8ta_q8csw.default",
      "et_vk.linear_qcs4w.default",
      "et_vk.q8ta_conv2d.default",
      "et_vk.q8ta_conv2d_dw.default",
      "et_vk.q8ta_conv2d_pw.default",
      "et_vk.q8ta_conv2d_transposed.default",
      "et_vk.q8ta_linear.default",
      "et_vk.q8ta_linear_gemv.default",
      "et_vk.rms_norm.default",
      "llama.sdpa_with_kv_cache.default",
      "quantized_decomposed.embedding_4bit.dtype",
  };
  if (std::ranges::find(kSelfPrepackingOps, key) ==
      std::end(kSelfPrepackingOps)) {
    return true;
  }

  // Even self-prepacking kernels expect the activation or indices on device.
  size_t primary = 0;
  if (key == "aten.embedding.default") {
    primary = 1;
  } else if (key == "et_vk.embedding_q4gsw.default") {
    primary = 3;
  }
  return primary < node.inputs.size() &&
      node.inputs[primary].arg.kind() == ArgKind::Tensor &&
      node.inputs[primary].arg.as_tensor().id == constant_id;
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
      if (needs_prepack(graph.node(consumer_id), binding.value_id)) {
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

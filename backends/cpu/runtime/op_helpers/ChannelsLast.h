// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <executorch/backends/cpu/runtime/KernelProvider.h>

#include <algorithm>
#include <optional>
#include <vector>

namespace executorch::backends::cpu {

/// Adapts FP32 channels-last convolution and pooling to ATen argument order.
/// Returns nullopt for unsupported targets, qparams, operand metadata or arity.
/// Activations, weights and outputs keep their tensor IDs and channels-last
/// graph shapes. The optional bias is one-dimensional. Providers validate the
/// remaining operator-specific attributes.
inline std::optional<Kernel> fp32_channels_last(
    const Kernel& node,
    const ptn::Graph& graph) {
  const char* target;
  size_t tensors = 1, attributes = 6, outputs = 1;
  if (node.target ==
      "torch.ops.fused_quant.convolution_channels_last.default") {
    target = "torch.ops.aten.convolution.default";
    tensors = 3;
  } else if (
      node.target == "torch.ops.fused_quant.avg_pool2d_channels_last.default") {
    target = "torch.ops.aten.avg_pool2d.default";
  } else if (
      node.target ==
      "torch.ops.fused_quant.max_pool2d_with_indices_channels_last.default") {
    target = "torch.ops.aten.max_pool2d_with_indices.default";
    attributes = 5;
    outputs = 2;
  } else {
    return std::nullopt;
  }
  const auto params_end = tensors + 5 * (tensors + 1);
  if (node.inputs.size() != params_end + attributes ||
      node.outputs.size() != outputs ||
      std::any_of(
          node.inputs.begin(), node.inputs.end(), [](const auto& input) {
            return input.mutated;
          })) {
    return std::nullopt;
  }
  for (size_t i = tensors; i < params_end; i += 5) {
    const auto arg = [&](size_t offset) -> const ptn::Argument& {
      return node.inputs[i + offset].arg;
    };
    if (arg(0).kind() != ptn::ArgKind::None ||
        arg(1).kind() != ptn::ArgKind::None ||
        arg(2).kind() != ptn::ArgKind::ScalarType) {
      return std::nullopt;
    }
    for (size_t offset : {3, 4}) {
      if (arg(offset).kind() != ptn::ArgKind::Int ||
          arg(offset).as_int().id != ptn::kInvalid) {
        return std::nullopt;
      }
    }
  }
  size_t rank = 4;
  if (tensors == 3) {
    const auto& stride = node.inputs[params_end].arg;
    const auto& transposed = node.inputs[params_end + 3].arg;
    if (stride.kind() != ptn::ArgKind::IntList ||
        transposed.kind() != ptn::ArgKind::Bool ||
        transposed.as_bool().id != ptn::kInvalid) {
      return std::nullopt;
    }
    rank = 2 + stride.as_int_list().values.size();
    if (rank < 3 || rank > 5) {
      return std::nullopt;
    }
  }
  const auto valid = [&](ptn::ValueId id, ptn::ScalarType dtype, size_t rank) {
    if (id >= graph.values.size() || !graph.value(id).is_tensor()) {
      return false;
    }
    const auto& value = graph.value(id);
    const auto& meta = value.tensor_meta();
    return meta.dtype == dtype && !meta.quant && meta.sizes.size() == rank &&
        tensor_bytes(value).ok();
  };
  for (size_t i = 0; i < tensors; ++i) {
    const auto& arg = node.inputs[i].arg;
    if (i == 2 && arg.kind() == ptn::ArgKind::None) {
      continue;
    }
    if (arg.kind() != ptn::ArgKind::Tensor ||
        !valid(arg.as_tensor().id, ptn::ScalarType::Float, i == 2 ? 1 : rank)) {
      return std::nullopt;
    }
  }
  for (size_t i = 0; i < outputs; ++i) {
    const auto& output = node.outputs[i];
    if (output.kind != ptn::OutputValueKind::Tensor ||
        !valid(
            output.value_id,
            i == 0 ? ptn::ScalarType::Float : ptn::ScalarType::Long,
            rank)) {
      return std::nullopt;
    }
  }
  Kernel result = node;
  result.target = target;
  result.inputs.erase(
      result.inputs.begin() + tensors, result.inputs.begin() + params_end);
  return result;
}

/// Move the channel axis between position 1 and the last position.
template <typename T>
inline void move_channel_axis(std::vector<T>& dims, bool to_channels_first) {
  if (dims.size() < 3) {
    return;
  }
  std::rotate(
      dims.begin() + 1,
      to_channels_first ? dims.end() - 1 : dims.begin() + 2,
      dims.end());
}

inline std::vector<int64_t> channels_first_sizes(
    const ptn::Value& value,
    bool channels_last) {
  auto sizes = value.tensor_meta().sizes;
  if (channels_last) {
    move_channel_axis(sizes, true);
  }
  return sizes;
}

} // namespace executorch::backends::cpu

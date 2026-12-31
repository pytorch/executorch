// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/vulkan/VulkanEngineExecutable.h>

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/backends/native/runtime/graph/Argument.h>
#include <executorch/backends/native/runtime/graph/Graph.h>
#include <executorch/backends/native/runtime/graph/Ids.h>
#include <executorch/backends/native/runtime/graph/MemoryPlanning.h>
#include <executorch/backends/native/runtime/graph/Node.h>
#include <executorch/backends/native/runtime/graph/Scalar.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/backends/native/runtime/graph/TensorMeta.h>
#include <executorch/backends/native/runtime/graph/Value.h>
#include <executorch/backends/native/runtime/graph/utils/Aliases.h>
#include <executorch/backends/native/runtime/graph/utils/GraphUtils.h>
#include <executorch/backends/native/runtime/utils/ReferenceGgufQuant.h>
#include <executorch/backends/native/runtime/vulkan/VulkanConstantMaterializationTracker.h>
#include <executorch/backends/native/runtime/vulkan/passes/FlattenLinearBatch.h>
#include <executorch/backends/native/runtime/vulkan/passes/FuseQuantizedEmbedding.h>
#include <executorch/backends/native/runtime/vulkan/passes/FuseQuantizedLinear.h>
#include <executorch/backends/native/runtime/vulkan/passes/InsertPrepack.h>
#include <executorch/backends/native/runtime/vulkan/passes/LowerHFAttention.h>
#include <executorch/backends/native/runtime/vulkan/passes/LowerRMSNorm.h>
#include <executorch/backends/native/runtime/vulkan/passes/LowerSDPA.h>
#include <executorch/backends/native/runtime/vulkan/passes/MaterializeViewCopies.h>
#include <executorch/backends/native/runtime/vulkan/passes/NormalizeDims.h>
#include <executorch/backends/native/runtime/vulkan/passes/UseReferenceGgufQuant.h>
#include <executorch/runtime/core/freeable_buffer.h>

#include <executorch/backends/vulkan/runtime/api/api.h>
#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Staging.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/unary/UnaryOp.h>

namespace ptn {
namespace {

using vkcompute::ComputeGraph;
using vkcompute::GraphConfig;
using VkRef = vkcompute::ValueRef;
constexpr VkRef kNoOutputStaging = -1;
namespace vkapi = vkcompute::vkapi;
namespace utils = vkcompute::utils;

void release_owned_bytes(void* context, void*, size_t) {
  delete static_cast<std::shared_ptr<OwnedBytes>*>(context);
}

// Prepack reads constants through typed pointers, so the package's bytes are
// used in place only when aligned to the element size.
std::optional<OwnedBytes> load_constant(
    const Package& package,
    const ConstantInfo& info) {
  std::optional<OwnedBytes> view = package.view_constant(info.owner);
  if (view &&
      reinterpret_cast<uintptr_t>(view->span().data()) %
              element_size(info.dtype) ==
          0) {
    return view;
  }
  return package.acquire_constant(info.owner);
}

// Native ScalarType -> ET-VK vkapi::ScalarType. The ids are pinned to the same
// ExecuTorch base, but map explicitly so an unsupported dtype fails by name
// instead of being reinterpreted at another width.
vkapi::ScalarType to_vk_dtype(ScalarType t) {
  switch (t) {
    case ScalarType::Float:
      return vkapi::kFloat;
    case ScalarType::Half:
      return vkapi::kHalf;
    case ScalarType::Double:
      return vkapi::kDouble;
    case ScalarType::Int:
      return vkapi::kInt;
    case ScalarType::Long:
      return vkapi::kLong;
    case ScalarType::Char:
      return vkapi::kChar;
    case ScalarType::Byte:
      return vkapi::kByte;
    case ScalarType::Bool:
      return vkapi::kBool;
    case ScalarType::Short:
    case ScalarType::BFloat16:
    case ScalarType::UInt16:
    case ScalarType::UInt32:
    case ScalarType::UInt64:
      break;
  }
  throw std::runtime_error(
      std::string("vulkan: unsupported dtype ") + scalar_type_name(t));
}

ScalarType device_dtype(ScalarType dtype) {
  return dtype == ScalarType::Long ? ScalarType::Int : dtype;
}

size_t logical_numel(const TensorMeta& meta) {
  const int64_t numel = meta.numel();
  if (static_cast<uint64_t>(numel) > std::numeric_limits<size_t>::max()) {
    throw std::runtime_error("vulkan: tensor element count overflows");
  }
  return static_cast<size_t>(numel);
}

size_t logical_numel(const std::vector<int64_t>& sizes) {
  TensorMeta meta;
  meta.sizes = sizes;
  return logical_numel(meta);
}

size_t logical_nbytes(const TensorMeta& meta) {
  const size_t element_bytes = element_size(meta.dtype);
  if (element_bytes == 0) {
    throw std::runtime_error("vulkan: tensor dtype has zero element size");
  }
  const size_t numel = logical_numel(meta);
  if (numel > std::numeric_limits<size_t>::max() / element_bytes) {
    throw std::runtime_error("vulkan: tensor byte size overflows");
  }
  return numel * element_bytes;
}

// In-place unary ops and the functional ET-VK kernels they run as.
constexpr std::array<std::pair<std::string_view, std::string_view>, 3>
    kInPlaceKernels{{
        {"aten.gelu_.default", "aten.gelu.default"},
        {"aten.relu_.default", "aten.relu.default"},
        {"aten.sigmoid_.default", "aten.sigmoid.default"},
    }};

const std::pair<std::string_view, std::string_view>* in_place_kernel(
    std::string_view key) {
  const auto it = std::ranges::find_if(
      kInPlaceKernels, [&](const auto& entry) { return entry.first == key; });
  return it == kInPlaceKernels.end() ? nullptr : &*it;
}

// ET-VK operator-registry key for a native fx target: strips the leading
// "torch.ops." namespace (torch.ops.aten.add.Tensor -> aten.add.Tensor) and
// renames targets whose ET-VK kernel is registered under another key.
std::string registry_key(const std::string& target) {
  constexpr std::string_view kPrefix = "torch.ops.";
  std::string key =
      target.starts_with(kPrefix) ? target.substr(kPrefix.size()) : target;
  if (const auto* in_place = in_place_kernel(key)) {
    key = std::string(in_place->second);
  } else if (key == "llama.update_cache.default") {
    key = "update_cache.default";
  } else if (key == "aten.sym_size.int") {
    key = "sym_size.int";
  } else {
    constexpr std::array<std::string_view, 4> kSymbolicOps{
        "add", "floordiv", "mul", "sub"};
    constexpr std::string_view kOperatorPrefix = "_operator.";
    if (key.starts_with(kOperatorPrefix)) {
      const std::string_view candidate =
          std::string_view(key).substr(kOperatorPrefix.size());
      if (std::ranges::find(kSymbolicOps, candidate) != kSymbolicOps.end()) {
        key = candidate;
      }
    }
  }
  return key;
}

// In-place targets that registry_key maps to a functional ET-VK kernel.
bool is_functional_in_place(const std::string& target) {
  constexpr std::string_view kPrefix = "torch.ops.";
  const std::string_view key = target.starts_with(kPrefix)
      ? std::string_view(target).substr(kPrefix.size())
      : std::string_view(target);
  return in_place_kernel(key) != nullptr;
}

// Ops whose ET-VK implementations require width-packed operands. This list
// seeds layout assignment; propagation below determines the final layouts.
bool is_width_packed_op(std::string_view key) {
  constexpr std::array<std::string_view, 13> kOps{
      "aten.linear.default",
      "aten.addmm.default",
      "aten.mm.default",
      "aten.bmm.default",
      "et_vk.apply_rotary_emb_hf.default",
      "et_vk.embedding_q4gsw.default",
      "et_vk.linear_dq8ca_q4gsw.default",
      "et_vk.linear_q4gsw.default",
      "et_vk.rms_norm.default",
      "et_vk.sdpa.default",
      "llama.custom_sdpa.default",
      "update_cache.default",
      "torchao.choose_qparams_affine.default"};
  return std::ranges::find(kOps, key) != kOps.end();
}

// Ops whose activation inputs are converted to the storage of their output.
bool converts_activation_storage(std::string_view key) {
  return key == "aten.addmm.default" || key == "aten.bmm.default" ||
      key == "aten.linear.default" || key == "aten.mm.default" ||
      key == "et_vk.linear_dq8ca_q4gsw.default" ||
      key == "et_vk.linear_q4gsw.default" ||
      key == "et_vk.apply_rotary_emb_hf.default" ||
      key == "llama.custom_sdpa.default";
}

// Which inputs of a converts_activation_storage op take its output storage.
// Only activation tensors are converted: dispatch leaves constants, such as the
// rotary cos and sin tables, in their own storage.
bool is_activation_input(std::string_view key, std::string_view input) {
  if (key == "et_vk.apply_rotary_emb_hf.default") {
    return true;
  }
  if (key == "llama.custom_sdpa.default") {
    return input == "query";
  }
  if (key == "aten.addmm.default" || key == "aten.bmm.default" ||
      key == "aten.mm.default") {
    return input == "mat1" || input == "mat2" || input == "self";
  }
  return input == "input";
}

// Ops whose ET-VK kernels bind every tensor input, constants and state
// included, in the output's storage, so dispatch converts any input whose
// storage differs. TensorList entries also take the output's layout. When
// consumers agree, constants in those lists are prepacked in the output's
// storage and layout. The binary ops all run through add_binary_op_node, which
// also prepacks tensor references like its output.
bool binds_output_storage(std::string_view key) {
  constexpr std::array<std::string_view, 21> kOps{
      "aten.add.Tensor",          "aten.bitwise_and.Tensor",
      "aten.bitwise_or.Tensor",   "aten.cat.default",
      "aten.div.Tensor",          "aten.div.Tensor_mode",
      "aten.eq.Tensor",           "aten.ge.Tensor",
      "aten.gt.Tensor",           "aten.le.Tensor",
      "aten.logical_and.default", "aten.logical_or.default",
      "aten.lt.Tensor",           "aten.minimum.default",
      "aten.mul.Tensor",          "aten.pow.Tensor_Tensor",
      "aten.sub.Tensor",          "aten.view_copy.default",
      "aten.where.self",          "et_vk.sdpa.default",
      "et_vk.swiglu.default"};
  return std::ranges::find(kOps, key) != kOps.end();
}

// Ops whose ET-VK kernels read `self` in the output's layout and storage, which
// later layout steps can leave unlike the input's.
bool reads_self_as_output(std::string_view key) {
  return key == "aten.constant_pad_nd.default" ||
      key == "aten.permute_copy.default" || key == "aten.repeat.default" ||
      key == "aten.select_copy.int" || key == "aten.slice_copy.Tensor" ||
      vkcompute::uses_unary_kernel(key);
}

// Texture texels address [C * N, H, W] with W or H packed, and
// [ceil(C / 4) * N, H, W] with C packed. A reshape that keeps W, H and C * N,
// and also C when C is packed, reads the same texels as its source.
bool remaps_texels(
    const std::vector<int64_t>& sizes,
    const std::vector<int64_t>& source_sizes,
    utils::GPUMemoryLayout layout) {
  const auto extents = [layout](const std::vector<int64_t>& s) {
    std::array<int64_t, 4> whcn{1, 1, 1, 1};
    for (size_t i = 0; i < s.size(); ++i) {
      whcn[std::min<size_t>(i, 3)] *= s[s.size() - 1 - i];
    }
    if (layout != utils::kChannelsPacked) {
      whcn[2] *= std::exchange(whcn[3], 1);
    }
    return whcn;
  };
  return extents(sizes) != extents(source_sizes);
}

size_t dynamic_dims(const TensorMeta& meta) {
  size_t count = 0;
  for (size_t i = 0; i < meta.lower_bounds.size(); ++i) {
    count += meta.lower_bounds[i] != meta.sizes[i];
  }
  return count;
}

// Ops that read an input in a packing other than their output's: copies that
// convert it, ops whose dispatch repacks their own inputs, and fused ops with
// layouts of their own.
bool reads_any_input_layout(std::string_view key) {
  constexpr std::array<std::string_view, 10> kOps{
      "aten.clone.default",
      "aten.view_copy.default",
      "aten.convolution.default",
      "aten.embedding.default",
      "aten.index.Tensor",
      "aten.constant_pad_nd.default",
      "llama.custom_sdpa.default",
      "native.rope.default",
      "update_cache.default",
      "et_vk.prepack.default",
  };
  return key.starts_with("et_vk.") ||
      std::ranges::find(kOps, key) != kOps.end();
}

bool matches_input_layout_to_output(std::string_view key) {
  return !is_width_packed_op(key) && !reads_any_input_layout(key) &&
      !reads_self_as_output(key);
}

const TensorListArg* tensor_list_using_output_layout(
    std::string_view key,
    const Argument& arg) {
  return arg.kind() == ArgKind::TensorList &&
          (binds_output_storage(key) || matches_input_layout_to_output(key))
      ? &arg.as_tensor_list()
      : nullptr;
}

bool preserves_packed_layout(std::string_view key) {
  constexpr std::array<std::string_view, 8> kOps{
      "aten._to_copy.default",
      "aten.add.Tensor",
      "aten.constant_pad_nd.default",
      "aten.mul.Tensor",
      "aten.native_layer_norm.default",
      "aten.sigmoid.default",
      "aten.silu.default",
      "aten.sub.Tensor"};
  return std::ranges::find(kOps, key) != kOps.end();
}

constexpr std::array<std::string_view, 4> kReduceOps{
    "aten.amax.default",
    "aten.amin.default",
    "aten.mean.dim",
    "aten.sum.dim_IntList",
};

struct Reduce2dLayoutConstraint {
  ValueId input_id;
  std::array<bool, 3> allowed_packed_dims;
};

std::optional<Reduce2dLayoutConstraint> reduce2d_layout_constraint(
    const Graph& graph,
    const Node& node) {
  if (std::ranges::find(kReduceOps, registry_key(node.target)) ==
      kReduceOps.end()) {
    return std::nullopt;
  }

  const auto input = std::ranges::find_if(node.inputs, [](const auto& arg) {
    return arg.name == "self" && arg.arg.kind() == ArgKind::Tensor;
  });
  const auto dims = std::ranges::find_if(node.inputs, [](const auto& arg) {
    return arg.name == "dim" && arg.arg.kind() == ArgKind::IntList;
  });
  if (input == node.inputs.end() || dims == node.inputs.end() ||
      dims->arg.as_int_list().values.size() != 2) {
    return std::nullopt;
  }
  if (!dims->arg.as_int_list().ids.empty()) {
    throw std::runtime_error(
        "vulkan: symbolic dimensions are not supported for 2D reductions");
  }

  const ValueId input_id = input->arg.as_tensor().id;
  const int64_t ndim =
      static_cast<int64_t>(graph.value(input_id).tensor_meta().ndim());
  std::array<bool, 3> allowed{true, true, true};
  for (int64_t dim : dims->arg.as_int_list().values) {
    dim = dim < 0 ? dim + ndim : dim;
    if (dim < 0 || dim >= ndim) {
      throw std::runtime_error("vulkan: reduction dimension is out of range");
    }
    const int64_t whcn_dim = ndim - 1 - dim;
    if (whcn_dim < static_cast<int64_t>(allowed.size())) {
      allowed[static_cast<size_t>(whcn_dim)] = false;
    }
  }
  return Reduce2dLayoutConstraint{input_id, allowed};
}

int32_t packed_dim(utils::GPUMemoryLayout layout) {
  if (layout == utils::kWidthPacked) {
    return 0;
  }
  if (layout == utils::kHeightPacked) {
    return 1;
  }
  if (layout == utils::kChannelsPacked) {
    return 2;
  }
  throw std::runtime_error("vulkan: unsupported packed layout");
}

utils::GPUMemoryLayout layout_for_packed_dim(int32_t dim) {
  constexpr std::array<utils::GPUMemoryLayout, 3> kLayouts{
      utils::kWidthPacked,
      utils::kHeightPacked,
      utils::kChannelsPacked,
  };
  return kLayouts.at(static_cast<size_t>(dim));
}

bool exceeds_texture_limit(
    const TensorMeta& meta,
    utils::GPUMemoryLayout layout,
    uint32_t limit) {
  if (meta.sizes.size() > 4) {
    return true;
  }
  std::array<uint64_t, 4> sizes{1, 1, 1, 1};
  std::copy(
      meta.sizes.begin(), meta.sizes.end(), sizes.end() - meta.sizes.size());
  if (layout == utils::kWidthPacked) {
    sizes[3] = (sizes[3] + 3) / 4;
  } else if (layout == utils::kHeightPacked) {
    sizes[2] = (sizes[2] + 3) / 4;
  } else if (layout == utils::kChannelsPacked) {
    sizes[1] = (sizes[1] + 3) / 4;
  }
  return sizes[3] > limit || sizes[2] > limit || sizes[0] * sizes[1] > limit;
}

// Load-time fusions leave the values they replace behind with no producer and
// no consumers.
bool is_active(const Value& value) {
  return valid(value.producer_id) || !value.consumer_ids.empty() ||
      value.role == ValueRole::Buffer;
}

bool requires_bias_tensor(std::string_view key) {
  return key == "aten.linear.default" || key == "aten.convolution.default";
}

bool is_metadata_only_view(std::string_view key) {
  constexpr std::array<std::string_view, 7> kOps{
      "aten.alias.default",
      "aten.permute.default",
      "aten.select.int",
      "aten.squeeze.dim",
      "aten.squeeze.dims",
      "aten.transpose.int",
      "aten.unsqueeze.default",
  };
  return key == "aten.view.default" ||
      std::ranges::find(kOps, key) != kOps.end();
}

bool same_element_order(const TensorMeta& a, const TensorMeta& b) {
  return a.dim_order_hint == b.dim_order_hint ||
      (a.is_contiguous() && b.is_contiguous());
}

bool same_static_indexing(const TensorMeta& view, const TensorMeta& source) {
  return view.lower_bounds.empty() && source.lower_bounds.empty() &&
      view.sizes == source.sizes && same_element_order(view, source);
}

void resize_to_input_sizes(
    ComputeGraph* graph,
    const std::vector<vkcompute::ArgGroup>& /*args*/,
    const std::vector<VkRef>& resize_args) {
  graph->virtual_resize(resize_args.at(0), graph->sizes_of(resize_args.at(1)));
}

// View shapes must be validated and updated whenever their source resizes.
void resize_view(
    ComputeGraph* graph,
    const std::vector<vkcompute::ArgGroup>& /*args*/,
    const std::vector<VkRef>& resize_args) {
  const int64_t numel =
      utils::multiply_integers(graph->sizes_of(resize_args.at(1)));
  std::vector<int64_t> sizes =
      graph->extract_int_or_symint_list(resize_args.at(2));
  int64_t known_numel = 1;
  auto inferred = sizes.end();
  for (auto it = sizes.begin(); it != sizes.end(); ++it) {
    if (*it == -1 && inferred == sizes.end()) {
      inferred = it;
    } else if (
        *it < 0 || __builtin_mul_overflow(known_numel, *it, &known_numel)) {
      throw std::runtime_error("vulkan: invalid view size list");
    }
  }
  if (inferred != sizes.end()) {
    if (known_numel != 0 && numel % known_numel != 0) {
      throw std::runtime_error("vulkan: view size list does not divide input");
    }
    *inferred = known_numel == 0 ? 0 : numel / known_numel;
  } else if (known_numel != numel) {
    throw std::runtime_error("vulkan: view size list does not match input");
  }
  graph->virtual_resize(resize_args.at(0), sizes);
}

MemoryKind memory_kind(utils::StorageType storage) {
  switch (storage) {
    case utils::StorageType::BUFFER:
      return 0;
    case utils::StorageType::TEXTURE_3D:
      return 1;
    case utils::StorageType::TEXTURE_2D:
      return 2;
  }
  throw std::runtime_error("vulkan: unrecognized storage type");
}

template <typename Fn>
void for_each_output_value(const Node& node, Fn&& fn) {
  for (const Output& output : node.outputs) {
    if (output.kind == OutputValueKind::TensorList) {
      for (const ValueId id : output.elem_ids) {
        if (valid(id)) {
          fn(id);
        }
      }
    } else if (valid(output.value_id)) {
      fn(output.value_id);
    }
  }
}

// cppcheck-suppress-begin useStlAlgorithm
void validate_user_io(
    const Method& method,
    const std::vector<size_t>& user_output_positions) {
  for (const ValueId id : method.graph.input_ids) {
    if (!method.graph.value(id).is_tensor()) {
      throw std::runtime_error("vulkan: user inputs must be tensors");
    }
  }
  for (const ValueId id : method.graph.output_ids) {
    if (!method.graph.value(id).is_tensor()) {
      throw std::runtime_error("vulkan: graph outputs must be tensors");
    }
  }
  const auto is_quantized = [&method](ValueId id) {
    return method.graph.value(id).tensor_meta().quant.has_value();
  };
  if (std::ranges::any_of(method.graph.input_ids, is_quantized) ||
      std::ranges::any_of(method.graph.output_ids, is_quantized)) {
    throw std::runtime_error(
        "vulkan: quantized graph inputs and outputs are not supported");
  }
  // set_input and get_output copy contiguous bytes.
  const auto is_contiguous = [&method](ValueId id) {
    return method.graph.value(id).tensor_meta().is_contiguous();
  };
  if (!std::ranges::all_of(method.graph.input_ids, is_contiguous) ||
      !std::ranges::all_of(user_output_positions, [&](size_t i) {
        return is_contiguous(method.graph.output_ids.at(i));
      })) {
    throw std::runtime_error(
        "vulkan: user inputs and user outputs must be contiguous");
  }
}
// cppcheck-suppress-end useStlAlgorithm

void validate_int64_to_int32(const void* data, size_t numel) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < numel; ++i) {
    int64_t value;
    std::memcpy(&value, bytes + i * sizeof(value), sizeof(value));
    if (value < std::numeric_limits<int32_t>::min() ||
        value > std::numeric_limits<int32_t>::max()) {
      throw std::runtime_error(
          "vulkan: int64 input value is outside int32 range");
    }
  }
}

void check_cache_position_input(
    const void* data,
    size_t numel,
    ScalarType dtype,
    const vulkan::CachePosition& bound,
    int64_t& rows_written) {
  std::vector<int64_t> positions(numel);
  if (dtype == ScalarType::Long) {
    std::memcpy(positions.data(), data, numel * sizeof(int64_t));
  } else if (dtype == ScalarType::Int) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < numel; ++i) {
      int32_t value;
      std::memcpy(&value, bytes + i * sizeof(value), sizeof(value));
      positions[i] = value;
    }
  } else {
    throw std::runtime_error(
        "vulkan: cache_position input must be int32 or int64");
  }
  vulkan::check_cache_positions(positions, bound, rows_written);
}

// Holds a method's non-empty mutable DataBinding keys in `owners` for the
// lifetime of its executable.
class MutableStateClaim {
 public:
  MutableStateClaim(VulkanMutableStateOwners& owners, const Method& method)
      : owners_(owners) {
    for (const DataBinding& binding : method.data_bindings) {
      if (!binding.mutated || binding.key.empty()) {
        continue;
      }
      const auto owner = owners_.find(binding.key);
      if (owner != owners_.end()) {
        // TODO(Native-VK): share it instead: the context would own one buffer
        // per key and each graph would wrap it via
        // ComputeGraph::add_tensor(const vkapi::VulkanBuffer&).
        throw std::runtime_error(
            "vulkan: mutable state '" + binding.key + "' of method '" +
            method.name + "' is already held by a live executable of method '" +
            owner->second +
            "'; sharing mutable state across executables is not implemented");
      }
    }
    for (const DataBinding& binding : method.data_bindings) {
      if (binding.mutated && !binding.key.empty() &&
          owners_.try_emplace(binding.key, method.name).second) {
        keys_.push_back(binding.key);
      }
    }
  }

  MutableStateClaim(const MutableStateClaim&) = delete;
  MutableStateClaim& operator=(const MutableStateClaim&) = delete;
  MutableStateClaim(MutableStateClaim&&) = delete;
  MutableStateClaim& operator=(MutableStateClaim&&) = delete;

  ~MutableStateClaim() {
    for (const std::string& key : keys_) {
      owners_.erase(key);
    }
  }

 private:
  VulkanMutableStateOwners& owners_;
  std::vector<std::string> keys_;
};

// One region of a Method lowered onto an ET-VK ComputeGraph.
//
// Deliberately not in the header: EngineContext::compile hands this back
// through the base pointer, so nothing outside this file needs to name it.
class VulkanEngineExecutable final : public EngineExecutable {
 private:
  Method method_;
  VulkanConstantMaterializationTracker& materializations_;
  MutableStateClaim mutable_state_claim_;

  // The region this executable covers. Today this is the whole method. The
  // lowering helpers still inspect the full method graph, so narrower runtime
  // partitioning requires auditing those walks first.
  std::vector<NodeId> nodes_;
  std::vector<ValueId> inputs_;
  std::vector<ValueId> outputs_;
  // Aligned to inputs_: set on the positions the lowered attention reads.
  std::vector<std::optional<vulkan::CachePosition>> cache_positions_;
  // Rows filled by completed executions. set_input stages its extension in
  // pending_cache_rows_written_, which execute() commits once it succeeds.
  std::vector<int64_t> cache_rows_written_;
  std::vector<int64_t> pending_cache_rows_written_;
  // Public output index -> graph output position. Mutation outputs remain in
  // outputs_ for execution but are not part of the EngineExecutable API.
  std::vector<size_t> user_output_positions_;

  std::unique_ptr<ComputeGraph> graph_;
  // native ValueId -> ET-VK ValueRef, one slot per value in the method graph.
  std::vector<VkRef> vref_;
  // Dynamic integer outputs need mutable ET-VK SymInt values rather than the
  // placeholder None payload carried by the serialized native Value.
  std::vector<uint8_t> symint_;
  // native ValueId -> the method binding that supplies its storage, null for a
  // value with none. Indexed so the value walk can ask about external storage
  // without scanning the binding list per value.
  std::vector<const DataBinding*> binding_;
  // Chosen memory layout per native value; channels-packed backbone by default.
  std::vector<utils::GPUMemoryLayout> layout_;
  std::vector<utils::StorageType> storage_;
  // Views of dynamically shaped sources that now run as copies. They keep
  // their source's layout as the views did, while other copies, such as
  // clone, may convert layouts.
  std::unordered_set<NodeId> view_copies_;
  MemoryPlan memory_plan_;
  size_t writeback_bytes_ = 0;
  VkRef none_ref_ = -1;
  // Staging refs, aligned to inputs_ / outputs_.
  std::vector<VkRef> input_staging_;
  std::vector<VkRef> output_staging_;
  // Backing bytes for synthesized zero biases. add_tensorref keeps each data
  // pointer until prepack.
  std::deque<std::vector<uint8_t>> synth_bias_;
  std::vector<uint8_t> zero_state_;
  // Bytes shared by tensor references until ET-VK consumes and releases them
  // during prepack: raw package bytes by canonical owner, and bytes computed
  // from them (int32-narrowed Long constants, q4 repacks) by derivation key.
  std::unordered_map<std::string, std::shared_ptr<OwnedBytes>>
      source_constants_;
  std::unordered_map<std::string, std::shared_ptr<OwnedBytes>>
      derived_constants_;
  // Owners whose GGUF source bytes this executable has recorded.
  std::unordered_set<std::string> gguf_source_owners_;

  // vref_ and layout_ are sized to the method graph's value list, so every
  // ValueId the graph hands out addresses them. An id that does not means the
  // tables have gone out of sync with the graph; throw rather than read past
  // the end, matching Graph's own bounds-checked accessors.
  template <typename Vec>
  static auto& checked_slot(Vec& vec, ValueId id, const char* what) {
    if (!in_bounds(id, vec.size())) {
      throw std::runtime_error(
          std::string("vulkan: ") + what + " id " + std::to_string(id) +
          " does not address the value list");
    }
    return vec[static_cast<size_t>(id)];
  }
  VkRef& vref_at(ValueId id) {
    return checked_slot(vref_, id, "vref");
  }
  const VkRef& vref_at(ValueId id) const {
    return checked_slot(vref_, id, "vref");
  }
  utils::GPUMemoryLayout& layout_at(ValueId id) {
    return checked_slot(layout_, id, "layout");
  }
  utils::StorageType& storage_at(ValueId id) {
    return checked_slot(storage_, id, "storage");
  }
  const DataBinding* binding_at(ValueId id) {
    return checked_slot(binding_, id, "binding");
  }

 public:
  size_t writeback_bytes() const {
    return writeback_bytes_;
  }

  VulkanEngineExecutable(
      const Method& method,
      const Package& package,
      VulkanConstantMaterializationTracker& materializations,
      VulkanMutableStateOwners& mutable_state_owners,
      const GraphConfig& config)
      : method_(method),
        materializations_(materializations),
        mutable_state_claim_(mutable_state_owners, method),
        graph_(std::make_unique<ComputeGraph>(config)) {
    method_.graph.rebuild_def_use();
    warn_reference_fallback(vulkan::use_reference_gguf(method_));
    vulkan::lower_hf_attention(method_.graph);
    vulkan::lower_sdpa(method_.graph);
    vulkan::flatten_linear_batches(method_.graph);
    vulkan::fuse_quantized_embeddings(method_);
    vulkan::fuse_quantized_linears(method_);
    vulkan::lower_rms_norms(method_.graph);
    vulkan::insert_prepack_nodes(method_);
    // After the fusions, which match dims as exported.
    vulkan::make_dims_non_negative(method_.graph);
    validate_graph(method_.graph);
    nodes_ = method_.graph.schedule;
    inputs_ = method_.graph.input_ids;
    outputs_ = method_.graph.output_ids;
    for (const ValueId input : inputs_) {
      const auto& attrs = g().value(input).attrs;
      const auto attr = attrs.find(vulkan::kCachePositionAttr);
      if (attr == attrs.end()) {
        cache_positions_.emplace_back();
        continue;
      }
      const auto* bound = std::any_cast<vulkan::CachePosition>(&attr->second);
      if (bound == nullptr) {
        throw std::runtime_error("vulkan: malformed cache_position annotation");
      }
      cache_positions_.emplace_back(*bound);
    }
    cache_rows_written_.assign(inputs_.size(), 0);
    pending_cache_rows_written_ = cache_rows_written_;
    if (!method_.output_specs.empty() &&
        method_.output_specs.size() != outputs_.size()) {
      throw std::runtime_error(
          "vulkan: output_specs must be empty or match graph outputs");
    }
    for (size_t i = 0; i < outputs_.size(); ++i) {
      if (method_.output_specs.empty() ||
          method_.output_specs.at(i).kind == OutputKind::UserOutput) {
        user_output_positions_.push_back(i);
      }
    }
    validate_user_io(method_, user_output_positions_);
    build(package);
  }

  size_t num_inputs() const override {
    return inputs_.size();
  }

  size_t num_outputs() const override {
    return user_output_positions_.size();
  }

  std::vector<int64_t> input_sizes(size_t i) const override {
    return graph_->sizes_of(vref_at(inputs_.at(i)));
  }

  std::vector<int64_t> output_sizes(size_t i) const override {
    return graph_->sizes_of(vref_at(outputs_.at(user_output_positions_.at(i))));
  }

  ScalarType input_dtype(size_t i) const override {
    return meta_of(inputs_.at(i)).dtype;
  }

  ScalarType output_dtype(size_t i) const override {
    return meta_of(outputs_.at(user_output_positions_.at(i))).dtype;
  }

  void resize_input(size_t i, const std::vector<int64_t>& sizes) override {
    const ValueId input = inputs_.at(i);
    if (!meta_of(input).accepts_sizes(sizes)) {
      throw std::runtime_error(
          "vulkan: input shape is outside serialized bounds");
    }
    graph_->resize_input(static_cast<int64_t>(i), sizes);
  }

  void set_input(size_t i, const void* data, size_t numel, ScalarType src_dtype)
      override {
    const TensorMeta& meta = meta_of(inputs_.at(i));
    if (numel != logical_numel(input_sizes(i))) {
      throw std::runtime_error(
          "vulkan: input element count does not match its current shape");
    }
    if (numel == 0) {
      return;
    }
    if (data == nullptr) {
      throw std::runtime_error("vulkan: input data is null");
    }
    if (src_dtype == ScalarType::Long &&
        device_dtype(meta.dtype) == ScalarType::Int) {
      validate_int64_to_int32(data, numel);
    }
    if (const auto& bound = cache_positions_.at(i)) {
      int64_t rows_written = cache_rows_written_.at(i);
      check_cache_position_input(data, numel, src_dtype, *bound, rows_written);
      pending_cache_rows_written_.at(i) = rows_written;
    }
    // With FP16 buffers, uploading FP32 data to a half input rounds to nearest
    // even on the host. Devices without FP16 buffers use FP32 staging.
    graph_->maybe_cast_and_copy_into_staging(
        input_staging_.at(i), data, numel, to_vk_dtype(src_dtype));
  }

  void execute() override {
    graph_->propagate_resize();
    graph_->execute();
    cache_rows_written_ = pending_cache_rows_written_;
  }

  void get_output(size_t i, void* data, size_t numel, ScalarType dst_dtype)
      override {
    const size_t output_position = user_output_positions_.at(i);
    if (numel != logical_numel(output_sizes(i))) {
      throw std::runtime_error(
          "vulkan: output element count does not match its current shape");
    }
    if (numel == 0) {
      return;
    }
    if (data == nullptr) {
      throw std::runtime_error("vulkan: output data is null");
    }
    graph_->maybe_cast_and_copy_from_staging(
        output_staging_.at(output_position),
        data,
        numel,
        to_vk_dtype(dst_dtype));
  }

 private:
  const Graph& g() const {
    return method_.graph;
  }

  const TensorMeta& meta_of(ValueId id) const {
    return g().value(id).tensor_meta();
  }

  // ET-VK checks the padded [H, S, C] attention weights against
  // max_buffer_numel(), which is a byte limit, and shrinks S instead of
  // failing. Only choose buffer when they fit in bytes.
  bool buffer_attention_fits(const Node& n) {
    const std::string key = registry_key(n.target);
    if (key != "llama.custom_sdpa.default") {
      return false;
    }
    const auto tensor_input = [&](std::string_view name) -> const TensorMeta* {
      const auto it =
          std::ranges::find_if(n.inputs, [&](const NamedArgument& na) {
            return na.name == name && na.arg.kind() == ArgKind::Tensor &&
                valid(na.arg.as_tensor().id);
          });
      return it == n.inputs.end()
          ? nullptr
          : &g().value(it->arg.as_tensor().id).tensor_meta();
    };
    const TensorMeta* query = tensor_input("query");
    const TensorMeta* cache = tensor_input("key");
    if (query == nullptr || cache == nullptr || query->sizes.size() != 4 ||
        cache->sizes.size() != 4) {
      return false;
    }
    const auto align4 = [](int64_t v) { return (v + 3) / 4 * 4; };
    const int64_t limit = graph_->max_buffer_numel();
    const int64_t elem = static_cast<int64_t>(element_size(query->dtype));
    int64_t weights = 0;
    if (__builtin_mul_overflow(
            query->sizes[2] * align4(query->sizes[1]),
            align4(cache->sizes[1]) * elem,
            &weights)) {
      return false;
    }
    return weights < limit;
  }

  void assign_layouts(
      const std::vector<ValueId>& width_packed_writebacks = {}) {
    layout_.assign(g().values.size(), utils::kChannelsPacked);
    storage_.assign(g().values.size(), utils::kTexture3D);

    const auto mark_width = [&](ValueId id) {
      if (!valid(id) || !g().value(id).is_tensor() ||
          layout_at(id) == utils::kWidthPacked) {
        return false;
      }
      layout_at(id) = utils::kWidthPacked;
      return true;
    };
    const auto mark_node_width = [&](const Node& node) {
      bool changed = false;
      for (const ValueId input_id : node.input_value_ids()) {
        changed |= mark_width(input_id);
      }
      for_each_output_value(
          node, [&](ValueId output_id) { changed |= mark_width(output_id); });
      return changed;
    };
    const auto node_is_width = [&](const Node& node) {
      if (std::ranges::any_of(node.input_value_ids(), [&](ValueId input_id) {
            return g().value(input_id).is_tensor() &&
                layout_at(input_id) == utils::kWidthPacked;
          })) {
        return true;
      }
      bool output_is_width = false;
      for_each_output_value(node, [&](ValueId output_id) {
        output_is_width |= g().value(output_id).is_tensor() &&
            layout_at(output_id) == utils::kWidthPacked;
      });
      return output_is_width;
    };

    for (const ValueId id : width_packed_writebacks) {
      mark_width(id);
      storage_at(id) = utils::kBuffer;
    }

    for (const NodeId nid : nodes_) {
      const Node& n = g().node(nid);
      if (!n.is_call() || !is_width_packed_op(registry_key(n.target))) {
        continue;
      }
      mark_node_width(n);
    }

    for (const NodeId nid : nodes_) {
      const Node& n = g().node(nid);
      if (!n.is_call()) {
        continue;
      }
      const auto key = registry_key(n.target);
      if (key != "aten.index.Tensor" && key != "native.rope.default") {
        continue;
      }
      const std::vector<ValueId> inputs = n.input_value_ids();
      if (key == "aten.index.Tensor" &&
          (inputs.empty() || !valid(inputs.front()) ||
           !g().value(inputs.front()).is_tensor() ||
           g().value(inputs.front()).tensor_meta().sizes.size() <= 1)) {
        continue;
      }
      mark_node_width(n);
      for (const ValueId input_id : inputs) {
        if (valid(input_id) && g().value(input_id).is_tensor()) {
          storage_at(input_id) = utils::kBuffer;
        }
      }
      for_each_output_value(n, [&](ValueId output_id) {
        if (g().value(output_id).is_tensor()) {
          storage_at(output_id) = utils::kBuffer;
        }
      });
    }

    // SDPA stores attention weights in the query's storage. For compatible
    // shapes, use buffer storage and convert the query to the output's storage.
    for (const NodeId nid : nodes_) {
      const Node& n = g().node(nid);
      if (n.is_call() && buffer_attention_fits(n)) {
        for_each_output_value(n, [&](ValueId output_id) {
          storage_at(output_id) = utils::kBuffer;
        });
      }
    }

    bool changed;
    do {
      changed = false;
      for (const NodeId node_id : nodes_) {
        const Node& node = g().node(node_id);
        if (node.is_call() &&
            (preserves_packed_layout(registry_key(node.target)) ||
             view_copies_.contains(node_id)) &&
            node_is_width(node)) {
          changed |= mark_node_width(node);
        }
      }
      for (ValueId id = 0; id < static_cast<ValueId>(g().values.size()); ++id) {
        const ValueId source = g().value(id).alias_id;
        if (valid(source) &&
            (layout_at(id) == utils::kWidthPacked ||
             layout_at(source) == utils::kWidthPacked)) {
          changed |= mark_width(id);
          changed |= mark_width(source);
        }
      }
    } while (changed);

    for (const NodeId node_id : nodes_) {
      const Node& node = g().node(node_id);
      if (!node.is_call()) {
        continue;
      }
      const auto constraint = reduce2d_layout_constraint(g(), node);
      if (!constraint) {
        continue;
      }
      utils::GPUMemoryLayout required = layout_at(constraint->input_id);
      if (!constraint->allowed_packed_dims.at(
              static_cast<size_t>(packed_dim(required)))) {
        for (int32_t dim = 2; dim >= 0; --dim) {
          if (constraint->allowed_packed_dims.at(static_cast<size_t>(dim))) {
            required = layout_for_packed_dim(dim);
            break;
          }
        }
      }
      layout_at(constraint->input_id) = required;
      for_each_output_value(
          node, [&](ValueId output_id) { layout_at(output_id) = required; });
    }

    const uint32_t texture_limit =
        graph_->context()->adapter_ptr()->max_texture3d_dim();
    for (ValueId id = 0; id < static_cast<ValueId>(g().values.size()); ++id) {
      const Value& value = g().value(id);
      if (value.is_tensor() &&
          exceeds_texture_limit(
              value.tensor_meta(), layout_at(id), texture_limit)) {
        storage_at(id) = utils::kBuffer;
      }
    }
    for (const NodeId node_id : nodes_) {
      const Node& node = g().node(node_id);
      const std::string key = registry_key(node.target);
      if (!node.is_call() || !binds_output_storage(key)) {
        continue;
      }
      const bool needs_buffer =
          std::ranges::any_of(node.input_value_ids(), [&](ValueId input_id) {
            const Value& input = g().value(input_id);
            const auto layout = is_width_packed_op(key) ? utils::kWidthPacked
                                                        : layout_at(input_id);
            return input.is_tensor() &&
                exceeds_texture_limit(
                       input.tensor_meta(), layout, texture_limit);
          });
      if (needs_buffer) {
        for_each_output_value(node, [&](ValueId output_id) {
          storage_at(output_id) = utils::kBuffer;
        });
      }
    }
    // Sibling views and alias chains need repeated passes before every alias
    // agrees with the storage of its root.
    do {
      changed = false;
      for (ValueId id = 0; id < static_cast<ValueId>(g().values.size()); ++id) {
        const ValueId source = g().value(id).alias_id;
        if (!valid(source)) {
          continue;
        }
        if (storage_at(id) == utils::kBuffer &&
            storage_at(source) != utils::kBuffer) {
          storage_at(source) = utils::kBuffer;
          changed = true;
        }
        if (storage_at(id) != storage_at(source)) {
          storage_at(id) = storage_at(source);
          changed = true;
        }
      }
      // ET-VK's copy kernels for these views read and write one storage type.
      for (const NodeId node_id : view_copies_) {
        const Node& node = g().node(node_id);
        const ValueId in_id = node.inputs.at(0).arg.as_tensor().id;
        const ValueId out_id = node.outputs.at(0).value_id;
        if (storage_at(in_id) != storage_at(out_id)) {
          storage_at(in_id) = utils::kBuffer;
          storage_at(out_id) = utils::kBuffer;
          changed = true;
        }
      }
    } while (changed);

    // A constant whose readers all convert it to one representation at
    // dispatch is prepacked in it once instead of converted on every execute.
    using Representation =
        std::pair<utils::StorageType, utils::GPUMemoryLayout>;
    const auto wanted =
        [&](ValueId constant_id,
            NodeId consumer_id) -> std::optional<Representation> {
      const Node& consumer = g().node(consumer_id);
      const std::string key = registry_key(consumer.target);
      ValueId out_id = kInvalid;
      for_each_output_value(consumer, [&](ValueId id) { out_id = id; });
      if (!valid(out_id)) {
        return std::nullopt;
      }
      if (g().value(out_id).alias_id == constant_id) {
        return Representation{storage_at(out_id), layout_at(out_id)};
      }
      if (binds_output_storage(key)) {
        for (const NamedArgument& input : consumer.inputs) {
          if (input.arg.kind() != ArgKind::TensorList) {
            continue;
          }
          const auto& ids = input.arg.as_tensor_list().ids;
          if (std::ranges::find(ids, constant_id) != ids.end()) {
            return Representation{storage_at(out_id), layout_at(out_id)};
          }
        }
        return Representation{storage_at(out_id), layout_at(constant_id)};
      }
      const Argument* self = find_input(consumer, "self");
      if (reads_self_as_output(key) && self != nullptr &&
          tensor_id(self) == constant_id) {
        return Representation{storage_at(out_id), layout_at(out_id)};
      }
      return std::nullopt;
    };
    for (const NodeId node_id : nodes_) {
      const Node& node = g().node(node_id);
      if (!node.is_call() ||
          registry_key(node.target) != "et_vk.prepack.default") {
        continue;
      }
      for_each_output_value(node, [&](ValueId constant_id) {
        const std::vector<NodeId>& consumers =
            g().value(constant_id).consumer_ids;
        if (consumers.empty()) {
          return;
        }
        const std::optional<Representation> representation =
            wanted(constant_id, consumers.front());
        if (!representation ||
            !std::ranges::all_of(
                consumers,
                [&](NodeId consumer_id) {
                  return wanted(constant_id, consumer_id) == representation;
                }) ||
            (representation->first == utils::kTexture3D &&
             exceeds_texture_limit(
                 meta_of(constant_id),
                 representation->second,
                 texture_limit))) {
          return;
        }
        storage_at(constant_id) = representation->first;
        layout_at(constant_id) = representation->second;
      });
    }
  }

  bool buffer_padding_possible(ValueId id) {
    const TensorMeta& meta = meta_of(id);
    const int64_t axis =
        static_cast<int64_t>(meta.sizes.size()) - 1 - packed_dim(layout_at(id));
    return axis < 0 || meta.sizes.at(axis) % 4 != 0 ||
        (!meta.lower_bounds.empty() &&
         meta.lower_bounds.at(axis) != meta.sizes.at(axis));
  }

  bool view_needs_copy(ValueId id, ValueId source_id) {
    if (layout_at(id) != layout_at(source_id)) {
      return true;
    }
    const TensorMeta& meta = meta_of(id);
    const TensorMeta& source = meta_of(source_id);
    if (same_static_indexing(meta, source)) {
      return false;
    }
    // The root's physical indexing follows its ET-VK layout. Exported strides
    // relative to a non-contiguous native root can address different elements.
    if (!meta_of(alias_root(g(), source_id)).is_contiguous()) {
      return true;
    }
    if (storage_at(id) == utils::kBuffer) {
      if (!source.is_contiguous() || buffer_padding_possible(source_id) ||
          buffer_padding_possible(id)) {
        return true;
      }
      // Packing puts the packed axis innermost. A view with different indexing
      // can use its exported strides only if that preserves element order.
      return std::ranges::any_of(
          source.sizes | std::views::reverse |
              std::views::take(packed_dim(layout_at(source_id))),
          [](int64_t size) { return size > 1; });
    }
    // Texture views ignore dim order, so they cannot permute their source.
    if (!meta.is_contiguous() ||
        remaps_texels(meta.sizes, source.sizes, layout_at(id))) {
      return true;
    }
    if (meta.lower_bounds.empty() && source.lower_bounds.empty()) {
      return false;
    }
    // Texel extents are products of sizes. With at most one dynamic dim per
    // tensor, the view's is proportional to its source's, so each extent is
    // linear in one size and extents that match at both bounds always match.
    const auto lower = [](const TensorMeta& m) {
      return m.lower_bounds.empty() ? m.sizes : m.lower_bounds;
    };
    return dynamic_dims(meta) > 1 || dynamic_dims(source) > 1 ||
        remaps_texels(lower(meta), lower(source), layout_at(id));
  }

  void materialize_packed_views() {
    for (const NodeId node_id : nodes_) {
      Node& node = method_.graph.node(node_id);
      if (!node.is_call() ||
          !is_metadata_only_view(registry_key(node.target))) {
        continue;
      }
      for_each_output_value(node, [&](ValueId id) {
        const Value& view = g().value(id);
        if (valid(view.alias_id) && view_needs_copy(id, view.alias_id) &&
            !vulkan::materialize_view_copy(method_.graph, node)) {
          throw std::runtime_error(
              storage_at(id) == utils::kBuffer
                  ? "vulkan: buffer view '" + view.name +
                      "' of a mutated tensor cannot alias its packed source"
                  : "vulkan: texture view '" + view.name +
                      "' of a mutated tensor would read the wrong texels");
        }
      });
    }
    validate_graph(method_.graph);
  }

  // Resolve a bound value's package bytes and verify them against the
  // serialized metadata before upload.
  executorch::runtime::FreeableBuffer constant_buffer(
      const Package& package,
      const DataBinding& b,
      const Value& v) {
    const auto gguf = v.attrs.find(vulkan::kReferenceGgufAttr);
    if (gguf != v.attrs.end()) {
      const auto* codec = std::any_cast<std::string>(&gguf->second);
      if (codec == nullptr) {
        throw std::runtime_error("vulkan: malformed GGUF annotation");
      }
      return gguf_buffer(package, b, v, *codec);
    }
    if (v.tensor_meta().quant.has_value()) {
      throw std::runtime_error(
          "vulkan: quantized constant '" + b.key +
          "' is read by an op the Vulkan engine does not lower");
    }
    const std::optional<ConstantInfo> info = package.constant_info(b.key);
    if (!info) {
      throw std::runtime_error(
          "vulkan: package holds no constant for key '" + b.key + "'");
    }
    if (info->dtype != v.tensor_meta().dtype) {
      throw std::runtime_error(
          "vulkan: constant '" + b.key + "' is " +
          scalar_type_name(info->dtype) + " but the program declares " +
          scalar_type_name(v.tensor_meta().dtype));
    }
    const size_t expected = logical_nbytes(v.tensor_meta());
    if (info->nbytes != expected) {
      throw std::runtime_error(
          "vulkan: constant '" + b.key + "' holds " +
          std::to_string(info->nbytes) + " bytes but its shape and dtype " +
          "need " + std::to_string(expected));
    }
    std::shared_ptr<OwnedBytes> storage = source_constant(package, b);
    const ByteSpan source = storage->span();
    if (source.size() != expected) {
      throw std::runtime_error(
          "vulkan: loaded constant '" + b.key + "' has " +
          std::to_string(source.size()) + " bytes but metadata declares " +
          std::to_string(expected));
    }
    if (info->dtype == ScalarType::Long) {
      std::shared_ptr<OwnedBytes>& narrowed = derived_constants_
          [std::to_string(info->owner.size()) + ":" + info->owner + ":int32"];
      if (!narrowed) {
        std::vector<uint8_t> converted(
            static_cast<size_t>(v.tensor_meta().numel()) * sizeof(int32_t));
        for (size_t i = 0; i < converted.size() / sizeof(int32_t); ++i) {
          int64_t value;
          std::memcpy(&value, source.data() + i * sizeof(value), sizeof(value));
          if (value < std::numeric_limits<int32_t>::min() ||
              value > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error(
                "vulkan: int64 constant value is outside int32 range");
          }
          const int32_t downcast = static_cast<int32_t>(value);
          std::memcpy(
              converted.data() + i * sizeof(downcast),
              &downcast,
              sizeof(downcast));
        }
        narrowed = std::make_shared<OwnedBytes>(
            OwnedBytes::from_vector(std::move(converted)));
      }
      storage = narrowed;
    }
    const ByteSpan bytes = storage->span();
    auto* context = new std::shared_ptr<OwnedBytes>(storage);
    return executorch::runtime::FreeableBuffer(
        bytes.data(), bytes.size(), release_owned_bytes, context);
  }

  static void warn_reference_fallback(
      const vulkan::ReferenceGgufFallback& fallback) {
    if (fallback.constants == 0) {
      return;
    }
    std::string codecs;
    for (const std::string& codec : fallback.codecs) {
      codecs += (codecs.empty() ? "" : ", ") + codec;
    }
    std::fprintf(
        stderr,
        "warning: vulkan: no native lowering for %s; decoding %zu constants "
        "to %zu fp32 bytes with the slow reference decoder. This is a "
        "correctness fallback, not a supported configuration.\n",
        codecs.c_str(),
        fallback.constants,
        fallback.decoded_bytes);
  }

  // use_reference_gguf retyped this constant as the fp32 tensor that its
  // stored GGUF blocks decode to. The package keeps one copy of byte-identical
  // constants, and codecs whose rows have the same byte count decode the same
  // bytes differently, so a decoded copy is shared only by the same owner,
  // codec and shape.
  executorch::runtime::FreeableBuffer gguf_buffer(
      const Package& package,
      const DataBinding& b,
      const Value& v,
      const std::string& codec) {
    const TensorMeta& meta = v.tensor_meta();
    const std::optional<ConstantInfo> info = package.constant_info(b.key);
    if (!info) {
      throw std::runtime_error(
          "vulkan: package holds no constant for key '" + b.key + "'");
    }
    const int64_t cols = meta.sizes.empty() ? 0 : meta.sizes.back();
    const int64_t rows = cols == 0 ? 0 : meta.numel() / cols;
    const size_t decoded_nbytes = logical_nbytes(meta);
    size_t stored_nbytes = 0;
    if (__builtin_mul_overflow(
            static_cast<size_t>(rows),
            reference::gguf_row_nbytes(codec, cols),
            &stored_nbytes) ||
        info->nbytes != stored_nbytes) {
      throw std::runtime_error(
          "vulkan: GGUF constant '" + b.key +
          "' does not hold its declared shape");
    }
    std::shared_ptr<OwnedBytes>& storage = derived_constants_
        [std::to_string(info->owner.size()) + ":" + info->owner + ":" + codec +
         ":" + std::to_string(rows) + "x" + std::to_string(cols)];
    if (!storage) {
      std::optional<OwnedBytes> raw = load_constant(package, *info);
      if (!raw) {
        throw std::runtime_error(
            "vulkan: package could not load constant for key '" + b.key + "'");
      }
      if (raw->span().size() != stored_nbytes) {
        throw std::runtime_error(
            "vulkan: GGUF constant '" + b.key +
            "' does not hold its declared shape");
      }
      std::vector<uint8_t> bytes(decoded_nbytes);
      reference::decode_gguf(
          codec,
          raw->span().data(),
          raw->span().size(),
          rows,
          cols,
          // cppcheck-suppress invalidPointerCast
          reinterpret_cast<float*>(bytes.data()));
      storage = std::make_shared<OwnedBytes>(
          OwnedBytes::from_vector(std::move(bytes)));
      if (gguf_source_owners_.insert(info->owner).second) {
        materializations_.record(info->package_id, info->owner, info->nbytes);
      }
    }
    if (storage->span().size() != decoded_nbytes) {
      throw std::runtime_error(
          "vulkan: GGUF constant '" + b.key +
          "' does not match its declared size");
    }
    const ByteSpan bytes = storage->span();
    auto* context = new std::shared_ptr<OwnedBytes>(storage);
    return executorch::runtime::FreeableBuffer(
        bytes.data(), bytes.size(), release_owned_bytes, context);
  }

  // Package bytes are acquired only here and in gguf_buffer; both
  // record each owner's source bytes once.
  std::shared_ptr<OwnedBytes> source_constant(
      const Package& package,
      const DataBinding& binding) {
    const std::optional<ConstantInfo> info = package.constant_info(binding.key);
    if (!info) {
      throw std::runtime_error(
          "vulkan: package holds no source constant for key '" + binding.key +
          "'");
    }
    std::shared_ptr<OwnedBytes>& storage = source_constants_[info->owner];
    if (!storage) {
      std::optional<OwnedBytes> acquired = load_constant(package, *info);
      if (!acquired) {
        throw std::runtime_error(
            "vulkan: package could not load source constant for key '" +
            binding.key + "'");
      }
      storage = std::make_shared<OwnedBytes>(std::move(acquired.value()));
      materializations_.record(info->package_id, info->owner, info->nbytes);
    }
    return storage;
  }

  void validate_zero_constant(
      const Package& package,
      ValueId id,
      const std::string& what) {
    const DataBinding* binding = binding_at(id);
    if (binding == nullptr || !binding->has_data || binding->mutated) {
      throw std::runtime_error(
          "vulkan: " + what + " must be a read-only stored constant");
    }
    const std::shared_ptr<OwnedBytes> storage =
        source_constant(package, *binding);
    if (!std::ranges::all_of(
            storage->span(), [](uint8_t value) { return value == 0; })) {
      throw std::runtime_error("vulkan: " + what + " must all be zero");
    }
  }

  void validate_zero_points(const Package& package, ValueId zero_points_id) {
    if (!valid(zero_points_id)) {
      return;
    }
    validate_zero_constant(package, zero_points_id, "q4 weight zero points");
  }

  void validate_marked_zero_constants(const Package& package) {
    for (ValueId id = 0; id < static_cast<ValueId>(g().values.size()); ++id) {
      const Value& value = g().value(id);
      if (value.attrs.contains(vulkan::kZeroConstantAttr)) {
        validate_zero_constant(package, id, "constant '" + value.name + "'");
      }
    }
  }

  std::vector<uint8_t> pack_q4_weight(
      ByteSpan source,
      const ConstantInfo& info,
      const TensorMeta& output) {
    if (info.dtype != ScalarType::Char || info.sizes == nullptr ||
        info.sizes->size() != 2 || output.dtype != ScalarType::Byte ||
        output.sizes.size() != 2 || info.sizes->at(0) != output.sizes[0] ||
        info.sizes->at(1) != output.sizes[1] * 2 ||
        source.size() !=
            static_cast<size_t>(info.sizes->at(0) * info.sizes->at(1))) {
      throw std::runtime_error(
          "vulkan: invalid source metadata for q4 packing");
    }
    std::vector<uint8_t> packed(logical_nbytes(output));
    for (size_t i = 0; i < packed.size(); ++i) {
      const int8_t even = static_cast<int8_t>(source[i * 2]);
      const int8_t odd = static_cast<int8_t>(source[i * 2 + 1]);
      if (even < -8 || even > 7 || odd < -8 || odd > 7) {
        throw std::runtime_error("vulkan: q4 weight value is outside [-8, 7]");
      }
      packed[i] = static_cast<uint8_t>(
          (static_cast<uint8_t>(odd + 8) << 4) |
          static_cast<uint8_t>(even + 8));
    }
    return packed;
  }

  std::vector<uint8_t> transpose_q4_scales(
      ByteSpan source,
      const ConstantInfo& info,
      const TensorMeta& output) {
    if ((info.dtype != ScalarType::Float && info.dtype != ScalarType::Half) ||
        info.sizes == nullptr || info.sizes->size() != 2 ||
        output.dtype != info.dtype || output.sizes.size() != 2 ||
        info.sizes->at(0) > output.sizes[1] ||
        info.sizes->at(1) != output.sizes[0]) {
      throw std::runtime_error(
          "vulkan: invalid source metadata for q4 scale transpose");
    }
    const size_t elem_size = element_size(info.dtype);
    const size_t rows = static_cast<size_t>(info.sizes->at(0));
    const size_t cols = static_cast<size_t>(info.sizes->at(1));
    const size_t output_cols = static_cast<size_t>(output.sizes[1]);
    if (source.size() != rows * cols * elem_size) {
      throw std::runtime_error("vulkan: q4 scale source byte count is invalid");
    }
    std::vector<uint8_t> transposed(logical_nbytes(output), 0);
    for (size_t row = 0; row < rows; ++row) {
      for (size_t col = 0; col < cols; ++col) {
        std::memcpy(
            transposed.data() + (col * output_cols + row) * elem_size,
            source.data() + (row * cols + col) * elem_size,
            elem_size);
      }
    }
    return transposed;
  }

  std::vector<uint8_t> q4_weight_sums(
      ByteSpan source,
      const ConstantInfo& info,
      const TensorMeta& output,
      int64_t group_size) {
    if (info.sizes == nullptr || info.sizes->size() != 2 ||
        output.dtype != ScalarType::Int || output.sizes.size() != 2 ||
        group_size <= 0 || info.sizes->at(0) > output.sizes[1]) {
      throw std::runtime_error(
          "vulkan: invalid source metadata for q4 group sums");
    }
    const size_t rows = static_cast<size_t>(info.sizes->at(0));
    const size_t groups = static_cast<size_t>(output.sizes[0]);
    const size_t cols = groups * static_cast<size_t>(group_size);
    const size_t output_cols = static_cast<size_t>(output.sizes[1]);
    const bool packed = info.dtype == ScalarType::Byte;
    const size_t stored_cols = static_cast<size_t>(info.sizes->at(1));
    if ((!packed && info.dtype != ScalarType::Char) ||
        stored_cols * (packed ? 2 : 1) != cols ||
        source.size() != rows * stored_cols) {
      throw std::runtime_error(
          "vulkan: invalid source metadata for q4 group sums");
    }
    const std::vector<int32_t> sums = vulkan::q4_group_sums(
        source,
        {.rows = rows,
         .cols = cols,
         .group_size = static_cast<size_t>(group_size),
         .output_cols = output_cols,
         .packed = packed});
    std::vector<uint8_t> bytes(logical_nbytes(output));
    std::memcpy(bytes.data(), sums.data(), bytes.size());
    return bytes;
  }

  executorch::runtime::FreeableBuffer derived_q4_constant_buffer(
      const Package& package,
      const Value& value,
      const vulkan::Q4ConstantTransform& transform) {
    const DataBinding* source_binding = binding_at(transform.source_id);
    if (source_binding == nullptr || !source_binding->has_data) {
      throw std::runtime_error(
          "vulkan: derived q4 value has no stored source constant");
    }
    const std::optional<ConstantInfo> info =
        package.constant_info(source_binding->key);
    if (!info) {
      throw std::runtime_error(
          "vulkan: package holds no q4 source constant for key '" +
          source_binding->key + "'");
    }
    const std::string cache_key = std::to_string(info->owner.size()) + ":" +
        info->owner +
        ":q4:" + std::to_string(static_cast<int>(transform.kind)) + ":" +
        value.name;
    std::shared_ptr<OwnedBytes>& storage = derived_constants_[cache_key];
    if (!storage) {
      const std::shared_ptr<OwnedBytes> source =
          source_constant(package, *source_binding);
      std::vector<uint8_t> transformed;
      switch (transform.kind) {
        case vulkan::Q4ConstantTransformKind::PackWeight:
          validate_zero_points(package, transform.zero_points_id);
          if (info->dtype == ScalarType::Byte && info->sizes != nullptr &&
              *info->sizes == value.tensor_meta().sizes &&
              info->nbytes == logical_nbytes(value.tensor_meta())) {
            storage = source;
          } else {
            transformed =
                pack_q4_weight(source->span(), *info, value.tensor_meta());
          }
          break;
        case vulkan::Q4ConstantTransformKind::TransposeScales:
          transformed =
              transpose_q4_scales(source->span(), *info, value.tensor_meta());
          break;
        case vulkan::Q4ConstantTransformKind::WeightSums:
          validate_zero_points(package, transform.zero_points_id);
          transformed = q4_weight_sums(
              source->span(), *info, value.tensor_meta(), transform.group_size);
          break;
      }
      if (!storage) {
        storage = std::make_shared<OwnedBytes>(
            OwnedBytes::from_vector(std::move(transformed)));
      }
    }
    const ByteSpan bytes = storage->span();
    if (bytes.size() != logical_nbytes(value.tensor_meta())) {
      throw std::runtime_error(
          "vulkan: derived q4 constant '" + value.name +
          "' does not match its declared size");
    }
    auto* context = new std::shared_ptr<OwnedBytes>(storage);
    return executorch::runtime::FreeableBuffer(
        bytes.data(), bytes.size(), release_owned_bytes, context);
  }

  executorch::runtime::FreeableBuffer derived_rope_table_buffer(
      const Package& package,
      const Value& value,
      const vulkan::RopeTable& table) {
    const DataBinding* source_binding = binding_at(table.inv_freq_id);
    if (source_binding == nullptr || !source_binding->has_data) {
      throw std::runtime_error("vulkan: RoPE table has no stored inv_freq");
    }
    const TensorMeta& meta = value.tensor_meta();
    std::shared_ptr<OwnedBytes>& storage =
        derived_constants_["rope:" + value.name];
    if (!storage) {
      if (meta.dtype != ScalarType::Float) {
        throw std::runtime_error("vulkan: RoPE tables are only built in fp32");
      }
      const std::shared_ptr<OwnedBytes> source =
          source_constant(package, *source_binding);
      const size_t half = source->span().size() / sizeof(float);
      const size_t rows = static_cast<size_t>(meta.sizes.at(0));
      if (static_cast<size_t>(meta.sizes.at(1)) != 2 * half) {
        throw std::runtime_error(
            "vulkan: RoPE table width mismatches inv_freq");
      }
      std::vector<float> inv_freq(half);
      std::memcpy(inv_freq.data(), source->span().data(), half * sizeof(float));
      std::vector<float> values(rows * 2 * half);
      for (size_t p = 0; p < rows; ++p) {
        for (size_t j = 0; j < half; ++j) {
          const float phase = static_cast<float>(p) * inv_freq[j];
          const float v = static_cast<float>(
              (table.use_sin ? std::sin(phase) : std::cos(phase)) *
              table.attention_scale);
          values[p * 2 * half + j] = v;
          values[p * 2 * half + half + j] = v;
        }
      }
      std::vector<uint8_t> bytes(values.size() * sizeof(float));
      std::memcpy(bytes.data(), values.data(), bytes.size());
      storage = std::make_shared<OwnedBytes>(
          OwnedBytes::from_vector(std::move(bytes)));
    }
    const ByteSpan bytes = storage->span();
    auto* context = new std::shared_ptr<OwnedBytes>(storage);
    return executorch::runtime::FreeableBuffer(
        bytes.data(), bytes.size(), release_owned_bytes, context);
  }

  VkRef make_value(const Package& package, const Value& v, ValueId native_id) {
    switch (v.kind()) {
      case ValueKind::None:
        return checked_slot(symint_, native_id, "symint") != 0
            ? graph_->add_symint(0)
            : graph_->add_none();
      case ValueKind::Scalar: {
        const Scalar& s = v.scalar();
        if (s.is_int()) {
          return graph_->add_scalar<int64_t>(s.to_int());
        }
        if (s.is_double()) {
          return graph_->add_scalar<double>(s.to_double());
        }
        return graph_->add_scalar<bool>(s.to_bool());
      }
      case ValueKind::List: {
        const std::vector<ValueId>& ids = v.content_ids();
        std::vector<VkRef> refs(ids.size());
        std::transform(ids.begin(), ids.end(), refs.begin(), [this](ValueId e) {
          return valid(e) ? vref_at(e) : none_ref_;
        });
        return graph_->add_value_list(std::move(refs));
      }
      case ValueKind::Tensor: {
        if (!is_active(v)) {
          return none_ref_;
        }
        const TensorMeta& m = v.tensor_meta();
        const std::vector<int64_t>& sizes = m.sizes;
        const auto rope = v.attrs.find(vulkan::kRopeTableAttr);
        if (rope != v.attrs.end()) {
          const auto* table = std::any_cast<vulkan::RopeTable>(&rope->second);
          if (table == nullptr) {
            throw std::runtime_error("vulkan: malformed RoPE table annotation");
          }
          return graph_->add_tensorref(
              sizes,
              to_vk_dtype(device_dtype(m.dtype)),
              derived_rope_table_buffer(package, v, *table));
        }
        const auto transform = v.attrs.find(vulkan::kQ4ConstantTransformAttr);
        if (transform != v.attrs.end()) {
          const auto* q4 =
              std::any_cast<vulkan::Q4ConstantTransform>(&transform->second);
          if (q4 == nullptr) {
            throw std::runtime_error(
                "vulkan: malformed q4 constant transform annotation");
          }
          return graph_->add_tensorref(
              sizes,
              to_vk_dtype(device_dtype(m.dtype)),
              derived_q4_constant_buffer(package, v, *q4));
        }
        if (valid(v.alias_id)) {
          const VkRef source = vref_at(v.alias_id);
          const TensorMeta& source_meta = g().value(v.alias_id).tensor_meta();
          if (m.dtype != source_meta.dtype ||
              logical_nbytes(m) > logical_nbytes(source_meta)) {
            throw std::runtime_error(
                "vulkan: alias must match its source dtype and fit within it");
          }
          if (storage_at(native_id) == utils::kBuffer &&
              same_static_indexing(m, source_meta)) {
            return graph_->add_tensor_view(
                source, sizes, graph_->dim_order_of(source));
          }
          std::vector<int64_t> dim_order(
              m.dim_order_hint.begin(), m.dim_order_hint.end());
          if (dim_order.empty()) {
            dim_order.resize(m.sizes.size());
            std::iota(dim_order.begin(), dim_order.end(), 0);
          }
          return graph_->add_tensor_view(source, sizes, dim_order);
        }
        const vkapi::ScalarType dt = to_vk_dtype(device_dtype(m.dtype));
        const DataBinding* b = binding_at(native_id);
        if (b != nullptr && b->has_data) {
          const VkRef source =
              graph_->add_tensorref(sizes, dt, constant_buffer(package, *b, v));
          if (!b->mutated) {
            return source;
          }
          const VkRef tensor = graph_->add_tensor(
              sizes,
              dt,
              storage_at(native_id),
              layout_at(native_id),
              memory_plan_.allocation_id(native_id));
          VK_GET_OP_FN("et_vk.prepack.default")(*graph_, {source, tensor});
          return tensor;
        }
        if (b != nullptr && b->mutated &&
            !v.attrs.contains(vulkan::kWrittenBeforeReadAttr)) {
          return zero_initialized_tensor(v, native_id);
        }
        return graph_->add_tensor(
            sizes,
            dt,
            storage_at(native_id),
            layout_at(native_id),
            memory_plan_.allocation_id(native_id));
      }
    }
    throw std::runtime_error("vulkan: unhandled value kind");
  }

  // Resolve one native argument to an ET-VK ValueRef, materializing scalar and
  // list literals as fresh graph values.
  VkRef resolve_arg(const Argument& arg) {
    switch (arg.kind()) {
      case ArgKind::None:
        return none_ref_;
      case ArgKind::Tensor: {
        const ValueId t = arg.as_tensor().id;
        return valid(t) ? vref_at(t) : none_ref_;
      }
      case ArgKind::Int: {
        const IntArg& a = arg.as_int();
        return valid(a.id) ? vref_at(a.id)
                           : graph_->add_scalar<int64_t>(a.value);
      }
      case ArgKind::Float: {
        const FloatArg& a = arg.as_float();
        return valid(a.id) ? vref_at(a.id)
                           : graph_->add_scalar<double>(a.value);
      }
      case ArgKind::Bool: {
        const BoolArg& a = arg.as_bool();
        return valid(a.id) ? vref_at(a.id) : graph_->add_scalar<bool>(a.value);
      }
      case ArgKind::IntList: {
        const IntListArg& list = arg.as_int_list();
        if (list.ids.empty()) {
          return graph_->add_scalar_list(std::vector<int64_t>(list.values));
        }
        if (list.ids.size() != list.values.size()) {
          throw std::runtime_error(
              "vulkan: symbolic IntList ids and values must have equal size");
        }
        std::vector<VkRef> refs;
        refs.reserve(list.values.size());
        for (size_t i = 0; i < list.values.size(); ++i) {
          refs.push_back(
              valid(list.ids.at(i))
                  ? vref_at(list.ids.at(i))
                  : graph_->add_scalar<int64_t>(list.values[i]));
        }
        return graph_->add_value_list(std::move(refs));
      }
      case ArgKind::FloatList:
        return graph_->add_scalar_list(
            std::vector<double>(arg.as_float_list().values));
      case ArgKind::BoolList:
        return graph_->add_scalar_list(
            std::vector<bool>(arg.as_bool_list().values));
      case ArgKind::String:
        return graph_->add_string(std::string(arg.as_string().value));
      case ArgKind::ScalarType:
        return graph_->add_scalar<int64_t>(
            static_cast<int64_t>(arg.as_scalar_type().value));
      case ArgKind::TensorList: {
        const std::vector<ValueId>& ids = arg.as_tensor_list().ids;
        std::vector<VkRef> refs(ids.size());
        std::transform(ids.begin(), ids.end(), refs.begin(), [this](ValueId e) {
          return valid(e) ? vref_at(e) : none_ref_;
        });
        return graph_->add_value_list(std::move(refs));
      }
      case ArgKind::OptionalTensorList: {
        const std::vector<ValueId>& ids = arg.as_optional_tensor_list().ids;
        std::vector<VkRef> refs(ids.size());
        std::transform(ids.begin(), ids.end(), refs.begin(), [this](ValueId e) {
          return valid(e) ? vref_at(e) : none_ref_;
        });
        return graph_->add_value_list(std::move(refs));
      }
      case ArgKind::Graph:
        throw std::runtime_error(
            "vulkan: higher-order-op subgraphs not supported");
    }
    throw std::runtime_error("vulkan: unhandled argument kind");
  }

  // TensorRefs are prepacked by their consumer. Only materialized tensors need
  // a clone.
  VkRef in_layout(
      ValueId id,
      VkRef ref,
      utils::GPUMemoryLayout layout,
      std::optional<utils::StorageType> storage = std::nullopt) {
    if (!valid(id) || graph_->val_is_tref(ref) || !g().value(id).is_tensor() ||
        (layout_at(id) == layout && (!storage || storage_at(id) == *storage))) {
      return ref;
    }
    return repack(ref, g().value(id), storage.value_or(storage_at(id)), layout);
  }

  VkRef tensor_list_in_layout(
      const TensorListArg& list,
      utils::GPUMemoryLayout layout,
      std::optional<utils::StorageType> storage) {
    std::vector<VkRef> refs;
    refs.reserve(list.ids.size());
    std::unordered_map<ValueId, VkRef> converted;
    for (const ValueId id : list.ids) {
      auto [it, inserted] = converted.try_emplace(id, none_ref_);
      if (inserted && valid(id)) {
        it->second = in_layout(id, vref_at(id), layout, storage);
      }
      refs.push_back(it->second);
    }
    return graph_->add_value_list(std::move(refs));
  }

  // Insert a same-shape clone into a fresh width-packed tensor when an
  // activation's current layout or storage cannot satisfy its consumer.
  VkRef repack_to_width(VkRef src, const Value& v, utils::StorageType storage) {
    return repack(src, v, storage, utils::kWidthPacked);
  }

  VkRef repack(
      VkRef src,
      const Value& v,
      utils::StorageType storage,
      utils::GPUMemoryLayout layout) {
    if (storage == utils::kTexture3D &&
        exceeds_texture_limit(
            v.tensor_meta(),
            layout,
            graph_->context()->adapter_ptr()->max_texture3d_dim())) {
      throw std::runtime_error(
          "vulkan: repack exceeds the device's 3D texture limit");
    }
    const std::vector<int64_t>& sizes = v.tensor_meta().sizes;
    const VkRef dst = graph_->add_tensor(
        sizes,
        to_vk_dtype(device_dtype(v.tensor_meta().dtype)),
        storage,
        layout);
    std::vector<VkRef> args = {src, none_ref_, dst};
    VK_GET_OP_FN("aten.clone.default")(*graph_, args);
    return dst;
  }

  // ET-VK conv and linear require a real bias tensor, but the native graph
  // carries bias=None for bias-free layers. Synthesize a zero bias shaped
  // [out_channels] in the weight's dtype. A transposed conv weight is
  // [in_channels, out_channels / groups, ...].
  //
  // Finds the weight by argument name, which is what the current op set gives
  // us; a schema-driven lookup would be needed for anything beyond conv/linear.
  static const Argument* find_input(const Node& n, std::string_view name) {
    const auto it = std::find_if(
        n.inputs.begin(), n.inputs.end(), [name](const NamedArgument& na) {
          return na.name == name;
        });
    return it == n.inputs.end() ? nullptr : &it->arg;
  }

  static bool
  constant_bool_input(const Node& n, std::string_view name, bool fallback) {
    const Argument* arg = find_input(n, name);
    if (arg == nullptr) {
      return fallback;
    }
    if (arg->kind() != ArgKind::Bool || valid(arg->as_bool().id)) {
      throw std::runtime_error(
          "vulkan: '" + std::string(name) + "' must be a constant bool");
    }
    return arg->as_bool().value;
  }

  static int64_t
  constant_int_input(const Node& n, std::string_view name, int64_t fallback) {
    const Argument* arg = find_input(n, name);
    if (arg == nullptr) {
      return fallback;
    }
    if (arg->kind() != ArgKind::Int || valid(arg->as_int().id)) {
      throw std::runtime_error(
          "vulkan: '" + std::string(name) + "' must be a constant int");
    }
    return arg->as_int().value;
  }

  VkRef synth_zero_bias(const Node& n) {
    const auto weight = std::find_if(
        n.inputs.begin(), n.inputs.end(), [](const NamedArgument& na) {
          return na.name == "weight" && na.arg.kind() == ArgKind::Tensor &&
              valid(na.arg.as_tensor().id);
        });
    if (weight == n.inputs.end()) {
      throw std::runtime_error(
          "vulkan: cannot synthesize a bias (no weight argument found)");
    }
    const TensorMeta& m = meta_of(weight->arg.as_tensor().id);
    if (m.sizes.empty()) {
      throw std::runtime_error(
          "vulkan: cannot synthesize a bias from a scalar weight");
    }
    const bool transposed = constant_bool_input(n, "transposed", false);
    const int64_t out_channels = transposed
        ? m.sizes.at(1) * constant_int_input(n, "groups", 1)
        : m.sizes[0];
    const ScalarType dtype = device_dtype(m.dtype);
    const TensorMeta bias_meta{
        .dtype = dtype,
        .sizes = {out_channels},
    };
    synth_bias_.emplace_back(logical_nbytes(bias_meta), 0);
    return graph_->add_tensorref(
        {out_channels}, to_vk_dtype(dtype), synth_bias_.back().data());
  }

  // A data-less mutable buffer starts as zeros. Every such buffer prepacks from
  // one shared host zero block sized for the largest of them.
  VkRef zero_initialized_tensor(const Value& v, ValueId native_id) {
    if (zero_state_.empty()) {
      size_t nbytes = 0;
      for (const DataBinding& b : method_.data_bindings) {
        if (b.mutated && !b.has_data) {
          nbytes = std::max(nbytes, logical_nbytes(device_meta(b.value_id)));
        }
      }
      zero_state_.assign(nbytes, 0);
    }
    const std::vector<int64_t>& sizes = v.tensor_meta().sizes;
    const vkapi::ScalarType dt =
        to_vk_dtype(device_dtype(v.tensor_meta().dtype));
    const VkRef source = graph_->add_tensorref(sizes, dt, zero_state_.data());
    const VkRef tensor = graph_->add_tensor(
        sizes,
        dt,
        storage_at(native_id),
        layout_at(native_id),
        memory_plan_.allocation_id(native_id));
    VK_GET_OP_FN("et_vk.prepack.default")(*graph_, {source, tensor});
    return tensor;
  }

  // log_softmax over a dim of one element is exactly 0, or NaN where x is not
  // finite, which x - x gives; ET-VK's log(sum(exp)) is an ulp or so off.
  bool dispatch_unit_log_softmax(const Node& n, const std::string& key) {
    const Argument* self = find_input(n, "self");
    if (key != "aten._log_softmax.default" || self == nullptr ||
        self->kind() != ArgKind::Tensor) {
      return false;
    }
    const TensorMeta& meta = meta_of(self->as_tensor().id);
    const auto rank = static_cast<int64_t>(meta.sizes.size());
    int64_t dim = constant_int_input(n, "dim", -1);
    dim = dim < 0 ? dim + rank : dim;
    if (dim < 0 || dim >= rank || meta.sizes[dim] != 1 ||
        (!meta.lower_bounds.empty() && meta.lower_bounds[dim] != 1)) {
      return false;
    }
    // x is read in the output's storage and layout, as softmax reads it.
    const ValueId in_id = self->as_tensor().id;
    const ValueId out_id = n.outputs.at(0).value_id;
    const VkRef out = vref_at(out_id);
    VkRef x = resolve_arg(*self);
    if (!graph_->val_is_tref(x) &&
        (graph_->storage_type_of(x) != graph_->storage_type_of(out) ||
         graph_->hashed_layout_of(x) != graph_->hashed_layout_of(out))) {
      x = repack(x, g().value(in_id), storage_at(out_id), layout_at(out_id));
    }
    VK_GET_OP_FN("aten.sub.Tensor")
    (*graph_, {x, x, graph_->add_scalar<double>(1.0), out});
    return true;
  }

  // ET-VK's texture reductions write the reduced dims as size 1 whatever
  // keepdim says (its own partitioner sends them only keepdim=True), so a
  // keepdim=False reduction writes a keepdim temporary and squeeze_copy then
  // drops the reduced dims. Buffer inputs take ET-VK's per-row path, which
  // honors keepdim, or are rejected by ET-VK.
  bool dispatch_squeezed_reduce(const Node& n, const std::string& key) {
    const Argument* self = find_input(n, "self");
    const Argument* dims = find_input(n, "dim");
    if (std::ranges::find(kReduceOps, key) == kReduceOps.end() ||
        constant_bool_input(n, "keepdim", false) || self == nullptr ||
        self->kind() != ArgKind::Tensor) {
      return false;
    }
    std::vector<int64_t> reduced_dims;
    const bool listed = dims != nullptr && dims->kind() == ArgKind::IntList &&
        dims->as_int_list().ids.empty();
    if (listed && !dims->as_int_list().values.empty()) {
      reduced_dims = dims->as_int_list().values;
    } else if (
        (dims == nullptr || dims->kind() == ArgKind::None ||
         (listed && dims->as_int_list().values.empty())) &&
        meta_of(self->as_tensor().id).sizes.size() == 1) {
      // A rank-1 reduction over every dim (None or []) reduces dim 0.
      reduced_dims = {0};
    } else {
      return false;
    }
    const bool every_dim = !listed || dims->as_int_list().values.empty();
    const auto rank =
        static_cast<int64_t>(meta_of(self->as_tensor().id).sizes.size());
    std::vector<int64_t> squeezed(reduced_dims.size());
    std::ranges::transform(reduced_dims, squeezed.begin(), [rank](int64_t dim) {
      return dim < 0 ? dim + rank : dim;
    });
    std::ranges::sort(squeezed);
    if (std::ranges::adjacent_find(squeezed) != squeezed.end()) {
      throw std::runtime_error("vulkan: " + key + " repeats a reduced dim");
    }
    const VkRef input = resolve_arg(*self);
    if (graph_->is_buffer_storage(input)) {
      return false;
    }
    std::vector<int64_t> sizes = graph_->sizes_of(input);
    for (const int64_t dim : squeezed) {
      sizes.at(static_cast<size_t>(dim)) = 1;
    }
    const VkRef out = vref_at(n.outputs.at(0).value_id);
    VkRef reduced = graph_->add_tensor(
        sizes,
        graph_->dtype_of(out),
        graph_->storage_type_of(input),
        graph_->estimate_memory_layout_of(input));
    std::vector<VkRef> args;
    for (const NamedArgument& na : n.inputs) {
      if (na.name == "dim" && every_dim) {
        args.push_back(graph_->add_scalar_list(std::vector<int64_t>{0}));
        continue;
      }
      args.push_back(
          na.name == "keepdim"    ? graph_->add_scalar<bool>(true)
              : na.name == "self" ? input
                                  : resolve_arg(na.arg));
    }
    args.push_back(reduced);
    VK_GET_OP_FN(key)(*graph_, args);
    // squeeze_copy's permute needs its input stored and packed like its output.
    if (graph_->storage_type_of(reduced) != graph_->storage_type_of(out) ||
        graph_->packed_dim_of(reduced) != graph_->packed_dim_of(out)) {
      const VkRef repacked = graph_->add_tensor(
          sizes,
          graph_->dtype_of(out),
          graph_->storage_type_of(out),
          graph_->estimate_memory_layout_of(out));
      VK_GET_OP_FN("aten.clone.default")
      (*graph_, {reduced, none_ref_, repacked});
      reduced = repacked;
    }
    // A buffer squeeze_copy shifts the dims it stores down on every resize,
    // which keeps only a single dim right, so squeeze one dim per node, highest
    // first, which shifts no dim still to squeeze.
    for (auto dim = squeezed.rbegin(); dim != squeezed.rend(); ++dim) {
      sizes.erase(sizes.begin() + *dim);
      const VkRef next = std::next(dim) == squeezed.rend()
          ? out
          : graph_->add_tensor(
                sizes,
                graph_->dtype_of(out),
                graph_->storage_type_of(out),
                graph_->estimate_memory_layout_of(out));
      VK_GET_OP_FN("aten.squeeze_copy.dims")
      (*graph_,
       {reduced, graph_->add_scalar_list(std::vector<int64_t>{*dim}), next});
      reduced = next;
    }
    return true;
  }

  // A squeeze of a scalar is a copy: ET-VK's squeeze_copy reads its input's
  // first size, which a scalar does not have.
  bool dispatch_scalar_squeeze(const Node& n, const std::string& key) {
    const Argument* self = find_input(n, "self");
    if (!key.starts_with("aten.squeeze_copy.") || self == nullptr ||
        self->kind() != ArgKind::Tensor ||
        !meta_of(self->as_tensor().id).sizes.empty()) {
      return false;
    }
    VK_GET_OP_FN("aten.clone.default")
    (*graph_,
     {resolve_arg(*self), none_ref_, vref_at(n.outputs.at(0).value_id)});
    return true;
  }

  // ET-VK has no symbolic neg, so -a runs as sub(0, a), which ET-VK computes in
  // int32. An int literal must negate within int32. A symbolic operand must be
  // a graph input's size whose serialized upper bound is within int32: every
  // execution checks input sizes against their bounds, so -a stays
  // representable.
  void dispatch_symbolic_neg(const Node& n) {
    if (n.inputs.size() != 1 || n.outputs.size() != 1 ||
        n.inputs.front().arg.kind() != ArgKind::Int) {
      throw std::runtime_error("vulkan: symbolic neg takes one int operand");
    }
    const IntArg& operand = n.inputs.front().arg.as_int();
    constexpr int64_t kMax = std::numeric_limits<int32_t>::max();
    if (!valid(operand.id)) {
      if (operand.value < -kMax || operand.value > kMax) {
        throw std::runtime_error(
            "vulkan: symbolic neg of " + std::to_string(operand.value) +
            " does not fit int32");
      }
    } else if (!size_within_int32(operand.id)) {
      throw std::runtime_error(
          "vulkan: symbolic neg supports graph input sizes bounded within "
          "int32 and int32 literals only");
    }
    VK_GET_OP_FN("sub")
    (*graph_,
     {graph_->add_scalar<int64_t>(0),
      resolve_arg(n.inputs.front().arg),
      vref_at(n.outputs.front().value_id)});
  }

  // Whether symbolic `id` is a graph input's size, at a literal dim, whose
  // upper bound fits int32.
  bool size_within_int32(ValueId id) const {
    const NodeId producer = g().value(id).producer_id;
    if (!valid(producer)) {
      return false;
    }
    const Node& node = g().node(producer);
    if (!node.is_call() || registry_key(node.target) != "sym_size.int") {
      return false;
    }
    const Argument* self = find_input(node, "self");
    const Argument* dim = find_input(node, "dim");
    if (self == nullptr || self->kind() != ArgKind::Tensor || dim == nullptr ||
        dim->kind() != ArgKind::Int || valid(dim->as_int().id) ||
        std::ranges::find(g().input_ids, self->as_tensor().id) ==
            g().input_ids.end()) {
      return false;
    }
    const std::vector<int64_t>& sizes = meta_of(self->as_tensor().id).sizes;
    const auto rank = static_cast<int64_t>(sizes.size());
    int64_t d = dim->as_int().value;
    d = d < 0 ? d + rank : d;
    return d >= 0 && d < rank &&
        sizes[static_cast<size_t>(d)] <= std::numeric_limits<int32_t>::max();
  }

  TensorMeta device_meta(ValueId id) const {
    const TensorMeta& m = meta_of(id);
    return TensorMeta{.dtype = device_dtype(m.dtype), .sizes = m.sizes};
  }

  void dispatch(const Node& n) {
    if (n.target == "_operator.neg") {
      dispatch_symbolic_neg(n);
      return;
    }
    const std::string key = registry_key(n.target);
    if (dispatch_scalar_squeeze(n, key)) {
      return;
    }
    if (dispatch_squeezed_reduce(n, key) || dispatch_unit_log_softmax(n, key)) {
      return;
    }
    if (!VK_HAS_OP(key)) {
      throw std::runtime_error(
          "vulkan: unsupported op '" + key + "' (target " + n.target + ")");
    }
    // ET-VK runs every rank-3 convolution as a forward conv1d, ignoring
    // transposed and output_padding.
    if (key == "aten.convolution.default" &&
        constant_bool_input(n, "transposed", false)) {
      const Argument* input = find_input(n, "input");
      if (input != nullptr && input->kind() == ArgKind::Tensor &&
          meta_of(input->as_tensor().id).sizes.size() == 3) {
        throw std::runtime_error(
            "vulkan: transposed 1D convolution is not supported");
      }
    }
    const bool width = is_width_packed_op(key);
    const bool binds_output = binds_output_storage(key);
    std::optional<utils::StorageType> output_storage;
    if (converts_activation_storage(key) || binds_output) {
      const auto output =
          std::ranges::find_if(n.outputs, [this](const Output& candidate) {
            return valid(candidate.value_id) &&
                g().value(candidate.value_id).is_tensor();
          });
      if (output != n.outputs.end()) {
        output_storage = storage_at(output->value_id);
      }
    }

    std::optional<utils::GPUMemoryLayout> output_layout;
    for_each_output_value(n, [&](ValueId id) {
      if (!output_layout && g().value(id).is_tensor()) {
        output_layout = layout_at(id);
      }
    });

    std::vector<VkRef> args;
    args.reserve(n.inputs.size() + 1);
    const bool tensors_in_output_layout =
        output_layout && !binds_output && matches_input_layout_to_output(key);
    for (const NamedArgument& na : n.inputs) {
      if (na.name == "bias" && na.arg.kind() == ArgKind::None &&
          requires_bias_tensor(key)) {
        args.push_back(synth_zero_bias(n));
        continue;
      }
      // Layout assignment packs a width-packed op's neighbors along width,
      // which leaves an op that reads and writes one packing, such as a
      // reduction, expand or cat, with inputs in another packing. Ops that
      // read `self` or bind tensor inputs in the output's storage convert them
      // below.
      const auto* list = tensor_list_using_output_layout(key, na.arg);
      VkRef a = output_layout && list
          ? tensor_list_in_layout(*list, *output_layout, output_storage)
          : resolve_arg(na.arg);
      if (tensors_in_output_layout && na.arg.kind() == ArgKind::Tensor) {
        a = in_layout(na.arg.as_tensor().id, a, *output_layout);
      }
      if (width && na.arg.kind() == ArgKind::Tensor) {
        const ValueId value_id = na.arg.as_tensor().id;
        if (valid(value_id)) {
          const Value& v = g().value(value_id);
          const bool activation = v.role == ValueRole::Intermediate ||
              v.role == ValueRole::UserInput;
          const bool storage_mismatch = output_storage.has_value() &&
              (binds_output || is_activation_input(key, na.name)) &&
              storage_at(value_id) != *output_storage;
          // The fused SDPA shaders index buffers as contiguous rows.
          const bool strided_buffer = key == "et_vk.sdpa.default" &&
              graph_->val_is_tensor(a) && graph_->is_buffer_storage(a) &&
              !graph_->is_contiguous(a);
          if ((activation || binds_output) &&
              (layout_at(value_id) != utils::kWidthPacked || storage_mismatch ||
               strided_buffer)) {
            a = repack_to_width(
                a, v, output_storage.value_or(storage_at(value_id)));
          }
        }
      }
      // ET-VK's convolution reads only channels-packed activations.
      if (key == "aten.convolution.default" && na.name == "input" &&
          na.arg.kind() == ArgKind::Tensor && valid(na.arg.as_tensor().id) &&
          layout_at(na.arg.as_tensor().id) != utils::kChannelsPacked) {
        const ValueId value_id = na.arg.as_tensor().id;
        a = repack(
            a,
            g().value(value_id),
            storage_at(value_id),
            utils::kChannelsPacked);
      }
      // ET-VK's softmax reads its input in the output's storage type and, for
      // textures, its layout.
      if ((key == "aten._softmax.default" ||
           key == "aten._log_softmax.default") &&
          na.name == "self" && na.arg.kind() == ArgKind::Tensor &&
          valid(na.arg.as_tensor().id) && !graph_->val_is_tref(a)) {
        const ValueId out_id = n.outputs.at(0).value_id;
        const VkRef out = vref_at(out_id);
        if (graph_->storage_type_of(a) != graph_->storage_type_of(out) ||
            graph_->hashed_layout_of(a) != graph_->hashed_layout_of(out)) {
          a = repack(
              a,
              g().value(na.arg.as_tensor().id),
              storage_at(out_id),
              layout_at(out_id));
        }
      }
      if (reads_self_as_output(key) && na.name == "self" &&
          na.arg.kind() == ArgKind::Tensor && valid(na.arg.as_tensor().id)) {
        const ValueId in_id = na.arg.as_tensor().id;
        ValueId out_id = kInvalid;
        for_each_output_value(n, [&](ValueId id) { out_id = id; });
        if (valid(out_id) &&
            (layout_at(in_id) != layout_at(out_id) ||
             storage_at(in_id) != storage_at(out_id))) {
          a = repack(
              a, g().value(in_id), storage_at(out_id), layout_at(out_id));
        }
      }
      if (!width && output_storage.has_value() && binds_output &&
          na.arg.kind() == ArgKind::Tensor && !graph_->val_is_tref(a)) {
        const ValueId in_id = na.arg.as_tensor().id;
        if (valid(in_id) && storage_at(in_id) != *output_storage) {
          a = repack(a, g().value(in_id), *output_storage, layout_at(in_id));
        }
      }
      args.push_back(a);
    }

    // Outputs: a single tensor output is appended directly; otherwise every
    // output ref is grouped into one ValueList, which is ET-VK's multi-return
    // and Tensor[] calling convention, even for a one-element Tensor[].
    std::vector<VkRef> outs;
    for_each_output_value(
        n, [&](ValueId output_id) { outs.push_back(vref_at(output_id)); });
    // ET-VK's embedding and convolution only write channels-packed outputs.
    if ((key == "aten.embedding.default" ||
         key == "aten.convolution.default") &&
        outs.size() == 1 &&
        graph_->packed_dim_of(outs[0]) != vkcompute::WHCN::kChannelsDim) {
      const VkRef tmp = graph_->add_tensor(
          graph_->sizes_of(outs[0]),
          graph_->dtype_of(outs[0]),
          graph_->storage_type_of(outs[0]),
          utils::kChannelsPacked);
      args.push_back(tmp);
      VK_GET_OP_FN(key)(*graph_, args);
      std::vector<VkRef> clone_args = {tmp, none_ref_, outs[0]};
      VK_GET_OP_FN("aten.clone.default")(*graph_, clone_args);
      return;
    }
    const bool returns_list =
        std::ranges::any_of(n.outputs, [](const Output& output) {
          return output.kind == OutputValueKind::TensorList;
        });
    if (outs.size() == 1 && !returns_list) {
      args.push_back(outs[0]);
    } else if (!outs.empty()) {
      args.push_back(graph_->add_value_list(std::move(outs)));
    }

    VK_GET_OP_FN(key)(*graph_, args);
  }

  bool is_dynamic(ValueId id) const {
    return !meta_of(id).lower_bounds.empty();
  }

  void add_input_sizes_resize(const Node& n) {
    graph_->execute_nodes().emplace_back(new vkcompute::ExecuteNode(
        resize_to_input_sizes,
        {vref_at(n.outputs.at(0).value_id), resolve_arg(n.inputs.at(0).arg)}));
  }

  void add_view_resize(const Node& n) {
    graph_->execute_nodes().emplace_back(new vkcompute::ExecuteNode(
        resize_view,
        {vref_at(n.outputs.at(0).value_id),
         resolve_arg(n.inputs.at(0).arg),
         resolve_arg(n.inputs.at(1).arg)}));
  }

  void index_output_kinds() {
    symint_.assign(g().values.size(), 0);
    for (const NodeId node_id : nodes_) {
      for (const Output& output : g().node(node_id).outputs) {
        if (output.kind == OutputValueKind::Int && valid(output.value_id)) {
          checked_slot(symint_, output.value_id, "symint") = 1;
        }
      }
    }
  }

  // The bindings live in the Method copy owned by this executable, so the
  // indexed pointers stay valid.
  void index_bindings() {
    binding_.assign(g().values.size(), nullptr);
    for (const DataBinding& b : method_.data_bindings) {
      if (in_bounds(b.value_id, binding_.size())) {
        binding_.at(static_cast<size_t>(b.value_id)) = &b;
      }
    }
  }

  // A view only forwards its base, so a write through it stays private while
  // every value up the alias chain has this single reader.
  bool is_observed(ValueId id) const {
    const Value& value = g().value(id);
    if ((value.role != ValueRole::Intermediate &&
         value.role != ValueRole::UserInput) ||
        value.consumer_ids.size() != 1 ||
        std::ranges::find(outputs_, id) != outputs_.end()) {
      return true;
    }
    return valid(value.alias_id) && is_observed(value.alias_id);
  }

  // Functional in-place ops run out of place (detach_in_place_outputs), so
  // their input is never written and must not keep a view of it from being
  // materialized.
  void unmark_functional_in_place_mutations() {
    for (const NodeId nid : nodes_) {
      Node& n = method_.graph.node(nid);
      if (n.is_call() && is_functional_in_place(n.target) &&
          !n.inputs.empty() && n.inputs[0].arg.kind() == ArgKind::Tensor &&
          valid(n.inputs[0].arg.as_tensor().id) &&
          !is_observed(n.inputs[0].arg.as_tensor().id)) {
        n.inputs[0].mutated = false;
      }
    }
  }

  // A functional kernel whose output views its input binds one storage for
  // both read and write. ET-VK records only the last binding's access, so the
  // write is forgotten and the next reader of the output gets no barrier. Such
  // ops run out of place instead, which is only equivalent while nothing else
  // reads the mutated tensor. Runs after layout assignment so the detached
  // output keeps its input's layout and storage.
  void detach_in_place_outputs() {
    for (const NodeId nid : nodes_) {
      const Node& n = g().node(nid);
      if (!n.is_call() || !is_functional_in_place(n.target) ||
          n.inputs.empty() || n.inputs[0].arg.kind() != ArgKind::Tensor ||
          n.outputs.size() != 1) {
        continue;
      }
      const ValueId self_id = n.inputs[0].arg.as_tensor().id;
      const ValueId out_id = n.outputs[0].value_id;
      if (!valid(self_id) || !valid(out_id) ||
          g().value(out_id).alias_id != self_id) {
        continue;
      }
      const Value& self = g().value(self_id);
      if (is_observed(self_id)) {
        throw std::runtime_error(
            "vulkan: node '" + n.name + "' (" + n.target +
            "): in-place update of '" + self.name +
            "' is read elsewhere; only an unshared input can run out of place");
      }
      method_.graph.value(out_id).alias_id = kInvalid;
    }
  }

  void plan_allocations() {
    std::vector<AllocationRequest> requests;
    requests.reserve(g().values.size());
    for (ValueId id = 0; id < static_cast<ValueId>(g().values.size()); ++id) {
      const Value& value = g().value(id);
      if (!value.is_tensor()) {
        continue;
      }
      if (valid(value.alias_id) || value.role == ValueRole::Parameter ||
          value.role == ValueRole::ConstantTensor) {
        continue;
      }
      const DataBinding* binding = binding_at(id);
      // Prepacked values get a dedicated allocation during prepack.
      if (binding != nullptr && (binding->has_data || binding->mutated)) {
        continue;
      }
      if (!is_active(value)) {
        continue;
      }
      requests.push_back(AllocationRequest{
          .value_id = id,
          .size_bytes = logical_nbytes(value.tensor_meta()),
          .memory_kind = memory_kind(storage_at(id)),
      });
    }
    memory_plan_ = plan_memory(g(), requests);
  }

  struct StateWriteback {
    ValueId output;
    ValueId source_root;
    VkRef src;
  };

  void emit_state_writebacks(std::map<ValueId, StateWriteback>& pending) {
    std::unordered_map<ValueId, size_t> readers;
    for (const auto& [target, copy] : pending) {
      ++readers[copy.source_root];
    }
    std::vector<ValueId> ready;
    for (const auto& [target, copy] : pending) {
      if (!readers.contains(target)) {
        ready.push_back(target);
      }
    }
    while (!pending.empty()) {
      if (ready.empty()) {
        // Every remaining target has a reader. With one source per copy,
        // these are disjoint cycles. Snapshot one source before overwriting it.
        auto& [target, copy] = *pending.begin();
        copy.src = repack(
            copy.src,
            g().value(copy.output),
            storage_at(target),
            layout_at(target));
        writeback_bytes_ += logical_nbytes(device_meta(copy.output));
        ready.push_back(copy.source_root);
        continue;
      }
      const ValueId target = ready.back();
      ready.pop_back();
      const StateWriteback copy = pending.at(target);
      pending.erase(target);
      writeback_bytes_ += logical_nbytes(device_meta(copy.output));
      VK_GET_OP_FN("aten.clone.default")
      (*graph_, {copy.src, none_ref_, vref_at(target)});
      if (--readers.at(copy.source_root) == 0 &&
          pending.contains(copy.source_root)) {
        ready.push_back(copy.source_root);
      }
    }
  }

  std::string state_shape_error(ValueId output, ValueId target) {
    return "vulkan: mutation output '" + g().value(output).name +
        "' must match the shape and dtype of buffer '" +
        binding_at(target)->key + "'";
  }

  void validate_state_mutations() {
    for (size_t i = 0; i < method_.output_specs.size(); ++i) {
      const OutputSpec& spec = method_.output_specs[i];
      if (spec.kind == OutputKind::UserOutput) {
        continue;
      }
      if (spec.kind == OutputKind::UserInputMutation) {
        throw std::runtime_error(
            "vulkan: mutation of user input '" +
            g().value(spec.target_id).name +
            "' is not supported; results are not copied back to the caller");
      }
      const ValueId output = outputs_.at(i);
      const ValueId target = spec.target_id;
      const DataBinding& binding = *binding_at(target);
      if (!binding.mutated) {
        throw std::runtime_error(
            "vulkan: mutation target '" + binding.key + "' is bound read-only");
      }
      const TensorMeta& meta = meta_of(output);
      if (meta.dtype != meta_of(target).dtype ||
          meta.sizes != meta_of(target).sizes) {
        throw std::runtime_error(state_shape_error(output, target));
      }
    }
  }

  void add_state_writebacks() {
    std::map<ValueId, StateWriteback> pending;
    for (size_t i = 0; i < method_.output_specs.size(); ++i) {
      const OutputSpec& spec = method_.output_specs[i];
      if (spec.kind != OutputKind::BufferMutation) {
        continue;
      }
      const ValueId output = outputs_.at(i);
      const ValueId target = spec.target_id;
      if (output == target || logical_numel(meta_of(output)) == 0) {
        continue;
      }
      const VkRef dst = vref_at(target);
      const VkRef src = vkcompute::prepack_standard_like(
          *graph_, vref_at(output), dst, /*passthrough=*/true);
      if (is_dynamic(output) || is_dynamic(target)) {
        graph_->execute_nodes().emplace_back(new vkcompute::ExecuteNode(
            [mismatch = state_shape_error(output, target)](
                ComputeGraph* graph, const auto&, const auto& refs) {
              if (graph->sizes_of(refs.at(0)) != graph->sizes_of(refs.at(1))) {
                throw std::runtime_error(mismatch);
              }
            },
            {src, dst}));
      }
      const ValueId root = alias_root(g(), output);
      if (root == target &&
          same_element_order(meta_of(output), meta_of(target))) {
        continue;
      }
      pending.emplace(target, StateWriteback{output, root, src});
    }
    if (!pending.empty()) {
      emit_state_writebacks(pending);
    }
  }

  std::vector<ValueId> value_dependencies(const Value& v) const {
    if (v.kind() == ValueKind::List) {
      std::vector<ValueId> ids;
      std::ranges::copy_if(
          v.content_ids(), std::back_inserter(ids), [](ValueId id) {
            return valid(id);
          });
      return ids;
    }
    if (v.is_tensor() && valid(v.alias_id)) {
      return {v.alias_id};
    }
    return {};
  }

  // Creates values dependencies first: a view or list may precede the values
  // it refers to, e.g. when a pass appends the source of an existing view.
  void make_values(const Package& package) {
    none_ref_ = graph_->add_none();
    vref_.assign(g().values.size(), -1);
    std::vector<bool> on_path(g().values.size());
    std::vector<ValueId> stack;
    for (ValueId root = 0; root < static_cast<ValueId>(g().values.size());
         ++root) {
      stack.push_back(root);
      while (!stack.empty()) {
        const ValueId id = stack.back();
        if (vref_at(id) >= 0) {
          stack.pop_back();
          continue;
        }
        const Value& v = g().values[id];
        on_path.at(id) = true;
        const std::vector<ValueId> deps = value_dependencies(v);
        const auto missing = std::ranges::find_if(
            deps, [this](ValueId dep) { return vref_at(dep) < 0; });
        if (missing != deps.end()) {
          if (on_path.at(*missing)) {
            throw std::runtime_error(
                "vulkan: value '" + v.name + "' depends on itself");
          }
          stack.push_back(*missing);
          continue;
        }
        try {
          vref_at(id) = make_value(package, v, id);
        } catch (const std::exception& e) {
          throw std::runtime_error(
              "vulkan: value[" + std::to_string(id) + "] '" + v.name +
              "': " + e.what());
        }
        on_path.at(id) = false;
        stack.pop_back();
      }
    }
  }

  // ET-VK views share their source's base address, so select is only a view
  // at index 0.
  void check_view_offset(const Node& n) const {
    if (registry_key(n.target) != "aten.select.int") {
      return;
    }
    const auto arg = [&n](std::string_view name) -> const IntArg* {
      const auto it = std::ranges::find(n.inputs, name, &NamedArgument::name);
      return it == n.inputs.end() || it->arg.kind() != ArgKind::Int ||
              valid(it->arg.as_int().id)
          ? nullptr
          : &it->arg.as_int();
    };
    const IntArg* dim = arg("dim");
    const IntArg* index = arg("index");
    const std::vector<int64_t>& sizes =
        g().value(n.inputs.at(0).arg.as_tensor().id).tensor_meta().sizes;
    const int64_t ndim = static_cast<int64_t>(sizes.size());
    if (dim == nullptr || index == nullptr || dim->value < -ndim ||
        dim->value >= ndim) {
      throw std::runtime_error("vulkan: select view needs a constant index");
    }
    const int64_t extent =
        sizes.at(dim->value < 0 ? dim->value + ndim : dim->value);
    if (index->value != 0 && index->value != -extent) {
      throw std::runtime_error(
          "vulkan: select view at a nonzero index is not supported");
    }
  }

  void build(const Package& package) {
    index_bindings();
    validate_state_mutations();
    // Unmarking first lets views that feed a functional in-place op become
    // copies too; layout assignment then sees the final aliases.
    unmark_functional_in_place_mutations();
    for (const NodeId id :
         vulkan::materialize_dynamic_view_copies(method_.graph)) {
      view_copies_.insert(id);
    }
    assign_layouts();
    // Width-packed buffers can alias strided writebacks into a contiguous root.
    // Texture selection already accounts for the propagated layouts.
    std::vector<ValueId> width_packed_writebacks;
    for (size_t i = 0; i < method_.output_specs.size(); ++i) {
      const ValueId id = outputs_.at(i);
      if (method_.output_specs[i].kind == OutputKind::BufferMutation &&
          valid(g().value(id).alias_id) && storage_at(id) == utils::kBuffer &&
          layout_at(id) != utils::kWidthPacked &&
          !meta_of(id).is_contiguous() &&
          meta_of(alias_root(g(), id)).is_contiguous()) {
        width_packed_writebacks.push_back(id);
      }
    }
    if (!width_packed_writebacks.empty()) {
      assign_layouts(width_packed_writebacks);
    }
    materialize_packed_views();
    detach_in_place_outputs();
    index_output_kinds();
    validate_marked_zero_constants(package);
    plan_allocations();

    // 1. Materialize every native value as an ET-VK value.
    make_values(package);

    // 2. Register the region's inputs, creating host->device staging.
    input_staging_.resize(inputs_.size());
    std::transform(
        inputs_.begin(),
        inputs_.end(),
        input_staging_.begin(),
        [this](ValueId in) { return graph_->set_input_tensor(vref_at(in)); });

    // 3. Dispatch executable call nodes in schedule order.
    for (const NodeId nid : nodes_) {
      const Node& n = g().node(nid);
      if (!n.is_call()) {
        continue;
      }
      const std::string key = registry_key(n.target);
      if (is_metadata_only_view(key) &&
          std::ranges::all_of(n.outputs, [&](const Output& output) {
            return valid(output.value_id) &&
                valid(g().value(output.value_id).alias_id);
          })) {
        check_view_offset(n);
        if (key == "aten.view.default") {
          add_view_resize(n);
        } else if (is_dynamic(g().value(n.outputs.at(0).value_id).alias_id)) {
          throw std::runtime_error(
              "vulkan: node '" + n.name + "' (" + n.target +
              "): only aten.view can alias a dynamically shaped source");
        }
        continue;
      }
      if (key == "aten.view_copy.default") {
        add_view_resize(n);
      }
      // ET-VK runs a same-dtype or float/half _to_copy as a blit, which has no
      // resize hook, so its output would keep the sizes it was built with.
      if (key == "aten._to_copy.default") {
        add_input_sizes_resize(n);
      }
      try {
        dispatch(n);
      } catch (const std::exception& e) {
        throw std::runtime_error(
            "vulkan: node '" + n.name + "' (" + n.target + "): " + e.what());
      }
    }

    // 4. Register graph outputs. User outputs get host staging; mutation
    // outputs remain device-resident.
    output_staging_.reserve(outputs_.size());
    for (size_t i = 0; i < outputs_.size(); ++i) {
      const VkRef output = vref_at(outputs_[i]);
      const bool is_mutation = !method_.output_specs.empty() &&
          method_.output_specs.at(i).kind != OutputKind::UserOutput;
      if (is_mutation) {
        graph_->set_output_tensor(output, false);
        output_staging_.push_back(kNoOutputStaging);
      } else {
        const ScalarType output_type = meta_of(outputs_[i]).dtype;
        const vkapi::ScalarType staging_type = output_type == ScalarType::Half
            ? vkapi::kFloat
            : to_vk_dtype(device_dtype(output_type));
        output_staging_.push_back(
            graph_->set_output_tensor(output, staging_type));
      }
    }

    // 5. Write back only after staging user outputs that may alias the old
    // state.
    add_state_writebacks();
    for (const DataBinding& binding : method_.data_bindings) {
      if (binding.mutated && logical_numel(meta_of(binding.value_id)) != 0) {
        graph_->mark_persistent(vref_at(binding.value_id));
      }
    }

    // 6. Finalize and upload constants. TensorRef owns the remaining shared
    // references and releases each source after its final prepack consumer.
    source_constants_.clear();
    derived_constants_.clear();
    gguf_source_owners_.clear();
    graph_->prepare();
    graph_->prepare_pipelines();
    graph_->prepack();
  }
};

} // namespace

// cppcheck-suppress unusedFunction
std::unique_ptr<EngineExecutable> create_vulkan_engine_executable(
    const Method& method,
    const Package& package,
    VulkanConstantMaterializationTracker& materializations,
    VulkanMutableStateOwners& mutable_state_owners,
    const GraphConfig& config,
    size_t& writeback_bytes) {
  auto executable = std::make_unique<VulkanEngineExecutable>(
      method, package, materializations, mutable_state_owners, config);
  writeback_bytes = executable->writeback_bytes();
  return executable;
}

} // namespace ptn

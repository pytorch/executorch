// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlGraphBuilder.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include <ggml.h>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlTypes.h>
#include <executorch/backends/native/runtime/graph/Graph.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/backends/native/runtime/graph/Value.h>

namespace ptn::ggml_detail {
namespace {

constexpr std::string_view kTorchOpsPrefix = "torch.ops.";

} // namespace

std::string op_key(std::string_view target) {
  if (target.starts_with(kTorchOpsPrefix)) {
    target.remove_prefix(kTorchOpsPrefix.size());
  }
  return std::string(target);
}

const NamedArgument*
find_arg(const Node& node, std::string_view name, size_t positional) {
  const auto named = std::find_if(
      node.inputs.begin(), node.inputs.end(), [&](const NamedArgument& arg) {
        return arg.name == name;
      });
  if (named != node.inputs.end()) {
    return &*named;
  }
  return positional < node.inputs.size() ? &node.inputs[positional] : nullptr;
}

const NamedArgument&
require_arg(const Node& node, std::string_view name, size_t positional) {
  const NamedArgument* arg = find_arg(node, name, positional);
  if (arg == nullptr) {
    throw std::runtime_error(
        "ggml: op '" + node.target + "' is missing argument '" +
        std::string(name) + "'");
  }
  return *arg;
}

// cppcheck-suppress unusedFunction
std::optional<FillParameter> fill_parameter(std::string_view op) {
  if (op == "aten.scalar_tensor.default") {
    return FillParameter{"s", 0};
  }
  if (op == "aten.full.default" || op == "aten.full_like.default") {
    return FillParameter{"fill_value", 1};
  }
  return std::nullopt;
}

std::vector<ValueId> output_ids(const Node& node) {
  std::vector<ValueId> ids;
  for (const Output& output : node.outputs) {
    if (output.kind == OutputValueKind::TensorList) {
      std::ranges::copy_if(
          output.elem_ids, std::back_inserter(ids), [](ValueId id) {
            return valid(id);
          });
    } else if (valid(output.value_id)) {
      ids.push_back(output.value_id);
    }
  }
  return ids;
}

std::vector<int64_t> broadcast_shape(
    const std::vector<int64_t>& a,
    const std::vector<int64_t>& b) {
  const size_t rank = std::max(a.size(), b.size());
  std::vector<int64_t> out(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t x = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
    const int64_t y = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
    if (x != y && x != 1 && y != 1) {
      throw std::runtime_error("ggml: incompatible broadcast shapes");
    }
    out[i] = x == 1 ? y : x;
  }
  return out;
}

int64_t normalize_dim(int64_t dim, size_t rank) {
  if (dim < 0) {
    dim += static_cast<int64_t>(rank);
  }
  if (dim < 0 || dim >= static_cast<int64_t>(rank)) {
    throw std::runtime_error("ggml: tensor dimension is out of range");
  }
  return dim;
}

const ggml_tensor* storage_root(const ggml_tensor* tensor) {
  while (tensor->view_src != nullptr) {
    tensor = tensor->view_src;
  }
  return tensor;
}

// ggml's row gathers and scatters do not bounds-check: a stray row aborts on
// the CPU and reads or writes out of bounds on GPUs. Input bytes are empty
// while compiling.
void check_index_bytes(const InputSlot& input, int64_t rows) {
  if (input.bytes.empty()) {
    return;
  }
  const auto in_range = [rows](int64_t row) { return row >= 0 && row < rows; };
  bool ok = true;
  if (input.meta.dtype == ScalarType::Long) {
    std::vector<int64_t> indices(input.bytes.size() / sizeof(int64_t));
    std::memcpy(indices.data(), input.bytes.data(), input.bytes.size());
    ok = std::ranges::all_of(indices, in_range);
  } else {
    std::vector<int32_t> indices(input.bytes.size() / sizeof(int32_t));
    std::memcpy(indices.data(), input.bytes.data(), input.bytes.size());
    ok = std::ranges::all_of(indices, in_range);
  }
  if (!ok) {
    throw std::out_of_range(
        "ggml: row index is outside [0, " + std::to_string(rows) + ")");
  }
}

bool is_integer(ScalarType dtype) {
  return dtype == ScalarType::Byte || dtype == ScalarType::Char ||
      dtype == ScalarType::Short || dtype == ScalarType::Int ||
      dtype == ScalarType::Long;
}

// Integer inputs that ops compute on in F32 must be ones F32 holds exactly.
void check_exact_integer_bytes(const InputSlot& input) {
  if (input.bytes.empty()) {
    return;
  }
  const auto exact = [](int64_t value) {
    return value >= -kExactF32Integer && value <= kExactF32Integer;
  };
  bool ok = true;
  if (input.meta.dtype == ScalarType::Long) {
    std::vector<int64_t> values(input.bytes.size() / sizeof(int64_t));
    std::memcpy(
        values.data(), input.bytes.data(), values.size() * sizeof(int64_t));
    ok = std::ranges::all_of(values, exact);
  } else if (input.meta.dtype == ScalarType::Int) {
    std::vector<int32_t> values(input.bytes.size() / sizeof(int32_t));
    std::memcpy(
        values.data(), input.bytes.data(), values.size() * sizeof(int32_t));
    ok = std::ranges::all_of(values, exact);
  }
  if (!ok) {
    throw std::out_of_range(
        "ggml: an integer input is outside +-2^24, which F32 holds exactly");
  }
}

// cppcheck-suppress unusedFunction
ggml_tensor* reshape(
    ggml_context* ctx,
    ggml_tensor* tensor,
    const std::vector<int64_t>& sizes) {
  if (!ggml_is_contiguous(tensor)) {
    tensor = ggml_cont(ctx, tensor);
  }
  const auto physical = storage_shape(sizes);
  const auto ne = reversed_extents(physical);
  switch (physical.size()) {
    case 0:
    case 1:
      return ggml_reshape_1d(ctx, tensor, ne[0]);
    case 2:
      return ggml_reshape_2d(ctx, tensor, ne[0], ne[1]);
    case 3:
      return ggml_reshape_3d(ctx, tensor, ne[0], ne[1], ne[2]);
    case 4:
      return ggml_reshape_4d(ctx, tensor, ne[0], ne[1], ne[2], ne[3]);
    default:
      throw std::runtime_error(
          "ggml: reshape needs rank 4 or below after folding leading 1s");
  }
}

// cppcheck-suppress unusedFunction
ggml_tensor* view_with_shape(
    ggml_context* ctx,
    ggml_tensor* tensor,
    const std::vector<int64_t>& sizes,
    size_t offset) {
  const auto ne = reversed_extents(sizes);
  switch (fold_leading_ones(sizes).size()) {
    case 0:
    case 1:
      return ggml_view_1d(ctx, tensor, ne[0], offset);
    case 2:
      return ggml_view_2d(ctx, tensor, ne[0], ne[1], tensor->nb[1], offset);
    case 3:
      return ggml_view_3d(
          ctx,
          tensor,
          ne[0],
          ne[1],
          ne[2],
          tensor->nb[1],
          tensor->nb[2],
          offset);
    case 4:
      return ggml_view_4d(
          ctx,
          tensor,
          ne[0],
          ne[1],
          ne[2],
          ne[3],
          tensor->nb[1],
          tensor->nb[2],
          tensor->nb[3],
          offset);
    default:
      throw std::runtime_error(
          "ggml: view needs rank 4 or below after folding leading 1s");
  }
}

GraphBuilder::GraphBuilder(
    const Method& method,
    const std::vector<InputSlot>& inputs,
    const std::vector<OutputSlot>& outputs,
    const std::unordered_map<ValueId, ggml_tensor*>& persistent,
    const std::unordered_map<ValueId, ggml_tensor*>& row_scales,
    const std::unordered_map<ValueId, ggml_tensor*>& rope_factors,
    const FoldedBatchNorms& batch_norms,
    std::unordered_map<ValueId, int64_t> key_extents,
    std::unordered_map<ValueId, int64_t> key_starts,
    std::unordered_map<ValueId, int64_t> host_flags,
    size_t graph_size,
    ggml_backend_dev_t gpu,
    bool exact_topk,
    bool exact_gelu,
    ConstantInts constant_ints,
    bool f32_accumulation,
    bool flash_attention,
    bool f32_attention_kv,
    const OffGraphCacheBinding* offgraph_cache)
    : method_(method),
      inputs_(inputs),
      outputs_(outputs),
      persistent_(persistent),
      row_scales_(row_scales),
      rope_factors_(rope_factors),
      batch_norms_(batch_norms),
      key_extents_(std::move(key_extents)),
      key_starts_(std::move(key_starts)),
      host_flags_(std::move(host_flags)),
      graph_size_(graph_size),
      gpu_(gpu),
      exact_topk_(exact_topk),
      exact_gelu_(exact_gelu),
      f32_accumulation_(f32_accumulation),
      flash_attention_(flash_attention),
      f32_attention_kv_(f32_attention_kv),
      constant_ints_(std::move(constant_ints)),
      offgraph_cache_(offgraph_cache),
      values_(method.graph.values.size()) {
  for (const auto& [id, tensor] : persistent) {
    persistent_storage_.insert(tensor);
  }
}

namespace {

bool is_input_extent(
    const Graph& graph,
    const IntListArg& output_size,
    ValueId input,
    size_t axis) {
  const size_t i = axis - 2;
  if (output_size.values.size() != 2) {
    return false;
  }
  if (output_size.ids.empty() || !valid(output_size.ids.at(i))) {
    const TensorMeta& meta = graph.value(input).tensor_meta();
    return meta.sizes[axis] == output_size.values[i] &&
        (meta.lower_bounds.empty() ||
         meta.lower_bounds[axis] == meta.sizes[axis]);
  }
  const NodeId producer = graph.value(output_size.ids[i]).producer_id;
  if (!valid(producer)) {
    return false;
  }
  const Node& size = graph.node(producer);
  if (op_key(size.target) != "aten.sym_size.int") {
    return false;
  }
  const auto& self = require_arg(size, "self", 0).arg.as_tensor();
  const auto& dim = require_arg(size, "dim", 1).arg.as_int();
  return self.id == input && !valid(dim.id) &&
      normalize_dim(dim.value, 4) == static_cast<int64_t>(axis);
}

size_t resize_axis_budget(
    int64_t input,
    int64_t output_min,
    int64_t output_max,
    int radius) {
  if (input <= 0 || output_max <= 0) {
    return 0;
  }
  // Empty executions are rejected by lowering; bound every nonempty execution.
  output_min = std::max<int64_t>(output_min, 1);
  const double scale = std::max(static_cast<double>(input) / output_min, 1.0);
  const double bound = 2 * (std::ceil(radius * scale) + 1) + 1;
  const double tap_bound = std::min(static_cast<double>(input), bound);
  if (tap_bound > static_cast<double>(kResizeMaxTapSpan)) {
    throw std::runtime_error("ggml: resize tap span exceeds resource limit");
  }
  const size_t taps = static_cast<size_t>(tap_bound);
  if (output_max > kResizeMaxGatherRows ||
      static_cast<size_t>(output_max) >
          static_cast<size_t>(kResizeMaxGatherRows) / taps) {
    throw std::runtime_error("ggml: resize gather rows exceed I32 limit");
  }
  const size_t groups = std::min(static_cast<size_t>(output_max), taps);
  if (taps > (SIZE_MAX - 7) / 2 || groups > (SIZE_MAX - 8) / (7 + 2 * taps)) {
    throw std::runtime_error("ggml: resize metadata budget overflows");
  }
  return 8 + groups * (7 + 2 * taps);
}

size_t resize_metadata_budget(const Method& method) {
  size_t total = 0;
  for (const Node& node : method.graph.nodes) {
    const std::string key = op_key(node.target);
    const bool bilinear = key == "aten._upsample_bilinear2d_aa.default";
    if (!node.is_call() ||
        (!bilinear && key != "aten._upsample_bicubic2d_aa.default")) {
      continue;
    }
    const auto* input = find_arg(node, "self", 0);
    const auto ids = output_ids(node);
    if (input == nullptr || input->arg.kind() != ArgKind::Tensor ||
        ids.size() != 1) {
      continue;
    }
    const ValueId input_id = input->arg.as_tensor().id;
    const TensorMeta& in = method.graph.value(input_id).tensor_meta();
    const TensorMeta& out = method.graph.value(ids.front()).tensor_meta();
    if (in.sizes.size() != 4 || out.sizes.size() != 4) {
      continue;
    }
    const auto& output_size =
        require_arg(node, "output_size", 1).arg.as_int_list();
    for (size_t axis : {size_t{2}, size_t{3}}) {
      if (is_input_extent(method.graph, output_size, input_id, axis)) {
        continue;
      }
      const int64_t low =
          out.lower_bounds.empty() ? out.sizes[axis] : out.lower_bounds[axis];
      const size_t extra = resize_axis_budget(
          in.sizes[axis], low, out.sizes[axis], bilinear ? 1 : 2);
      if (extra > kResizeMaxMetadataTensors - total) {
        throw std::runtime_error(
            "ggml: resize metadata exceeds resource limit");
      }
      total += extra;
    }
  }
  return total;
}

size_t metadata_budget(const Method& method) {
  constexpr size_t kTensorsPerValue = 12;
  // Lowerings expand a node into dozens of tensors (views, casts, argument
  // reductions and fallbacks), which 80 per node and 12 for its output value
  // cover. The context holds tensor metadata only, and pages it never touches
  // stay uncommitted.
  constexpr size_t kTensorsPerNode = 80;
  // cat casts and concatenates each entry of its list, which may repeat one
  // value any number of times.
  constexpr size_t kTensorsPerListEntry = 4;
  constexpr size_t kReservedTensors = 256;
  const size_t list_entries = std::accumulate(
      method.graph.nodes.begin(),
      method.graph.nodes.end(),
      size_t{0},
      [](size_t total, const Node& node) {
        return std::accumulate(
            node.inputs.begin(),
            node.inputs.end(),
            total,
            [](size_t sum, const NamedArgument& input) {
              return input.arg.kind() == ArgKind::TensorList
                  ? sum + input.arg.as_tensor_list().ids.size()
                  : sum;
            });
      });
  const size_t base = method.graph.values.size() * kTensorsPerValue +
      method.graph.nodes.size() * kTensorsPerNode +
      list_entries * kTensorsPerListEntry + kReservedTensors;
  const size_t resize = resize_metadata_budget(method);
  if (resize > SIZE_MAX - base ||
      base + resize > SIZE_MAX / ggml_tensor_overhead()) {
    throw std::runtime_error("ggml: graph metadata budget overflows");
  }
  return base + resize;
}

} // namespace

size_t graph_capacity(const Method& method, size_t graph_size) {
  return std::max(graph_size, metadata_budget(method));
}

void GraphBuilder::begin() {
  const size_t capacity = graph_capacity(method_, graph_size_);
  ggml_init_params params{
      .mem_size = ggml_tensor_overhead() * metadata_budget(method_) +
          ggml_graph_overhead_custom(capacity, false),
      .mem_buffer = nullptr,
      .no_alloc = true,
  };
  instance_.context.reset(ggml_init(params));
  if (!instance_.context) {
    throw std::runtime_error("ggml: failed to allocate graph metadata");
  }
  instance_.graph =
      ggml_new_graph_custom(instance_.context.get(), capacity, /*grads=*/false);
  if (instance_.graph == nullptr) {
    throw std::runtime_error("ggml: failed to create cgraph");
  }
}

void GraphBuilder::bind_rows(
    std::vector<ggml_tensor*> input_rows,
    std::vector<RowsColumns> output_rows) {
  input_rows_ = std::move(input_rows);
  output_rows_ = std::move(output_rows);
}

GraphInstance GraphBuilder::build() {
  begin();
  seed_values();
  index_written_values();
  for (const NodeId id : method_.graph.schedule) {
    const Node& node = method_.graph.node(id);
    if (node.is_call() && !folded(node)) {
      copy_required_ = touches_written_value(node);
      lower(node);
    }
  }
  // In-place writes are already in the graph (expand_write); rows-buffer
  // writes and write-backs run after every output, so that no output reads
  // rows or a buffer this run already overwrote.
  std::vector<ggml_tensor*> row_writes;
  for (size_t i = 0; i < outputs_.size(); ++i) {
    const OutputSlot& output = outputs_[i];
    TensorRef value = tensor(output.id);
    value.tensor = as_output(value.tensor, output.meta);
    ggml_set_output(value.tensor);
    ggml_build_forward_expand(instance_.graph, value.tensor);
    instance_.outputs.push_back(value);
    if (i < output_rows_.size() && output_rows_[i].rows != nullptr) {
      ggml_context* ctx = instance_.context.get();
      ggml_tensor* rows = output_rows_[i].rows;
      const int64_t width = value.tensor->ne[0];
      if (width == 0) {
        throw std::runtime_error(
            "ggml: an output of no columns cannot write rows of a rows buffer");
      }
      // The binding fit the declared width in the buffer; more computed
      // columns would write over a neighbouring output's.
      const int64_t column = output_rows_[i].first_column;
      const int64_t declared =
          output.meta.sizes.empty() ? 0 : output.meta.sizes.back();
      if (width > declared) {
        throw std::runtime_error(
            "ggml: output " + std::to_string(i) + " computes " +
            std::to_string(width) + " columns, more than the " +
            std::to_string(declared) + " it declares");
      }
      if (width != rows->ne[0]) {
        rows = ggml_view_2d(
            ctx,
            rows,
            width,
            rows->ne[1],
            rows->nb[1],
            static_cast<size_t>(column) * ggml_element_size(rows));
      }
      const int64_t count = ggml_nelements(value.tensor) / width;
      ggml_tensor* index = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
      ggml_set_input(index);
      ggml_tensor* written = set_rows_checked(
          ctx,
          rows,
          ggml_reshape_2d(ctx, value.tensor, width, count),
          index,
          "output " + std::to_string(i));
      row_writes.push_back(written);
      instance_.rows_indices.push_back(
          {.index = index, .op = written, .output = true, .slot = i});
    }
  }
  std::vector<ggml_tensor*> copies;
  for (size_t i = 0; i < method_.output_specs.size(); ++i) {
    if (method_.output_specs[i].kind == OutputKind::BufferMutation) {
      if (ggml_tensor* copy = write_back(
              method_.graph.output_ids[i], method_.output_specs[i].target_id)) {
        copies.push_back(copy);
      }
    }
  }
  for (ggml_tensor* written : row_writes) {
    ggml_build_forward_expand(instance_.graph, written);
  }
  for (ggml_tensor* copy : copies) {
    ggml_build_forward_expand(instance_.graph, copy);
  }
  // ggml's allocator aborts on a tensor without elements.
  for (int i = 0; i < ggml_graph_n_nodes(instance_.graph); ++i) {
    const ggml_tensor* node = ggml_graph_node(instance_.graph, i);
    if (ggml_nelements(node) == 0 ||
        std::any_of(node->src, node->src + GGML_MAX_SRC, [](auto* src) {
          return src != nullptr && ggml_nelements(src) == 0;
        })) {
      throw std::runtime_error(
          "ggml: tensors without elements are not supported");
    }
  }
  check_quantized_conversions(instance_.graph);
  return std::move(instance_);
}

// Whether the executable computed `node`'s results once from constants and
// holds them as persistent tensors.
bool GraphBuilder::folded(const Node& node) const {
  const std::vector<ValueId> outputs = output_ids(node);
  return !outputs.empty() &&
      std::ranges::all_of(outputs, [this](ValueId output) {
        return persistent_.contains(output);
      });
}

FoldGraph GraphBuilder::build_folds(
    const std::vector<NodeId>& nodes,
    const std::vector<ValueId>& values) {
  begin();
  seed_values();
  index_written_values();
  for (const NodeId id : nodes) {
    lower(method_.graph.node(id));
  }
  FoldGraph fold;
  for (const ValueId id : values) {
    TensorRef value = view(id);
    const ggml_tensor* source = value.tensor;
    while (source->op == GGML_OP_VIEW || source->op == GGML_OP_RESHAPE ||
           source->op == GGML_OP_PERMUTE || source->op == GGML_OP_TRANSPOSE) {
      source = source->src[0];
    }
    if (source->op == GGML_OP_NONE) {
      continue;
    }
    value.tensor = contiguous(value.tensor);
    ggml_set_output(value.tensor);
    ggml_build_forward_expand(instance_.graph, value.tensor);
    instance_.outputs.push_back(std::move(value));
    fold.values.push_back(id);
  }
  check_quantized_conversions(instance_.graph);
  fold.instance = std::move(instance_);
  return fold;
}

// Outputs leave through a byte copy, so they must be contiguous and of the
// declared type. int64 is widened on the host.
ggml_tensor* GraphBuilder::as_output(
    ggml_tensor* result,
    const TensorMeta& meta) {
  const ggml_type type = compute_type(meta);
  if (result->type != type) {
    return ggml_cast(instance_.context.get(), result, type);
  }
  return ggml_is_contiguous(result)
      ? result
      : ggml_cont(instance_.context.get(), result);
}

// ggml runs nodes in the order they enter the graph. An in-place write enters
// as soon as it is lowered, after every earlier op that reads the storage it
// writes, so those reads see the old value as the schedule says.
void GraphBuilder::expand_write(ggml_tensor* write) {
  const ggml_tensor* root = storage_root(write);
  ggml_context* ctx = instance_.context.get();
  for (ggml_tensor* t = ggml_get_first_tensor(ctx); t != nullptr;
       t = ggml_get_next_tensor(ctx, t)) {
    if (t == write || t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW ||
        t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
        t->op == GGML_OP_TRANSPOSE) {
      continue;
    }
    if (std::ranges::any_of(t->src, [root](const ggml_tensor* src) {
          return src != nullptr && storage_root(src) == root;
        })) {
      ggml_build_forward_expand(instance_.graph, t);
    }
  }
  ggml_build_forward_expand(instance_.graph, write);
}

// In-place lowerings already wrote their buffer; anything else is copied
// back after every output has read the old value. The returned copy must
// enter the graph after every write-back's value, so that no value reads a
// buffer another write-back has already overwritten.
ggml_tensor* GraphBuilder::write_back(ValueId value_id, ValueId target_id) {
  const auto target = persistent_.find(target_id);
  if (target == persistent_.end()) {
    throw std::runtime_error("ggml: mutated buffer is not a persistent tensor");
  }
  // ggml_cpy reads any strides, so a deferred view is copied once, here.
  ggml_tensor* value = view(value_id).tensor;
  if (value == target->second ||
      (value->view_src == target->second && value->view_offs == 0 &&
       ggml_is_contiguous(value))) {
    return nullptr;
  }
  value = snapshot(value);
  ggml_build_forward_expand(instance_.graph, value);
  return ggml_cpy(instance_.context.get(), value, target->second);
}

// `tensor`, or a copy of it if it shares persistent storage, which
// write-backs and in-place writes may overwrite.
ggml_tensor* GraphBuilder::snapshot(ggml_tensor* tensor) {
  const ggml_tensor* root = storage_root(tensor);
  for (const auto& [id, persistent] : persistent_) {
    if (persistent == root) {
      return ggml_cont(instance_.context.get(), tensor);
    }
  }
  return tensor;
}

void check_long_copy_range(const std::vector<float>& values) {
  constexpr float kMinI32 = std::numeric_limits<int32_t>::min();
  if (!std::ranges::all_of(
          values, [](float x) { return x >= kMinI32 && x < -kMinI32; })) {
    throw std::out_of_range(
        "ggml: floating copy to Long exceeds the I32 range");
  }
}

std::vector<uint8_t> InputSlot::upload_bytes() const {
  if (check_long_copy && !bytes.empty()) {
    check_long_copy_range(to_float_vector(bytes, meta.dtype));
  }
  if (meta.dtype == ScalarType::Long) {
    return narrow_to_int32(bytes);
  }
  if (meta.dtype != ScalarType::Bool || bytes.empty()) {
    return bytes;
  }
  std::vector<uint8_t> packed(checked_nbytes(sizes, ScalarType::Float));
  for (size_t i = 0; i < bytes.size(); ++i) {
    const float truth = bytes[i] != 0 ? 1.0f : 0.0f;
    std::memcpy(packed.data() + i * sizeof(truth), &truth, sizeof(truth));
  }
  return packed;
}

// The input gathers its rows from `rows` at indices filled on every run.
void GraphBuilder::seed_from_rows(size_t i, ggml_tensor* rows) {
  const InputSlot& input = inputs_[i];
  ggml_context* ctx = instance_.context.get();
  const int64_t count =
      static_cast<int64_t>(checked_numel(input.sizes)) / rows->ne[0];
  ggml_tensor* index = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
  ggml_set_name(index, method_.graph.value(input.id).name.c_str());
  ggml_set_input(index);
  ggml_tensor* gathered = ggml_get_rows(ctx, rows, index);
  const auto ne = reversed_extents(input.sizes);
  set(input.id,
      TensorRef{
          ggml_reshape_4d(ctx, gathered, ne[0], ne[1], ne[2], ne[3]),
          input.sizes});
  instance_.rows_indices.push_back(
      {.index = index, .op = gathered, .output = false, .slot = i});
}

void GraphBuilder::seed_values() {
  for (size_t i = 0; i < inputs_.size(); ++i) {
    const InputSlot& input = inputs_[i];
    if (i < input_rows_.size() && input_rows_[i] != nullptr) {
      seed_from_rows(i, input_rows_[i]);
      continue;
    }
    const ggml_type type = input.meta.dtype == ScalarType::Bool
        ? GGML_TYPE_F32
        : compute_type(input.meta);
    ggml_tensor* tensor =
        new_tensor(instance_.context.get(), type, input.sizes);
    ggml_set_name(tensor, method_.graph.value(input.id).name.c_str());
    ggml_set_input(tensor);
    set(input.id, TensorRef{tensor, input.sizes});
    instance_.uploads.push_back(
        Upload{.tensor = tensor, .bytes = input.upload_bytes(), .input = i});
  }
  for (const auto& [id, tensor] : persistent_) {
    set(id, TensorRef{tensor, method_.graph.value(id).tensor_meta().sizes});
  }
  for (ValueId id = 0; id < static_cast<ValueId>(method_.graph.values.size());
       ++id) {
    const Value& value = method_.graph.value(id);
    if (!value.is_scalar()) {
      continue;
    }
    const Scalar& scalar = value.scalar();
    if (scalar.is_int()) {
      set(id, scalar.to_int());
    } else if (scalar.is_double()) {
      set(id, scalar.to_double());
    } else {
      set(id, scalar.to_bool());
    }
  }
}

void GraphBuilder::set(ValueId id, RuntimeValue value) {
  if (!in_bounds(id, values_.size())) {
    throw std::runtime_error("ggml: value id is out of range");
  }
  auto* ref = std::get_if<TensorRef>(&value);
  if (ref != nullptr) {
    const auto ne = reversed_extents(storage_shape(ref->sizes));
    if ((needs_flat_storage(ref->sizes) && !ggml_is_contiguous(ref->tensor)) ||
        !std::equal(ne.begin(), ne.end(), ref->tensor->ne)) {
      throw std::logic_error(
          "ggml: lowered tensor shape disagrees with value '" +
          method_.graph.value(id).name + "'");
    }
    ref->tensor = narrowed_to_declared(id, ref->tensor);
  }
  values_.at(static_cast<size_t>(id)) = std::move(value);
}

// Eager rounds each op's result to its dtype, so an F16 or BF16 node result
// that a lowering left in F32 (ggml_mul_mat always returns F32) is rounded
// before later ops read it. Constants keep the types the codec gave them.
ggml_tensor* GraphBuilder::narrowed_to_declared(
    ValueId id,
    ggml_tensor* tensor) {
  const Value& value = method_.graph.value(id);
  if (value.role != ValueRole::Intermediate || !value.is_tensor() ||
      tensor->type != GGML_TYPE_F32) {
    return tensor;
  }
  const ScalarType dtype = value.tensor_meta().dtype;
  if (dtype != ScalarType::Half && dtype != ScalarType::BFloat16) {
    return tensor;
  }
  return ggml_cast(
      instance_.context.get(),
      tensor,
      dtype == ScalarType::Half ? GGML_TYPE_F16 : GGML_TYPE_BF16);
}

const RuntimeValue& GraphBuilder::value(ValueId id) const {
  if (!in_bounds(id, values_.size())) {
    throw std::runtime_error("ggml: argument value id is out of range");
  }
  return values_.at(static_cast<size_t>(id));
}

// The value as lowered, which may be a strided view (see set_view).
TensorRef GraphBuilder::view(ValueId id) const {
  const TensorRef* ref = std::get_if<TensorRef>(&value(id));
  if (ref == nullptr || ref->tensor == nullptr) {
    throw std::runtime_error("ggml: argument does not resolve to a tensor");
  }
  return *ref;
}

// The value with any deferred permutation copied out, once per value.
TensorRef GraphBuilder::tensor(ValueId id) const {
  TensorRef ref = view(id);
  if (!deferred_.contains(id)) {
    return ref;
  }
  auto [it, inserted] = deferred_copies_.try_emplace(id, nullptr);
  if (inserted) {
    it->second = ggml_cont(instance_.context.get(), ref.tensor);
  }
  ref.tensor = it->second;
  return ref;
}

TensorRef GraphBuilder::tensor_arg(
    const Node& node,
    std::string_view name,
    size_t positional) const {
  return tensor(tensor_arg_id(node, name, positional));
}

// For lowerings whose ggml ops read any strides.
TensorRef GraphBuilder::view_arg(
    const Node& node,
    std::string_view name,
    size_t positional) const {
  return view(tensor_arg_id(node, name, positional));
}

// For lowerings whose ggml ops read any outer strides but need contiguous
// rows: a deferred permutation that moves the last dim is copied.
TensorRef GraphBuilder::rows_arg(
    const Node& node,
    std::string_view name,
    size_t positional) const {
  const ValueId id = tensor_arg_id(node, name, positional);
  const TensorRef ref = view(id);
  return ggml_is_contiguous_rows(ref.tensor) ? ref : tensor(id);
}

ValueId GraphBuilder::tensor_arg_id(
    const Node& node,
    std::string_view name,
    size_t positional) const {
  const Argument& arg = require_arg(node, name, positional).arg;
  if (arg.kind() != ArgKind::Tensor || !valid(arg.as_tensor().id)) {
    throw std::runtime_error(
        "ggml: argument '" + std::string(name) + "' must be a tensor");
  }
  return arg.as_tensor().id;
}

// The result of a permutation. A contiguous result goes through
// materialize(). A strided view of storage the graph never writes stays a
// view, shared like materialize()'s (so a later in-place write throws):
// generic consumers get one copy from tensor(), while view-aware lowerings
// (permute, cast, rope, index_put rows, attention, matmul's right operand)
// read the strides, so a transpose -> rope -> transpose back chain costs no
// copies at any length.
void GraphBuilder::set_view(ValueId id, TensorRef ref) {
  const ggml_tensor* root = storage_root(ref.tensor);
  if (ggml_is_contiguous(ref.tensor)) {
    ref.tensor = materialize(ref.tensor);
    set(id, std::move(ref));
  } else if (
      copy_required_ || persistent_storage_.contains(root) ||
      written_storage_.contains(root)) {
    ref.tensor = ggml_cont(instance_.context.get(), ref.tensor);
    set(id, std::move(ref));
  } else {
    aliased_storage_.insert(root);
    set(id, std::move(ref));
    deferred_.insert(id);
  }
}

void GraphBuilder::set_single_view(const Node& node, TensorRef result) {
  const std::vector<ValueId> ids = output_ids(node);
  if (ids.size() != 1) {
    throw std::runtime_error(
        "ggml: op '" + node.target + "' must produce one tensor");
  }
  set_view(ids.front(), std::move(result));
}

// The key extent a mask value is computed over, if truncated.
std::optional<int64_t> GraphBuilder::key_extent_of(const Node& node) const {
  const std::vector<ValueId> ids = output_ids(node);
  if (ids.size() != 1) {
    return std::nullopt;
  }
  const auto found = key_extents_.find(ids.front());
  return found == key_extents_.end() ? std::nullopt
                                     : std::optional(found->second);
}

// The first `extent` entries along the last axis.
TensorRef GraphBuilder::last_axis_prefix(TensorRef ref, int64_t extent) {
  if (ref.sizes.empty() || ref.sizes.back() <= extent) {
    return ref;
  }
  ggml_tensor* t = ref.tensor;
  ref.tensor = ggml_view_4d(
      instance_.context.get(),
      t,
      extent,
      t->ne[1],
      t->ne[2],
      t->ne[3],
      t->nb[1],
      t->nb[2],
      t->nb[3],
      0);
  ref.sizes.back() = extent;
  return ref;
}

int64_t GraphBuilder::int_value(const Argument& arg) const {
  if (arg.kind() != ArgKind::Int) {
    throw std::runtime_error("ggml: expected integer argument");
  }
  const IntArg& integer = arg.as_int();
  if (!valid(integer.id)) {
    return integer.value;
  }
  const RuntimeValue& resolved = value(integer.id);
  if (const auto* i = std::get_if<int64_t>(&resolved)) {
    return *i;
  }
  throw std::runtime_error("ggml: symbolic integer is unresolved");
}

int64_t GraphBuilder::int_arg(
    const Node& node,
    std::string_view name,
    size_t positional,
    int64_t fallback,
    bool optional) const {
  const NamedArgument* found = find_arg(node, name, positional);
  if (found == nullptr || found->arg.kind() == ArgKind::None) {
    if (optional) {
      return fallback;
    }
    throw std::runtime_error(
        "ggml: op '" + node.target + "' is missing integer argument '" +
        std::string(name) + "'");
  }
  return int_value(found->arg);
}

double GraphBuilder::float_arg(
    const Node& node,
    std::string_view name,
    size_t positional,
    double fallback,
    bool optional) const {
  const NamedArgument* found = find_arg(node, name, positional);
  if (found == nullptr || found->arg.kind() == ArgKind::None) {
    if (optional) {
      return fallback;
    }
    throw std::runtime_error("ggml: missing floating-point argument");
  }
  if (found->arg.kind() == ArgKind::Float) {
    const FloatArg& arg = found->arg.as_float();
    if (!valid(arg.id)) {
      return arg.value;
    }
    const RuntimeValue& resolved = value(arg.id);
    if (const auto* f = std::get_if<double>(&resolved)) {
      return *f;
    }
  }
  if (found->arg.kind() == ArgKind::Int) {
    return static_cast<double>(int_value(found->arg));
  }
  throw std::runtime_error("ggml: floating-point argument is unresolved");
}

bool GraphBuilder::bool_arg(
    const Node& node,
    std::string_view name,
    size_t positional,
    bool fallback) const {
  const NamedArgument* found = find_arg(node, name, positional);
  if (found == nullptr || found->arg.kind() == ArgKind::None) {
    return fallback;
  }
  if (found->arg.kind() != ArgKind::Bool) {
    throw std::runtime_error("ggml: expected boolean argument");
  }
  const BoolArg& arg = found->arg.as_bool();
  if (!valid(arg.id)) {
    return arg.value;
  }
  const RuntimeValue& resolved = value(arg.id);
  if (const auto* b = std::get_if<bool>(&resolved)) {
    return *b;
  }
  throw std::runtime_error("ggml: symbolic boolean is unresolved");
}

std::vector<int64_t> GraphBuilder::int_list(const Argument& arg) const {
  if (arg.kind() != ArgKind::IntList) {
    throw std::runtime_error("ggml: expected integer-list argument");
  }
  const IntListArg& list = arg.as_int_list();
  std::vector<int64_t> out = list.values;
  if (list.ids.empty()) {
    return out;
  }
  if (list.ids.size() != out.size()) {
    throw std::runtime_error("ggml: malformed symbolic integer list");
  }
  for (size_t i = 0; i < out.size(); ++i) {
    if (valid(list.ids[i])) {
      const RuntimeValue& resolved = value(list.ids[i]);
      const auto* integer = std::get_if<int64_t>(&resolved);
      if (integer == nullptr) {
        throw std::runtime_error("ggml: symbolic list element is unresolved");
      }
      out[i] = *integer;
    }
  }
  return out;
}

void GraphBuilder::set_single_output(const Node& node, TensorRef result) {
  const std::vector<ValueId> ids = output_ids(node);
  if (ids.size() != 1) {
    throw std::runtime_error(
        "ggml: op '" + node.target + "' must produce one tensor");
  }
  set(ids.front(), std::move(result));
}

void GraphBuilder::check_high_rank_node(
    const Node& node,
    const std::string& key) const {
  static const std::unordered_set<std::string> kFlatShapeOps = {
      "aten._unsafe_view.default",   "aten.view.default",
      "aten.view_copy.default",      "aten.reshape.default",
      "aten.permute.default",        "aten.permute_copy.default",
      "aten.transpose_copy.int",     "aten.unsqueeze.default",
      "aten.unsqueeze_copy.default", "aten.squeeze.dims",
      "aten.squeeze_copy.dims",      "aten.expand.default",
      "aten.expand_copy.default",    "aten.clone.default",
      "aten.contiguous.default",     "aten.alias.default",
      "aten._to_copy.default",       "aten.sym_size.int",
      "aten.convolution.default",    "aten.conv3d.default",
  };
  const auto check = [&](ValueId id) {
    if (!valid(id)) {
      return;
    }
    const Value& declared = method_.graph.value(id);
    const auto* ref = std::get_if<TensorRef>(&value(id));
    const bool flat = ref != nullptr ? needs_flat_storage(ref->sizes)
                                     : declared.is_tensor() &&
            needs_flat_storage(declared.tensor_meta().sizes);
    if (flat && !kFlatShapeOps.contains(key)) {
      throw std::runtime_error(
          "ggml: op '" + node.target +
          "' cannot consume or produce flattened logical high-rank storage; "
          "only shape operations and patch Conv3d are supported");
    }
  };
  for (const NamedArgument& input : node.inputs) {
    if (input.arg.kind() == ArgKind::Tensor) {
      check(input.arg.as_tensor().id);
    } else if (input.arg.kind() == ArgKind::TensorList) {
      for (const ValueId id : input.arg.as_tensor_list().ids) {
        check(id);
      }
    } else if (input.arg.kind() == ArgKind::OptionalTensorList) {
      for (const ValueId id : input.arg.as_optional_tensor_list().ids) {
        check(id);
      }
    }
  }
  for (const ValueId id : output_ids(node)) {
    check(id);
  }
}

void GraphBuilder::lower(const Node& node) {
  const std::string key = op_key(node.target);
  check_high_rank_node(node, key);
  if (key == "aten.linear.default") {
    lower_linear(node);
  } else if (key == "aten.embedding.default" || key == "aten.index.Tensor") {
    // An expert gather is lowered with the bmm that reads it.
    if (expert_matmul(method_, node) == nullptr) {
      lower_row_gather(node);
    }
  } else if (key == "aten.rms_norm.default") {
    lower_rms_norm(node);
  } else if (
      key == "aten.view_copy.default" || key == "aten.reshape.default" ||
      key == "aten._unsafe_view.default" || key == "aten.view.default") {
    lower_reshape(node);
  } else if (
      key == "aten.permute_copy.default" || key == "aten.permute.default") {
    lower_permute(node);
  } else if (key == "aten.transpose_copy.int") {
    lower_transpose(node);
  } else if (
      key == "aten.clone.default" || key == "aten.contiguous.default" ||
      key == "aten.alias.default") {
    lower_copy_or_alias(node, key == "aten.alias.default");
  } else if (key == "aten._to_copy.default") {
    lower_cast(node);
  } else if (
      key == "aten.add.Tensor" || key == "aten.mul.Tensor" ||
      key == "aten.sub.Tensor" || key == "aten.div.Tensor") {
    lower_binary(node, key);
  } else if (key == "aten.silu.default") {
    lower_unary(node, ggml_silu);
  } else if (key == "aten.sigmoid.default" || key == "aten.sigmoid_.default") {
    lower_unary(node, ggml_sigmoid);
  } else if (key == "aten.tanh.default") {
    lower_unary(node, ggml_tanh);
  } else if (key == "aten.cos.default") {
    lower_unary(node, ggml_cos);
  } else if (key == "aten.sin.default") {
    lower_unary(node, ggml_sin);
  } else if (key == "aten.softplus.default") {
    lower_softplus(node);
  } else if (key == "aten.gelu.default" || key == "aten.gelu_.default") {
    lower_gelu(node);
  } else if (key == "aten.glu.default") {
    lower_glu(node);
  } else if (key == "aten.native_layer_norm.default") {
    lower_layer_norm(node);
  } else if (key == "aten.constant_pad_nd.default") {
    lower_constant_pad(node);
  } else if (key == "aten.reflection_pad1d.default") {
    lower_reflection_pad(node, 1);
  } else if (key == "aten.reflection_pad2d.default") {
    lower_reflection_pad(node, 2);
  } else if (key == "aten.reflection_pad3d.default") {
    lower_reflection_pad(node, 3);
  } else if (key == "aten.log10.default") {
    lower_log10(node);
  } else if (key == "aten.log.default") {
    lower_unary(node, ggml_log);
  } else if (key == "aten.exp.default") {
    lower_unary(node, ggml_exp);
  } else if (key == "aten.neg.default") {
    lower_unary(node, ggml_neg);
  } else if (key == "aten.relu.default" || key == "aten.relu_.default") {
    lower_unary(node, ggml_relu);
  } else if (
      key == "aten.hardtanh.default" || key == "aten.hardtanh_.default") {
    lower_hardtanh(node);
  } else if (key == "aten.elu.default") {
    lower_elu(node);
  } else if (key == "aten.sqrt.default") {
    lower_sqrt(node);
  } else if (
      key == "aten._upsample_bicubic2d_aa.default" ||
      key == "aten._upsample_bilinear2d_aa.default") {
    lower_resize2d_aa(node);
  } else if (
      key == "aten.convolution.default" || key == "aten.conv3d.default") {
    lower_convolution(node);
  } else if (key == "aten._native_batch_norm_legit_no_training.default") {
    lower_batch_norm(node);
  } else if (
      key == "aten.max_pool2d_with_indices.default" ||
      key == "aten.max_pool2d.default") {
    lower_max_pool2d(node);
  } else if (key == "aten.mean.dim") {
    lower_mean(node);
  } else if (key == "aten.sum.dim_IntList") {
    lower_sum(node);
  } else if (key == "aten.amax.default" || key == "aten.max.default") {
    lower_amax(node);
  } else if (key == "aten.index_select.default") {
    lower_index_select(node);
  } else if (key == "aten._softmax.default") {
    lower_softmax(node);
  } else if (
      key == "aten.split_with_sizes_copy.default" ||
      key == "aten.split_with_sizes.default" ||
      key == "aten.split_copy.Tensor" || key == "aten.split.Tensor") {
    lower_split(node, key);
  } else if (key == "aten.topk.default") {
    lower_topk(node);
  } else if (key == "aten.argmax.default") {
    lower_argmax(node);
  } else if (key == "aten.slice_copy.Tensor" || key == "aten.slice.Tensor") {
    lower_slice(node, key == "aten.slice_copy.Tensor");
  } else if (key == "aten.select_copy.int" || key == "aten.select.int") {
    lower_select(node, key == "aten.select_copy.int");
  } else if (
      key == "aten.unsqueeze_copy.default" || key == "aten.unsqueeze.default") {
    lower_unsqueeze(node);
  } else if (key == "aten.squeeze_copy.dims" || key == "aten.squeeze.dims") {
    lower_squeeze(node);
  } else if (
      key == "aten.expand_copy.default" || key == "aten.expand.default") {
    lower_expand(node);
  } else if (key == "aten.repeat.default") {
    lower_repeat(node);
  } else if (key == "aten.cat.default") {
    lower_cat(node);
  } else if (
      key == "aten.matmul.default" || key == "aten.mm.default" ||
      key == "aten.bmm.default") {
    const Node* gather = expert_gather(method_, node);
    if (gather != nullptr) {
      lower_expert_matmul(node, *gather);
    } else {
      lower_matmul(node);
    }
  } else if (key == "llama.update_cache.default") {
    lower_update_cache(node);
  } else if (key == "llama.custom_sdpa.default") {
    lower_custom_sdpa(node);
  } else if (key == "aten.le.Tensor" || key == "aten.le.Scalar") {
    lower_compare(node, Comparison::Le);
  } else if (key == "aten.lt.Tensor" || key == "aten.lt.Scalar") {
    lower_compare(node, Comparison::Lt);
  } else if (key == "aten.ge.Tensor" || key == "aten.ge.Scalar") {
    lower_compare(node, Comparison::Ge);
  } else if (key == "aten.ne.Tensor" || key == "aten.ne.Scalar") {
    lower_compare(node, Comparison::Ne);
  } else if (key == "aten.where.self") {
    lower_where(node);
  } else if (key == "aten.scalar_tensor.default") {
    lower_full(node, {});
  } else if (key == "aten.full.default") {
    lower_full(node, int_list(require_arg(node, "size", 0).arg));
  } else if (key == "aten.copy.default") {
    lower_functional_copy(node);
  } else if (key == "aten.arange.start_step") {
    lower_arange(node);
  } else if (key == "torchao.choose_qparams_affine.default") {
    lower_choose_qparams(node);
  } else if (key == "torchao.quantize_affine.default") {
    lower_quantize_affine(node);
  } else if (key == "torchao.dequantize_affine.default") {
    lower_dequantize_affine(node);
  } else if (key == "native.rope.default") {
    lower_rope(node);
  } else if (key == "native.gated_delta_rule.default") {
    lower_gated_delta_rule(node);
  } else if (key == "aten.index_put_.default") {
    lower_index_put(node);
  } else if (key == "aten.scaled_dot_product_attention.default") {
    lower_sdpa(node);
  } else if (key == "kvcache.update_and_attend.default") {
    lower_update_and_attend(node);
  } else if (key == "aten.sym_size.int") {
    lower_sym_size(node);
  } else if (
      key == "_operator.add" || key == "_operator.sub" ||
      key == "_operator.mul" || key == "_operator.floordiv" ||
      key == "_operator.neg") {
    lower_symbolic(node, key);
  } else {
    throw std::runtime_error("ggml: unsupported PTG op '" + node.target + "'");
  }
}

// Ops whose integer result holds values of their `self`: casts, views and
// repeats.
bool keeps_integer_values(const std::string& key) {
  static const std::unordered_set<std::string> kOps = {
      "aten._to_copy.default",     "aten.alias.default",
      "aten.clone.default",        "aten.contiguous.default",
      "aten.expand.default",       "aten.expand_copy.default",
      "aten.permute.default",      "aten.permute_copy.default",
      "aten.repeat.default",       "aten.reshape.default",
      "aten._unsafe_view.default", "aten.select.int",
      "aten.select_copy.int",      "aten.slice.Tensor",
      "aten.slice_copy.Tensor",    "aten.squeeze.dims",
      "aten.squeeze_copy.dims",    "aten.transpose_copy.int",
      "aten.unsqueeze.default",    "aten.unsqueeze_copy.default",
      "aten.view.default",         "aten.view_copy.default",
  };
  return kOps.contains(key);
}

// Row indices are checked on the host, which needs them to come from a
// graph input or a small constant through integer casts, views or repeats, an
// integer arange whose bounds are resolved when building the graph, or topk's
// indices.
void GraphBuilder::check_row_indices(ValueId id, int64_t rows) {
  const auto is_index = [this](ValueId value) {
    const ScalarType dtype = method_.graph.value(value).tensor_meta().dtype;
    return dtype == ScalarType::Long || dtype == ScalarType::Int;
  };
  while (is_index(id)) {
    const auto input = std::ranges::find(inputs_, id, &InputSlot::id);
    if (input != inputs_.end()) {
      check_index_bytes(*input, rows);
      instance_.row_index_checks.push_back(
          RowIndexCheck{.input_id = id, .rows = rows});
      return;
    }
    const NodeId producer = method_.graph.value(id).producer_id;
    if (!valid(producer)) {
      break;
    }
    const Node& node = method_.graph.node(producer);
    if (!node.is_call()) {
      const std::optional<std::vector<int64_t>> constant =
          constant_ints_ ? constant_ints_(id) : std::nullopt;
      if (!constant) {
        break;
      }
      if (std::ranges::any_of(
              *constant, [rows](int64_t i) { return i < 0 || i >= rows; })) {
        throw std::out_of_range(
            "ggml: constant row index is outside the table");
      }
      return;
    }
    if (op_key(node.target) == "aten.topk.default" &&
        node.outputs.size() == 2 && node.outputs[1].value_id == id) {
      const std::vector<int64_t> searched =
          view(tensor_arg_id(node, "self", 0)).sizes;
      if (searched.empty() || searched.back() > rows) {
        throw std::out_of_range("ggml: topk row index is outside the table");
      }
      return;
    }
    if (op_key(node.target) == "aten.arange.start_step") {
      const int64_t start = int_arg(node, "start", 0, 0);
      const int64_t step = int_arg(node, "step", 2, 1, true);
      const int64_t count = ggml_nelements(tensor(id).tensor);
      int64_t last = 0;
      if (count > 0 &&
          (__builtin_mul_overflow(count - 1, step, &last) ||
           __builtin_add_overflow(start, last, &last) ||
           std::min(start, last) < 0 || std::max(start, last) >= rows)) {
        throw std::out_of_range("ggml: arange row index is outside the table");
      }
      return;
    }
    const NamedArgument* source = find_arg(node, "self", 0);
    if (!keeps_integer_values(op_key(node.target)) || source == nullptr ||
        source->arg.kind() != ArgKind::Tensor) {
      break;
    }
    id = source->arg.as_tensor().id;
  }
  throw std::runtime_error(
      "ggml: row indices must come from a graph input or a small constant, "
      "through integer casts, views or repeats, an integer arange, or topk");
}

// Integers some ops compute on in F32 must be exact there: from a graph input,
// checked on every run, or a small constant or an arange whose values are known
// when building, through integer casts, views or repeats. `defer_to_host`
// permits any other integer and leaves it to the host, which refuses at compile
// one it can never bound (it follows adds and subtracts too) and checks that it
// stays within +-2^24: once per graph when constants and shapes bound it, else
// every run.
void GraphBuilder::require_exact_integers(
    ValueId id,
    const std::string& what,
    bool defer_to_host) {
  const auto integer = [this](ValueId value) {
    return is_integer(method_.graph.value(value).tensor_meta().dtype);
  };
  if (!integer(id)) {
    return;
  }
  while (integer(id)) {
    const auto input = std::ranges::find(inputs_, id, &InputSlot::id);
    if (input != inputs_.end()) {
      check_exact_integer_bytes(*input);
      instance_.exact_integer_checks.push_back(id);
      return;
    }
    const NodeId producer = method_.graph.value(id).producer_id;
    if (!valid(producer)) {
      break;
    }
    const Node& node = method_.graph.node(producer);
    if (!node.is_call()) {
      const std::optional<std::vector<int64_t>> constant =
          constant_ints_ ? constant_ints_(id) : std::nullopt;
      if (!constant) {
        break;
      }
      if (std::ranges::any_of(*constant, [](int64_t value) {
            return value < -kExactF32Integer || value > kExactF32Integer;
          })) {
        throw std::out_of_range(
            "ggml: " + what +
            " is a constant outside +-2^24, which "
            "F32 holds exactly");
      }
      return;
    }
    // lower_where checks both candidates, including on cached graph replays.
    if (op_key(node.target) == "aten.where.self") {
      return;
    }
    if (op_key(node.target) == "aten.arange.start_step") {
      const int64_t start = int_arg(node, "start", 0, 0);
      const int64_t step = int_arg(node, "step", 2, 1, true);
      const int64_t count = ggml_nelements(tensor(id).tensor);
      int64_t last = start;
      if (count > 0 &&
          (__builtin_mul_overflow(count - 1, step, &last) ||
           __builtin_add_overflow(start, last, &last) ||
           std::min(start, last) < -kExactF32Integer ||
           std::max(start, last) > kExactF32Integer)) {
        throw std::out_of_range(
            "ggml: " + what +
            " is an arange outside +-2^24, which F32 holds "
            "exactly");
      }
      return;
    }
    const NamedArgument* source = find_arg(node, "self", 0);
    if (!keeps_integer_values(op_key(node.target)) || source == nullptr ||
        source->arg.kind() != ArgKind::Tensor) {
      break;
    }
    id = source->arg.as_tensor().id;
  }
  if (defer_to_host) {
    instance_.host_integer_checks.push_back({.id = id, .what = what});
    return;
  }
  throw std::runtime_error(
      "ggml: " + what +
      " must be an integer F32 holds exactly: a graph input, "
      "a small constant or an arange, through integer casts, views or repeats");
}

ggml_tensor* GraphBuilder::as_f32(ggml_tensor* tensor) {
  return tensor->type == GGML_TYPE_F32
      ? tensor
      : ggml_cast(instance_.context.get(), tensor, GGML_TYPE_F32);
}

ggml_tensor* GraphBuilder::half_as_f32(ggml_tensor* tensor) {
  return tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16
      ? as_f32(tensor)
      : tensor;
}

ggml_tensor* GraphBuilder::as_i32(ggml_tensor* tensor) {
  if (tensor->type == GGML_TYPE_I32) {
    return tensor;
  }
  // Reuse conversions of an immutable arithmetic result (or one of its
  // views), e.g. an index consumed by several independent operations.
  // Never reuse a conversion of a graph input or a potentially writable
  // op; explicit in-place writes invalidate conversions of their storage.
  const ggml_tensor* root = storage_root(tensor);
  const bool reusable = tensor->type == GGML_TYPE_F32 &&
      (root->op == GGML_OP_ADD || root->op == GGML_OP_SUB ||
       root->op == GGML_OP_MUL || root->op == GGML_OP_DIV ||
       root->op == GGML_OP_ARANGE || root->op == GGML_OP_REPEAT);
  if (reusable) {
    if (const auto it = i32_casts_.find(tensor); it != i32_casts_.end()) {
      return it->second;
    }
  }
  ggml_tensor* result =
      ggml_cast(instance_.context.get(), tensor, GGML_TYPE_I32);
  if (reusable) {
    i32_casts_.emplace(tensor, result);
  }
  return result;
}

void GraphBuilder::invalidate_cached_transforms(const ggml_tensor* target) {
  const ggml_tensor* root = storage_root(target);
  for (auto it = i32_casts_.begin(); it != i32_casts_.end();) {
    if (storage_root(it->first) == root) {
      it = i32_casts_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = attention_masks_.begin(); it != attention_masks_.end();) {
    if (storage_root(tensor(it->first.first).tensor) == root) {
      it = attention_masks_.erase(it);
    } else {
      ++it;
    }
  }
}

ggml_tensor* GraphBuilder::contiguous(ggml_tensor* tensor) {
  return ggml_is_contiguous(tensor)
      ? tensor
      : ggml_cont(instance_.context.get(), tensor);
}

// The values the graph writes in place, and those that share their storage
// through view lowerings, so copies that touch them stay real copies.
void GraphBuilder::index_written_values() {
  static const std::unordered_set<std::string> kViews = {
      "aten._unsafe_view.default",
      "aten.alias.default",
      "aten.permute.default",
      "aten.permute_copy.default",
      "aten.reshape.default",
      "aten.select.int",
      "aten.slice.Tensor",
      "aten.squeeze.dims",
      "aten.squeeze_copy.dims",
      "aten.transpose_copy.int",
      "aten.unsqueeze.default",
      "aten.unsqueeze_copy.default",
      "aten.view.default",
      "aten.view_copy.default",
  };
  for (const NodeId id : method_.graph.schedule) {
    const Node& node = method_.graph.node(id);
    const std::string key = node.is_call() ? op_key(node.target) : "";
    const NamedArgument* target = key == "aten.index_put_.default"
        ? find_arg(node, "self", 0)
        : key == "llama.update_cache.default" ? find_arg(node, "cache", 1)
                                              : nullptr;
    if (target != nullptr && target->arg.kind() == ArgKind::Tensor) {
      written_values_.insert(target->arg.as_tensor().id);
    }
  }
  for (bool grew = !written_values_.empty(); grew;) {
    grew = false;
    for (const NodeId id : method_.graph.schedule) {
      const Node& node = method_.graph.node(id);
      const NamedArgument* source = find_arg(node, "self", 0);
      if (!node.is_call() || !kViews.contains(op_key(node.target)) ||
          source == nullptr || source->arg.kind() != ArgKind::Tensor) {
        continue;
      }
      std::vector<ValueId> shared = output_ids(node);
      shared.push_back(source->arg.as_tensor().id);
      if (std::ranges::any_of(shared, [this](ValueId value) {
            return written_values_.contains(value);
          })) {
        for (const ValueId shared_id : shared) {
          grew |= written_values_.insert(shared_id).second;
        }
      }
    }
  }
}

bool GraphBuilder::touches_written_value(const Node& node) const {
  if (std::ranges::any_of(node.inputs, [this](const NamedArgument& input) {
        return input.arg.kind() == ArgKind::Tensor &&
            written_values_.contains(input.arg.as_tensor().id);
      })) {
    return true;
  }
  return std::ranges::any_of(output_ids(node), [this](ValueId value) {
    return written_values_.contains(value);
  });
}

// The result of a copying op. Contiguous storage is shared through a view
// instead of copied unless it is persistent, already written, or the node
// touches a value the graph writes in place (index_written_values).
ggml_tensor* GraphBuilder::materialize(ggml_tensor* tensor) {
  const ggml_tensor* root = storage_root(tensor);
  if (copy_required_ || !ggml_is_contiguous(tensor) ||
      persistent_storage_.contains(root) || written_storage_.contains(root)) {
    return ggml_cont(instance_.context.get(), tensor);
  }
  aliased_storage_.insert(root);
  return ggml_reshape_4d(
      instance_.context.get(),
      tensor,
      tensor->ne[0],
      tensor->ne[1],
      tensor->ne[2],
      tensor->ne[3]);
}

void GraphBuilder::mark_written(const ggml_tensor* target) {
  const ggml_tensor* root = storage_root(target);
  if (aliased_storage_.contains(root)) {
    throw std::runtime_error(
        "ggml: in-place write to storage shared by a copy's view");
  }
  written_storage_.insert(root);
}

GraphBuilder::BinaryOperands GraphBuilder::tensor_operands(
    const TensorRef& left,
    const TensorRef& right,
    bool force_f32) {
  BinaryOperands out{
      .lhs = left.tensor,
      .rhs = right.tensor,
      .sizes = broadcast_shape(left.sizes, right.sizes),
  };
  // ggml has no integer arithmetic kernels; F32 holds the I32 values the
  // engine carries exactly up to 2^24.
  const auto is_integer_tensor = [](const ggml_tensor* t) {
    return t->type == GGML_TYPE_I8 || t->type == GGML_TYPE_I16 ||
        t->type == GGML_TYPE_I32 || t->type == GGML_TYPE_I64;
  };
  if (force_f32 || out.lhs->type != out.rhs->type ||
      is_integer_tensor(out.lhs)) {
    out.lhs = as_f32(out.lhs);
    out.rhs = as_f32(out.rhs);
  }
  // ggml only broadcasts the right operand.
  if (reversed_extents(left.sizes) != reversed_extents(out.sizes)) {
    ggml_context* ctx = instance_.context.get();
    out.lhs =
        ggml_repeat(ctx, out.lhs, new_tensor(ctx, out.lhs->type, out.sizes));
  }
  return out;
}

std::array<int, 2> GraphBuilder::pair_arg(
    const Node& node,
    std::string_view name,
    size_t positional,
    std::array<int, 2> fallback,
    int64_t min_value) const {
  const NamedArgument* found = find_arg(node, name, positional);
  if (found == nullptr || found->arg.kind() == ArgKind::None) {
    return fallback;
  }
  const std::vector<int64_t> values = int_list(found->arg);
  if (values.empty()) {
    return fallback;
  }
  if (values.size() > 2) {
    throw std::runtime_error(
        "ggml: '" + std::string(name) + "' must have one or two entries");
  }
  if (std::ranges::any_of(values, [min_value](int64_t entry) {
        return entry < min_value || entry > std::numeric_limits<int>::max();
      })) {
    throw std::runtime_error(
        "ggml: '" + std::string(name) + "' entry is out of range");
  }
  // PyTorch lists are (height, width); ggml takes width first.
  return {static_cast<int>(values.back()), static_cast<int>(values.front())};
}

std::optional<TensorRef> GraphBuilder::optional_tensor(
    const Node& node,
    std::string_view name,
    size_t positional) const {
  const NamedArgument* found = find_arg(node, name, positional);
  if (found == nullptr || found->arg.kind() != ArgKind::Tensor ||
      !valid(found->arg.as_tensor().id)) {
    return std::nullopt;
  }
  return tensor(found->arg.as_tensor().id);
}

// These lowerings produce only their first output, so a consumer of any
// other output is rejected here instead of failing to resolve later.
void GraphBuilder::require_only_first_output_used(const Node& node) const {
  const std::vector<ValueId> ids = output_ids(node);
  for (size_t i = 1; i < ids.size(); ++i) {
    if (!method_.graph.value(ids[i]).consumer_ids.empty() ||
        std::ranges::find(method_.graph.output_ids, ids[i]) !=
            method_.graph.output_ids.end()) {
      throw std::runtime_error(
          "ggml: op '" + node.target + "' lowers only its first output");
    }
  }
}

void GraphBuilder::require_f32(const Node& node, const ggml_tensor* tensor) {
  if (tensor->type != GGML_TYPE_F32) {
    throw std::runtime_error(
        "ggml: op '" + node.target + "' supports F32 tensors only");
  }
}

void GraphBuilder::lower_sym_size(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const int64_t dim =
      normalize_dim(int_arg(node, "dim", 1, 0), input.sizes.size());
  const std::vector<ValueId> ids = output_ids(node);
  if (ids.size() != 1) {
    throw std::runtime_error("ggml: sym_size must produce one value");
  }
  set(ids.front(), input.sizes[static_cast<size_t>(dim)]);
}

int64_t GraphBuilder::symbolic_operand(const Argument& arg) const {
  if (arg.kind() == ArgKind::Int) {
    return int_value(arg);
  }
  throw std::runtime_error("ggml: symbolic arithmetic expects integers");
}

void GraphBuilder::lower_symbolic(const Node& node, const std::string& key) {
  const size_t operands = key == "_operator.neg" ? 1 : 2;
  if (node.inputs.size() < operands) {
    throw std::runtime_error("ggml: symbolic arithmetic is missing operands");
  }
  const int64_t a = symbolic_operand(node.inputs[0].arg);
  const int64_t b = operands == 2 ? symbolic_operand(node.inputs[1].arg) : 0;
  int64_t result = 0;
  bool overflow = false;
  if (key == "_operator.neg") {
    overflow = __builtin_sub_overflow(int64_t{0}, a, &result);
  } else if (key == "_operator.add") {
    overflow = __builtin_add_overflow(a, b, &result);
  } else if (key == "_operator.sub") {
    overflow = __builtin_sub_overflow(a, b, &result);
  } else if (key == "_operator.mul") {
    overflow = __builtin_mul_overflow(a, b, &result);
  } else {
    if (b == 0) {
      throw std::runtime_error("ggml: symbolic floor division by zero");
    }
    overflow = a == std::numeric_limits<int64_t>::min() && b == -1;
    result = overflow ? 0 : a / b;
    if (!overflow && a % b != 0 && (a < 0) != (b < 0)) {
      --result;
    }
  }
  if (overflow) {
    throw std::runtime_error("ggml: symbolic integer arithmetic overflows");
  }
  const std::vector<ValueId> ids = output_ids(node);
  if (ids.size() != 1) {
    throw std::runtime_error("ggml: symbolic op must produce one value");
  }
  set(ids.front(), result);
}

} // namespace ptn::ggml_detail

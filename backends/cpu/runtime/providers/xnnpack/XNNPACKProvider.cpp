// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/cpu/runtime/op_helpers/ChannelsLast.h>
#include <executorch/backends/cpu/runtime/op_helpers/Convolution.h>
#include <executorch/backends/cpu/runtime/providers/xnnpack/XNNPACKPasses.h>
#include <executorch/backends/cpu/runtime/providers/xnnpack/XNNPACKProvider.h>
#include <executorch/backends/xnnpack/runtime/profiling/XNNProfiler.h>
#include <executorch/extension/memory_allocator/malloc_memory_allocator.h>
#include <xnnpack.h>
#ifdef ENABLE_CPU_XNNPACK_OPERATOR_SHAPES
#include "src/xnnpack/subgraph.h" // @manual
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace executorch::backends::cpu {
namespace {
using namespace executorch::runtime;
using executorch::backends::xnnpack::delegate::profiling::XNNProfiler;
using xnnpack::clamp_bound;
using xnnpack::literal_scalar;

Error check(xnn_status status, const char* operation) {
  if (status == xnn_status_success) {
    return Error::Ok;
  }
  ET_LOG(
      Error, "CPU XNNPACK %s failed: %d", operation, static_cast<int>(status));
  return status == xnn_status_out_of_memory ? Error::MemoryAllocationFailed
                                            : Error::NotSupported;
}

#define CPU_XNN_CHECK(expression)                                \
  do {                                                           \
    const auto cpu_xnn_error = check((expression), #expression); \
    if (cpu_xnn_error != Error::Ok) {                            \
      return cpu_xnn_error;                                      \
    }                                                            \
  } while (false)

bool check_profiling(Error error, const char* operation) {
  if (error != Error::Ok) {
    ET_LOG(
        Error,
        "CPU XNNPACK profiling %s failed: %u",
        operation,
        static_cast<unsigned int>(error));
  }
  return error == Error::Ok;
}

bool constant(const ptn::Value& value) {
  return value.role == ptn::ValueRole::Parameter ||
      value.role == ptn::ValueRole::ConstantTensor ||
      value.role == ptn::ValueRole::Buffer;
}

const ptn::Argument& arg(const Kernel& node, size_t index) {
  return node.inputs.at(index).arg;
}

std::vector<ptn::ValueId> tensor_values(const Kernel& node) {
  auto values = node.input_value_ids();
  for (const auto& output : node.outputs) {
    if (output.kind == ptn::OutputValueKind::Tensor) {
      values.push_back(output.value_id);
    }
  }
  return values;
}

bool fp32(const Kernel& node, const ptn::Graph& graph) {
  const auto values = tensor_values(node);
  return std::all_of(values.begin(), values.end(), [&graph](auto id) {
    return graph.value(id).tensor_meta().dtype == ptn::ScalarType::Float;
  });
}

struct MaxPool2d {
  ptn::ValueId input;
  ptn::ValueId output;
  int64_t kh, kw, sh, sw, ph, pw, dh, dw;
  bool ceil_mode;
};

const std::vector<int64_t>* static_pool_list(const ptn::Argument& argument) {
  if (argument.kind() != ptn::ArgKind::IntList) {
    return nullptr;
  }
  const auto& list = argument.as_int_list();
  return std::all_of(
             list.ids.begin(),
             list.ids.end(),
             [](auto id) { return id == ptn::kInvalid; })
      ? &list.values
      : nullptr;
}

// Broadcasts an aten int[2] argument: empty uses the fallback, one element
// broadcasts, two elements pass through; anything else is malformed.
bool pool_pair(
    const std::vector<int64_t>& list,
    int64_t fallback,
    int64_t& first,
    int64_t& second) {
  if (list.empty()) {
    first = fallback;
    second = fallback;
    return true;
  }
  if (list.size() == 1) {
    first = list[0];
    second = list[0];
    return true;
  }
  if (list.size() == 2) {
    first = list[0];
    second = list[1];
    return true;
  }
  return false;
}

int64_t pooling_output_size(
    int64_t in,
    int64_t k,
    int64_t s,
    int64_t p,
    int64_t d,
    bool ceil_mode) {
  const int64_t numerator = in + 2 * p - d * (k - 1) - 1;
  int64_t out = ceil_mode ? (numerator + s - 1) / s + 1 : numerator / s + 1;
  if (ceil_mode && (out - 1) * s >= in + p) {
    out -= 1;
  }
  return out;
}

// Extra trailing padding so floor-only pooling produces aten ceil-mode output
// sizes. Ports the ceil handling of the main XNNPACK backend: pad just enough
// for the final partial window, unless aten's adjustment drops that window.
int64_t ceil_pad_amount(
    int64_t in_size,
    int64_t kernel_size,
    int64_t stride,
    int64_t padding,
    int64_t dilation) {
  const int64_t no_ceil =
      in_size + 2 * padding - dilation * (kernel_size - 1) - 1;
  const int64_t output_size = (no_ceil + stride - 1) / stride + 1;
  const bool needs_adjust = (output_size - 1) * stride >= in_size + padding;
  const int64_t partial_stride = no_ceil % stride;
  return (partial_stride > 0 && !needs_adjust) ? stride - partial_stride : 0;
}

std::optional<MaxPool2d> parse_max_pool2d(const Kernel& node) {
  if (node.target != "torch.ops.aten.max_pool2d_with_indices.default" ||
      node.inputs.size() != 6 || node.outputs.size() != 2 ||
      node.outputs[0].kind != ptn::OutputValueKind::Tensor ||
      node.outputs[1].kind != ptn::OutputValueKind::Tensor ||
      std::any_of(node.inputs.begin(), node.inputs.end(), [](const auto& in) {
        return in.mutated;
      })) {
    return std::nullopt;
  }
  const auto& input = node.inputs[0].arg;
  const auto* kernel = static_pool_list(node.inputs[1].arg);
  const auto* stride = static_pool_list(node.inputs[2].arg);
  const auto* padding = static_pool_list(node.inputs[3].arg);
  const auto* dilation = static_pool_list(node.inputs[4].arg);
  const auto& ceil = node.inputs[5].arg;
  if (input.kind() != ptn::ArgKind::Tensor || !kernel || !stride || !padding ||
      !dilation || ceil.kind() != ptn::ArgKind::Bool ||
      ceil.as_bool().id != ptn::kInvalid) {
    return std::nullopt;
  }
  MaxPool2d parsed;
  parsed.input = input.as_tensor().id;
  parsed.output = node.outputs[0].value_id;
  if (!pool_pair(*kernel, 0, parsed.kh, parsed.kw) || parsed.kh < 1 ||
      parsed.kw < 1) {
    return std::nullopt;
  }
  if (stride->empty()) {
    parsed.sh = parsed.kh;
    parsed.sw = parsed.kw;
  } else if (
      !pool_pair(*stride, 0, parsed.sh, parsed.sw) || parsed.sh < 1 ||
      parsed.sw < 1) {
    return std::nullopt;
  }
  if (!pool_pair(*padding, 0, parsed.ph, parsed.pw) || parsed.ph < 0 ||
      parsed.pw < 0) {
    return std::nullopt;
  }
  if (!pool_pair(*dilation, 1, parsed.dh, parsed.dw) || parsed.dh < 1 ||
      parsed.dw < 1) {
    return std::nullopt;
  }
  if (parsed.ph > parsed.kh / 2 || parsed.pw > parsed.kw / 2) {
    return std::nullopt;
  }
  parsed.ceil_mode = ceil.as_bool().value;
  return parsed;
}

struct AvgPool2d {
  ptn::ValueId input;
  ptn::ValueId output;
  int64_t kh, kw, sh, sw, ph, pw;
  bool ceil_mode;
  bool count_include_pad;
};

std::optional<AvgPool2d> parse_avg_pool2d(const Kernel& node) {
  if (node.target != "torch.ops.aten.avg_pool2d.default" ||
      node.inputs.size() != 7 || node.outputs.size() != 1 ||
      node.outputs[0].kind != ptn::OutputValueKind::Tensor ||
      std::any_of(node.inputs.begin(), node.inputs.end(), [](const auto& in) {
        return in.mutated;
      })) {
    return std::nullopt;
  }
  const auto& input = arg(node, 0);
  const auto* kernel = static_pool_list(arg(node, 1));
  const auto* stride = static_pool_list(arg(node, 2));
  const auto* padding = static_pool_list(arg(node, 3));
  const auto& ceil = arg(node, 4);
  const auto& include_pad = arg(node, 5);
  if (input.kind() != ptn::ArgKind::Tensor || !kernel || !stride || !padding ||
      ceil.kind() != ptn::ArgKind::Bool || ceil.as_bool().id != ptn::kInvalid ||
      include_pad.kind() != ptn::ArgKind::Bool ||
      include_pad.as_bool().id != ptn::kInvalid ||
      arg(node, 6).kind() != ptn::ArgKind::None) {
    return std::nullopt;
  }
  AvgPool2d parsed;
  parsed.input = input.as_tensor().id;
  parsed.output = node.outputs[0].value_id;
  if (!pool_pair(*kernel, 0, parsed.kh, parsed.kw) || parsed.kh < 1 ||
      parsed.kw < 1) {
    return std::nullopt;
  }
  if (stride->empty()) {
    parsed.sh = parsed.kh;
    parsed.sw = parsed.kw;
  } else if (
      !pool_pair(*stride, 0, parsed.sh, parsed.sw) || parsed.sh < 1 ||
      parsed.sw < 1) {
    return std::nullopt;
  }
  if (padding->empty() || !pool_pair(*padding, 0, parsed.ph, parsed.pw) ||
      parsed.ph < 0 || parsed.pw < 0 || parsed.ph > parsed.kh / 2 ||
      parsed.pw > parsed.kw / 2) {
    return std::nullopt;
  }
  constexpr auto limit = std::numeric_limits<uint32_t>::max();
  if (parsed.kh > limit / parsed.kw || parsed.sh > limit || parsed.sw > limit) {
    return std::nullopt;
  }
  parsed.ceil_mode = ceil.as_bool().value;
  parsed.count_include_pad = include_pad.as_bool().value;
  return parsed;
}

class XNNExecutable;

struct XNNOp {
  std::string_view target;
  bool (*supports)(const Kernel&, const ptn::Graph&);
  Error (XNNExecutable::*define)(const Kernel&);
};

const XNNOp* find_op(std::string_view target);

class XNNState {
 public:
  XNNState() = default;
  ~XNNState() {
    if (workspace) {
      xnn_release_workspace(workspace);
    }
    if (cache) {
      xnn_delete_weights_cache(cache);
    }
  }
  XNNState(const XNNState&) = delete;
  XNNState& operator=(const XNNState&) = delete;
  XNNState(XNNState&&) = delete;
  XNNState& operator=(XNNState&&) = delete;
  Error initialize() {
    if (workspace) {
      return Error::Ok;
    }
    CPU_XNN_CHECK(xnn_initialize(nullptr));
    CPU_XNN_CHECK(xnn_create_weights_cache(&cache));
    CPU_XNN_CHECK(xnn_create_workspace(&workspace));
    return Error::Ok;
  }
  // Runtime creation packs these copies and never reads them again.
  Result<Buffer> allocate_packing_source(size_t bytes) {
    auto storage = allocate_buffer(packing_sources_, bytes);
    if (storage.ok()) {
      packing_source_bytes_ += storage->readable_bytes;
    }
    return storage;
  }
  size_t release_packing_sources() {
    converted_weights.clear();
    packing_sources_.reset();
    return std::exchange(packing_source_bytes_, 0);
  }
  std::map<std::pair<ptn::ValueId, bool>, Buffer> converted_weights;
  /// Numbers ETDump operator names uniquely across the provider's regions.
  std::unordered_map<std::string, uint32_t> operator_counts;
  xnn_workspace_t workspace = nullptr;
  xnn_weights_cache_t cache = nullptr;

 private:
  extension::MallocMemoryAllocator packing_sources_;
  size_t packing_source_bytes_ = 0;
};

class XNNExecutable final : public Executable {
 public:
  XNNExecutable(PreparationContext context, XNNState& state)
      : context_(context), state_(state) {}
  ~XNNExecutable() override {
    if (runtime_) {
      xnn_delete_runtime(runtime_);
    }
    if (subgraph_) {
      xnn_delete_subgraph(subgraph_);
    }
  }
  XNNExecutable(const XNNExecutable&) = delete;
  XNNExecutable& operator=(const XNNExecutable&) = delete;
  XNNExecutable(XNNExecutable&&) = delete;
  XNNExecutable& operator=(XNNExecutable&&) = delete;

  Error initialize(const KernelRegion& region) {
    CPU_XNN_CHECK(xnn_create_subgraph(
        static_cast<uint32_t>(context_.graph.values.size()), 0, &subgraph_));
    std::unordered_set<ptn::ValueId> inputs(
        region.inputs.begin(), region.inputs.end());
    std::unordered_set<ptn::ValueId> outputs(
        region.outputs.begin(), region.outputs.end());
    const auto hardswish_chains = xnnpack::find_hardswish_chains(
        region, context_.graph, context_.buffers);
    std::unordered_map<KernelId, const xnnpack::HardswishChain*> recomposed;
    std::unordered_set<ptn::ValueId> used;
    for (const auto& chain : hardswish_chains) {
      for (auto id : chain.nodes) {
        recomposed.emplace(id, &chain);
      }
      used.insert(chain.input);
      used.insert(chain.output);
    }
    for (auto id : region.nodes) {
      if (recomposed.count(id)) {
        continue;
      }
      const auto& node = context_.graph.node(id);
      for (auto value : node.input_value_ids()) {
        used.insert(value);
      }
      const auto output_count =
          (node.target == "torch.ops.aten.max_pool2d_with_indices.default" ||
           node.target ==
               "torch.ops.fused_quant.max_pool2d_with_indices_channels_last.default")
          ? 1
          : node.outputs.size();
      for (size_t i = 0; i < output_count; ++i) {
        used.insert(node.outputs[i].value_id);
      }
    }
    bindings_.reserve(inputs.size() + outputs.size());
    for (auto id : used) {
      const auto& value = context_.graph.value(id);
      const auto shape = dimensions(id);
      const void* data = nullptr;
      uint32_t flags = 0;
      if (constant(value)) {
        const auto& buffer = context_.buffers.at(id);
        ET_CHECK_OR_RETURN_ERROR(
            buffer.accepts(tensor_bytes(value).get(), false),
            InvalidArgument,
            "XNNPACK constant lacks alignment/readable tail: %s",
            value.name.c_str());
        data = buffer.data;
      } else {
        if (inputs.count(id)) {
          flags |= XNN_VALUE_FLAG_EXTERNAL_INPUT;
        }
        if (outputs.count(id)) {
          flags |= XNN_VALUE_FLAG_EXTERNAL_OUTPUT;
        }
      }
      uint32_t defined = XNN_INVALID_VALUE_ID;
      CPU_XNN_CHECK(xnn_define_tensor_value(
          subgraph_,
          xnn_datatype_fp32,
          shape.size(),
          shape.data(),
          data,
          id,
          flags,
          &defined));
      if (flags) {
        bindings_.push_back({id, flags});
      }
    }
    for (auto id : region.nodes) {
      const auto chain = recomposed.find(id);
      if (chain != recomposed.end() && chain->second->nodes.back() != id) {
        continue;
      }
      const auto error = chain == recomposed.end()
          ? define(context_.graph.node(id))
          : hardswish(*chain->second);
      if (error != Error::Ok) {
        ET_LOG(
            Error,
            "XNNPACK semantic lowering failed: %s",
            context_.graph.node(id).target.c_str());
        return error;
      }
    }
    uint32_t runtime_flags = 0;
#ifdef ET_EVENT_TRACER_ENABLED
    auto* tracer = context_.execution.event_tracer;
    if (tracer &&
        tracer->event_tracer_profiling_level() >
            EventTracerProfilingLevel::kProfileMethodOnly) {
      runtime_flags |= XNN_FLAG_BASIC_PROFILING;
    }
#endif
    CPU_XNN_CHECK(xnn_create_runtime_v4(
        subgraph_,
        state_.cache,
        state_.workspace,
        context_.execution.threadpool,
        runtime_flags,
        &runtime_));
    CPU_XNN_CHECK(xnn_delete_subgraph(subgraph_));
    subgraph_ = nullptr;
    if (runtime_flags & XNN_FLAG_BASIC_PROFILING) {
      profiling_ = check_profiling(
          profiler_.initialize(runtime_, &state_.operator_counts),
          "initialization");
    }
    return Error::Ok;
  }

  Error reshape() override {
    CPU_XNN_CHECK(xnn_reshape_runtime(runtime_));
    for (const auto& binding : bindings_) {
      size_t rank = 0;
      std::array<size_t, XNN_MAX_TENSOR_DIMS> shape{};
      CPU_XNN_CHECK(xnn_get_external_value_shape(
          runtime_, binding.id, &rank, shape.data()));
      const auto expected = dimensions(binding.id);
      ET_CHECK_OR_RETURN_ERROR(
          rank == expected.size() &&
              std::equal(expected.begin(), expected.end(), shape.begin()),
          InvalidProgram,
          "XNNPACK inferred a different semantic shape for %s",
          context_.graph.value(binding.id).name.c_str());
    }
#ifdef ENABLE_CPU_XNNPACK_OPERATOR_SHAPES
    if (profiling_) {
      check_profiling(describe_operators(), "metadata");
    }
#endif
    return Error::Ok;
  }

  Error bind(const Buffer&) override {
    bound_ = false;
    external_.clear();
    external_.reserve(bindings_.size());
    for (const auto& binding : bindings_) {
      const auto& buffer = context_.buffers.at(binding.id);
      const bool output = binding.flags & XNN_VALUE_FLAG_EXTERNAL_OUTPUT;
      ET_CHECK_OR_RETURN_ERROR(
          buffer.accepts(
              tensor_bytes(context_.graph.value(binding.id)).get(), output),
          InvalidArgument,
          "XNNPACK binding lacks required bounds/alignment: %s",
          context_.graph.value(binding.id).name.c_str());
      external_.push_back({static_cast<uint32_t>(binding.id), buffer.data});
    }
    bound_ = true;
    return Error::Ok;
  }

  Error run(const ExecutionContext& context) override {
    // Closes a session left open by a caller that skipped submit_trace.
    submit_trace();
    ET_CHECK_OR_RETURN_ERROR(
        bound_, InvalidState, "XNNPACK requires a successful bind");
    // Shared workspace growth can relocate another region's internal values.
    CPU_XNN_CHECK(
        xnn_setup_runtime_v2(runtime_, external_.size(), external_.data()));
    tracing_ = profiling_ &&
        check_profiling(profiler_.start(context.event_tracer), "start");
    CPU_XNN_CHECK(xnn_invoke_runtime(runtime_));
    return Error::Ok;
  }

  void submit_trace() override {
    if (tracing_) {
      tracing_ = false;
      check_profiling(profiler_.end(), "end");
    }
  }

 private:
  friend const XNNOp* find_op(std::string_view target);

#ifdef ENABLE_CPU_XNNPACK_OPERATOR_SHAPES
  // Reads XNNPACK's internal runtime, which the public API does not expose.
  // xnn_get_runtime_profiling_info reports names and timings for opdata with a
  // primary operator, in opdata order; this must apply the same filter.
  Error describe_operators() {
    std::vector<std::string> shapes;
    for (size_t index = 0; index < runtime_->num_ops; ++index) {
      const auto& op = runtime_->opdata[index];
      if (op.operator_objects[0] != nullptr) {
        shapes.push_back(
            "{\"inputs\":" + value_shapes(op.inputs, op.num_inputs) +
            ",\"outputs\":" + value_shapes(op.outputs, op.num_outputs) + "}");
      }
    }
    return profiler_.set_operator_metadata(std::move(shapes));
  }

  std::string value_shapes(const uint32_t* ids, uint32_t count) const {
    std::string text = "[";
    for (uint32_t index = 0; index < count; ++index) {
      text += index ? "," : "";
      if (ids[index] == XNN_INVALID_VALUE_ID ||
          ids[index] >= runtime_->num_values) {
        text += "null";
        continue;
      }
      const auto& shape = runtime_->values[ids[index]].shape;
      text += "[";
      for (size_t dim = 0; dim < shape.num_dims; ++dim) {
        text += (dim ? "," : "") + std::to_string(shape.dim[dim]);
      }
      text += "]";
    }
    return text + "]";
  }
#endif

  std::vector<size_t> dimensions(ptn::ValueId id) const {
    const auto& sizes = context_.graph.value(id).tensor_meta().sizes;
    return {sizes.begin(), sizes.end()};
  }

  Error tensor(
      const std::vector<size_t>& shape,
      uint32_t& id,
      const void* data = nullptr) {
    CPU_XNN_CHECK(xnn_define_tensor_value(
        subgraph_,
        xnn_datatype_fp32,
        shape.size(),
        shape.data(),
        data,
        XNN_INVALID_VALUE_ID,
        0,
        &id));
    return Error::Ok;
  }

  static bool supports_convolution(
      const Kernel& original,
      const ptn::Graph& graph) {
    const auto normalized = fp32_channels_last(original, graph);
    const auto& node = normalized ? *normalized : original;
    const bool channels_last = normalized.has_value();
    const auto parsed = parse_convolution(node);
    if (!parsed || parsed->transposed || !fp32(node, graph)) {
      return false;
    }
    const auto input =
        channels_first_sizes(graph.value(parsed->input), channels_last);
    const auto& weight = graph.value(parsed->weight);
    const auto filter = channels_first_sizes(weight, channels_last);
    const auto groups = parsed->groups;
    if ((input.size() != 3 && input.size() != 4) ||
        filter.size() != input.size() ||
        graph.value(parsed->output).tensor_meta().sizes.size() !=
            input.size() ||
        !constant(weight) || groups <= 0 || input[1] != filter[1] * groups ||
        filter[0] % groups != 0) {
      return false;
    }
    const auto spatial_rank = input.size() - 2;
    const auto positive = [spatial_rank](const auto& list) {
      return list.size() == spatial_rank &&
          std::all_of(list.begin(), list.end(), [](auto v) { return v >= 1; });
    };
    if (!positive(parsed->stride) || !positive(parsed->dilation) ||
        parsed->padding.size() != spatial_rank ||
        std::any_of(
            parsed->padding.begin(),
            parsed->padding.end(),
            [](auto value) { return value < 0; }) ||
        parsed->output_padding != std::vector<int64_t>(spatial_rank, 0)) {
      return false;
    }
    return parsed->bias == ptn::kInvalid || constant(graph.value(parsed->bias));
  }

  Error convolution(const Kernel& original) {
    const auto normalized = fp32_channels_last(original, context_.graph);
    const auto& node = normalized ? *normalized : original;
    const bool channels_last = normalized.has_value();
    const auto parsed = parse_convolution(node);
    ET_CHECK_OR_RETURN_ERROR(
        parsed, InvalidProgram, "XNNPACK convolution schema mismatch");
    uint32_t input = parsed->input, output = parsed->output;
    const auto weight = parsed->weight;
    const auto bias =
        parsed->bias == ptn::kInvalid ? XNN_INVALID_VALUE_ID : parsed->bias;
    const bool conv1d = parsed->stride.size() == 1;
    const auto shape_2d = [&](ptn::ValueId id) {
      auto shape = dimensions(id);
      if (conv1d) {
        shape.insert(shape.begin() + (channels_last ? 1 : 2), 1);
      }
      return shape;
    };
    auto in = shape_2d(input);
    auto out = shape_2d(output);
    auto filter = shape_2d(weight);
    const auto height_width = [conv1d](const auto& values, int64_t unit) {
      return std::array<int64_t, 2>{
          conv1d ? unit : values.front(), values.back()};
    };
    const auto stride = height_width(parsed->stride, 1);
    const auto padding = height_width(parsed->padding, 0);
    const auto dilation = height_width(parsed->dilation, 1);
    const size_t groups = parsed->groups;
    if (conv1d) {
      auto error = tensor(in, input);
      if (error != Error::Ok) {
        return error;
      }
      CPU_XNN_CHECK(xnn_define_static_reshape(
          subgraph_, in.size(), in.data(), parsed->input, input, 0));
      error = tensor(out, output);
      if (error != Error::Ok) {
        return error;
      }
    }
    if (channels_last) {
      for (auto* shape : {&in, &out, &filter}) {
        move_channel_axis(*shape, true);
      }
    }
    uint32_t nhwc_in = input, nhwc_out = output, packed_weight;
    if (!channels_last) {
      auto error = tensor({in[0], in[2], in[3], in[1]}, nhwc_in);
      if (error != Error::Ok) {
        return error;
      }
      error = tensor({out[0], out[2], out[3], out[1]}, nhwc_out);
      if (error != Error::Ok) {
        return error;
      }
    }
    constexpr std::array<size_t, 4> to_nhwc{0, 2, 3, 1};
    constexpr std::array<size_t, 4> to_nchw{0, 3, 1, 2};
    if (!channels_last) {
      CPU_XNN_CHECK(xnn_define_static_transpose(
          subgraph_, 4, to_nhwc.data(), input, nhwc_in, 0));
    }
    const bool depthwise =
        groups == in[1] && filter[1] == 1 && filter[0] == groups;
    const auto key = std::make_pair(weight, depthwise);
    const float* packed =
        static_cast<const float*>(context_.buffers.at(weight).data);
    const bool compatible = depthwise
        ? (filter[0] == 1 || filter[2] * filter[3] == 1)
        : (channels_last || filter[1] == 1 || filter[2] * filter[3] == 1);
    if (!compatible) {
      const auto cached = state_.converted_weights.find(key);
      if (cached != state_.converted_weights.end()) {
        packed = static_cast<const float*>(cached->second.data);
      } else {
        auto storage = state_.allocate_packing_source(
            tensor_bytes(context_.graph.value(weight)).get());
        if (!storage.ok()) {
          return storage.error();
        }
        context_.private_constant_bytes += storage->readable_bytes;
        auto* converted = static_cast<float*>(storage->data);
        const auto* source =
            static_cast<const float*>(context_.buffers.at(weight).data);
        for (size_t oc = 0; oc < filter[0]; ++oc) {
          for (size_t ic = 0; ic < filter[1]; ++ic) {
            for (size_t y = 0; y < filter[2]; ++y) {
              for (size_t x = 0; x < filter[3]; ++x) {
                const size_t from = channels_last
                    ? ((oc * filter[2] + y) * filter[3] + x) * filter[1] + ic
                    : ((oc * filter[1] + ic) * filter[2] + y) * filter[3] + x;
                const size_t to = depthwise
                    ? (y * filter[3] + x) * filter[0] + oc
                    : ((oc * filter[2] + y) * filter[3] + x) * filter[1] + ic;
                converted[to] = source[from];
              }
            }
          }
        }
        state_.converted_weights.emplace(key, storage.get());
        packed = converted;
      }
    }
    const auto error = tensor(
        depthwise
            ? std::vector<size_t>{1, filter[2], filter[3], filter[0]}
            : std::vector<size_t>{filter[0], filter[2], filter[3], filter[1]},
        packed_weight,
        packed);
    if (error != Error::Ok) {
      return error;
    }
    const auto infinity = std::numeric_limits<float>::infinity();
    if (depthwise) {
      CPU_XNN_CHECK(xnn_define_depthwise_convolution_2d(
          subgraph_,
          static_cast<uint32_t>(padding[0]),
          static_cast<uint32_t>(padding[1]),
          static_cast<uint32_t>(padding[0]),
          static_cast<uint32_t>(padding[1]),
          static_cast<uint32_t>(filter[2]),
          static_cast<uint32_t>(filter[3]),
          static_cast<uint32_t>(stride[0]),
          static_cast<uint32_t>(stride[1]),
          static_cast<uint32_t>(dilation[0]),
          static_cast<uint32_t>(dilation[1]),
          1,
          in[1],
          -infinity,
          infinity,
          nhwc_in,
          packed_weight,
          bias,
          nhwc_out,
          0));
    } else {
      CPU_XNN_CHECK(xnn_define_convolution_2d(
          subgraph_,
          static_cast<uint32_t>(padding[0]),
          static_cast<uint32_t>(padding[1]),
          static_cast<uint32_t>(padding[0]),
          static_cast<uint32_t>(padding[1]),
          static_cast<uint32_t>(filter[2]),
          static_cast<uint32_t>(filter[3]),
          static_cast<uint32_t>(stride[0]),
          static_cast<uint32_t>(stride[1]),
          static_cast<uint32_t>(dilation[0]),
          static_cast<uint32_t>(dilation[1]),
          static_cast<uint32_t>(groups),
          filter[1],
          filter[0] / groups,
          -infinity,
          infinity,
          nhwc_in,
          packed_weight,
          bias,
          nhwc_out,
          0));
    }
    if (!channels_last) {
      CPU_XNN_CHECK(xnn_define_static_transpose(
          subgraph_, 4, to_nchw.data(), nhwc_out, output, 0));
    }
    if (conv1d) {
      const auto shape = dimensions(parsed->output);
      CPU_XNN_CHECK(xnn_define_static_reshape(
          subgraph_, shape.size(), shape.data(), output, parsed->output, 0));
    }
    return Error::Ok;
  }

  static bool supports_layer_norm(const Kernel& node, const ptn::Graph& graph) {
    if (!fp32(node, graph) || node.inputs.size() != 5 ||
        node.outputs.size() != 3) {
      return false;
    }
    const auto& shape =
        graph.value(arg(node, 0).as_tensor().id).tensor_meta().sizes;
    const auto& normalized = arg(node, 1).as_int_list().values;
    return !normalized.empty() && normalized.size() <= shape.size() &&
        std::equal(normalized.rbegin(), normalized.rend(), shape.rbegin()) &&
        arg(node, 4).as_float().value >= 0 &&
        std::isfinite(arg(node, 4).as_float().value);
  }

  Error layer_norm(const Kernel& node) {
    const auto input = arg(node, 0).as_tensor().id;
    const auto output = node.outputs.at(0).value_id;
    const auto mean = node.outputs.at(1).value_id;
    const auto rstd = node.outputs.at(2).value_id;
    const auto shape = dimensions(input);
    const auto reduced_shape = dimensions(mean);
    const size_t normalized_rank = arg(node, 1).as_int_list().values.size();
    std::vector<int64_t> axes(normalized_rank);
    std::iota(axes.begin(), axes.end(), shape.size() - normalized_rank);
    uint32_t centered = XNN_INVALID_VALUE_ID;
    uint32_t squared = XNN_INVALID_VALUE_ID;
    uint32_t variance = XNN_INVALID_VALUE_ID;
    uint32_t shifted = XNN_INVALID_VALUE_ID;
    uint32_t normalized = XNN_INVALID_VALUE_ID;
    for (auto* id : {&centered, &squared, &normalized}) {
      const auto error = tensor(shape, *id);
      if (error != Error::Ok) {
        return error;
      }
    }
    for (auto* id : {&variance, &shifted}) {
      const auto error = tensor(reduced_shape, *id);
      if (error != Error::Ok) {
        return error;
      }
    }
    auto epsilon = allocate_buffer(context_.allocator, sizeof(float));
    if (!epsilon.ok()) {
      return epsilon.error();
    }
    *static_cast<float*>(epsilon->data) =
        static_cast<float>(arg(node, 4).as_float().value);
    context_.private_constant_bytes += epsilon->readable_bytes;
    uint32_t epsilon_id;
    const auto error = tensor({}, epsilon_id, epsilon->data);
    if (error != Error::Ok) {
      return error;
    }
    CPU_XNN_CHECK(xnn_define_static_reduce_v2(
        subgraph_,
        xnn_reduce_mean,
        axes.size(),
        axes.data(),
        input,
        mean,
        XNN_FLAG_KEEP_DIMS));
    CPU_XNN_CHECK(xnn_define_binary(
        subgraph_, xnn_binary_subtract, nullptr, input, mean, centered, 0));
    CPU_XNN_CHECK(xnn_define_unary(
        subgraph_, xnn_unary_square, nullptr, centered, squared, 0));
    CPU_XNN_CHECK(xnn_define_static_reduce_v2(
        subgraph_,
        xnn_reduce_mean,
        axes.size(),
        axes.data(),
        squared,
        variance,
        XNN_FLAG_KEEP_DIMS));
    CPU_XNN_CHECK(xnn_define_binary(
        subgraph_, xnn_binary_add, nullptr, variance, epsilon_id, shifted, 0));
    CPU_XNN_CHECK(xnn_define_unary(
        subgraph_,
        xnn_unary_reciprocal_square_root,
        nullptr,
        shifted,
        rstd,
        0));
    const bool weight = arg(node, 2).kind() == ptn::ArgKind::Tensor;
    const bool bias = arg(node, 3).kind() == ptn::ArgKind::Tensor;
    CPU_XNN_CHECK(xnn_define_binary(
        subgraph_,
        xnn_binary_multiply,
        nullptr,
        centered,
        rstd,
        weight || bias ? normalized : output,
        0));
    uint32_t scaled = normalized;
    if (weight) {
      if (bias) {
        const auto result = tensor(shape, scaled);
        if (result != Error::Ok) {
          return result;
        }
      } else {
        scaled = output;
      }
      CPU_XNN_CHECK(xnn_define_binary(
          subgraph_,
          xnn_binary_multiply,
          nullptr,
          normalized,
          arg(node, 2).as_tensor().id,
          scaled,
          0));
    }
    if (bias) {
      CPU_XNN_CHECK(xnn_define_binary(
          subgraph_,
          xnn_binary_add,
          nullptr,
          scaled,
          arg(node, 3).as_tensor().id,
          output,
          0));
    }
    return Error::Ok;
  }

  template <xnn_unary_operator Operator>
  Error unary(const Kernel& node) {
    CPU_XNN_CHECK(xnn_define_unary(
        subgraph_,
        Operator,
        nullptr,
        arg(node, 0).as_tensor().id,
        node.outputs.at(0).value_id,
        0));
    return Error::Ok;
  }

  Error hardswish(const xnnpack::HardswishChain& chain) {
    CPU_XNN_CHECK(xnn_define_unary(
        subgraph_, xnn_unary_hardswish, nullptr, chain.input, chain.output, 0));
    return Error::Ok;
  }

  static bool supports_activation(const Kernel& node, const ptn::Graph& graph) {
    return node.inputs.size() == 1 && elementwise_unary(node, graph);
  }

  static bool elementwise_unary(const Kernel& node, const ptn::Graph& graph) {
    if (node.outputs.size() != 1 ||
        arg(node, 0).kind() != ptn::ArgKind::Tensor ||
        node.outputs[0].kind != ptn::OutputValueKind::Tensor ||
        !fp32(node, graph)) {
      return false;
    }
    const auto& input = graph.value(arg(node, 0).as_tensor().id).tensor_meta();
    const auto& output = graph.value(node.outputs[0].value_id).tensor_meta();
    return !input.quant && !output.quant && input.sizes == output.sizes;
  }

  Error relu(const Kernel& node) {
    xnn_unary_params params{};
    params.clamp.min = 0.0f;
    params.clamp.max = std::numeric_limits<float>::infinity();
    CPU_XNN_CHECK(xnn_define_unary(
        subgraph_,
        xnn_unary_clamp,
        &params,
        arg(node, 0).as_tensor().id,
        node.outputs[0].value_id,
        0));
    return Error::Ok;
  }

  static bool supports_linear(const Kernel& node, const ptn::Graph& graph) {
    if (!fp32(node, graph) || node.inputs.size() != 3 ||
        node.outputs.size() != 1) {
      return false;
    }
    const auto& weight = graph.value(arg(node, 1).as_tensor().id);
    const auto& filter = weight.tensor_meta().sizes;
    if (!constant(weight) || filter.size() != 2) {
      return false;
    }
    if (arg(node, 2).kind() == ptn::ArgKind::None) {
      return true;
    }
    const auto& bias = graph.value(arg(node, 2).as_tensor().id);
    const auto& shape = bias.tensor_meta().sizes;
    return constant(bias) &&
        (shape.empty() ||
         (shape.size() == 1 && (shape[0] == 1 || shape[0] == filter[0])));
  }

  static bool supports_avg_pool(
      const Kernel& original,
      const ptn::Graph& graph) {
    const auto normalized = fp32_channels_last(original, graph);
    const auto& node = normalized ? *normalized : original;
    const bool channels_last = normalized.has_value();
    const auto parsed = parse_avg_pool2d(node);
    if (!parsed) {
      return false;
    }
    const auto& input = graph.value(parsed->input);
    const auto& output = graph.value(parsed->output);
    const auto in_sizes = channels_first_sizes(input, channels_last);
    const auto out_sizes = channels_first_sizes(output, channels_last);
    if (input.tensor_meta().dtype != ptn::ScalarType::Float ||
        output.tensor_meta().dtype != ptn::ScalarType::Float ||
        input.tensor_meta().quant || output.tensor_meta().quant ||
        in_sizes.size() != 4 || out_sizes.size() != 4 ||
        in_sizes[0] != out_sizes[0] || in_sizes[1] != out_sizes[1]) {
      return false;
    }
    for (const auto& [axis, kernel, stride, padding] :
         {std::array<int64_t, 4>{2, parsed->kh, parsed->sh, parsed->ph},
          std::array<int64_t, 4>{3, parsed->kw, parsed->sw, parsed->pw}}) {
      const auto size = in_sizes[axis];
      if (size > std::numeric_limits<uint32_t>::max() ||
          size + 2 * padding < kernel ||
          out_sizes[axis] !=
              pooling_output_size(
                  size, kernel, stride, padding, 1, parsed->ceil_mode) ||
          (parsed->ceil_mode &&
           padding + ceil_pad_amount(size, kernel, stride, padding, 1) >
               std::numeric_limits<uint32_t>::max())) {
        return false;
      }
    }
    return true;
  }

  Error avg_pool(const Kernel& original) {
    const auto normalized = fp32_channels_last(original, context_.graph);
    const auto& node = normalized ? *normalized : original;
    const bool channels_last = normalized.has_value();
    const auto parsed = parse_avg_pool2d(node);
    ET_CHECK_OR_RETURN_ERROR(
        parsed, InvalidProgram, "XNNPACK avg_pool2d schema mismatch");
    const auto input = parsed->input;
    const auto output = parsed->output;
    const auto in_sizes =
        channels_first_sizes(context_.graph.value(input), channels_last);
    const std::vector<size_t> in(in_sizes.begin(), in_sizes.end());
    const auto out_sizes =
        channels_first_sizes(context_.graph.value(output), channels_last);
    const std::vector<size_t> out(out_sizes.begin(), out_sizes.end());
    if (parsed->ph == 0 && parsed->pw == 0 &&
        static_cast<size_t>(parsed->kh) == in[2] &&
        static_cast<size_t>(parsed->kw) == in[3]) {
      const int64_t axes[] = {channels_last ? 1 : 2, channels_last ? 2 : 3};
      CPU_XNN_CHECK(xnn_define_static_reduce_v2(
          subgraph_,
          xnn_reduce_mean,
          2,
          axes,
          input,
          output,
          XNN_FLAG_KEEP_DIMS));
      return Error::Ok;
    }
    uint32_t nhwc_in = input, nhwc_out = output;
    Error error = Error::Ok;
    const size_t to_nhwc[] = {0, 2, 3, 1};
    const size_t to_nchw[] = {0, 3, 1, 2};
    if (!channels_last) {
      error = tensor({in[0], in[2], in[3], in[1]}, nhwc_in);
      if (error != Error::Ok) {
        return error;
      }
      error = tensor({out[0], out[2], out[3], out[1]}, nhwc_out);
      if (error != Error::Ok) {
        return error;
      }
      CPU_XNN_CHECK(xnn_define_static_transpose(
          subgraph_, 4, to_nhwc, input, nhwc_in, 0));
    }
    int64_t top = parsed->ph, left = parsed->pw;
    int64_t bottom = top, right = left;
    if (parsed->ceil_mode) {
      bottom += ceil_pad_amount(in[2], parsed->kh, parsed->sh, top, 1);
      right += ceil_pad_amount(in[3], parsed->kw, parsed->sw, left, 1);
    }
    if (parsed->count_include_pad && (top != 0 || left != 0)) {
      // XNNPACK excludes implicit padding from the divisor. Materialize only
      // declared padding; ceil-mode overhang must still be excluded.
      const size_t pads[] = {
          0, static_cast<size_t>(top), static_cast<size_t>(left), 0};
      uint32_t padded_input;
      error = tensor(
          {in[0], in[2] + 2 * pads[1], in[3] + 2 * pads[2], in[1]},
          padded_input);
      if (error != Error::Ok) {
        return error;
      }
      CPU_XNN_CHECK(xnn_define_static_constant_pad_v2(
          subgraph_, 4, pads, pads, 0.0f, nhwc_in, padded_input, 0));
      nhwc_in = padded_input;
      bottom -= top;
      right -= left;
      top = left = 0;
    }
    const auto infinity = std::numeric_limits<float>::infinity();
    CPU_XNN_CHECK(xnn_define_average_pooling_2d(
        subgraph_,
        static_cast<uint32_t>(top),
        static_cast<uint32_t>(right),
        static_cast<uint32_t>(bottom),
        static_cast<uint32_t>(left),
        static_cast<uint32_t>(parsed->kh),
        static_cast<uint32_t>(parsed->kw),
        static_cast<uint32_t>(parsed->sh),
        static_cast<uint32_t>(parsed->sw),
        -infinity,
        infinity,
        nhwc_in,
        nhwc_out,
        0));
    if (!channels_last) {
      CPU_XNN_CHECK(xnn_define_static_transpose(
          subgraph_, 4, to_nchw, nhwc_out, output, 0));
    }
    return Error::Ok;
  }

  static bool supports_max_pool(
      const Kernel& original,
      const ptn::Graph& graph) {
    const auto normalized = fp32_channels_last(original, graph);
    const auto& node = normalized ? *normalized : original;
    const bool channels_last = normalized.has_value();
    const auto parsed = parse_max_pool2d(node);
    if (!parsed) {
      return false;
    }
    const auto& input = graph.value(parsed->input);
    const auto& output = graph.value(parsed->output);
    const auto in_sizes = channels_first_sizes(input, channels_last);
    const auto out_sizes = channels_first_sizes(output, channels_last);
    const auto indices_id = node.outputs[1].value_id;
    const auto& indices = graph.value(indices_id);
    if (!indices.consumer_ids.empty() ||
        std::find(
            graph.output_ids.begin(), graph.output_ids.end(), indices_id) !=
            graph.output_ids.end() ||
        indices.tensor_meta().dtype != ptn::ScalarType::Long ||
        channels_first_sizes(indices, channels_last) != out_sizes ||
        input.tensor_meta().dtype != ptn::ScalarType::Float ||
        output.tensor_meta().dtype != ptn::ScalarType::Float ||
        in_sizes.size() != 4 || out_sizes.size() != 4 ||
        input.tensor_meta().quant || output.tensor_meta().quant ||
        in_sizes[0] != out_sizes[0] || in_sizes[1] != out_sizes[1]) {
      return false;
    }
    return out_sizes[2] ==
        pooling_output_size(
               in_sizes[2],
               parsed->kh,
               parsed->sh,
               parsed->ph,
               parsed->dh,
               parsed->ceil_mode) &&
        out_sizes[3] ==
        pooling_output_size(
            in_sizes[3],
            parsed->kw,
            parsed->sw,
            parsed->pw,
            parsed->dw,
            parsed->ceil_mode);
  }

  Error max_pool(const Kernel& original) {
    const auto normalized = fp32_channels_last(original, context_.graph);
    const auto& node = normalized ? *normalized : original;
    const bool channels_last = normalized.has_value();
    const auto parsed = parse_max_pool2d(node);
    ET_CHECK_OR_RETURN_ERROR(
        parsed, InvalidProgram, "XNNPACK max_pool2d schema mismatch");
    const auto input = parsed->input;
    const auto output = parsed->output;
    const auto in_sizes =
        channels_first_sizes(context_.graph.value(input), channels_last);
    const std::vector<size_t> in(in_sizes.begin(), in_sizes.end());
    const auto out_sizes =
        channels_first_sizes(context_.graph.value(output), channels_last);
    const std::vector<size_t> out(out_sizes.begin(), out_sizes.end());
    int64_t pad_top = parsed->ph, pad_left = parsed->pw;
    int64_t pad_bottom = parsed->ph, pad_right = parsed->pw;
    if (parsed->ceil_mode) {
      pad_bottom += ceil_pad_amount(
          in[2], parsed->kh, parsed->sh, parsed->ph, parsed->dh);
      pad_right += ceil_pad_amount(
          in[3], parsed->kw, parsed->sw, parsed->pw, parsed->dw);
    }
    uint32_t nhwc_in = input, nhwc_out = output;
    if (!channels_last) {
      const auto error = tensor({in[0], in[2], in[3], in[1]}, nhwc_in);
      if (error != Error::Ok) {
        return error;
      }
    }
    if (!channels_last) {
      const auto error = tensor({out[0], out[2], out[3], out[1]}, nhwc_out);
      if (error != Error::Ok) {
        return error;
      }
    }
    const size_t to_nhwc[] = {0, 2, 3, 1};
    const size_t to_nchw[] = {0, 3, 1, 2};
    if (!channels_last) {
      CPU_XNN_CHECK(xnn_define_static_transpose(
          subgraph_, 4, to_nhwc, input, nhwc_in, 0));
    }
    const auto infinity = std::numeric_limits<float>::infinity();
    // XNNPACK's implicit padding assumes every window samples the input.
    if (in[2] < static_cast<size_t>(parsed->dh) ||
        in[3] < static_cast<size_t>(parsed->dw)) {
      pad_bottom = std::max<int64_t>(
          pad_bottom,
          (static_cast<int64_t>(out[2]) - 1) * parsed->sh +
              (parsed->kh - 1) * parsed->dh + 1 - static_cast<int64_t>(in[2]) -
              pad_top);
      pad_right = std::max<int64_t>(
          pad_right,
          (static_cast<int64_t>(out[3]) - 1) * parsed->sw +
              (parsed->kw - 1) * parsed->dw + 1 - static_cast<int64_t>(in[3]) -
              pad_left);
      const size_t pre[] = {
          0, static_cast<size_t>(pad_top), static_cast<size_t>(pad_left), 0};
      const size_t post[] = {
          0,
          static_cast<size_t>(pad_bottom),
          static_cast<size_t>(pad_right),
          0};
      uint32_t padded_input;
      const auto error = tensor(
          {in[0], in[2] + pre[1] + post[1], in[3] + pre[2] + post[2], in[1]},
          padded_input);
      if (error != Error::Ok) {
        return error;
      }
      CPU_XNN_CHECK(xnn_define_static_constant_pad_v2(
          subgraph_, 4, pre, post, -infinity, nhwc_in, padded_input, 0));
      nhwc_in = padded_input;
      pad_top = pad_left = pad_bottom = pad_right = 0;
    }
    CPU_XNN_CHECK(xnn_define_max_pooling_2d(
        subgraph_,
        static_cast<uint32_t>(pad_top),
        static_cast<uint32_t>(pad_right),
        static_cast<uint32_t>(pad_bottom),
        static_cast<uint32_t>(pad_left),
        static_cast<uint32_t>(parsed->kh),
        static_cast<uint32_t>(parsed->kw),
        static_cast<uint32_t>(parsed->sh),
        static_cast<uint32_t>(parsed->sw),
        static_cast<uint32_t>(parsed->dh),
        static_cast<uint32_t>(parsed->dw),
        -infinity,
        infinity,
        nhwc_in,
        nhwc_out,
        0));
    if (!channels_last) {
      CPU_XNN_CHECK(xnn_define_static_transpose(
          subgraph_, 4, to_nchw, nhwc_out, output, 0));
    }
    return Error::Ok;
  }

  static bool supports_bmm(const Kernel& node, const ptn::Graph& graph) {
    if (!fp32(node, graph) || node.inputs.size() != 2 ||
        node.outputs.size() != 1 ||
        node.outputs[0].kind != ptn::OutputValueKind::Tensor ||
        arg(node, 0).kind() != ptn::ArgKind::Tensor ||
        arg(node, 1).kind() != ptn::ArgKind::Tensor) {
      return false;
    }
    const auto& lhs =
        graph.value(arg(node, 0).as_tensor().id).tensor_meta().sizes;
    const auto& rhs =
        graph.value(arg(node, 1).as_tensor().id).tensor_meta().sizes;
    const auto& output =
        graph.value(node.outputs[0].value_id).tensor_meta().sizes;
    return lhs.size() == 3 && rhs.size() == 3 && output.size() == 3 &&
        lhs[0] == rhs[0] && lhs[2] == rhs[1] && output[0] == lhs[0] &&
        output[1] == lhs[1] && output[2] == rhs[2];
  }

  Error bmm(const Kernel& node) {
    CPU_XNN_CHECK(xnn_define_batch_matrix_multiply(
        subgraph_,
        arg(node, 0).as_tensor().id,
        arg(node, 1).as_tensor().id,
        node.outputs.at(0).value_id,
        0));
    return Error::Ok;
  }

  static bool supports_softmax(const Kernel& node, const ptn::Graph& graph) {
    if (node.inputs.size() != 3 || node.outputs.size() != 1 ||
        node.outputs[0].kind != ptn::OutputValueKind::Tensor ||
        arg(node, 0).kind() != ptn::ArgKind::Tensor ||
        arg(node, 1).kind() != ptn::ArgKind::Int ||
        arg(node, 2).kind() != ptn::ArgKind::Bool || !fp32(node, graph)) {
      return false;
    }
    const auto& input =
        graph.value(arg(node, 0).as_tensor().id).tensor_meta().sizes;
    const auto& output =
        graph.value(node.outputs[0].value_id).tensor_meta().sizes;
    const auto dim = arg(node, 1).as_int();
    const auto half_to_float = arg(node, 2).as_bool();
    return !input.empty() && input == output && dim.id == ptn::kInvalid &&
        half_to_float.id == ptn::kInvalid && !half_to_float.value &&
        (dim.value == -1 ||
         dim.value == static_cast<int64_t>(input.size()) - 1);
  }

  Error softmax(const Kernel& node) {
    CPU_XNN_CHECK(xnn_define_softmax(
        subgraph_,
        arg(node, 0).as_tensor().id,
        node.outputs.at(0).value_id,
        0));
    return Error::Ok;
  }

  Error linear(const Kernel& node) {
    const auto weight = arg(node, 1).as_tensor().id;
    const size_t channels = dimensions(weight)[0];
    uint32_t bias = arg(node, 2).kind() == ptn::ArgKind::None
        ? XNN_INVALID_VALUE_ID
        : arg(node, 2).as_tensor().id;
    if (bias != XNN_INVALID_VALUE_ID &&
        dimensions(bias) != std::vector<size_t>{channels}) {
      auto broadcast = state_.allocate_packing_source(channels * sizeof(float));
      if (!broadcast.ok()) {
        return broadcast.error();
      }
      std::fill_n(
          static_cast<float*>(broadcast->data),
          channels,
          *static_cast<const float*>(context_.buffers.at(bias).data));
      context_.private_constant_bytes += broadcast->readable_bytes;
      const auto error = tensor({channels}, bias, broadcast->data);
      if (error != Error::Ok) {
        return error;
      }
    }
    const float infinity = std::numeric_limits<float>::infinity();
    CPU_XNN_CHECK(xnn_define_fully_connected(
        subgraph_,
        -infinity,
        infinity,
        arg(node, 0).as_tensor().id,
        weight,
        bias,
        node.outputs.at(0).value_id,
        0));
    return Error::Ok;
  }

  static bool supports_clamp(const Kernel& node, const ptn::Graph& graph) {
    const float infinity = std::numeric_limits<float>::infinity();
    float min = 0;
    float max = 0;
    return node.inputs.size() == 3 && elementwise_unary(node, graph) &&
        (arg(node, 1).kind() != ptn::ArgKind::None ||
         arg(node, 2).kind() != ptn::ArgKind::None) &&
        clamp_bound(arg(node, 1), -infinity, min) &&
        clamp_bound(arg(node, 2), infinity, max) && min <= max;
  }

  Error clamp(const Kernel& node) {
    const float infinity = std::numeric_limits<float>::infinity();
    xnn_unary_params params{};
    clamp_bound(arg(node, 1), -infinity, params.clamp.min);
    clamp_bound(arg(node, 2), infinity, params.clamp.max);
    CPU_XNN_CHECK(xnn_define_unary(
        subgraph_,
        xnn_unary_clamp,
        &params,
        arg(node, 0).as_tensor().id,
        node.outputs[0].value_id,
        0));
    return Error::Ok;
  }

  static bool supports_binary(const Kernel& node, const ptn::Graph& graph) {
    if (node.outputs.size() != 1 || node.inputs.size() < 2 ||
        node.inputs.size() > 3 || arg(node, 0).kind() != ptn::ArgKind::Tensor ||
        arg(node, 1).kind() != ptn::ArgKind::Tensor || !fp32(node, graph)) {
      return false;
    }
    if (node.inputs.size() == 2) {
      return true;
    }
    const auto& alpha = arg(node, 2);
    return (alpha.kind() == ptn::ArgKind::Int && alpha.as_int().value == 1) ||
        (alpha.kind() == ptn::ArgKind::Float && alpha.as_float().value == 1);
  }

  template <xnn_binary_operator Operator>
  Error binary(const Kernel& node) {
    CPU_XNN_CHECK(xnn_define_binary(
        subgraph_,
        Operator,
        nullptr,
        arg(node, 0).as_tensor().id,
        arg(node, 1).as_tensor().id,
        node.outputs.at(0).value_id,
        0));
    return Error::Ok;
  }

  // ATen's elu is x > 0 ? scale * x : alpha * scale * expm1(input_scale * x),
  // and XNNPACK's x > 0 ? x : alpha * expm1(x). XNNPACK's x86 kernels
  // mishandle an infinite, zero or subnormal alpha.
  static bool supports_elu(const Kernel& node, const ptn::Graph& graph) {
    float alpha = 0;
    float scale = 0;
    float input_scale = 0;
    return node.inputs.size() == 4 && elementwise_unary(node, graph) &&
        literal_scalar(arg(node, 1), alpha) && std::isnormal(alpha) &&
        alpha > 0 && literal_scalar(arg(node, 2), scale) &&
        literal_scalar(arg(node, 3), input_scale) && scale == 1 &&
        input_scale == 1;
  }

  Error elu(const Kernel& node) {
    xnn_unary_params params{};
    literal_scalar(arg(node, 1), params.elu.alpha);
    CPU_XNN_CHECK(xnn_define_unary(
        subgraph_,
        xnn_unary_elu,
        &params,
        arg(node, 0).as_tensor().id,
        node.outputs[0].value_id,
        0));
    return Error::Ok;
  }

  static bool supports_gelu(const Kernel& node, const ptn::Graph& graph) {
    return fp32(node, graph) && node.inputs.size() == 2 &&
        node.outputs.size() == 1 && arg(node, 1).as_string().value == "none";
  }

  static bool supports_mean(const Kernel& node, const ptn::Graph& graph) {
    return fp32(node, graph) && node.inputs.size() == 4 &&
        node.outputs.size() == 1 &&
        arg(node, 1).kind() == ptn::ArgKind::IntList &&
        !arg(node, 1).as_int_list().values.empty() &&
        (arg(node, 3).kind() == ptn::ArgKind::None ||
         arg(node, 3).as_scalar_type().value == ptn::ScalarType::Float);
  }

  Error mean(const Kernel& node) {
    if (dimensions(arg(node, 0).as_tensor().id).empty()) {
      return static_reshape(node);
    }
    const auto& axes = arg(node, 1).as_int_list().values;
    CPU_XNN_CHECK(xnn_define_static_reduce_v2(
        subgraph_,
        xnn_reduce_mean,
        axes.size(),
        axes.data(),
        arg(node, 0).as_tensor().id,
        node.outputs.at(0).value_id,
        arg(node, 2).as_bool().value ? XNN_FLAG_KEEP_DIMS : 0));
    return Error::Ok;
  }

  static bool supports_shape_copy(const Kernel& node, const ptn::Graph& graph) {
    return fp32(node, graph) && node.inputs.size() == 2 &&
        node.outputs.size() == 1;
  }

  Error permute(const Kernel& node) {
    const auto shape = dimensions(arg(node, 0).as_tensor().id);
    const auto& order = arg(node, 1).as_int_list().values;
    if (order.empty()) {
      return static_reshape(node);
    }
    ET_CHECK_OR_RETURN_ERROR(
        order.size() == shape.size(), InvalidProgram, "Invalid permutation");
    std::vector<size_t> permutation(order.size());
    std::transform(
        order.begin(), order.end(), permutation.begin(), [&](auto dimension) {
          return dimension < 0 ? dimension + order.size() : dimension;
        });
    std::vector<bool> seen(shape.size());
    std::vector<size_t> before, after;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
      if (shape[axis] != 1) {
        before.push_back(axis);
      }
    }
    for (auto axis : permutation) {
      ET_CHECK_OR_RETURN_ERROR(
          axis < shape.size() && !seen[axis],
          InvalidProgram,
          "Invalid permutation axis");
      seen[axis] = true;
      if (shape[axis] != 1) {
        after.push_back(axis);
      }
    }
    if (before == after) {
      return static_reshape(node);
    }
    CPU_XNN_CHECK(xnn_define_static_transpose(
        subgraph_,
        permutation.size(),
        permutation.data(),
        arg(node, 0).as_tensor().id,
        node.outputs.at(0).value_id,
        0));
    return Error::Ok;
  }

  static bool supports_as_strided(const Kernel& node, const ptn::Graph& graph) {
    if (!fp32(node, graph) || node.inputs.size() != 4 ||
        node.outputs.size() != 1 ||
        (arg(node, 3).kind() != ptn::ArgKind::None &&
         arg(node, 3).as_int().value != 0)) {
      return false;
    }
    const auto& shape = arg(node, 1).as_int_list().values;
    const auto& strides = arg(node, 2).as_int_list().values;
    if (shape.size() > XNN_MAX_TENSOR_DIMS || shape.size() != strides.size() ||
        shape != graph.value(node.outputs[0].value_id).tensor_meta().sizes) {
      return false;
    }
    int64_t expected_stride = 1;
    for (size_t reverse = shape.size(); reverse > 0; --reverse) {
      const auto dimension = reverse - 1;
      if (shape[dimension] <= 0 || shape[dimension] > INT32_MAX ||
          expected_stride > INT32_MAX / shape[dimension] ||
          (shape[dimension] > 1 && strides[dimension] != expected_stride)) {
        return false;
      }
      expected_stride *= shape[dimension];
    }
    int64_t input_elements = 1;
    for (auto size :
         graph.value(arg(node, 0).as_tensor().id).tensor_meta().sizes) {
      if (size > INT32_MAX || input_elements > INT32_MAX / size) {
        return false;
      }
      input_elements *= size;
    }
    return input_elements == expected_stride;
  }

  Error static_reshape(const Kernel& node) {
    const auto output = node.outputs.at(0).value_id;
    const auto shape = dimensions(output);
    CPU_XNN_CHECK(xnn_define_static_reshape(
        subgraph_,
        shape.size(),
        shape.data(),
        arg(node, 0).as_tensor().id,
        output,
        0));
    return Error::Ok;
  }

  Error define(const Kernel& node) {
    const auto* op = find_op(node.target);
    return op ? (this->*op->define)(node) : Error::NotSupported;
  }

  struct Binding {
    ptn::ValueId id;
    uint32_t flags;
  };
  PreparationContext context_;
  XNNState& state_;
  xnn_subgraph_t subgraph_ = nullptr;
  xnn_runtime_t runtime_ = nullptr;
  bool bound_ = false;
  std::vector<Binding> bindings_;
  std::vector<xnn_external_value> external_;
  XNNProfiler profiler_;
  bool profiling_ = false;
  bool tracing_ = false;
};

const XNNOp* find_op(std::string_view target) {
  using E = XNNExecutable;
  static constexpr XNNOp kOps[] = {
      {"torch.ops.fused_quant.convolution_channels_last.default",
       &E::supports_convolution,
       &E::convolution},
      {"torch.ops.fused_quant.avg_pool2d_channels_last.default",
       &E::supports_avg_pool,
       &E::avg_pool},
      {"torch.ops.fused_quant.max_pool2d_with_indices_channels_last.default",
       &E::supports_max_pool,
       &E::max_pool},
      {"torch.ops.aten.add.Tensor",
       &E::supports_binary,
       &E::binary<xnn_binary_add>},
      {"torch.ops.aten.as_strided_copy.default",
       &E::supports_as_strided,
       &E::static_reshape},
      {"torch.ops.aten._softmax.default", &E::supports_softmax, &E::softmax},
      {"torch.ops.aten.avg_pool2d.default",
       &E::supports_avg_pool,
       &E::avg_pool},
      {"torch.ops.aten.bmm.default", &E::supports_bmm, &E::bmm},
      {"torch.ops.aten.clamp.default", &E::supports_clamp, &E::clamp},
      {"torch.ops.aten.convolution.default",
       &E::supports_convolution,
       &E::convolution},
      {"torch.ops.aten.div.Tensor",
       &E::supports_binary,
       &E::binary<xnn_binary_divide>},
      {"torch.ops.aten.elu.default", &E::supports_elu, &E::elu},
      {"torch.ops.aten.gelu.default",
       &E::supports_gelu,
       &E::unary<xnn_unary_gelu>},
      {"torch.ops.aten.linear.default", &E::supports_linear, &E::linear},
      {"torch.ops.aten.max_pool2d_with_indices.default",
       &E::supports_max_pool,
       &E::max_pool},
      {"torch.ops.aten.mean.dim", &E::supports_mean, &E::mean},
      {"torch.ops.aten.mul.Tensor",
       &E::supports_binary,
       &E::binary<xnn_binary_multiply>},
      {"torch.ops.aten.native_layer_norm.default",
       &E::supports_layer_norm,
       &E::layer_norm},
      {"torch.ops.aten.permute_copy.default",
       &E::supports_shape_copy,
       &E::permute},
      {"torch.ops.aten.relu.default", &E::supports_activation, &E::relu},
      {"torch.ops.aten.sigmoid.default",
       &E::supports_activation,
       &E::unary<xnn_unary_sigmoid>},
      {"torch.ops.aten.view_copy.default",
       &E::supports_shape_copy,
       &E::static_reshape},
  };
  const auto found = std::find_if(
      std::begin(kOps), std::end(kOps), [&](const auto& candidate) {
        return candidate.target == target;
      });
  return found == std::end(kOps) ? nullptr : found;
}

// For selected nodes, XNNPACK packs these constant operands at runtime creation
// and reads every other operand on each run.
bool packed_operand(const Kernel& node, ptn::ValueId id) {
  if (node.target == "torch.ops.aten.linear.default" ||
      node.target == "torch.ops.aten.convolution.default" ||
      node.target ==
          "torch.ops.fused_quant.convolution_channels_last.default") {
    return arg(node, 0).as_tensor().id != id &&
        (arg(node, 1).as_tensor().id == id ||
         (arg(node, 2).kind() == ptn::ArgKind::Tensor &&
          arg(node, 2).as_tensor().id == id));
  }
  if (node.target == "torch.ops.aten.bmm.default") {
    return arg(node, 0).as_tensor().id != id &&
        arg(node, 1).as_tensor().id == id;
  }
  return false;
}

class XNNImplementation final : public KernelImplementation {
 public:
  explicit XNNImplementation(XNNState& state) : state_(state) {}
  std::string_view name() const override {
    return "subgraph";
  }
  int priority() const override {
    return 100;
  }
  bool accepts_regions() const override {
    return true;
  }

  Support supports(
      const Kernel& node,
      const ptn::Graph& graph,
      const ExecutionContext&) const override {
    const bool supported = supports_node(node, graph);
    return {
        supported,
        supported
            ? "XNNPACK FP32 route"
            : "unsupported XNNPACK schema, attributes or tensor metadata"};
  }

  bool supports_node(const Kernel& node, const ptn::Graph& graph) const {
    const auto* op = find_op(node.target);
    if (!op) {
      return false;
    }
    const auto values = tensor_values(node);
    return std::all_of(
               values.begin(),
               values.end(),
               [&graph](auto id) {
                 const auto& value = graph.value(id);
                 if (!value.is_tensor()) {
                   return false;
                 }
                 const auto& meta = value.tensor_meta();
                 return meta.is_contiguous() &&
                     meta.sizes.size() <= XNN_MAX_TENSOR_DIMS &&
                     std::all_of(
                            meta.sizes.begin(),
                            meta.sizes.end(),
                            [](auto size) { return size > 0; });
               }) &&
        op->supports(node, graph);
  }

  Result<StorageRequirements> requirements(
      const KernelRegion& region,
      const ptn::Graph& graph,
      const ExecutionContext& context) const override {
    auto storage = KernelImplementation::requirements(region, graph, context);
    if (!storage.ok()) {
      return storage.error();
    }
    for (auto& value : storage->values) {
      if (!constant(graph.value(value.id))) {
        continue;
      }
      bool packed = false;
      bool retained = false;
      for (auto id : region.nodes) {
        const auto& node = graph.node(id);
        const auto inputs = node.input_value_ids();
        if (std::find(inputs.begin(), inputs.end(), value.id) == inputs.end()) {
          continue;
        }
        // A constant can also feed an unpacked operation in this region.
        const bool packed_use = packed_operand(node, value.id);
        packed |= packed_use;
        retained |= !packed_use;
      }
      value.preparation_only = packed && !retained;
    }
    return storage;
  }

  Result<std::unique_ptr<Executable>> compile(
      const KernelRegion& region,
      PreparationContext& context) override {
    auto error = state_.initialize();
    if (error != Error::Ok) {
      return error;
    }
    auto executable = std::make_unique<XNNExecutable>(context, state_);
    error = executable->initialize(region);
    if (error != Error::Ok) {
      return error;
    }
    return std::unique_ptr<Executable>(std::move(executable));
  }

 private:
  XNNState& state_;
};

class XNNProvider final : public KernelProvider {
 public:
  XNNProvider() : implementation_(state_) {}
  std::string_view name() const override {
    return "XNNPACK";
  }
  std::vector<KernelImplementation*> implementations() override {
    return {&implementation_};
  }
  Error finish() override {
    if (state_.cache) {
      CPU_XNN_CHECK(xnn_finalize_weights_cache(
          state_.cache, xnn_weights_cache_finalization_kind_hard));
    }
    released_private_constant_bytes_ += state_.release_packing_sources();
    return Error::Ok;
  }
  size_t released_private_constant_bytes() const override {
    return released_private_constant_bytes_;
  }

 private:
  XNNState state_;
  XNNImplementation implementation_;
  size_t released_private_constant_bytes_ = 0;
};
} // namespace
// Referenced by generated provider registries and provider tests.
// cppcheck-suppress unusedFunction
std::unique_ptr<KernelProvider> create_xnnpack_provider() {
  return std::make_unique<XNNProvider>();
}
} // namespace executorch::backends::cpu

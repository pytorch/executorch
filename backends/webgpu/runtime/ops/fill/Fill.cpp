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
#include <executorch/backends/webgpu/runtime/ops/fill/fill_wgsl.h>

#include <webgpu/webgpu.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

// Uniform buffer layout matching the WGSL Params struct (16-byte aligned).
struct FillParams {
  uint32_t num_words;
  uint32_t fill_bits;
  uint32_t _pad[2];
};

// The fill value: a static Bool / Int / Double, or a SymInt read live (e.g.
// scalar_tensor(x.shape[1])).
double read_scalar(const WebGPUGraph& graph, int id, const char* op_name) {
  switch (graph.get_value_type(id)) {
    case WebGPUGraph::ValueType::Double:
      return graph.get_double(id);
    case WebGPUGraph::ValueType::Int:
      return static_cast<double>(graph.get_int(id));
    case WebGPUGraph::ValueType::Bool:
      return graph.get_bool(id) ? 1.0 : 0.0;
    case WebGPUGraph::ValueType::SymInt:
      return static_cast<double>(graph.read_symint(id));
    default:
      throw std::runtime_error(
          std::string(op_name) + ": fill value is not a scalar");
  }
}

enum class FillKind { Float, Int, Bool };

// The 32-bit word that holds `value` for each element kind.
uint32_t fill_bits(FillKind kind, double value) {
  switch (kind) {
    case FillKind::Float: {
      const float f = static_cast<float>(value);
      uint32_t bits;
      std::memcpy(&bits, &f, sizeof(bits));
      return bits;
    }
    case FillKind::Int:
      return static_cast<uint32_t>(static_cast<int32_t>(value));
    case FillKind::Bool:
    default:
      return value != 0.0 ? 0x01010101u : 0u;
  }
}

// Storage words covering `numel` elements of `kind`.
uint32_t fill_words(FillKind kind, uint64_t numel) {
  return static_cast<uint32_t>(
      kind == FillKind::Bool ? (numel + 3) / 4 : numel);
}

// Fills the (pre-allocated) output buffer with a constant scalar, or with a
// SymInt's live value when `value_id` is one.
void add_fill(
    WebGPUGraph& graph,
    int out_id,
    double fill_value,
    const char* op_name,
    int value_id = -1) {
  WGPUDevice device = graph.device();
  const auto& out_tensor = graph.get_tensor(out_id);
  if (out_tensor.buffer == nullptr) {
    throw std::runtime_error(std::string(op_name) + ": null output buffer");
  }
  FillKind kind = FillKind::Float;
  if (out_tensor.is_bool && out_tensor.elem_size == 1) {
    kind = FillKind::Bool;
  } else if (out_tensor.elem_size != sizeof(float)) {
    throw std::runtime_error(
        std::string(op_name) + ": only fp32, int32 or bool output");
  } else if (out_tensor.is_int) {
    kind = FillKind::Int;
  }
  const uint64_t numel = utils::numel_of(out_tensor.dims);
  if (numel == 0 || numel > UINT32_MAX) {
    throw std::runtime_error(
        std::string(op_name) + ": output numel is zero or exceeds u32");
  }

  uint32_t wg_size = utils::clamp_workgroup_size(device, kFillWorkgroupSizeX);
  utils::WgCount workgroup_count = utils::compute_2d_workgroup_count(
      device, fill_words(kind, numel), wg_size, op_name);

  WGPUConstantEntry wg_size_constant = {};
  wg_size_constant.key = {"wg_size", WGPU_STRLEN};
  wg_size_constant.value = static_cast<double>(wg_size);

  FillParams params = {};
  params.num_words = fill_words(kind, numel);
  params.fill_bits = fill_bits(kind, fill_value);
  WGPUBuffer uniform_buffer = graph.create_params_buffer(params);

  utils::ComputePipelineBundle bundle = utils::make_compute_pipeline(
      device,
      kFillWGSL,
      {
          {0,
           WGPUBufferBindingType_Storage,
           out_tensor.buffer,
           (out_tensor.nbytes + 3) & ~size_t(3)},
          {1,
           WGPUBufferBindingType_Uniform,
           uniform_buffer,
           sizeof(FillParams)},
      },
      &wg_size_constant,
      1);

  const size_t dispatch_idx = graph.add_dispatch(
      {bundle.pipeline,
       bundle.bind_group,
       workgroup_count.x,
       "",
       workgroup_count.y});

  // Dynamic shapes: recompute the word count / dispatch from the live output
  // dims, and the value from a SymInt fill value.
  WGPUBuffer params_buf = uniform_buffer;
  auto refill = [out_id,
                 kind,
                 fill_value,
                 value_id,
                 wg_size,
                 dispatch_idx,
                 params_buf,
                 op_name](WebGPUGraph& g) {
    FillParams p = {};
    p.num_words = fill_words(kind, utils::numel_of(g.cur_dims(out_id)));
    p.fill_bits = fill_bits(
        kind, value_id >= 0 ? read_scalar(g, value_id, op_name) : fill_value);
    g.write_params(params_buf, 0, &p, sizeof(p));
    const utils::WgCount wgc = utils::compute_2d_workgroup_count(
        g.device(), p.num_words, wg_size, "fill(resize)");
    g.dispatch_at(dispatch_idx).workgroup_count_x = wgc.x;
    g.dispatch_at(dispatch_idx).workgroup_count_y = wgc.y;
  };
  graph.add_tensor_resize_hook(out_id, refill);
  if (value_id >= 0 &&
      graph.get_value_type(value_id) == WebGPUGraph::ValueType::SymInt) {
    graph.add_resize_hook(value_id, refill);
  }
}

// *_like ops: the output takes the live shape of `self` (its fill hook then
// re-runs on the dirtied output).
void follow_input_shape(WebGPUGraph& graph, int self_id, int out_id) {
  graph.add_tensor_resize_hook(self_id, [self_id, out_id](WebGPUGraph& g) {
    g.set_cur_dims(out_id, g.cur_dims(self_id));
  });
}

// full / zeros / ones: a size list holding SymInts (a ValueList) sets the live
// output shape whenever one of them changes.
void follow_size_list(WebGPUGraph& graph, int size_id, int out_id) {
  if (graph.get_value_type(size_id) != WebGPUGraph::ValueType::ValueList) {
    return;
  }
  auto resize = [size_id, out_id](WebGPUGraph& g) {
    std::vector<int64_t> dims;
    for (int id : g.get_value_list(size_id)) {
      dims.push_back(
          g.get_value_type(id) == WebGPUGraph::ValueType::SymInt
              ? static_cast<int64_t>(g.read_symint(id))
              : g.get_int(id));
    }
    g.set_cur_dims(out_id, dims);
  };
  for (int id : graph.get_value_list(size_id)) {
    if (graph.get_value_type(id) == WebGPUGraph::ValueType::SymInt) {
      graph.add_resize_hook(id, resize);
    }
  }
}

void full_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int out_id = args.at(args.size() - 1);
  follow_size_list(graph, args.at(0), out_id);
  add_fill(graph, out_id, read_scalar(graph, args.at(1), "full"), "full");
}

void full_like_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int out_id = args.at(args.size() - 1);
  follow_input_shape(graph, args.at(0), out_id);
  add_fill(
      graph, out_id, read_scalar(graph, args.at(1), "full_like"), "full_like");
}

void zeros_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int out_id = args.at(args.size() - 1);
  follow_size_list(graph, args.at(0), out_id);
  add_fill(graph, out_id, 0.0, "zeros");
}

void zeros_like_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int out_id = args.at(args.size() - 1);
  follow_input_shape(graph, args.at(0), out_id);
  add_fill(graph, out_id, 0.0, "zeros_like");
}

void ones_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int out_id = args.at(args.size() - 1);
  follow_size_list(graph, args.at(0), out_id);
  add_fill(graph, out_id, 1.0, "ones");
}

void ones_like_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int out_id = args.at(args.size() - 1);
  follow_input_shape(graph, args.at(0), out_id);
  add_fill(graph, out_id, 1.0, "ones_like");
}

void scalar_tensor_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  add_fill(
      graph,
      args.at(args.size() - 1),
      read_scalar(graph, args.at(0), "scalar_tensor"),
      "scalar_tensor",
      args.at(0));
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(aten.full.default, full_impl);
  WEBGPU_REGISTER_OP(aten.full_like.default, full_like_impl);
  WEBGPU_REGISTER_OP(aten.zeros.default, zeros_impl);
  WEBGPU_REGISTER_OP(aten.zeros_like.default, zeros_like_impl);
  WEBGPU_REGISTER_OP(aten.ones.default, ones_impl);
  WEBGPU_REGISTER_OP(aten.ones_like.default, ones_like_impl);
  WEBGPU_REGISTER_OP(aten.scalar_tensor.default, scalar_tensor_impl);
}

} // namespace executorch::backends::webgpu

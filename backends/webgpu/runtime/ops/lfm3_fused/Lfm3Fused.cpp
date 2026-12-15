/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Single-dispatch forms of two LFM decoder-layer patterns:
//   lfm3.rms_norm_add(x, residual, weight, eps) = residual + rms_norm(x) *
//   weight lfm3.sigmoid_gate(x [.., H, D], g [.., H]) = x * sigmoid(g)[...,
//   None]

#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>
#include <executorch/backends/webgpu/runtime/WebGPUShaderRegistry.h>
#include <executorch/backends/webgpu/runtime/WebGPUUtils.h>
#include <executorch/backends/webgpu/runtime/ops/OperatorRegistry.h>

#include <limits>
#include <stdexcept>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

struct RowParams {
  uint32_t num_rows;
  uint32_t row_width;
  float epsilon;
  uint32_t _pad;
};

struct GateParams {
  uint32_t numel;
  uint32_t head_dim;
  uint32_t _pad0;
  uint32_t _pad1;
};

uint32_t checked_u32(uint64_t v, const char* op) {
  if (v == 0 || v > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error(std::string(op) + ": element count out of range");
  }
  return static_cast<uint32_t>(v);
}

// args: [x, residual, weight, eps, out]
void rms_norm_add_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int x_id = args.at(0);
  const int res_id = args.at(1);
  const int w_id = args.at(2);
  const int eps_id = args.at(3);
  const int out_id = args.at(4);
  for (int id : {x_id, res_id, w_id, out_id}) {
    if (!utils::is_fp32_tensor(graph.get_tensor(id))) {
      throw std::runtime_error("rms_norm_add: only fp32 is supported");
    }
  }
  const auto& x = graph.get_tensor(x_id);
  const auto& res = graph.get_tensor(res_id);
  const auto& w = graph.get_tensor(w_id);
  const auto& out = graph.get_tensor(out_id);
  if (x.dims != res.dims || x.dims != out.dims || x.dims.empty()) {
    throw std::runtime_error(
        "rms_norm_add: x, residual and out shapes must match");
  }
  const uint32_t width = checked_u32(x.dims.back(), "rms_norm_add");
  if (utils::numel_of(w.dims) != width) {
    throw std::runtime_error("rms_norm_add: weight must have the row width");
  }
  float eps = std::numeric_limits<float>::epsilon();
  if (graph.get_value_type(eps_id) == WebGPUGraph::ValueType::Double) {
    eps = static_cast<float>(graph.get_double(eps_id));
  }
  const uint32_t rows = checked_u32(
      utils::numel_of(graph.cur_dims(x_id)) / width, "rms_norm_add");
  const uint32_t wg_size = utils::clamp_workgroup_size_pow2(
      graph.device(), get_webgpu_shader_info("rms_norm_add").workgroup_size_x);
  const RowParams params = {rows, width, eps, 0u};
  WGPUBuffer params_buffer = graph.create_params_buffer(params);

  WebGPUComputeDispatchDescriptor d;
  d.shader_name = "rms_norm_add";
  d.bindings = {
      {out.buffer, 0u, out.nbytes},
      {x.buffer, 0u, x.nbytes},
      {res.buffer, 0u, res.nbytes},
      {w.buffer, 0u, w.nbytes},
      {params_buffer, 0u, sizeof(RowParams)}};
  d.constants = {{"wg_size", static_cast<double>(wg_size)}};
  d.grid = {rows, 1u};
  const size_t dispatch_idx = graph.add_compute_dispatch(d);

  auto resize = [x_id, res_id, out_id, width, eps, dispatch_idx, params_buffer](
                    WebGPUGraph& g) {
    const auto& xd = g.cur_dims(x_id);
    if (xd != g.cur_dims(res_id)) {
      throw std::runtime_error(
          "rms_norm_add(resize): x/residual shape mismatch");
    }
    g.set_cur_dims(out_id, xd);
    const uint32_t r =
        checked_u32(utils::numel_of(xd) / width, "rms_norm_add(resize)");
    const RowParams p = {r, width, eps, 0u};
    g.write_params(params_buffer, 0, &p, sizeof(p));
    g.dispatch_at(dispatch_idx).workgroup_count_x = r;
    g.dispatch_at(dispatch_idx).workgroup_count_y = 1u;
  };
  graph.add_tensor_resize_hook(x_id, resize);
  graph.add_tensor_resize_hook(res_id, resize);
}

// args: [x, g, out]
void sigmoid_gate_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int x_id = args.at(0);
  const int g_id = args.at(1);
  const int out_id = args.at(2);
  for (int id : {x_id, g_id, out_id}) {
    if (!utils::is_fp32_tensor(graph.get_tensor(id))) {
      throw std::runtime_error("sigmoid_gate: only fp32 is supported");
    }
  }
  const auto& x = graph.get_tensor(x_id);
  const auto& gt = graph.get_tensor(g_id);
  const auto& out = graph.get_tensor(out_id);
  if (x.dims.size() < 2 || x.dims != out.dims) {
    throw std::runtime_error("sigmoid_gate: x and out shapes must match");
  }
  const uint32_t head_dim = checked_u32(x.dims.back(), "sigmoid_gate");
  const uint32_t numel =
      checked_u32(utils::numel_of(graph.cur_dims(x_id)), "sigmoid_gate");
  const uint32_t wg_size = utils::clamp_workgroup_size(
      graph.device(), get_webgpu_shader_info("sigmoid_gate").workgroup_size_x);
  const GateParams params = {numel, head_dim, 0u, 0u};
  WGPUBuffer params_buffer = graph.create_params_buffer(params);
  const utils::WgCount count = utils::compute_2d_workgroup_count(
      graph.device(), numel, wg_size, "sigmoid_gate");

  WebGPUComputeDispatchDescriptor d;
  d.shader_name = "sigmoid_gate";
  d.bindings = {
      {out.buffer, 0u, out.nbytes},
      {x.buffer, 0u, x.nbytes},
      {gt.buffer, 0u, gt.nbytes},
      {params_buffer, 0u, sizeof(GateParams)}};
  d.constants = {{"wg_size", static_cast<double>(wg_size)}};
  d.grid = {count.x, count.y};
  const size_t dispatch_idx = graph.add_compute_dispatch(d);

  auto resize = [x_id, out_id, head_dim, wg_size, dispatch_idx, params_buffer](
                    WebGPUGraph& g) {
    const auto& xd = g.cur_dims(x_id);
    g.set_cur_dims(out_id, xd);
    const uint32_t n = checked_u32(utils::numel_of(xd), "sigmoid_gate(resize)");
    const GateParams p = {n, head_dim, 0u, 0u};
    g.write_params(params_buffer, 0, &p, sizeof(p));
    const utils::WgCount c = utils::compute_2d_workgroup_count(
        g.device(), n, wg_size, "sigmoid_gate(resize)");
    g.dispatch_at(dispatch_idx).workgroup_count_x = c.x;
    g.dispatch_at(dispatch_idx).workgroup_count_y = c.y;
  };
  graph.add_tensor_resize_hook(x_id, resize);
  graph.add_tensor_resize_hook(g_id, resize);
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(lfm3.rms_norm_add.default, rms_norm_add_impl);
  WEBGPU_REGISTER_OP(lfm3.sigmoid_gate.default, sigmoid_gate_impl);
}

} // namespace executorch::backends::webgpu

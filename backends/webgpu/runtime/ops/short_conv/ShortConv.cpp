/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// LFM-style gated short convolution (lfm3::short_conv, lfm3::short_conv_state):
// each is one dispatch in place of split / mul / permute / cat / slice /
// depthwise conv / permute / mul.

#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>
#include <executorch/backends/webgpu/runtime/WebGPUShaderRegistry.h>
#include <executorch/backends/webgpu/runtime/WebGPUUtils.h>
#include <executorch/backends/webgpu/runtime/ops/OperatorRegistry.h>

#include <limits>
#include <stdexcept>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

struct ShortConvParams {
  uint32_t T;
  uint32_t H;
  uint32_t K;
  uint32_t _pad;
};

struct ShortConvShape {
  uint32_t T;
  uint32_t H;
  uint32_t K;
};

// bcx [1, T, 3H], state [1, H, K-1]; live T from bcx's current dims.
ShortConvShape
live_shape(const WebGPUGraph& graph, int bcx_id, int state_id, const char* op) {
  const auto& b = graph.cur_dims(bcx_id);
  const auto& s = graph.get_tensor(state_id).dims;
  if (b.size() != 3 || s.size() != 3 || b[0] != 1 || s[0] != 1) {
    throw std::runtime_error(
        std::string(op) + ": expected bcx [1,T,3H], state [1,H,K-1]");
  }
  if (b[2] != 3 * s[1] || b[1] <= 0 || s[2] <= 0) {
    throw std::runtime_error(
        std::string(op) + ": bcx last dim must be 3 * state channels");
  }
  if (b[1] * s[1] > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error(std::string(op) + ": too many elements");
  }
  return {
      static_cast<uint32_t>(b[1]),
      static_cast<uint32_t>(s[1]),
      static_cast<uint32_t>(s[2] + 1)};
}

void check_fp32(
    const WebGPUGraph& graph,
    const std::vector<int>& ids,
    const char* op) {
  for (int id : ids) {
    if (!utils::is_fp32_tensor(graph.get_tensor(id))) {
      throw std::runtime_error(std::string(op) + ": only fp32 is supported");
    }
  }
}

// lfm3.short_conv.default args: [bcx, state, weight, out];
// lfm3.short_conv2.default args: [bcx, state, keep, weight, out].
void add_short_conv(
    WebGPUGraph& graph,
    int bcx_id,
    int state_id,
    int keep_id,
    int weight_id,
    int out_id) {
  check_fp32(graph, {bcx_id, state_id, weight_id, out_id}, "short_conv");
  const ShortConvShape shape =
      live_shape(graph, bcx_id, state_id, "short_conv");
  const auto& weight = graph.get_tensor(weight_id);
  if (utils::numel_of(weight.dims) !=
      static_cast<uint64_t>(shape.H) * shape.K) {
    throw std::runtime_error("short_conv: weight must be [H, 1, K]");
  }
  const auto& bcx = graph.get_tensor(bcx_id);
  const auto& state = graph.get_tensor(state_id);
  const auto& out = graph.get_tensor(out_id);

  const uint32_t wg_size = utils::clamp_workgroup_size(
      graph.device(), get_webgpu_shader_info("short_conv").workgroup_size_x);
  const ShortConvParams params = {shape.T, shape.H, shape.K, 0u};
  WGPUBuffer params_buffer = graph.create_params_buffer(params);
  const utils::WgCount count = utils::compute_2d_workgroup_count(
      graph.device(), shape.T * shape.H, wg_size, "short_conv");

  WebGPUComputeDispatchDescriptor descriptor;
  descriptor.shader_name = keep_id >= 0 ? "short_conv_keep" : "short_conv";
  descriptor.bindings = {
      {out.buffer, 0u, out.nbytes},
      {bcx.buffer, 0u, bcx.nbytes},
      {state.buffer, 0u, state.nbytes},
      {weight.buffer, 0u, weight.nbytes},
      {params_buffer, 0u, sizeof(ShortConvParams)}};
  if (keep_id >= 0) {
    const auto& keep = graph.get_tensor(keep_id);
    descriptor.bindings.push_back({keep.buffer, 0u, keep.nbytes});
  }
  descriptor.constants = {{"wg_size", static_cast<double>(wg_size)}};
  descriptor.grid = {count.x, count.y};
  const size_t dispatch_idx = graph.add_compute_dispatch(descriptor);

  graph.add_tensor_resize_hook(
      bcx_id,
      [bcx_id, state_id, out_id, wg_size, dispatch_idx, params_buffer](
          WebGPUGraph& g) {
        const ShortConvShape s =
            live_shape(g, bcx_id, state_id, "short_conv(resize)");
        g.set_cur_dims(
            out_id, {1, static_cast<int64_t>(s.T), static_cast<int64_t>(s.H)});
        const ShortConvParams p = {s.T, s.H, s.K, 0u};
        g.write_params(params_buffer, 0, &p, sizeof(p));
        const utils::WgCount c = utils::compute_2d_workgroup_count(
            g.device(), s.T * s.H, wg_size, "short_conv(resize)");
        g.dispatch_at(dispatch_idx).workgroup_count_x = c.x;
        g.dispatch_at(dispatch_idx).workgroup_count_y = c.y;
      });
}

// lfm3.short_conv_state.default args: [bcx, state, out];
// lfm3.short_conv_state2.default args: [bcx, state, keep, out]. Runs in place
// on `out`; when `out` is not aliased onto `state`, `state` is copied into it
// first.
void add_short_conv_state(
    WebGPUGraph& graph,
    int bcx_id,
    int state_id,
    int keep_id,
    int out_id,
    bool flags = false) {
  check_fp32(graph, {bcx_id, state_id, out_id}, "short_conv_state");
  const ShortConvShape shape =
      live_shape(graph, bcx_id, state_id, "short_conv_state");
  const auto& bcx = graph.get_tensor(bcx_id);
  const auto& state = graph.get_tensor(state_id);
  const auto& out = graph.get_tensor(out_id);
  if (out.nbytes != state.nbytes) {
    throw std::runtime_error("short_conv_state: output must match the state");
  }
  if (out.buffer != state.buffer) {
    graph.add_buffer_copy(state.buffer, out.buffer, state.nbytes);
  }

  const uint32_t wg_size = utils::clamp_workgroup_size(
      graph.device(),
      get_webgpu_shader_info("short_conv_state").workgroup_size_x);
  const ShortConvParams params = {shape.T, shape.H, shape.K, 0u};
  WGPUBuffer params_buffer = graph.create_params_buffer(params);
  const utils::WgCount count = utils::compute_2d_workgroup_count(
      graph.device(), shape.H, wg_size, "short_conv_state");

  WebGPUComputeDispatchDescriptor descriptor;
  descriptor.shader_name = flags ? "short_conv_state_flags"
      : keep_id >= 0             ? "short_conv_state_keep"
                                 : "short_conv_state";
  descriptor.bindings = {
      {out.buffer, 0u, out.nbytes},
      {bcx.buffer, 0u, bcx.nbytes},
      {params_buffer, 0u, sizeof(ShortConvParams)}};
  if (keep_id >= 0) {
    const auto& keep = graph.get_tensor(keep_id);
    descriptor.bindings.push_back({keep.buffer, 0u, keep.nbytes});
  }
  descriptor.constants = {{"wg_size", static_cast<double>(wg_size)}};
  descriptor.grid = {count.x, count.y};
  graph.add_compute_dispatch(descriptor);

  graph.add_tensor_resize_hook(
      bcx_id, [bcx_id, state_id, params_buffer](WebGPUGraph& g) {
        const ShortConvShape s =
            live_shape(g, bcx_id, state_id, "short_conv_state(resize)");
        const ShortConvParams p = {s.T, s.H, s.K, 0u};
        g.write_params(params_buffer, 0, &p, sizeof(p));
      });
}

void short_conv_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  add_short_conv(graph, args.at(0), args.at(1), -1, args.at(2), args.at(3));
}

void short_conv2_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  add_short_conv(
      graph, args.at(0), args.at(1), args.at(2), args.at(3), args.at(4));
}

void short_conv_state_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  add_short_conv_state(graph, args.at(0), args.at(1), -1, args.at(2));
}

void short_conv_state2_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  add_short_conv_state(graph, args.at(0), args.at(1), args.at(2), args.at(3));
}

// lfm3.short_conv_state3.default args: [bcx, state, flags, out]; flags =
// [keep, freeze, 0, 0] from lfm3.step_flags (freeze leaves the state as is).
void short_conv_state3_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  add_short_conv_state(
      graph, args.at(0), args.at(1), args.at(2), args.at(3), true);
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(lfm3.short_conv.default, short_conv_impl);
  WEBGPU_REGISTER_OP(lfm3.short_conv_state.default, short_conv_state_impl);
  WEBGPU_REGISTER_OP(lfm3.short_conv2.default, short_conv2_impl);
  WEBGPU_REGISTER_OP(lfm3.short_conv_state2.default, short_conv_state2_impl);
  WEBGPU_REGISTER_OP(lfm3.short_conv_state3.default, short_conv_state3_impl);
}

} // namespace executorch::backends::webgpu

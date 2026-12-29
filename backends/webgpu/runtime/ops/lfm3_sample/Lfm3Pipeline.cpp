/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Helper ops for pipelined decoding with in-graph sampling, and the
// sliding-window attention mask:
//   lfm3.step_flags(cache_position, done, samp) -> [keep, freeze, 0, 0]
//   lfm3.hist_push(hist, tokens, flags) -> recent context ids (repetition
//   penalty) (lfm3.sample itself is in Lfm3Sample.cpp) lfm3.eos_done(token,
//   flags, eos) -> done flag that freezes later steps
//   lfm3.swa_mask(cache_position, window, max_len) -> [T, max_len] additive
//   mask

#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>
#include <executorch/backends/webgpu/runtime/WebGPUShaderRegistry.h>
#include <executorch/backends/webgpu/runtime/WebGPUUtils.h>
#include <executorch/backends/webgpu/runtime/ops/OperatorRegistry.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

struct TwoU32Params {
  uint32_t a;
  uint32_t b;
  uint32_t c;
  uint32_t _pad;
};

const WebGPUTensor& tensor_of(
    WebGPUGraph& graph,
    int id,
    bool want_int,
    size_t min_numel,
    const char* op,
    const char* what) {
  if (graph.get_value_type(id) != WebGPUGraph::ValueType::Tensor) {
    throw std::runtime_error(
        std::string(op) + ": " + what + " is not a tensor");
  }
  const auto& t = graph.get_tensor(id);
  const bool ok_dtype =
      want_int ? (t.is_int && t.elem_size == 4) : utils::is_fp32_tensor(t);
  if (!ok_dtype) {
    throw std::runtime_error(
        std::string(op) + ": " + what +
        (want_int ? " must be an int32/int64 tensor" : " must be fp32"));
  }
  if (utils::numel_of(t.dims) < min_numel) {
    throw std::runtime_error(std::string(op) + ": " + what + " is too small");
  }
  return t;
}

size_t add_single(
    WebGPUGraph& graph,
    const char* shader,
    std::vector<WebGPUBufferBinding> bindings) {
  WebGPUComputeDispatchDescriptor d;
  d.shader_name = shader;
  d.kernel_name = shader;
  d.bindings = std::move(bindings);
  d.grid = {1u, 1u};
  return graph.add_compute_dispatch(d);
}

// args: [cache_position, done, samp, out]
void step_flags_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const char* op = "lfm3.step_flags";
  const auto& pos = tensor_of(graph, args.at(0), true, 1, op, "cache_position");
  const auto& done = tensor_of(graph, args.at(1), false, 1, op, "done");
  const auto& samp = tensor_of(graph, args.at(2), false, 8, op, "samp");
  const auto& out = tensor_of(graph, args.at(3), false, 4, op, "out");
  add_single(
      graph,
      "step_flags",
      {{out.buffer, 0u, out.nbytes},
       {pos.buffer, 0u, pos.nbytes},
       {done.buffer, 0u, done.nbytes},
       {samp.buffer, 0u, samp.nbytes}});
}

// args: [hist, tokens, flags, out]
void hist_push_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const char* op = "lfm3.hist_push";
  const int tokens_id = args.at(1);
  const auto& hist = tensor_of(graph, args.at(0), false, 1, op, "hist");
  const auto& tokens = tensor_of(graph, tokens_id, true, 1, op, "tokens");
  const auto& flags = tensor_of(graph, args.at(2), false, 4, op, "flags");
  const auto& out = tensor_of(graph, args.at(3), false, 1, op, "out");
  const uint32_t W = static_cast<uint32_t>(utils::numel_of(hist.dims));
  if (W > 128u || out.nbytes != hist.nbytes) {
    throw std::runtime_error(
        "lfm3.hist_push: hist must be [1, W <= 128], out like hist");
  }
  const uint32_t T =
      static_cast<uint32_t>(utils::numel_of(graph.cur_dims(tokens_id)));
  const TwoU32Params p = {W, T, 0u, 0u};
  WGPUBuffer params = graph.create_params_buffer(p);
  if (out.buffer != hist.buffer) {
    graph.add_buffer_copy(hist.buffer, out.buffer, hist.nbytes);
  }
  add_single(
      graph,
      "hist_push",
      {{out.buffer, 0u, out.nbytes},
       {tokens.buffer, 0u, tokens.nbytes},
       {flags.buffer, 0u, flags.nbytes},
       {params, 0u, sizeof(TwoU32Params)}});
  graph.add_tensor_resize_hook(
      tokens_id, [tokens_id, W, params](WebGPUGraph& g) {
        const TwoU32Params q = {
            W,
            static_cast<uint32_t>(utils::numel_of(g.cur_dims(tokens_id))),
            0u,
            0u};
        g.write_params(params, 0, &q, sizeof(q));
      });
}

// args: [token, flags, eos, out]
void eos_done_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const char* op = "lfm3.eos_done";
  const auto& token = tensor_of(graph, args.at(0), true, 1, op, "token");
  const auto& flags = tensor_of(graph, args.at(1), false, 4, op, "flags");
  const auto& eos = tensor_of(graph, args.at(2), false, 4, op, "eos");
  const auto& out = tensor_of(graph, args.at(3), false, 1, op, "out");
  add_single(
      graph,
      "eos_done",
      {{out.buffer, 0u, out.nbytes},
       {token.buffer, 0u, token.nbytes},
       {flags.buffer, 0u, flags.nbytes},
       {eos.buffer, 0u, eos.nbytes}});
}

// args: [cache_position, window, max_len, out]
void swa_mask_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const char* op = "lfm3.swa_mask";
  const int pos_id = args.at(0);
  const auto& pos = tensor_of(graph, pos_id, true, 1, op, "cache_position");
  const auto& out = tensor_of(graph, args.at(3), false, 1, op, "out");
  const uint32_t W = static_cast<uint32_t>(graph.get_int(args.at(1)));
  const uint32_t L = static_cast<uint32_t>(graph.get_int(args.at(2)));
  if (out.dims.size() != 2 || static_cast<uint32_t>(out.dims[1]) != L) {
    throw std::runtime_error("lfm3.swa_mask: out must be [T, max_len]");
  }
  const uint32_t wg_size = utils::clamp_workgroup_size(
      graph.device(), get_webgpu_shader_info("swa_mask").workgroup_size_x);
  const uint32_t T =
      static_cast<uint32_t>(utils::numel_of(graph.cur_dims(pos_id)));
  const TwoU32Params p = {T, L, W, 0u};
  WGPUBuffer params = graph.create_params_buffer(p);
  const utils::WgCount count =
      utils::compute_2d_workgroup_count(graph.device(), T * L, wg_size, op);
  WebGPUComputeDispatchDescriptor d;
  d.shader_name = "swa_mask";
  d.kernel_name = "swa_mask";
  d.bindings = {
      {out.buffer, 0u, out.nbytes},
      {pos.buffer, 0u, pos.nbytes},
      {params, 0u, sizeof(TwoU32Params)}};
  d.constants = {{"wg_size", static_cast<double>(wg_size)}};
  d.grid = {count.x, count.y};
  const size_t dispatch_idx = graph.add_compute_dispatch(d);
  const int out_id = args.at(3);
  graph.add_tensor_resize_hook(
      pos_id,
      [pos_id, out_id, L, W, wg_size, params, dispatch_idx](WebGPUGraph& g) {
        const uint32_t t =
            static_cast<uint32_t>(utils::numel_of(g.cur_dims(pos_id)));
        g.set_cur_dims(
            out_id, {static_cast<int64_t>(t), static_cast<int64_t>(L)});
        const TwoU32Params q = {t, L, W, 0u};
        g.write_params(params, 0, &q, sizeof(q));
        const utils::WgCount c = utils::compute_2d_workgroup_count(
            g.device(), t * L, wg_size, "lfm3.swa_mask(resize)");
        g.dispatch_at(dispatch_idx).workgroup_count_x = c.x;
        g.dispatch_at(dispatch_idx).workgroup_count_y = c.y;
      });
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(lfm3.swa_mask.default, swa_mask_impl);
  WEBGPU_REGISTER_OP(lfm3.step_flags.default, step_flags_impl);
  WEBGPU_REGISTER_OP(lfm3.hist_push.default, hist_push_impl);
  WEBGPU_REGISTER_OP(lfm3.eos_done.default, eos_done_impl);
}

} // namespace executorch::backends::webgpu

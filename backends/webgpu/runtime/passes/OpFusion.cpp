/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/webgpu/runtime/passes/OpFusion.h>

#include <executorch/backends/webgpu/runtime/WebGPUDevice.h>
#include <executorch/backends/webgpu/runtime/WebGPUShaderRegistry.h>
#include <executorch/backends/webgpu/runtime/WebGPUUtils.h>
#include <executorch/backends/webgpu/runtime/ops/OperatorRegistry.h>
#include <executorch/runtime/platform/log.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace executorch::backends::webgpu::passes {

namespace {

struct OpView {
  std::string name;
  std::vector<int> args;
};

bool op_at(const vkgraph::VkGraph* fb_graph, unsigned i, OpView& out) {
  const auto* chain = fb_graph != nullptr ? fb_graph->chain() : nullptr;
  if (chain == nullptr || i >= chain->size()) {
    return false;
  }
  const auto* op_call = chain->Get(i);
  out.name = op_call->name()->str();
  out.args.clear();
  if (const auto* fb_args = op_call->args()) {
    for (unsigned j = 0; j < fb_args->size(); j++) {
      out.args.push_back(static_cast<int>(fb_args->Get(j)));
    }
  }
  return true;
}

float read_eps(const WebGPUGraph& graph, int id) {
  if (graph.get_value_type(id) == WebGPUGraph::ValueType::Double) {
    return static_cast<float>(graph.get_double(id));
  }
  if (graph.get_value_type(id) == WebGPUGraph::ValueType::Int) {
    return static_cast<float>(graph.get_int(id));
  }
  return std::numeric_limits<float>::epsilon();
}

bool is_tensor(const WebGPUGraph& graph, int id) {
  return graph.get_value_type(id) == WebGPUGraph::ValueType::Tensor;
}

void init_state(
    const WebGPUGraph& graph,
    const vkgraph::VkGraph* fb_graph,
    OpFusionState& state) {
  if (state.initialized) {
    return;
  }
  state.initialized = true;
  const auto* chain = fb_graph->chain();
  for (unsigned i = 0; chain != nullptr && i < chain->size(); i++) {
    const auto* fb_args = chain->Get(i)->args();
    for (unsigned j = 0; fb_args != nullptr && j < fb_args->size(); j++) {
      const int id = static_cast<int>(fb_args->Get(j));
      state.uses[id]++;
      state.last_use[id] = i;
      if (graph.get_value_type(id) == WebGPUGraph::ValueType::ValueList) {
        for (int member : graph.get_value_list(id)) {
          state.uses[member]++;
          state.last_use[member] = i;
        }
      }
    }
  }
}

unsigned use_count(const OpFusionState& state, int id) {
  const auto it = state.uses.find(id);
  return it == state.uses.end() ? 0u : it->second;
}

// A fused dispatch writes `out_id` while it still reads `inputs`; the planner
// may have given `out_id` the buffer of an input that dies at the op the fusion
// absorbs. Moves `out_id` to a pooled scratch buffer in that case.
void ensure_distinct_output(
    WebGPUGraph& graph,
    OpFusionState& state,
    unsigned op_index,
    int out_id,
    const std::vector<int>& inputs) {
  WebGPUTensor& out = graph.get_tensor(out_id);
  bool shared = false;
  for (int id : inputs) {
    shared = shared || graph.get_tensor(id).buffer == out.buffer;
  }
  if (!shared) {
    return;
  }
  const auto last = state.last_use.find(out_id);
  const unsigned busy_until =
      last == state.last_use.end() ? op_index : last->second;
  for (auto& scratch : state.pool) {
    if (scratch.busy_until < op_index && scratch.nbytes >= out.nbytes) {
      scratch.busy_until = busy_until;
      out.buffer = scratch.buffer;
      return;
    }
  }
  OpFusionState::Scratch scratch;
  scratch.buffer = graph.create_scratch_buffer(out.nbytes);
  scratch.nbytes = out.nbytes;
  scratch.busy_until = busy_until;
  state.pool.push_back(scratch);
  out.buffer = scratch.buffer;
}

size_t build_op(WebGPUGraph& graph, const OpView& op) {
  webgpu_operator_registry().get_op_fn(op.name)(graph, op.args);
  return graph.num_dispatches();
}

// ---- lfm3.rms_norm_add followed by et_vk.rms_norm of its output ----------
// lfm3.rms_norm_add args: [x, residual, weight, eps, out]
// et_vk.rms_norm args:    [in, weight, eps, out]

constexpr uint32_t kAddNormMaxWidth = 256u * 16u; // WG * PER in the shader
// The *_an GEMVs stage the normed input in 512 vec4s of workgroup memory.
constexpr uint32_t kAddNormGemvMaxWidth = 2048u;

WGPUBuffer pack_norm_weights(
    WebGPUGraph& graph,
    int w_post_id,
    int w_next_id,
    uint32_t width) {
  const uint64_t bytes = static_cast<uint64_t>(width) * sizeof(float);
  WGPUBuffer packed = graph.create_scratch_buffer(2 * bytes);
  WGPUCommandEncoder encoder =
      wgpuDeviceCreateCommandEncoder(graph.device(), nullptr);
  wgpuCommandEncoderCopyBufferToBuffer(
      encoder, graph.get_tensor(w_post_id).buffer, 0, packed, 0, bytes);
  wgpuCommandEncoderCopyBufferToBuffer(
      encoder, graph.get_tensor(w_next_id).buffer, 0, packed, bytes, bytes);
  WGPUCommandBuffer command = wgpuCommandEncoderFinish(encoder, nullptr);
  wgpuQueueSubmit(graph.queue(), 1, &command);
  wgpuCommandBufferRelease(command);
  wgpuCommandEncoderRelease(encoder);
  return packed;
}

// The pending rms_norm_add_norm if op `op_index` reads only its normed output
// (`uses` = references of y including its producer) and the device can bind
// `storage` storage buffers; nullptr otherwise.
OpFusionState::PendingAddNorm* absorbable_addnorm(
    WebGPUGraph& graph,
    OpFusionState& state,
    unsigned op_index,
    int in_id,
    unsigned uses,
    uint32_t storage) {
  OpFusionState::PendingAddNorm& p = state.addnorm;
  WGPULimits limits = {};
  if (!p.valid || p.next_op != op_index || p.y_id != in_id ||
      use_count(state, in_id) != uses ||
      wgpuDeviceGetLimits(graph.device(), &limits) != WGPUStatus_Success ||
      limits.maxStorageBuffersPerShaderStage < storage) {
    return nullptr;
  }
  if (p.norm_w == nullptr) {
    p.norm_w = pack_norm_weights(graph, p.w_post_id, p.w_next_id, p.width);
  }
  return &p;
}

struct AnGemvParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t K_packed;
  uint32_t group_size;
  uint32_t padded_N;
  float eps_post;
  float eps_next;
};

struct AddNormParams {
  uint32_t num_rows;
  uint32_t row_width;
  float eps_post;
  float eps_next;
};

unsigned try_rms_norm_add_norm(
    WebGPUGraph& graph,
    OpFusionState& state,
    unsigned op_index,
    const OpView& add,
    const OpView& norm) {
  if (add.name != "lfm3.rms_norm_add.default" ||
      norm.name != "et_vk.rms_norm.default" || add.args.size() != 5 ||
      norm.args.size() != 4) {
    return 0;
  }
  const int x_id = add.args[0];
  const int res_id = add.args[1];
  const int w_post_id = add.args[2];
  const int h_id = add.args[4];
  const int w_next_id = norm.args[1];
  const int y_id = norm.args[3];
  if (norm.args[0] != h_id) {
    return 0;
  }
  for (int id : {x_id, res_id, w_post_id, h_id, w_next_id, y_id}) {
    if (!is_tensor(graph, id) || !utils::is_fp32_tensor(graph.get_tensor(id))) {
      return 0;
    }
  }
  if (graph.get_tensor(h_id).buffer == graph.get_tensor(x_id).buffer ||
      graph.get_tensor(h_id).buffer == graph.get_tensor(res_id).buffer ||
      graph.get_tensor(h_id).buffer == graph.get_tensor(y_id).buffer) {
    return 0;
  }
  const auto& x = graph.get_tensor(x_id);
  const auto& res = graph.get_tensor(res_id);
  const auto& h = graph.get_tensor(h_id);
  const auto& y = graph.get_tensor(y_id);
  const auto& w_post = graph.get_tensor(w_post_id);
  const auto& w_next = graph.get_tensor(w_next_id);
  if (x.dims.empty() || x.dims != res.dims || x.dims != h.dims ||
      x.dims != y.dims) {
    return 0;
  }
  const uint64_t width = static_cast<uint64_t>(x.dims.back());
  if (width == 0 || width > kAddNormMaxWidth ||
      utils::numel_of(w_post.dims) != width ||
      utils::numel_of(w_next.dims) != width || w_post.buffer == nullptr ||
      w_next.buffer == nullptr) {
    return 0;
  }
  const uint64_t rows = utils::numel_of(graph.cur_dims(x_id)) / width;
  if (rows == 0 || rows > utils::queried_max_workgroups(graph.device())) {
    return 0;
  }
  ensure_distinct_output(graph, state, op_index, y_id, {x_id, res_id});
  const float eps_post = read_eps(graph, add.args[3]);
  const float eps_next = read_eps(graph, norm.args[2]);
  const AddNormParams params = {
      static_cast<uint32_t>(rows),
      static_cast<uint32_t>(width),
      eps_post,
      eps_next};
  WGPUBuffer params_buffer = graph.create_params_buffer(params);

  WebGPUComputeDispatchDescriptor d;
  d.shader_name = "rms_norm_add_norm";
  d.bindings = {
      {h.buffer, 0u, h.nbytes},
      {y.buffer, 0u, y.nbytes},
      {x.buffer, 0u, x.nbytes},
      {res.buffer, 0u, res.nbytes},
      {w_post.buffer, 0u, w_post.nbytes},
      {w_next.buffer, 0u, w_next.nbytes},
      {params_buffer, 0u, sizeof(AddNormParams)}};
  d.grid = {static_cast<uint32_t>(rows), 1u};
  const size_t dispatch_idx = graph.add_compute_dispatch(d);

  const uint32_t w32 = static_cast<uint32_t>(width);
  auto resize = [x_id,
                 res_id,
                 h_id,
                 y_id,
                 w32,
                 eps_post,
                 eps_next,
                 dispatch_idx,
                 params_buffer](WebGPUGraph& g) {
    const auto& xd = g.cur_dims(x_id);
    if (xd != g.cur_dims(res_id)) {
      throw std::runtime_error(
          "rms_norm_add_norm(resize): x/residual shape mismatch");
    }
    g.set_cur_dims(h_id, xd);
    g.set_cur_dims(y_id, xd);
    const uint64_t r = utils::numel_of(xd) / w32;
    if (r == 0 || r > utils::queried_max_workgroups(g.device())) {
      throw std::runtime_error(
          "rms_norm_add_norm(resize): row count out of range");
    }
    const AddNormParams p = {static_cast<uint32_t>(r), w32, eps_post, eps_next};
    g.write_params(params_buffer, 0, &p, sizeof(p));
    g.dispatch_at(dispatch_idx).workgroup_count_x = static_cast<uint32_t>(r);
    g.dispatch_at(dispatch_idx).workgroup_count_y = 1u;
  };
  graph.add_tensor_resize_hook(x_id, resize);
  graph.add_tensor_resize_hook(res_id, resize);

  if (width <= kAddNormGemvMaxWidth && width % 4u == 0u) {
    OpFusionState::PendingAddNorm& p = state.addnorm;
    p = {};
    p.valid = true;
    p.next_op = op_index + 2;
    p.x_id = x_id;
    p.res_id = res_id;
    p.h_id = h_id;
    p.y_id = y_id;
    p.eps_post = eps_post;
    p.eps_next = eps_next;
    p.width = static_cast<uint32_t>(width);
    p.dispatch = dispatch_idx;
    p.w_post_id = w_post_id;
    p.w_next_id = w_next_id;
  }
  return 2;
}

// ---- gate/up q4gsw linears + et_vk.swiglu -> one M == 1 dispatch ----------
// et_vk.linear_q4gsw args: [in, weight, scales, group_size, bias, out]
// et_vk.swiglu args:       [gate, up, out]
// The three ops are built as usual (prefill keeps them); a fused decode
// dispatch is added after them and swapped in whenever the live M is 1.

struct GemvParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t K_packed;
  uint32_t group_size;
  uint32_t padded_N;
  uint32_t has_bias;
  uint32_t _pad;
};

constexpr uint32_t kSwigluRowsPerThread = 4u;
constexpr uint32_t kSwigluInvocations = 256u;

struct SwigluFusion {
  int in_id;
  uint32_t K;
  uint32_t N;
  uint32_t rows_per_wg;
  size_t ranges[3][2];
  size_t fused;
  // The absorbed rms_norm_add_norm dispatch (*_an kernel), or SIZE_MAX.
  size_t addnorm = SIZE_MAX;
};

void apply_swiglu_route(WebGPUGraph& g, const SwigluFusion& f) {
  const uint64_t numel = utils::numel_of(g.cur_dims(f.in_id));
  const bool decode = numel == f.K;
  auto& fused = g.dispatch_at(f.fused);
  fused.workgroup_count_x =
      decode ? (f.N + f.rows_per_wg - 1u) / f.rows_per_wg : 1u;
  fused.workgroup_count_y = 1u;
  fused.suppressed = !decode;
  for (const auto& range : f.ranges) {
    for (size_t i = range[0]; i < range[1]; i++) {
      if (g.dispatch_at(i).kind == WebGPUDispatch::Kind::Compute) {
        g.dispatch_at(i).suppressed = decode;
      }
    }
  }
  if (f.addnorm != SIZE_MAX) {
    g.dispatch_at(f.addnorm).suppressed = decode;
  }
}

unsigned try_gate_up_swiglu(
    WebGPUGraph& graph,
    OpFusionState& state,
    unsigned op_index,
    const OpView& gate_op,
    const OpView& up_op,
    const OpView& swiglu_op,
    bool absorb_addnorm) {
  const char* kLinear = "et_vk.linear_q4gsw.default";
  if (gate_op.name != kLinear || up_op.name != kLinear ||
      swiglu_op.name != "et_vk.swiglu.default" || gate_op.args.size() != 6 ||
      up_op.args.size() != 6 || swiglu_op.args.size() != 3) {
    return 0;
  }
  const int in_id = gate_op.args[0];
  const int gate_id = gate_op.args[5];
  const int up_id = up_op.args[5];
  const int out_id = swiglu_op.args[2];
  if (up_op.args[0] != in_id || swiglu_op.args[0] != gate_id ||
      swiglu_op.args[1] != up_id) {
    return 0;
  }
  // Only the SwiGLU may read the gate/up projections: decode never writes them.
  if (use_count(state, gate_id) != 2u || use_count(state, up_id) != 2u) {
    return 0;
  }
  if (is_tensor(graph, gate_op.args[4]) || is_tensor(graph, up_op.args[4]) ||
      graph.get_value_type(gate_op.args[3]) != WebGPUGraph::ValueType::Int ||
      graph.get_value_type(up_op.args[3]) != WebGPUGraph::ValueType::Int ||
      graph.get_int(gate_op.args[3]) != graph.get_int(up_op.args[3])) {
    return 0;
  }
  const WebGPUContext* ctx = get_default_webgpu_context();
  const uint32_t sg =
      ctx != nullptr && ctx->subgroups_supported ? ctx->subgroup_size : 0u;
  WGPULimits limits = {};
  if (sg < 4u || sg > 128u || (sg & (sg - 1u)) != 0u ||
      wgpuDeviceGetLimits(graph.device(), &limits) != WGPUStatus_Success ||
      limits.maxComputeInvocationsPerWorkgroup < kSwigluInvocations ||
      limits.maxComputeWorkgroupSizeX < kSwigluInvocations) {
    return 0;
  }
  const auto& in = graph.get_tensor(in_id);
  const auto& w1 =
      graph.get_tensor(gate_op.args[1]); // constants: eager buffers
  const auto& s1 = graph.get_tensor(gate_op.args[2]);
  const auto& w3 = graph.get_tensor(up_op.args[1]);
  const auto& s3 = graph.get_tensor(up_op.args[2]);
  const auto& out = graph.get_tensor(out_id);
  if (in.dims.empty() || w1.dims.size() < 2 || s1.dims.size() < 2 ||
      w1.dims != w3.dims || s1.dims != s3.dims || !utils::is_fp32_tensor(in) ||
      !utils::is_fp32_tensor(out)) {
    return 0;
  }
  const uint32_t K = static_cast<uint32_t>(in.dims.back());
  const uint32_t N = static_cast<uint32_t>(w1.dims[0]);
  const uint32_t K_packed = static_cast<uint32_t>(w1.dims[1]);
  const uint32_t padded_N = static_cast<uint32_t>(s1.dims[1]);
  const uint32_t gs = static_cast<uint32_t>(graph.get_int(gate_op.args[3]));
  if (K == 0u || K % 32u != 0u || gs == 0u || gs % 32u != 0u ||
      K_packed * 2u != K || padded_N % 4u != 0u || padded_N < N ||
      static_cast<uint64_t>(s1.dims[0]) * gs < K || out.dims.back() != N ||
      w1.nbytes != static_cast<uint64_t>(N) * K_packed ||
      s1.nbytes !=
          static_cast<uint64_t>(s1.dims[0]) * padded_N * sizeof(float)) {
    return 0;
  }
  // Decode-only: the graph must be able to run at M == 1.
  const uint64_t max_m = utils::numel_of(in.dims) / K;
  if (max_m != 1u && !graph.has_dynamic_shapes()) {
    return 0;
  }

  // y (the gate/up input) referenced by its producer and the two linears.
  OpFusionState::PendingAddNorm* an =
      absorb_addnorm && K <= kAddNormGemvMaxWidth
      ? absorbable_addnorm(graph, state, op_index, in_id, 3u, 9u)
      : nullptr;
  if (an != nullptr) {
    ensure_distinct_output(
        graph,
        state,
        op_index,
        out_id,
        {in_id, an->x_id, an->res_id, an->h_id});
  } else {
    ensure_distinct_output(graph, state, op_index, out_id, {in_id});
  }
  SwigluFusion f = {};
  f.in_id = in_id;
  f.K = K;
  f.N = N;
  const uint32_t rg = std::max(64u, sg);
  f.rows_per_wg = (kSwigluInvocations / rg) * kSwigluRowsPerThread;
  const OpView* ops[3] = {&gate_op, &up_op, &swiglu_op};
  for (int j = 0; j < 3; j++) {
    f.ranges[j][0] = graph.num_dispatches();
    f.ranges[j][1] = build_op(graph, *ops[j]);
  }
  WebGPUComputeDispatchDescriptor d;
  const auto& out2 = graph.get_tensor(out_id);
  if (an != nullptr) {
    const AnGemvParams params = {
        1u, N, K, K_packed, gs, padded_N, an->eps_post, an->eps_next};
    WGPUBuffer params_buffer = graph.create_params_buffer(params);
    const auto& x = graph.get_tensor(an->x_id);
    const auto& res = graph.get_tensor(an->res_id);
    const auto& h = graph.get_tensor(an->h_id);
    d.shader_name = "q4gsw_gemv_swiglu_sg_an";
    d.kernel_name = "linear_q4gsw_gemv_swiglu_sg_an";
    d.bindings = {
        {out2.buffer, 0u, out2.nbytes},
        {h.buffer, 0u, h.nbytes},
        {x.buffer, 0u, x.nbytes},
        {res.buffer, 0u, res.nbytes},
        {an->norm_w, 0u, 2ull * K * sizeof(float)},
        {w1.buffer, 0u, w1.nbytes},
        {s1.buffer, 0u, s1.nbytes},
        {w3.buffer, 0u, w3.nbytes},
        {s3.buffer, 0u, s3.nbytes},
        {params_buffer, 0u, sizeof(AnGemvParams)}};
    f.addnorm = an->dispatch;
    an->valid = false;
  } else {
    const GemvParams params = {1u, N, K, K_packed, gs, padded_N, 0u, 0u};
    WGPUBuffer params_buffer = graph.create_params_buffer(params);
    d.shader_name = "q4gsw_gemv_swiglu_sg";
    d.kernel_name = "linear_q4gsw_gemv_swiglu_sg";
    d.bindings = {
        {out2.buffer, 0u, out2.nbytes},
        {in.buffer, 0u, in.nbytes},
        {w1.buffer, 0u, w1.nbytes},
        {s1.buffer, 0u, s1.nbytes},
        {w3.buffer, 0u, w3.nbytes},
        {s3.buffer, 0u, s3.nbytes},
        {params_buffer, 0u, sizeof(GemvParams)}};
  }
  d.constants = {{"RG", static_cast<double>(rg)}};
  d.grid = {1u, 1u};
  f.fused = graph.add_compute_dispatch(d);
  apply_swiglu_route(graph, f);
  // Registered after the three ops' hooks, on the up projection (dirtied by
  // its linear's hook), so it sees the live M.
  graph.add_tensor_resize_hook(
      up_id, [f](WebGPUGraph& g) { apply_swiglu_route(g, f); });
  return 3;
}

// ---- merged-projection split + q/k rms_norm + rope -> one dispatch --------
// aten.split_with_sizes_copy [qkvg, sizes, dim, ValueList(q, k, v, g)]
// aten.view_copy [q, shape, qv]; et_vk.rms_norm [qv, q_w, eps, qn]
// aten.view_copy [k, shape, kv]; et_vk.rms_norm [kv, k_w, eps, kn]
// aten.view_copy [v, shape, v4]
// et_vk.apply_rotary_emb_hf [qn, kn, cos, sin, start_pos, ValueList(qr, kr)]
// The seven ops are built as usual (they keep shapes and resize hooks); their
// compute dispatches are switched off and one fused dispatch writes qr, kr, v4
// and g.

constexpr uint32_t kPrepHeadDim = 128u;

struct PrepParams {
  uint32_t tokens;
  uint32_t n_q;
  uint32_t n_kv;
  uint32_t start_pos;
  uint32_t stride;
  uint32_t k_off;
  uint32_t v_off;
  uint32_t g_off;
  float eps_q;
  float eps_k;
  uint32_t kv_to_cache; // k/v rows go to cache rows start_pos + t
  uint32_t _pad0;
};

struct PrepFusion {
  int qkvg_id;
  int start_pos_id; // -1: static position
  PrepParams params;
  size_t begin;
  size_t end;
  size_t fused;
  WGPUBuffer params_buffer;
};

void apply_prep(WebGPUGraph& g, PrepFusion& f) {
  const uint64_t numel = utils::numel_of(g.cur_dims(f.qkvg_id));
  f.params.tokens = static_cast<uint32_t>(numel / f.params.stride);
  if (f.start_pos_id >= 0) {
    f.params.start_pos = static_cast<uint32_t>(g.read_symint(f.start_pos_id));
  }
  g.write_params(f.params_buffer, 0, &f.params, sizeof(f.params));
  const uint64_t groups = static_cast<uint64_t>(f.params.tokens) *
      (f.params.n_q + 2u * f.params.n_kv + 1u);
  if (groups == 0 || groups > utils::queried_max_workgroups(g.device())) {
    throw std::runtime_error(
        "qk_norm_rope_split: workgroup count out of range");
  }
  auto& fused = g.dispatch_at(f.fused);
  fused.workgroup_count_x = static_cast<uint32_t>(groups);
  fused.workgroup_count_y = 1u;
}

// Optionally also absorbs the KV-cache writes of the sdpa_with_kv_cache that
// consumes k_rot and v (possibly after one unrelated aten.clone, e.g. of a
// mask): the fused kernel writes k/v straight into the fp32 caches and the
// sdpa op's update_cache dispatches are suppressed.
unsigned try_qk_norm_rope_split(
    WebGPUGraph& graph,
    const vkgraph::VkGraph* fb_graph,
    OpFusionState& state,
    unsigned op_index,
    bool fuse_cache_write,
    bool fuse_out_gate) {
  OpView ops[7];
  for (unsigned j = 0; j < 7; j++) {
    if (!op_at(fb_graph, op_index + j, ops[j])) {
      return 0;
    }
  }
  const char* kView = "aten.view_copy.default";
  const char* kNorm = "et_vk.rms_norm.default";
  if (ops[0].name != "aten.split_with_sizes_copy.default" ||
      ops[1].name != kView || ops[2].name != kNorm || ops[3].name != kView ||
      ops[4].name != kNorm || ops[5].name != kView ||
      ops[6].name != "et_vk.apply_rotary_emb_hf.default" ||
      ops[0].args.size() != 4 || ops[2].args.size() != 4 ||
      ops[4].args.size() != 4 || ops[6].args.size() != 6 ||
      ops[1].args.size() < 2 || ops[3].args.size() < 2 ||
      ops[5].args.size() < 2) {
    return 0;
  }
  const int qkvg_id = ops[0].args[0];
  if (graph.get_value_type(ops[0].args[1]) != WebGPUGraph::ValueType::IntList ||
      graph.get_value_type(ops[0].args[2]) != WebGPUGraph::ValueType::Int ||
      graph.get_value_type(ops[0].args[3]) !=
          WebGPUGraph::ValueType::ValueList ||
      graph.get_value_type(ops[6].args[5]) !=
          WebGPUGraph::ValueType::ValueList) {
    return 0;
  }
  const std::vector<int64_t> sizes = graph.get_int_list(ops[0].args[1]);
  const std::vector<int> outs = graph.get_value_list(ops[0].args[3]);
  const std::vector<int> rope_outs = graph.get_value_list(ops[6].args[5]);
  const int64_t dim = graph.get_int(ops[0].args[2]);
  if (sizes.size() != 4 || outs.size() != 4 || rope_outs.size() != 2) {
    return 0;
  }
  const int q_id = outs[0], k_id = outs[1], v_id = outs[2], g_id = outs[3];
  const int qv_id = ops[1].args.back(), qn_id = ops[2].args[3];
  const int kv_id = ops[3].args.back(), kn_id = ops[4].args[3];
  const int v4_id = ops[5].args.back();
  const int qr_id = rope_outs[0], kr_id = rope_outs[1];
  if (ops[1].args[0] != q_id || ops[2].args[0] != qv_id ||
      ops[3].args[0] != k_id || ops[4].args[0] != kv_id ||
      ops[5].args[0] != v_id || ops[6].args[0] != qn_id ||
      ops[6].args[1] != kn_id) {
    return 0;
  }
  // Intermediates must not be read outside the pattern.
  for (int id : {q_id, qv_id, qn_id, k_id, kv_id, kn_id, v_id}) {
    if (use_count(state, id) != 2u) {
      return 0;
    }
  }
  for (int id :
       {qkvg_id,
        qn_id,
        kn_id,
        v4_id,
        g_id,
        qr_id,
        kr_id,
        ops[2].args[1],
        ops[4].args[1],
        ops[6].args[2],
        ops[6].args[3]}) {
    if (!is_tensor(graph, id) || !utils::is_fp32_tensor(graph.get_tensor(id))) {
      return 0;
    }
  }
  const auto& qkvg = graph.get_tensor(qkvg_id);
  const auto& qr = graph.get_tensor(qr_id);
  const auto& kr = graph.get_tensor(kr_id);
  const auto& v4 = graph.get_tensor(v4_id);
  const auto& cos = graph.get_tensor(ops[6].args[2]);
  const int64_t stride = qkvg.dims.empty() ? 0 : qkvg.dims.back();
  const uint64_t D = kPrepHeadDim;
  if ((dim != -1 && dim != static_cast<int64_t>(qkvg.dims.size()) - 1) ||
      sizes[0] % D != 0 || sizes[1] % D != 0 || sizes[1] != sizes[2] ||
      sizes[3] * static_cast<int64_t>(D) != sizes[0] ||
      sizes[0] + sizes[1] + sizes[2] + sizes[3] != stride ||
      qr.dims.size() != 4 || static_cast<uint64_t>(qr.dims.back()) != D ||
      static_cast<uint64_t>(kr.dims.back()) != D ||
      static_cast<uint64_t>(v4.dims.back()) != D || cos.dims.size() != 2 ||
      static_cast<uint64_t>(cos.dims.back()) != D ||
      utils::numel_of(graph.get_tensor(ops[2].args[1]).dims) != D ||
      utils::numel_of(graph.get_tensor(ops[4].args[1]).dims) != D) {
    return 0;
  }
  const int start_pos_id = ops[6].args[4];
  const auto pos_type = graph.get_value_type(start_pos_id);
  if (pos_type != WebGPUGraph::ValueType::SymInt &&
      pos_type != WebGPUGraph::ValueType::Int) {
    return 0;
  }
  WGPULimits limits = {};
  if (wgpuDeviceGetLimits(graph.device(), &limits) != WGPUStatus_Success ||
      limits.maxStorageBuffersPerShaderStage < 8u) {
    return 0;
  }

  // sdpa_with_kv_cache args: [q, k, v, k_cache, v_cache, input_pos, ...].
  OpView extra[2];
  unsigned num_extra = 0;
  if (fuse_cache_write && !graph.kv_f16()) {
    OpView next;
    unsigned j = op_index + 7;
    if (op_at(fb_graph, j, next) && next.name == "aten.clone.default") {
      extra[num_extra++] = next;
      j++;
    }
    OpView sdpa;
    const bool ok = op_at(fb_graph, j, sdpa) &&
        sdpa.name == "sdpa_with_kv_cache.default" && sdpa.args.size() >= 6 &&
        sdpa.args[0] == qr_id && sdpa.args[1] == kr_id &&
        sdpa.args[2] == v4_id && sdpa.args[5] == start_pos_id &&
        use_count(state, kr_id) == 2u && use_count(state, v4_id) == 2u &&
        is_tensor(graph, sdpa.args[3]) && is_tensor(graph, sdpa.args[4]);
    if (ok) {
      const auto& kc = graph.get_tensor(sdpa.args[3]);
      const auto& vc = graph.get_tensor(sdpa.args[4]);
      const uint64_t row = static_cast<uint64_t>(sizes[1]);
      if (utils::is_fp32_tensor(kc) && utils::is_fp32_tensor(vc) &&
          kc.dims == vc.dims && kc.dims.size() == 4 &&
          static_cast<uint64_t>(kc.dims[2] * kc.dims[3]) == row &&
          kc.buffer != vc.buffer) {
        extra[num_extra++] = sdpa;
      } else {
        num_extra = 0;
      }
    } else {
      num_extra = 0;
    }
  }
  const bool cache_write = num_extra > 0;
  // lfm3.sigmoid_gate [attn, g, out] right after the sdpa, on its output and
  // the gate slice: folded into the decode route's FlashDecoding reduce.
  OpView gate_op;
  const bool out_gate = cache_write && fuse_out_gate &&
      op_at(fb_graph, op_index + 7 + num_extra, gate_op) &&
      gate_op.name == "lfm3.sigmoid_gate.default" && gate_op.args.size() == 3 &&
      extra[num_extra - 1].args.size() == 12 &&
      gate_op.args[0] == extra[num_extra - 1].args[11] &&
      gate_op.args[1] == g_id && use_count(state, gate_op.args[0]) == 2u &&
      is_tensor(graph, gate_op.args[2]);

  PrepFusion f = {};
  f.qkvg_id = qkvg_id;
  f.start_pos_id =
      pos_type == WebGPUGraph::ValueType::SymInt ? start_pos_id : -1;
  f.begin = graph.num_dispatches();
  for (const auto& op : ops) {
    build_op(graph, op);
  }
  f.end = graph.num_dispatches();
  for (int out_id : {qr_id, kr_id, v4_id, g_id}) {
    if (!cache_write || (out_id != kr_id && out_id != v4_id)) {
      ensure_distinct_output(graph, state, op_index, out_id, {qkvg_id});
    }
  }
  if (out_gate) {
    // The decode attention pass writes the gated output while it reads q and
    // the gate, so q and g move off its buffer (moving the gated output would
    // break the view aliasing of its consumer).
    for (int in_id : {qr_id, g_id}) {
      ensure_distinct_output(graph, state, op_index, in_id, {gate_op.args[2]});
    }
  }

  // q_w | k_w side by side in one buffer (8 storage bindings in total).
  const auto& q_w = graph.get_tensor(ops[2].args[1]);
  const auto& k_w = graph.get_tensor(ops[4].args[1]);
  WGPUBuffer norm_w = graph.create_scratch_buffer(2 * D * sizeof(float));
  WGPUCommandEncoder encoder =
      wgpuDeviceCreateCommandEncoder(graph.device(), nullptr);
  wgpuCommandEncoderCopyBufferToBuffer(
      encoder, q_w.buffer, 0, norm_w, 0, D * sizeof(float));
  wgpuCommandEncoderCopyBufferToBuffer(
      encoder, k_w.buffer, 0, norm_w, D * sizeof(float), D * sizeof(float));
  WGPUCommandBuffer command = wgpuCommandEncoderFinish(encoder, nullptr);
  wgpuQueueSubmit(graph.queue(), 1, &command);
  wgpuCommandBufferRelease(command);
  wgpuCommandEncoderRelease(encoder);

  f.params.n_q = static_cast<uint32_t>(sizes[0] / static_cast<int64_t>(D));
  f.params.n_kv = static_cast<uint32_t>(sizes[1] / static_cast<int64_t>(D));
  f.params.stride = static_cast<uint32_t>(stride);
  f.params.k_off = static_cast<uint32_t>(sizes[0]);
  f.params.v_off = static_cast<uint32_t>(sizes[0] + sizes[1]);
  f.params.g_off = static_cast<uint32_t>(sizes[0] + sizes[1] + sizes[2]);
  f.params.eps_q = read_eps(graph, ops[2].args[2]);
  f.params.eps_k = read_eps(graph, ops[4].args[2]);
  f.params.start_pos = pos_type == WebGPUGraph::ValueType::Int
      ? static_cast<uint32_t>(graph.get_int(start_pos_id))
      : 0u;
  f.params.kv_to_cache = cache_write ? 1u : 0u;
  f.params_buffer = graph.create_params_buffer(f.params);

  const auto& qr2 = graph.get_tensor(qr_id);
  const int k_dst_id = cache_write ? extra[num_extra - 1].args[3] : kr_id;
  const int v_dst_id = cache_write ? extra[num_extra - 1].args[4] : v4_id;
  const auto& kr2 = graph.get_tensor(k_dst_id);
  const auto& v42 = graph.get_tensor(v_dst_id);
  const auto& g2 = graph.get_tensor(g_id);
  const auto& sin = graph.get_tensor(ops[6].args[3]);
  WebGPUComputeDispatchDescriptor d;
  d.shader_name = "qk_norm_rope_split";
  d.bindings = {
      {qr2.buffer, 0u, qr2.nbytes},
      {kr2.buffer, 0u, kr2.nbytes},
      {v42.buffer, 0u, v42.nbytes},
      {g2.buffer, 0u, g2.nbytes},
      {qkvg.buffer, 0u, qkvg.nbytes},
      {norm_w, 0u, 2 * D * sizeof(float)},
      {cos.buffer, 0u, cos.nbytes},
      {sin.buffer, 0u, sin.nbytes},
      {f.params_buffer, 0u, sizeof(PrepParams)}};
  d.grid = {1u, 1u};
  f.fused = graph.add_compute_dispatch(d);
  for (size_t i = f.begin; i < f.end; i++) {
    if (graph.dispatch_at(i).kind == WebGPUDispatch::Kind::Compute) {
      graph.dispatch_at(i).suppressed = true;
    }
  }
  apply_prep(graph, f);
  // Runs after the rope hook (which also fires on start_pos changes), so it
  // sees the live token count and position.
  graph.add_tensor_resize_hook(
      qn_id, [f](WebGPUGraph& g) mutable { apply_prep(g, f); });
  graph.add_tensor_resize_hook(
      kn_id, [f](WebGPUGraph& g) mutable { apply_prep(g, f); });
  if (!cache_write) {
    return 7;
  }
  for (unsigned j = 0; j + 1 < num_extra; j++) {
    build_op(graph, extra[j]);
  }
  const size_t sdpa_begin = graph.num_dispatches();
  if (out_gate) {
    graph.set_sdpa_output_gate({g_id, gate_op.args[2]});
  }
  build_op(graph, extra[num_extra - 1]);
  graph.take_sdpa_output_gate();
  bool gated = false;
  unsigned suppressed = 0;
  for (size_t i = sdpa_begin; i < graph.num_dispatches(); i++) {
    auto& dispatch = graph.dispatch_at(i);
    if (dispatch.kind == WebGPUDispatch::Kind::Compute &&
        dispatch.kernel_name == "update_cache") {
      dispatch.suppressed = true;
      suppressed++;
    }
    gated = gated || dispatch.kernel_name == "fd_reduce_gate" ||
        dispatch.kernel_name == "sdpa_decode_sg_gate";
  }
  if (suppressed != 2u) {
    throw std::runtime_error(
        "qk_norm_rope_split: expected two update_cache dispatches");
  }
  if (!gated) {
    return 7 + num_extra;
  }
  // The single-token route already wrote the gated output; the separate gate
  // only runs for longer inputs.
  const size_t gate_begin = graph.num_dispatches();
  const size_t gate_end = build_op(graph, gate_op);
  const uint64_t step_numel = static_cast<uint64_t>(f.params.n_q) * D;
  auto apply_gate_route =
      [qr_id, gate_begin, gate_end, step_numel](WebGPUGraph& g) {
        const bool step = utils::numel_of(g.cur_dims(qr_id)) == step_numel;
        for (size_t i = gate_begin; i < gate_end; i++) {
          g.dispatch_at(i).suppressed = step;
        }
      };
  apply_gate_route(graph);
  graph.add_tensor_resize_hook(qr_id, apply_gate_route);
  return 8 + num_extra;
}

// ---- single-token short conv + its state update -> one dispatch -----------
// lfm3.short_conv2 [bcx, state, keep, w, y]
// lfm3.short_conv_state2 [bcx, state, keep, state] or
// lfm3.short_conv_state3 [bcx, state, flags, state] (flags = [keep, freeze,
// ..]) At one token, one invocation per channel can read the old state, write y
// and then the new state; longer inputs keep the two dispatches.

constexpr uint32_t kShortConvMaxK = 16u; // xc array in the shader
constexpr uint32_t kShortConvWg = 64u;

struct ShortConvStepParams {
  uint32_t H;
  uint32_t K;
  uint32_t use_freeze;
  uint32_t _pad;
};

struct ShortConvFusion {
  int bcx_id;
  uint32_t H;
  size_t begin;
  size_t end;
  size_t fused;
};

void apply_short_conv_route(WebGPUGraph& g, const ShortConvFusion& f) {
  const uint64_t numel = utils::numel_of(g.cur_dims(f.bcx_id));
  const bool step = numel == 3ull * f.H;
  auto& fused = g.dispatch_at(f.fused);
  fused.workgroup_count_x =
      step ? (f.H + kShortConvWg - 1u) / kShortConvWg : 1u;
  fused.workgroup_count_y = 1u;
  fused.suppressed = !step;
  for (size_t i = f.begin; i < f.end; i++) {
    g.dispatch_at(i).suppressed = step;
  }
}

unsigned try_short_conv_pair(
    WebGPUGraph& graph,
    OpFusionState& state,
    unsigned op_index,
    const OpView& conv_op,
    const OpView& state_op) {
  const bool flags3 = state_op.name == "lfm3.short_conv_state3.default";
  if (conv_op.name != "lfm3.short_conv2.default" ||
      (!flags3 && state_op.name != "lfm3.short_conv_state2.default") ||
      conv_op.args.size() != 5 || state_op.args.size() != 4) {
    return 0;
  }
  const int bcx_id = conv_op.args[0];
  const int state_id = conv_op.args[1];
  const int keep_id = conv_op.args[2];
  const int w_id = conv_op.args[3];
  const int y_id = conv_op.args[4];
  if (state_op.args[0] != bcx_id || state_op.args[1] != state_id ||
      state_op.args[2] != keep_id) {
    return 0;
  }
  for (int id : {bcx_id, state_id, keep_id, w_id, y_id, state_op.args[3]}) {
    if (!is_tensor(graph, id) || !utils::is_fp32_tensor(graph.get_tensor(id))) {
      return 0;
    }
  }
  const auto& st = graph.get_tensor(state_id);
  const auto& bcx = graph.get_tensor(bcx_id);
  const auto& w = graph.get_tensor(w_id);
  const auto& keep = graph.get_tensor(keep_id);
  if (graph.get_tensor(state_op.args[3]).buffer != st.buffer ||
      st.dims.size() != 3 || bcx.dims.empty() || st.dims[2] <= 0 ||
      st.dims[2] + 1 > kShortConvMaxK || bcx.dims.back() != 3 * st.dims[1] ||
      utils::numel_of(w.dims) !=
          static_cast<uint64_t>(st.dims[1] * (st.dims[2] + 1)) ||
      utils::numel_of(keep.dims) < (flags3 ? 2u : 1u)) {
    return 0;
  }
  const uint32_t H = static_cast<uint32_t>(st.dims[1]);
  const uint64_t max_t = utils::numel_of(bcx.dims) / (3ull * H);
  if (max_t != 1u && !graph.has_dynamic_shapes()) {
    return 0;
  }

  ensure_distinct_output(graph, state, op_index, y_id, {bcx_id});
  ShortConvFusion f = {};
  f.bcx_id = bcx_id;
  f.H = H;
  f.begin = graph.num_dispatches();
  build_op(graph, conv_op);
  f.end = build_op(graph, state_op);
  for (size_t i = f.begin; i < f.end; i++) {
    if (graph.dispatch_at(i).kind != WebGPUDispatch::Kind::Compute) {
      throw std::runtime_error("short_conv_step: unexpected copy in the pair");
    }
  }
  const ShortConvStepParams params = {
      H, static_cast<uint32_t>(st.dims[2] + 1), flags3 ? 1u : 0u, 0u};
  WGPUBuffer params_buffer = graph.create_params_buffer(params);
  const auto& y = graph.get_tensor(y_id);
  WebGPUComputeDispatchDescriptor d;
  d.shader_name = "short_conv_step";
  d.kernel_name = "short_conv_step";
  d.bindings = {
      {y.buffer, 0u, y.nbytes},
      {st.buffer, 0u, st.nbytes},
      {bcx.buffer, 0u, bcx.nbytes},
      {w.buffer, 0u, w.nbytes},
      {keep.buffer, 0u, keep.nbytes},
      {params_buffer, 0u, sizeof(ShortConvStepParams)}};
  d.constants = {{"wg_size", static_cast<double>(kShortConvWg)}};
  d.grid = {1u, 1u};
  f.fused = graph.add_compute_dispatch(d);
  apply_short_conv_route(graph, f);
  // Registered after the pair's hooks on bcx, so it sees the live token count.
  graph.add_tensor_resize_hook(
      bcx_id, [f](WebGPUGraph& g) { apply_short_conv_route(g, f); });
  return 2;
}

// ---- rms_norm_add_norm + the q4gsw linear reading its normed output ------
// At M == 1 the linear's GEMV computes the norms itself (q4gsw_gemv_sg8_an):
// the rms_norm_add_norm dispatch and the linear's GEMV are switched off. The
// linear is built as usual for longer inputs.

constexpr uint32_t kAnRowGroup = 64u; // threads per row group
constexpr uint32_t kAnRowsPerThread = 8u; // q4gsw_gemv_sg8_an
constexpr uint32_t kAnMaxRows =
    32768u; // larger N (an LM head) keeps its own GEMV

struct LinearAnFusion {
  int in_id;
  uint32_t K;
  uint32_t N;
  uint32_t rows_per_wg;
  size_t addnorm;
  size_t gemv;
  size_t fused;
};

void apply_linear_an_route(WebGPUGraph& g, const LinearAnFusion& f) {
  const bool decode = utils::numel_of(g.cur_dims(f.in_id)) == f.K;
  auto& fused = g.dispatch_at(f.fused);
  fused.workgroup_count_x = decode
      ? utils::clamp_workgroup_count(
            g.device(), (f.N + f.rows_per_wg - 1u) / f.rows_per_wg)
      : 1u;
  fused.workgroup_count_y = 1u;
  fused.suppressed = !decode;
  g.dispatch_at(f.addnorm).suppressed = decode;
  g.dispatch_at(f.gemv).suppressed = decode;
}

unsigned try_linear_after_addnorm(
    WebGPUGraph& graph,
    OpFusionState& state,
    unsigned op_index,
    const OpView& op) {
  if (op.name != "et_vk.linear_q4gsw.default" || op.args.size() != 6 ||
      is_tensor(graph, op.args[4]) ||
      graph.get_value_type(op.args[3]) != WebGPUGraph::ValueType::Int) {
    return 0;
  }
  const int in_id = op.args[0];
  const int out_id = op.args[5];
  const WebGPUContext* ctx = get_default_webgpu_context();
  const uint32_t sg =
      ctx != nullptr && ctx->subgroups_supported ? ctx->subgroup_size : 0u;
  WGPULimits limits = {};
  if (sg < 4u || sg > kAnRowGroup || (sg & (sg - 1u)) != 0u ||
      wgpuDeviceGetLimits(graph.device(), &limits) != WGPUStatus_Success ||
      limits.maxComputeInvocationsPerWorkgroup < 256u ||
      limits.maxComputeWorkgroupSizeX < 256u) {
    return 0;
  }
  const auto& in = graph.get_tensor(in_id);
  const auto& w = graph.get_tensor(op.args[1]);
  const auto& sc = graph.get_tensor(op.args[2]);
  const auto& out = graph.get_tensor(out_id);
  if (in.dims.empty() || w.dims.size() < 2 || sc.dims.size() < 2 ||
      !utils::is_fp32_tensor(in) || !utils::is_fp32_tensor(out)) {
    return 0;
  }
  const uint32_t K = static_cast<uint32_t>(in.dims.back());
  const uint32_t N = static_cast<uint32_t>(w.dims[0]);
  const uint32_t K_packed = static_cast<uint32_t>(w.dims[1]);
  const uint32_t padded_N = static_cast<uint32_t>(sc.dims[1]);
  const uint32_t gs = static_cast<uint32_t>(graph.get_int(op.args[3]));
  if (K == 0u || K % 32u != 0u || K > kAddNormGemvMaxWidth || gs == 0u ||
      gs % 32u != 0u || K_packed * 2u != K || padded_N % 4u != 0u ||
      padded_N < N || N >= kAnMaxRows ||
      static_cast<uint64_t>(sc.dims[0]) * gs < K || out.dims.back() != N ||
      w.nbytes != static_cast<uint64_t>(N) * K_packed ||
      sc.nbytes !=
          static_cast<uint64_t>(sc.dims[0]) * padded_N * sizeof(float)) {
    return 0;
  }
  const uint64_t max_m = utils::numel_of(in.dims) / K;
  if (max_m != 1u && !graph.has_dynamic_shapes()) {
    return 0;
  }
  // y referenced by its producer and this linear only.
  OpFusionState::PendingAddNorm* an =
      absorbable_addnorm(graph, state, op_index, in_id, 2u, 7u);
  if (an == nullptr || an->width != K) {
    return 0;
  }
  ensure_distinct_output(
      graph, state, op_index, out_id, {in_id, an->x_id, an->res_id, an->h_id});

  LinearAnFusion f = {};
  f.in_id = in_id;
  f.K = K;
  f.N = N;
  f.rows_per_wg = (256u / kAnRowGroup) * kAnRowsPerThread;
  f.addnorm = an->dispatch;
  const size_t begin = graph.num_dispatches();
  const size_t end = build_op(graph, op);
  f.gemv = SIZE_MAX;
  for (size_t i = begin; i < end; i++) {
    // The decode GEMV is the first dispatch of the linear's route group.
    if (graph.dispatch_at(i).kernel_name.rfind("linear_q4gsw_gemv_sg", 0) ==
        0) {
      f.gemv = i;
      break;
    }
  }
  if (f.gemv == SIZE_MAX) {
    an->valid = false;
    return 1; // built normally; its decode kernel is not the subgroup GEMV
  }
  const AnGemvParams params = {
      1u, N, K, K_packed, gs, padded_N, an->eps_post, an->eps_next};
  WGPUBuffer params_buffer = graph.create_params_buffer(params);
  const auto& out2 = graph.get_tensor(out_id);
  const auto& x = graph.get_tensor(an->x_id);
  const auto& res = graph.get_tensor(an->res_id);
  const auto& h = graph.get_tensor(an->h_id);
  WebGPUComputeDispatchDescriptor d;
  d.shader_name = "q4gsw_gemv_sg8_an";
  d.kernel_name = "linear_q4gsw_gemv_sg8_an";
  d.bindings = {
      {out2.buffer, 0u, out2.nbytes},
      {h.buffer, 0u, h.nbytes},
      {x.buffer, 0u, x.nbytes},
      {res.buffer, 0u, res.nbytes},
      {an->norm_w, 0u, 2ull * K * sizeof(float)},
      {w.buffer, 0u, w.nbytes},
      {sc.buffer, 0u, sc.nbytes},
      {params_buffer, 0u, sizeof(AnGemvParams)}};
  d.constants = {{"RG", static_cast<double>(kAnRowGroup)}};
  d.grid = {1u, 1u};
  f.fused = graph.add_compute_dispatch(d);
  an->valid = false;
  apply_linear_an_route(graph, f);
  // After the linear's own hook (on the same input), so it sees the live M.
  graph.add_tensor_resize_hook(
      in_id, [f](WebGPUGraph& g) { apply_linear_an_route(g, f); });
  return 1;
}

} // namespace

unsigned fuse_op_sequence(
    WebGPUGraph& graph,
    const vkgraph::VkGraph* fb_graph,
    unsigned i,
    OpFusionState& state) {
  // WEBGPU_NO_OP_FUSION: unset = all patterns; a comma list of pattern names
  // disables those; any other value disables all.
  static const std::string disabled = [] {
    const char* v = std::getenv("WEBGPU_NO_OP_FUSION");
    return std::string(v != nullptr ? v : "");
  }();
  auto enabled = [](const char* name) {
    if (disabled.empty()) {
      return true;
    }
    static const char* const kPatterns[] = {
        "addnorm",
        "swiglu",
        "prep",
        "cachewrite",
        "shortconv",
        "outgate",
        "normgemv"};
    bool any = false;
    for (const char* pattern : kPatterns) {
      any = any || disabled.find(pattern) != std::string::npos;
    }
    return any && disabled.find(name) == std::string::npos;
  };
  OpView first;
  OpView second;
  if (!op_at(fb_graph, i, first) || !op_at(fb_graph, i + 1, second)) {
    return 0;
  }
  init_state(graph, fb_graph, state);
  if (state.addnorm.valid && state.addnorm.next_op != i) {
    state.addnorm.valid = false;
  }
  if (enabled("addnorm")) {
    if (unsigned n = try_rms_norm_add_norm(graph, state, i, first, second)) {
      return n;
    }
  }
  // The add-norm GEMV prologue measured slower than the separate add-norm
  // dispatch on Apple GPUs, so it defaults off there. WEBGPU_NORMGEMV=1 / 0
  // forces it on / off.
  static const bool normgemv_default = [] {
    const char* v = std::getenv("WEBGPU_NORMGEMV");
    if (v != nullptr) {
      return std::string(v) != "0";
    }
    const WebGPUContext* ctx = get_default_webgpu_context();
    const bool on = ctx == nullptr ||
        ctx->adapter_vendor.find("apple") == std::string::npos;
    if (!on) {
      ET_LOG(
          Info,
          "WebGPU op fusion: normgemv off by default for adapter vendor '%s'",
          ctx->adapter_vendor.c_str());
    }
    return on;
  }();
  if (normgemv_default && enabled("normgemv")) {
    if (unsigned n = try_linear_after_addnorm(graph, state, i, first)) {
      return n;
    }
  }
  if (enabled("shortconv")) {
    if (unsigned n = try_short_conv_pair(graph, state, i, first, second)) {
      return n;
    }
  }
  if (enabled("prep")) {
    if (unsigned n = try_qk_norm_rope_split(
            graph,
            fb_graph,
            state,
            i,
            enabled("cachewrite"),
            enabled("outgate"))) {
      return n;
    }
  }
  OpView third;
  if (enabled("swiglu") && op_at(fb_graph, i + 2, third)) {
    if (unsigned n = try_gate_up_swiglu(
            graph,
            state,
            i,
            first,
            second,
            third,
            normgemv_default && enabled("normgemv"))) {
      return n;
    }
  }
  return 0;
}

} // namespace executorch::backends::webgpu::passes

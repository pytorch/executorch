/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/Common.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/SDPA.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Staging.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/Permute.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/RepeatInterleave.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Slice.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/matmul/MatMul.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/utils/ScalarUtils.h>

#include <executorch/backends/vulkan/runtime/graph/ops/DynamicDispatchNode.h>
#include <executorch/backends/vulkan/runtime/graph/ops/utils/ShaderNameUtils.h>

#include <cmath>
#include <limits>

namespace vkcompute {

namespace {

//
// Common dimension helper: folds the axis-swap for LLM vs fused Q layouts.
// `input_pos_symint` is used only for LLM (context_len = S + input_pos);
// pass kDummyValueRef for FUSED.
//
struct SDPADims {
  int64_t B = 1;
  int64_t H = 0;
  int64_t S = 0;
  int64_t D = 0;
  int64_t context_len = 0; // LLM: S + input_pos_val; FUSED: size_at(-2, k)
  int64_t max_context_len = 0; // LLM: size_at(-3, k); FUSED: size_at(-2, k)
};

SDPADims compute_sdpa_dims(
    ComputeGraph& graph,
    const ValueRef q,
    const ValueRef k,
    const ValueRef input_pos_symint,
    const SDPAMode mode) {
  SDPADims d;
  d.D = graph.size_at<int64_t>(-1, q);
  if (mode == SDPAMode::LLM) {
    // Q: [B=1, S, H, D] (DHSB), K: [B=1, C_max, H_kv, D]
    // `k` may be kDummyValueRef in dispatch pickers that don't need it;
    // max_context_len is only read when k is valid.
    d.B = 1;
    d.H = graph.size_at<int64_t>(-2, q);
    d.S = graph.size_at<int64_t>(-3, q);
    d.max_context_len = is_valid(k) ? graph.size_at<int64_t>(-3, k) : 0;
    const int32_t input_pos_val =
        is_valid(input_pos_symint) ? graph.read_symint(input_pos_symint) : 0;
    d.context_len = d.S + input_pos_val;
  } else {
    // Q: [B, H, S, D] (DSHB), K: [B, H_kv, L, D]
    d.B = graph.size_at<int64_t>(-4, q);
    d.H = graph.size_at<int64_t>(-3, q);
    d.S = graph.size_at<int64_t>(-2, q);
    d.context_len = graph.size_at<int64_t>(-2, k);
    d.max_context_len = d.context_len;
  }
  return d;
}

} // namespace

bool is_single_token(ComputeGraph* graph, const ValueRef& q_projected) {
  return graph->size_at<uint32_t>(-3, q_projected) == 1;
}

//
// Resize functions
//

// Unified attn_weights resize. In LLM mode the shape is padded to multiples of
// 4 in the S/context_len dims (to match the tiled shader's iteration space);
// in fused mode it's the unpadded [B, H, S, L].
// resize_args layout: [q, k, input_pos_symint_or_dummy, mode_as_int]
void resize_sdpa_attn_weights_node(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  const ValueRef attn_weights = args.at(0).refs.at(0);
  const ValueRef q = resize_args.at(0);
  const ValueRef k = resize_args.at(1);
  const ValueRef input_pos_symint = resize_args.at(2);
  const SDPAMode mode = static_cast<SDPAMode>(resize_args.at(3));

  std::vector<int64_t> out_sizes;
  if (mode == SDPAMode::LLM) {
    const int64_t num_q_heads = graph->size_at<int64_t>(-2, q);
    const int64_t seq_len = graph->size_at<int64_t>(-3, q);
    const int32_t input_pos_val = graph->read_symint(input_pos_symint);
    const int64_t context_len = seq_len + input_pos_val;
    out_sizes = {
        1,
        num_q_heads,
        static_cast<int64_t>(utils::align_up_4(seq_len)),
        static_cast<int64_t>(utils::align_up_4(context_len))};
  } else {
    const int64_t B = graph->size_at<int64_t>(-4, q);
    const int64_t H = graph->size_at<int64_t>(-3, q);
    const int64_t S = graph->size_at<int64_t>(-2, q);
    const int64_t L = graph->size_at<int64_t>(-2, k);
    out_sizes = {B, H, S, L};
  }
  graph->virtual_resize(attn_weights, out_sizes);
}

// Softmax preserves attn_weights shape exactly; identical across modes.
void resize_sdpa_attn_weights_softmax_node(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  const ValueRef attn_weights_softmax = args.at(0).refs.at(0);
  const ValueRef attn_weights = args.at(1).refs.at(0);

  graph->virtual_resize(attn_weights_softmax, graph->sizes_of(attn_weights));
}

// Out matches Q's shape in both modes. resize_args[0] = q.
void resize_sdpa_out_node(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  const ValueRef out = args.at(0).refs.at(0);
  const ValueRef q = resize_args.at(0);

  graph->virtual_resize(out, graph->sizes_of(q));
}

//
// Shader dispatch pick functions
//

GlobalWorkGrid kv_cache_update_gwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)shader;
  (void)resize_args;

  const ValueRef projected = args.at(1).refs.at(0);

  const uint32_t head_dim_size = graph->size_at<uint32_t>(-1, projected);
  const uint32_t num_heads = graph->size_at<uint32_t>(-2, projected);
  const uint32_t seq_len = graph->size_at<uint32_t>(-3, projected);

  return GlobalWorkGrid(
      {utils::div_up_4(head_dim_size), seq_len, num_heads}, kTiledWorkGrid);
}

// resize_args layout for SDPA dispatch pickers mirrors the node creation
// helper: [q, k, input_pos_symint_or_dummy, mode_as_int].
static inline SDPAMode mode_of(const std::vector<ValueRef>& resize_args) {
  return static_cast<SDPAMode>(resize_args.at(3));
}

// Upper bound on the GQA group size the coop-GQA shader supports; must match
// MAX_GROUP_SIZE in the GQA branch of sdpa_compute_out_coop.glsl.
constexpr int64_t kMaxGqaGroupSize = 8;

// Whether the LLM decode AV path should use the GQA-reuse coop shader: one
// workgroup computes all G = Hq / Hkv query heads sharing a KV head, loading
// each V texel once. Requires GQA (Hq > Hkv, evenly divisible) and a group size
// within the shader's compile-time bound.
bool use_gqa_av_coop(
    ComputeGraph* graph,
    const int64_t num_q_heads,
    const int64_t num_kv_heads) {
  (void)graph;
  if (num_kv_heads <= 0 || num_q_heads <= num_kv_heads) {
    return false;
  }
  if (num_q_heads % num_kv_heads != 0) {
    return false;
  }
  const int64_t group_size = num_q_heads / num_kv_heads;
  return group_size <= kMaxGqaGroupSize;
}

// Resolve whether the AV decode path uses the GQA-reuse coop shader, honoring
// the test-only shader_override knob (see SDPA.h): auto selects via
// use_gqa_av_coop; kShaderOverrideForceNonGqa forces off; any other value
// forces the GQA family on.
bool resolve_use_gqa(
    ComputeGraph* graph,
    const ValueRef shader_override,
    const int64_t num_q_heads,
    const int64_t num_kv_heads) {
  if (shader_override == kDummyValueRef) {
    return use_gqa_av_coop(graph, num_q_heads, num_kv_heads);
  }
  const bool force_gqa = graph->extract_scalar<int64_t>(shader_override) !=
      kShaderOverrideForceNonGqa;
  // Forcing the GQA shader on an ineligible shape would silently drop query
  // heads (z-dispatch = Hkv cannot cover Hq, or group size exceeds the shader's
  // fixed accumulator array). Fail loudly instead of producing garbage output.
  if (force_gqa) {
    VK_CHECK_COND(
        num_kv_heads > 0 && num_q_heads % num_kv_heads == 0 &&
            num_q_heads / num_kv_heads <= kMaxGqaGroupSize,
        "forcing GQA via shader_override requires a GQA-eligible shape: Hq "
        "divisible by Hkv and group size <= kMaxGqaGroupSize");
  }
  return force_gqa;
}

// Resolve whether the GQA-reuse AV path uses the head_dim output-tiled (_tile2)
// variant. Auto (no override) and kShaderOverrideForceGqa defer to the vendor
// gate (tile2 on Adreno); the force values pin the variant on any device (see
// SDPA.h), giving the Adreno-only tile2 variant deterministic test coverage.
bool resolve_use_tile2(ComputeGraph* graph, const ValueRef shader_override) {
  if (shader_override != kDummyValueRef) {
    const int64_t ov = graph->extract_scalar<int64_t>(shader_override);
    if (ov == kShaderOverrideForceTile2) {
      return true;
    }
    if (ov == kShaderOverrideForceBase) {
      return false;
    }
  }
  return graph->device_is_adreno();
}

vkapi::ShaderInfo pick_sdpa_qk_shader(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  const SDPAMode mode = mode_of(resize_args);
  if (mode == SDPAMode::LLM) {
    const ValueRef q_projected = args.at(1).refs.at(0);
    const ValueRef k_cache = args.at(1).refs.at(1);
    const bool is_gemv = is_single_token(graph, q_projected);

    std::string shader_name = "sdpa_compute_attn_weights";
    shader_name += is_gemv ? "_coop" : "_tiled";
    add_storage_type_suffix(shader_name, graph->storage_type_of(q_projected));
    add_storage_type_suffix(shader_name, graph->storage_type_of(k_cache));
    add_dtype_suffix(shader_name, graph->dtype_of(q_projected));
    return VK_KERNEL_FROM_STR(shader_name);
  } else {
    const ValueRef q = args.at(1).refs.at(0);
    const ValueRef k = args.at(1).refs.at(1);
    // Fused path uses bias variant iff attn_mask was provided (signalled via
    // 3 inputs in the read group: q, k, attn_mask).
    const bool has_bias = args.at(1).refs.size() >= 3;
    std::string shader_name =
        has_bias ? "fused_sdpa_qk_tiled_bias" : "fused_sdpa_qk_tiled";
    add_storage_type_suffix(shader_name, graph->storage_type_of(q));
    add_storage_type_suffix(shader_name, graph->storage_type_of(k));
    add_dtype_suffix(shader_name, graph->dtype_of(q));
    return VK_KERNEL_FROM_STR(shader_name);
  }
}

GlobalWorkGrid pick_sdpa_qk_gwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)args;
  const SDPAMode mode = mode_of(resize_args);
  const ValueRef q = resize_args.at(0);
  const ValueRef k = resize_args.at(1);
  const ValueRef input_pos_symint = resize_args.at(2);
  const SDPADims d = compute_sdpa_dims(*graph, q, k, input_pos_symint, mode);

  // Dispatch grid: (context_len tiles, S tiles, H * B).
  const uint32_t N4 = utils::div_up_4(static_cast<uint32_t>(d.context_len));
  const uint32_t M4 = utils::div_up_4(static_cast<uint32_t>(d.S));
  const utils::uvec3 extents{N4, M4, static_cast<uint32_t>(d.H * d.B)};
  if (shader.kernel_name.find("_coop") != std::string::npos) {
    return GlobalWorkGrid(extents, kTiledWorkGrid, LocalWorkGroup(1u, 64u, 1u));
  }
  return GlobalWorkGrid(extents, kTiledWorkGrid);
}

LocalWorkGroup pick_sdpa_qk_lwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const GlobalWorkGrid& gwg,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  if (gwg.required_lwg_size().is_valid()) {
    return pick_required_lwg(graph, shader, gwg, args, resize_args);
  }
  const SDPAMode mode = mode_of(resize_args);
  if (mode == SDPAMode::LLM) {
    return pick_xy_square_lwg(graph, shader, gwg, args, resize_args);
  }
  return default_pick_lwg(graph, shader, gwg, args, resize_args);
}

GlobalWorkGrid pick_sdpa_softmax_gwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)shader;
  const SDPAMode mode = mode_of(resize_args);
  const ValueRef q = resize_args.at(0);
  // LLM reads H from axis -2, fused from axis -3 (handled by
  // compute_sdpa_dims).
  const int64_t num_q_heads = (mode == SDPAMode::LLM)
      ? graph->size_at<int64_t>(-2, q)
      : graph->size_at<int64_t>(-3, q);
  const int64_t seq_len = (mode == SDPAMode::LLM)
      ? graph->size_at<int64_t>(-3, q)
      : graph->size_at<int64_t>(-2, q);
  const int64_t B =
      (mode == SDPAMode::LLM) ? 1 : graph->size_at<int64_t>(-4, q);
  return GlobalWorkGrid(
      {1u,
       static_cast<uint32_t>(seq_len),
       static_cast<uint32_t>(num_q_heads * B)},
      kTiledWorkGrid,
      LocalWorkGroup(64u, 1u, 1u));
}

vkapi::ShaderInfo pick_sdpa_av_shader(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  const SDPAMode mode = mode_of(resize_args);
  if (mode == SDPAMode::LLM) {
    const ValueRef out = args.at(0).refs.at(0);
    const ValueRef v_cache = args.at(1).refs.at(1);
    const ValueRef q_projected = resize_args.at(0);
    const bool is_gemv = is_single_token(graph, q_projected);

    // Test-only knob (see SDPA.h): -1 auto, 0 forces per-query-head, 1 forces
    // the GQA-reuse shader.
    const ValueRef shader_override = resize_args.at(4);

    std::string shader_name = "sdpa_compute_out";
    if (is_gemv) {
      const int64_t num_q_heads = graph->size_at<int64_t>(-2, q_projected);
      const int64_t num_kv_heads = graph->size_at<int64_t>(-2, v_cache);
      if (resolve_use_gqa(graph, shader_override, num_q_heads, num_kv_heads)) {
        // Grouped-query attention: one workgroup computes all G = Hq / Hkv
        // query heads that share a KV head, loading each V texel once and
        // reusing it across the group. Cuts the dominant V-cache traffic ~Gx
        // for this bandwidth-bound kernel.
        shader_name += "_gqa_coop";
        // The _tile2 (head_dim output-tiled) variant amortizes the attn-weight
        // loads and shared-memory reduction over more outputs per workgroup. A
        // consistent win on Adreno (AV ~1.14-1.63x) but a regression on Mali at
        // common decode contexts (~0.67-0.86x, interleaved median), so it is
        // selected vendor-adaptively (tests can pin it via shader_override; see
        // resolve_use_tile2). pick_sdpa_av_gwg keys the x-dim
        // collapse off this same _tile2 suffix.
        if (resolve_use_tile2(graph, shader_override)) {
          shader_name += "_tile2";
        }
      } else {
        shader_name += "_coop";
      }
    } else {
      shader_name += "_tiled";
    }
    add_storage_type_suffix(shader_name, graph->storage_type_of(out));
    add_storage_type_suffix(shader_name, graph->storage_type_of(v_cache));
    add_dtype_suffix(shader_name, graph->dtype_of(out));
    return VK_KERNEL_FROM_STR(shader_name);
  } else {
    const ValueRef out = args.at(0).refs.at(0);
    const ValueRef v = args.at(1).refs.at(1);
    std::string shader_name = "fused_sdpa_av_tiled";
    add_storage_type_suffix(shader_name, graph->storage_type_of(out));
    add_storage_type_suffix(shader_name, graph->storage_type_of(v));
    add_dtype_suffix(shader_name, graph->dtype_of(out));
    return VK_KERNEL_FROM_STR(shader_name);
  }
}

GlobalWorkGrid pick_sdpa_av_gwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  const SDPAMode mode = mode_of(resize_args);
  const ValueRef q = resize_args.at(0);
  const ValueRef k = resize_args.at(1);
  const ValueRef input_pos_symint = resize_args.at(2);
  const SDPADims d = compute_sdpa_dims(*graph, q, k, input_pos_symint, mode);

  const uint32_t N4 = utils::div_up_4(static_cast<uint32_t>(d.D));
  const uint32_t M4 = utils::div_up_4(static_cast<uint32_t>(d.S));

  // The GQA-reuse AV coop shader assigns one workgroup per (d4, kv_h) and emits
  // all G query heads in the group, so the z-dim is the number of KV heads
  // rather than the number of Q heads. d.H is the Q-head count; recover the KV
  // count from the V cache (args read group: [attn_weights_softmax, v]).
  if (shader.kernel_name.find("_gqa_coop") != std::string::npos) {
    const ValueRef v = args.at(1).refs.at(1);
    const uint32_t num_kv_heads = graph->size_at<uint32_t>(-2, v);
    // The _tile2 variant has each workgroup own 2 head_dim texels, so its x-dim
    // collapses to div_up(D4, 2). The plain (TILE_N4 == 1) variant keeps x ==
    // D4.
    const uint32_t x_dim =
        shader.kernel_name.find("_tile2") != std::string::npos
        ? utils::div_up(N4, 2u)
        : N4;
    return GlobalWorkGrid(
        {x_dim, M4, static_cast<uint32_t>(num_kv_heads * d.B)},
        kTiledWorkGrid,
        LocalWorkGroup(1u, 64u, 1u));
  }

  const utils::uvec3 extents{N4, M4, static_cast<uint32_t>(d.H * d.B)};
  if (shader.kernel_name.find("_coop") != std::string::npos) {
    return GlobalWorkGrid(extents, kTiledWorkGrid, LocalWorkGroup(1u, 64u, 1u));
  }
  return GlobalWorkGrid(extents, kTiledWorkGrid);
}

LocalWorkGroup pick_sdpa_av_lwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const GlobalWorkGrid& gwg,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  if (gwg.required_lwg_size().is_valid()) {
    return pick_required_lwg(graph, shader, gwg, args, resize_args);
  }
  const SDPAMode mode = mode_of(resize_args);
  if (mode == SDPAMode::LLM) {
    const LocalWorkGroup lwg =
        pick_xy_square_lwg(graph, shader, gwg, args, resize_args);
    // On Adreno 830, the tiled buffer shader reads zeros from the V cache in
    // many workgroups shrunk below the recommended size to fit a small grid.
    const uint32_t nthreads =
        graph->context()->adapter_ptr()->recommended_lwg_nthreads();
    if (graph->device_is_adreno() &&
        graph->is_buffer_storage(args.at(0).refs.at(0)) &&
        lwg.nthreads() < nthreads) {
      return LocalWorkGroup(kSquareLwg, nthreads);
    }
    return lwg;
  }
  return default_pick_lwg(graph, shader, gwg, args, resize_args);
}

//
// Dispatch nodes
//

void add_sdpa_kv_cache_update_node(
    ComputeGraph& graph,
    const ValueRef input_pos_symint,
    const ValueRef projected,
    const ValueRef cache) {
  std::string kernel_name("sdpa_kv_cache_update");
  add_storage_type_suffix(kernel_name, graph.storage_type_of(cache));
  add_storage_type_suffix(kernel_name, graph.storage_type_of(projected));
  add_dtype_suffix(kernel_name, graph.dtype_of(projected));

  vkapi::ParamsBindList param_ubos = {
      graph.sizes_ubo(cache),
      graph.sizes_ubo(projected),
      graph.get_or_create_int_param_buffer(input_pos_symint)};

  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      VK_KERNEL_FROM_STR(kernel_name),
      kv_cache_update_gwg,
      default_pick_lwg,
      // Inputs and Outputs
      {{cache, vkapi::kWrite}, {projected, vkapi::kRead}},
      // Shader param buffers
      param_ubos,
      // Push Constants
      {},
      // Specialization Constants
      {},
      // Resize Args
      {input_pos_symint},
      // Resizing Logic
      nullptr));
}

// Unified QK node (attn_weights = scale * Q @ K^T [+ bias]).
// LLM: pass input_pos_symint (real symint), attn_mask = kDummyValueRef.
// FUSED: pass input_pos_symint = kDummyValueRef, attn_mask = valid ref or
//        kDummyValueRef to indicate no bias. scale_val is always passed as
//        a spec const; the LLM path computes it per head_dim and FUSED may
//        inherit from the caller-supplied scale.
void add_sdpa_compute_attn_weights_node(
    ComputeGraph& graph,
    const ValueRef q,
    const ValueRef k,
    const ValueRef input_pos_symint,
    const ValueRef attn_mask,
    const float scale_val,
    const ValueRef attn_weights,
    const SDPAMode mode) {
  vkapi::ParamsBindList param_ubos = {
      graph.sizes_ubo(q),
      graph.sizes_ubo(k),
  };
  std::vector<ValueRef> read_inputs = {q, k};

  if (mode == SDPAMode::LLM) {
    param_ubos.append(graph.get_or_create_int_param_buffer(input_pos_symint));
  } else if (is_valid(attn_mask)) {
    param_ubos.append(graph.sizes_ubo(attn_mask));
    read_inputs.push_back(attn_mask);
  }

  const ValueRef mode_ref = static_cast<ValueRef>(mode);

  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      pick_sdpa_qk_shader,
      pick_sdpa_qk_gwg,
      pick_sdpa_qk_lwg,
      // Inputs and Outputs
      {{attn_weights, vkapi::kWrite}, {read_inputs, vkapi::kRead}},
      // Shader param buffers
      param_ubos,
      // Push Constants
      {},
      // Specialization Constants
      {scale_val},
      // Resize Args: [q, k, input_pos_symint_or_dummy, mode]
      {q, k, input_pos_symint, mode_ref},
      // Resizing Logic
      resize_sdpa_attn_weights_node));
}

void add_sdpa_attn_weights_softmax_node(
    ComputeGraph& graph,
    const ValueRef attn_weights,
    const ValueRef q,
    const ValueRef k,
    const ValueRef input_pos_symint,
    const ValueRef attn_weights_softmax,
    const SDPAMode mode) {
  std::string shader_name;
  if (mode == SDPAMode::LLM) {
    shader_name = "sdpa_attn_weights_softmax";
    add_storage_type_suffix(
        shader_name, graph.storage_type_of(attn_weights_softmax));
    add_dtype_suffix(shader_name, graph.dtype_of(attn_weights_softmax));
  } else {
    shader_name = "fused_sdpa_softmax";
    add_storage_type_suffix(
        shader_name, graph.storage_type_of(attn_weights_softmax));
    add_dtype_suffix(shader_name, graph.dtype_of(attn_weights_softmax));
  }

  vkapi::ParamsBindList param_ubos;
  if (mode == SDPAMode::LLM) {
    param_ubos = {
        graph.sizes_ubo(q),
        graph.sizes_ubo(k),
        graph.get_or_create_int_param_buffer(input_pos_symint)};
  } else {
    param_ubos = {graph.sizes_ubo(q), graph.sizes_ubo(k)};
  }

  const ValueRef mode_ref = static_cast<ValueRef>(mode);

  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      VK_KERNEL_FROM_STR(shader_name),
      pick_sdpa_softmax_gwg,
      pick_required_lwg,
      // Inputs and Outputs
      {{attn_weights_softmax, vkapi::kWrite}, {attn_weights, vkapi::kRead}},
      // Shader param buffers
      param_ubos,
      // Push Constants
      {},
      // Specialization Constants
      {},
      // Resize Args: [q, k, input_pos_symint_or_dummy, mode]
      {q, k, input_pos_symint, mode_ref},
      // Resizing Logic
      resize_sdpa_attn_weights_softmax_node));
}

void add_sdpa_compute_out_node(
    ComputeGraph& graph,
    const ValueRef attn_weights_softmax,
    const ValueRef v,
    const ValueRef q,
    const ValueRef k,
    const ValueRef input_pos_symint,
    const ValueRef out,
    const SDPAMode mode,
    const ValueRef shader_override) {
  vkapi::ParamsBindList param_ubos;
  if (mode == SDPAMode::LLM) {
    param_ubos = {
        graph.sizes_ubo(q),
        graph.sizes_ubo(v),
        graph.get_or_create_int_param_buffer(input_pos_symint)};
  } else {
    param_ubos = {graph.sizes_ubo(q), graph.sizes_ubo(v)};
  }

  const ValueRef mode_ref = static_cast<ValueRef>(mode);

  // The GQA-reuse AV coop shader needs its group size G = Hq / Hkv as a
  // specialization constant. The shader declares spec consts [inv_scale (unused
  // in AV), group_size]; pass both positionally so group_size lands at the
  // right slot. Non-GQA AV shaders declare only inv_scale (or none), so the
  // trailing group_size entry is simply ignored there. The GQA gate is fixed at
  // build time (Hq/Hkv/capability don't change across decode steps), matching
  // pick_sdpa_av_shader.
  vkapi::SpecVarList spec_vars = {};
  if (mode == SDPAMode::LLM) {
    const int64_t num_q_heads = graph.size_at<int64_t>(-2, q);
    const int64_t num_kv_heads = graph.size_at<int64_t>(-2, v);
    if (resolve_use_gqa(&graph, shader_override, num_q_heads, num_kv_heads)) {
      const int32_t group_size =
          utils::safe_downcast<int32_t>(num_q_heads / num_kv_heads);
      spec_vars = {1.0f, group_size};
    }
  }

  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      pick_sdpa_av_shader,
      pick_sdpa_av_gwg,
      pick_sdpa_av_lwg,
      // Inputs and Outputs
      {{out, vkapi::kWrite}, {{attn_weights_softmax, v}, vkapi::kRead}},
      // Shader param buffers
      param_ubos,
      // Push Constants
      {},
      // Specialization Constants
      spec_vars,
      // Resize Args: [q, k, input_pos_symint_or_dummy, mode, shader_override]
      {q, k, input_pos_symint, mode_ref, shader_override},
      // Resizing Logic
      resize_sdpa_out_node));
}

//
// High level operator impl
//

void update_cache_impl(ComputeGraph& graph, const std::vector<ValueRef>& args) {
  int arg_idx = 0;
  const ValueRef value = args[arg_idx++];
  const ValueRef cache = args[arg_idx++];
  const ValueRef input_pos_symint = args[arg_idx++];
  const ValueRef out = args[arg_idx++];

  // Unused variables
  (void)out;

  VK_CHECK_COND(graph.size_at<int32_t>(-4, value) == 1);
  VK_CHECK_COND(graph.size_at<int32_t>(-4, cache) == 1);
  VK_CHECK_COND(
      graph.size_at<int32_t>(-1, value) == graph.size_at<int32_t>(-1, cache));
  VK_CHECK_COND(
      graph.size_at<int32_t>(-2, value) == graph.size_at<int32_t>(-2, cache));

  add_sdpa_kv_cache_update_node(graph, input_pos_symint, value, cache);
}

void sdpa_impl_with_shader_override(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args,
    const ValueRef shader_override) {
  int arg_idx = 0;
  const ValueRef q_projected = args[arg_idx++];
  const ValueRef k_cache = args[arg_idx++];
  const ValueRef v_cache = args[arg_idx++];
  const ValueRef input_pos_symint = args[arg_idx++];
  const ValueRef attn_mask = args[arg_idx++];
  const ValueRef dropout_p = args[arg_idx++];
  const ValueRef is_causal = args[arg_idx++];
  const ValueRef scale = args[arg_idx++];

  // Output tensors
  const ValueRef out = args[arg_idx++];

  // Batches must be 1
  VK_CHECK_COND(graph.size_at<int32_t>(-4, q_projected) == 1);
  VK_CHECK_COND(graph.size_at<int32_t>(-4, k_cache) == 1);
  VK_CHECK_COND(graph.size_at<int32_t>(-4, v_cache) == 1);
  // k and v projected must have the same shape
  VK_CHECK_COND(graph.sizes_of(k_cache) == graph.sizes_of(v_cache));
  // head dim must match between tensors
  VK_CHECK_COND(
      graph.size_at<int32_t>(-1, q_projected) ==
      graph.size_at<int32_t>(-1, k_cache));
  // All tensors must have the packed dim be the width (head) dimension
  VK_CHECK_COND(graph.packed_dim_of(q_projected) == WHCN::kWidthDim);
  VK_CHECK_COND(graph.packed_dim_of(k_cache) == WHCN::kWidthDim);
  VK_CHECK_COND(graph.packed_dim_of(v_cache) == WHCN::kWidthDim);
  // Some variables are not supported yet
  VK_CHECK_COND(
      graph.val_is_none(dropout_p) ||
      graph.extract_scalar<double>(dropout_p) == 0);
  // is_causal is assumed to be true in the current implementation.
  VK_CHECK_COND(
      graph.val_is_none(is_causal) || graph.extract_scalar<bool>(is_causal));
  VK_CHECK_COND(graph.val_is_none(attn_mask));

  const int64_t num_q_heads = graph.size_at<int64_t>(-2, q_projected);
  int64_t max_seq_len = graph.size_at<int64_t>(-3, q_projected);
  const int64_t max_context_len = graph.size_at<int32_t>(-3, k_cache);

  const utils::StorageType attn_weights_storage =
      graph.storage_type_of(q_projected);

  // The attn_weights S and context dims are padded up to a multiple of 4 to
  // match resize_sdpa_attn_weights_node(), which virtual_resizes to
  // align_up_4(seq_len)/align_up_4(context_len). The alignment originates from
  // an Adreno 750 (Samsung S24) correctness workaround (D86226134 / PR #15578).
  // With buffer-backed attn_weights the SDPA shaders index each head at a
  // per-head stride of align_up_4(S) * div_up_4(context) texels, so the
  // allocation must reserve that padded extent — otherwise heads past the first
  // few read/write out of bounds. The texture path is immune: it addresses each
  // head as an image layer rather than via a linear stride.
  const int64_t padded_context_len = utils::align_up_4(max_context_len);

  // If using buffer storage for attn weights, ensure the buffer numel limit is
  // not exceeded by the PADDED allocation. Checking the raw (unpadded) sizes is
  // insufficient: padding can push the actual allocation past the limit even
  // when the raw size fits — e.g. max_seq_len=2047 pads to 2048, so
  // 32*2048*2048 lands exactly on maxStorageBufferRange/4 and the shaders index
  // out of bounds, corrupting attention output.
  if (attn_weights_storage == utils::kBuffer) {
    const int64_t max_buffer_numel = graph.max_buffer_numel();
    if (num_q_heads * utils::align_up_4(max_seq_len) * padded_context_len >=
        max_buffer_numel) {
      // Largest max_seq_len whose padded allocation stays under the limit.
      max_seq_len = max_buffer_numel / (num_q_heads * padded_context_len);
      // Round down to a multiple of 4 (so align_up_4 is a no-op below) and keep
      // the allocation strictly below the limit.
      if (max_seq_len % 4 != 0) {
        max_seq_len = (max_seq_len / 4) * 4;
      } else {
        max_seq_len -= 4;
      }
    }
  }

  std::vector<int64_t> attn_weight_full_sizes = {
      1, // batch
      num_q_heads,
      utils::align_up_4(max_seq_len),
      padded_context_len};

  TmpTensor attn_weights(
      &graph,
      attn_weight_full_sizes,
      graph.dtype_of(q_projected),
      attn_weights_storage,
      utils::kWidthPacked);

  TmpTensor attn_weights_softmax(
      &graph,
      attn_weight_full_sizes,
      graph.dtype_of(q_projected),
      attn_weights_storage,
      utils::kWidthPacked);

  const int32_t head_dim_size = graph.size_at<int32_t>(-1, q_projected);
  const float scale_val = graph.val_is_none(scale)
      ? 1.0f / std::sqrt(static_cast<float>(head_dim_size))
      : graph.extract_scalar<float>(scale);

  add_sdpa_compute_attn_weights_node(
      graph,
      q_projected,
      k_cache,
      input_pos_symint,
      /*attn_mask=*/kDummyValueRef,
      scale_val,
      attn_weights,
      SDPAMode::LLM);

  add_sdpa_attn_weights_softmax_node(
      graph,
      attn_weights,
      q_projected,
      k_cache,
      input_pos_symint,
      attn_weights_softmax,
      SDPAMode::LLM);

  add_sdpa_compute_out_node(
      graph,
      attn_weights_softmax,
      v_cache,
      q_projected,
      /*k=*/kDummyValueRef,
      input_pos_symint,
      out,
      SDPAMode::LLM,
      shader_override);
}

void sdpa_impl(ComputeGraph& graph, const std::vector<ValueRef>& args) {
  sdpa_impl_with_shader_override(graph, args, kDummyValueRef);
}

void sdpa_with_kv_cache_impl(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args) {
  int arg_idx = 0;
  const ValueRef q_projected = args[arg_idx++];
  const ValueRef k_projected = args[arg_idx++];
  const ValueRef v_projected = args[arg_idx++];
  const ValueRef k_cache_data = args[arg_idx++];
  const ValueRef v_cache_data = args[arg_idx++];
  const ValueRef input_pos_symint = args[arg_idx++];
  const ValueRef sequence_len = args[arg_idx++];
  const ValueRef attn_mask = args[arg_idx++];
  const ValueRef dropout_p = args[arg_idx++];
  const ValueRef is_causal = args[arg_idx++];
  const ValueRef scale = args[arg_idx++];

  // Output tensors
  const ValueRef out = args[arg_idx];

  (void)sequence_len;

  utils::StorageType cache_storage = graph.storage_type_of(q_projected);
  const ValueRef k_cache = prepack_standard(
      graph,
      k_cache_data,
      cache_storage,
      utils::kWidthPacked,
      /*passthrough=*/true);
  const ValueRef v_cache = prepack_standard(
      graph,
      v_cache_data,
      cache_storage,
      utils::kWidthPacked,
      /*passthrough=*/true);

  update_cache_impl(graph, {k_projected, k_cache, input_pos_symint, -1});
  update_cache_impl(graph, {v_projected, v_cache, input_pos_symint, -1});

  sdpa_impl(
      graph,
      {q_projected,
       k_cache,
       v_cache,
       input_pos_symint,
       attn_mask,
       dropout_p,
       is_causal,
       scale,
       out});
}

// Reads a step of update_and_attend from its positions and admits it into the
// off-graph cache, on the host, on every execute. resize_args layout: [q,
// position, input_pos_symint, layer_id].
void admit_kv_cache_step(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)args;
  const int32_t n = graph->size_at<int32_t>(-2, resize_args.at(0));
  const ValueRef position = resize_args.at(1);
  const int32_t layer = graph->extract_scalar<int32_t>(resize_args.at(3));
  VK_CHECK_COND(
      graph->numel_of(position) == n,
      "update_and_attend: expected one position per query token");
  // A position input bound to external memory has no staging buffer for the
  // host to read, or one the backend does not fill.
  const StagingPtr staging = graph->get_staging(graph->staging_of(position));
  std::vector<int64_t> positions(n);
  switch (staging->dtype()) {
    case vkapi::kInt:
      staging->cast_and_copy_to<int32_t>(positions.data(), n);
      break;
    case vkapi::kLong:
      staging->cast_and_copy_to<int64_t>(positions.data(), n);
      break;
    default:
      VK_THROW("update_and_attend: positions must be int32 or int64");
  }
  for (int32_t i = 0; i < n; ++i) {
    VK_CHECK_COND(
        positions[i] == positions[0] + i,
        "update_and_attend: the positions of a step must be consecutive");
  }
  VK_CHECK_COND(
      positions[0] >= 0 &&
          positions[0] <= std::numeric_limits<int32_t>::max() - n,
      "update_and_attend: position ",
      positions[0],
      " is out of range");
  const int32_t start = static_cast<int32_t>(positions[0]);
  VK_CHECK_COND(
      graph->kv_cache()->admit(layer, start, n),
      "update_and_attend: ",
      n,
      " tokens at position ",
      start,
      " are not the next step of layer ",
      layer,
      "'s KV cache, or do not fit it");
  graph->set_symint(resize_args.at(2), start);
}

// kvcache::update_and_attend over the off-graph cache bound to the graph. q, k,
// v and out are [B, H, S, D], while the pools and the LLM-mode shaders index
// [B, S, H, D], so each crosses through a head/sequence permute.
void update_and_attend_impl(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args) {
  int arg_idx = 0;
  const ValueRef q = args[arg_idx++];
  const ValueRef k = args[arg_idx++];
  const ValueRef v = args[arg_idx++];
  const ValueRef position = args[arg_idx++];
  const ValueRef layer_id = args[arg_idx++];
  const ValueRef scale = args[arg_idx++];
  // out already carries out_dtype.
  const ValueRef out_dtype = args[arg_idx++];
  const ValueRef out = args[arg_idx++];
  (void)out_dtype;

  VulkanCache* cache = graph.kv_cache();
  VK_CHECK_COND(
      cache != nullptr, "update_and_attend: no KV cache is bound to the graph");
  const int layer = graph.extract_scalar<int32_t>(layer_id);
  VK_CHECK_COND(
      layer >= 0 && layer < cache->num_layers(),
      "update_and_attend: layer ",
      layer,
      " is outside the KV cache's ",
      cache->num_layers(),
      " layers");
  for (const ValueRef t : {q, k, v, out}) {
    VK_CHECK_COND(
        graph.storage_type_of(t) == utils::kBuffer,
        "update_and_attend: q, k, v and out must be buffer tensors");
  }
  VK_CHECK_COND(
      graph.dtype_of(out) == graph.dtype_of(q),
      "update_and_attend: out_dtype must match the query's dtype");

  const std::vector<int64_t> pool_sizes = cache->pool_sizes(layer);
  const ValueRef k_cache = graph.add_tensor(
      pool_sizes,
      cache->pool_dtype(),
      utils::kWidthPacked,
      cache->k_buffer(layer));
  const ValueRef v_cache = graph.add_tensor(
      pool_sizes,
      cache->pool_dtype(),
      utils::kWidthPacked,
      cache->v_buffer(layer));
  VK_CHECK_COND(
      graph.dtype_of(k_cache) == graph.dtype_of(k) &&
          graph.dtype_of(v_cache) == graph.dtype_of(v),
      "update_and_attend: the KV cache stores a dtype other than k and v's");

  // Admit the step before any node below sizes itself from its start.
  const ValueRef input_pos_symint = graph.add_symint(0);
  graph.execute_nodes().emplace_back(new ExecuteNode(
      admit_kv_cache_step,
      {q, position, input_pos_symint, layer_id},
      {},
      "update_and_attend_admit",
      /*has_data_dependent_shape=*/true));
  graph.set_has_data_dependent_shapes();

  const ValueRef swap_hs = graph.add_scalar_list<int64_t>({0, 2, 1, 3});
  auto bshd_sizes = [&graph](const ValueRef t) {
    std::vector<int64_t> sizes = graph.sizes_of(t);
    std::swap(sizes.at(1), sizes.at(2));
    return sizes;
  };
  TmpTensor q_bshd(
      &graph,
      bshd_sizes(q),
      graph.dtype_of(q),
      utils::kBuffer,
      utils::kWidthPacked);
  TmpTensor k_bshd(
      &graph,
      bshd_sizes(k),
      graph.dtype_of(k),
      utils::kBuffer,
      utils::kWidthPacked);
  TmpTensor v_bshd(
      &graph,
      bshd_sizes(v),
      graph.dtype_of(v),
      utils::kBuffer,
      utils::kWidthPacked);
  TmpTensor out_bshd(
      &graph,
      bshd_sizes(out),
      graph.dtype_of(out),
      utils::kBuffer,
      utils::kWidthPacked);

  add_permute_node(graph, q, swap_hs, q_bshd);
  add_permute_node(graph, k, swap_hs, k_bshd);
  add_permute_node(graph, v, swap_hs, v_bshd);

  update_cache_impl(graph, {k_bshd, k_cache, input_pos_symint, kDummyValueRef});
  update_cache_impl(graph, {v_bshd, v_cache, input_pos_symint, kDummyValueRef});

  sdpa_impl(
      graph,
      {q_bshd,
       k_cache,
       v_cache,
       input_pos_symint,
       /*attn_mask=*/kDummyValueRef,
       /*dropout_p=*/kDummyValueRef,
       /*is_causal=*/kDummyValueRef,
       scale,
       out_bshd});

  add_permute_node(graph, out_bshd, swap_hs, out);
}

void compute_attn_weight_with_kv_cache_impl(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args) {
  int arg_idx = 0;
  const ValueRef q_projected = args[arg_idx++];
  const ValueRef k_projected = args[arg_idx++];
  const ValueRef v_projected = args[arg_idx++];
  const ValueRef k_cache_data = args[arg_idx++];
  const ValueRef v_cache_data = args[arg_idx++];
  const ValueRef input_pos_symint = args[arg_idx++];
  const ValueRef sequence_len = args[arg_idx++];
  const ValueRef attn_mask = args[arg_idx++];
  (void)attn_mask;
  const ValueRef dropout_p = args[arg_idx++];
  (void)dropout_p;
  const ValueRef is_causal = args[arg_idx++];
  (void)is_causal;
  const ValueRef scale = args[arg_idx++];

  // Output tensors
  const ValueRef out = args[arg_idx++];

  (void)sequence_len;

  const utils::StorageType cache_storage = graph.storage_type_of(q_projected);
  const ValueRef k_cache = prepack_standard(
      graph,
      k_cache_data,
      cache_storage,
      utils::kWidthPacked,
      /*passthrough=*/true);
  const ValueRef v_cache = prepack_standard(
      graph,
      v_cache_data,
      cache_storage,
      utils::kWidthPacked,
      /*passthrough=*/true);

  update_cache_impl(graph, {k_projected, k_cache, input_pos_symint, -1});
  update_cache_impl(graph, {v_projected, v_cache, input_pos_symint, -1});

  const int32_t head_dim_size = graph.size_at<int32_t>(-1, q_projected);
  const float scale_val = graph.val_is_none(scale)
      ? 1.0f / std::sqrt(static_cast<float>(head_dim_size))
      : graph.extract_scalar<float>(scale);

  add_sdpa_compute_attn_weights_node(
      graph,
      q_projected,
      k_cache,
      input_pos_symint,
      /*attn_mask=*/kDummyValueRef,
      scale_val,
      out,
      SDPAMode::LLM);
}

//
// Fused SDPA entry point (et_vk.sdpa.default).
//
// Accepts pre-reshaped [B, H, S, D] tensors (DSHB) plus optional additive
// attn_mask and optional scale scalar. No KV cache; this is the general SDPA
// fused op used by non-LLM models.
//
void fused_sdpa_impl(ComputeGraph& graph, const std::vector<ValueRef>& args) {
  int arg_idx = 0;
  const ValueRef q = args[arg_idx++];
  const ValueRef k = args[arg_idx++];
  const ValueRef v = args[arg_idx++];
  const ValueRef attn_mask = args[arg_idx++];
  const ValueRef scale_ref = args[arg_idx++];
  const ValueRef out = args[arg_idx];

  // Validate inputs
  VK_CHECK_COND(graph.dim_of(q) == 4);
  VK_CHECK_COND(graph.dim_of(k) == 4);
  VK_CHECK_COND(graph.dim_of(v) == 4);
  // Head dim must match between Q and K
  VK_CHECK_COND(graph.size_at<int32_t>(-1, q) == graph.size_at<int32_t>(-1, k));
  // K and V must have same sequence length
  VK_CHECK_COND(graph.size_at<int32_t>(-2, k) == graph.size_at<int32_t>(-2, v));
  // All tensors must be width-packed
  VK_CHECK_COND(graph.packed_dim_of(q) == WHCN::kWidthDim);
  VK_CHECK_COND(graph.packed_dim_of(k) == WHCN::kWidthDim);
  VK_CHECK_COND(graph.packed_dim_of(v) == WHCN::kWidthDim);
  // The buffer shaders index every tensor as contiguous rows.
  for (const ValueRef t : {q, k, v, attn_mask, out}) {
    VK_CHECK_COND(
        graph.val_is_none(t) || !graph.val_is_tensor(t) ||
            !graph.is_buffer_storage(t) || graph.is_contiguous_buffer_tensor(t),
        "fused SDPA requires contiguous buffer tensors");
  }
  // The QK shader binds the mask and attention weights in the query's storage,
  // and the attention weights take the output's.
  for (const ValueRef t : {attn_mask, out}) {
    VK_CHECK_COND(
        graph.val_is_none(t) ||
            graph.storage_type_of(t) == graph.storage_type_of(q),
        "fused SDPA requires the attn_mask and output in the query's storage");
  }
  // Buffer shaders read the mask in the query's dtype; texture shaders sample
  // it as floats.
  VK_CHECK_COND(
      graph.val_is_none(attn_mask) ||
          (graph.is_buffer_storage(q)
               ? graph.dtype_of(attn_mask) == graph.dtype_of(q)
               : graph.dtype_of(attn_mask) == vkapi::kFloat ||
                   graph.dtype_of(attn_mask) == vkapi::kHalf),
      "fused SDPA requires an attn_mask of the query's dtype, or a float one "
      "in textures");

  // Compute scale
  const int32_t head_dim = graph.size_at<int32_t>(-1, q);
  float scale_val;
  if (graph.val_is_none(scale_ref)) {
    scale_val = 1.0f / std::sqrt(static_cast<float>(head_dim));
  } else {
    scale_val = graph.extract_scalar<float>(scale_ref);
  }

  // Resolve attn_mask: a None value is normalized to kDummyValueRef so the
  // unified helpers can branch with a single `is_valid()` check.
  const ValueRef attn_mask_ref =
      graph.val_is_none(attn_mask) ? kDummyValueRef : attn_mask;

  // Get dimensions for intermediate allocation
  const int64_t B = graph.size_at<int64_t>(-4, q);
  const int64_t H = graph.size_at<int64_t>(-3, q);
  const int64_t S = graph.size_at<int64_t>(-2, q);
  const int64_t L = graph.size_at<int64_t>(-2, k);

  bool use_d8 = !graph.graphconfig().expect_dynamic_shapes &&
      graph.val_is_none(attn_mask) && L > 0 && L <= 256;
  for (const ValueRef t : {q, k, v, out}) {
    use_d8 = use_d8 && graph.storage_type_of(t) == utils::kTexture3D &&
        graph.dtype_of(t) == vkapi::kHalf &&
        graph.packed_dim_of(t) == WHCN::kWidthDim &&
        graph.size_at<int64_t>(-4, t) == B &&
        graph.size_at<int64_t>(-3, t) == H &&
        graph.size_at<int64_t>(-1, t) == 8;
  }
  if (use_d8) {
    graph.execute_nodes().emplace_back(new DynamicDispatchNode(
        graph,
        VK_KERNEL_FROM_STR("fused_sdpa_d8"),
        [](ComputeGraph* g,
           const vkapi::ShaderInfo&,
           const std::vector<ArgGroup>&,
           const std::vector<ValueRef>& refs) {
          VK_CHECK_COND(
              g->size_at<int64_t>(-2, refs.at(1)) > 0 &&
              g->size_at<int64_t>(-2, refs.at(1)) <= 256);
          return GlobalWorkGrid(
              {g->size_at<uint32_t>(-2, refs.at(0)),
               1u,
               g->size_at<uint32_t>(-4, refs.at(0)) *
                   g->size_at<uint32_t>(-3, refs.at(0))},
              kExplicitWorkGrid,
              LocalWorkGroup(64u, 1u, 1u));
        },
        pick_required_lwg,
        {{out, vkapi::kWrite}, {{q, k, v}, vkapi::kRead}},
        {graph.sizes_ubo(q), graph.sizes_ubo(k)},
        {},
        {scale_val},
        {q, k},
        resize_sdpa_out_node));
    return;
  }

  std::vector<int64_t> attn_weight_sizes = {B, H, S, L};

  // attn_weights and attn_weights_softmax follow the output's storage so the
  // entire fused SDPA pipeline uses a uniform storage type. attn_weights stays
  // in fp32 for numerical stability of the Q@K^T accumulation.
  const utils::StorageType attn_storage = graph.storage_type_of(out);
  if (attn_storage == utils::kBuffer) {
    // max_buffer_numel() is maxStorageBufferRange, a byte limit, and buffer
    // rows are padded to whole texels.
    VK_CHECK_COND(
        B * H * S * static_cast<int64_t>(utils::align_up_4(L)) *
                static_cast<int64_t>(sizeof(float)) <=
            graph.max_buffer_numel(),
        "fused SDPA attention weights exceed the device's storage buffer "
        "range");
  }

  TmpTensor attn_weights(
      &graph,
      attn_weight_sizes,
      vkapi::ScalarType::Float,
      attn_storage,
      utils::kWidthPacked);

  TmpTensor attn_weights_softmax(
      &graph,
      attn_weight_sizes,
      graph.dtype_of(q),
      attn_storage,
      utils::kWidthPacked);

  // Phase 1: Q @ K^T with fp32 accumulation, apply scale and optional bias
  add_sdpa_compute_attn_weights_node(
      graph,
      q,
      k,
      /*input_pos_symint=*/kDummyValueRef,
      attn_mask_ref,
      scale_val,
      attn_weights,
      SDPAMode::FUSED);

  // Phase 2: Softmax in fp32, output in input dtype
  add_sdpa_attn_weights_softmax_node(
      graph,
      attn_weights,
      q,
      k,
      /*input_pos_symint=*/kDummyValueRef,
      attn_weights_softmax,
      SDPAMode::FUSED);

  // Phase 3: attn_weights_softmax @ V
  add_sdpa_compute_out_node(
      graph,
      attn_weights_softmax,
      v,
      q,
      k,
      /*input_pos_symint=*/kDummyValueRef,
      out,
      SDPAMode::FUSED);
}

REGISTER_OPERATORS {
  VK_REGISTER_OP(sdpa_with_kv_cache.default, sdpa_with_kv_cache_impl);
  VK_REGISTER_OP(update_cache.default, update_cache_impl);
  VK_REGISTER_OP(llama.custom_sdpa.default, sdpa_impl);
  VK_REGISTER_OP(
      testing.compute_attn_weight_with_kv_cache.default,
      compute_attn_weight_with_kv_cache_impl);
  VK_REGISTER_OP(et_vk.sdpa.default, fused_sdpa_impl);
  VK_REGISTER_OP(kvcache.update_and_attend.default, update_and_attend_impl);
}

} // namespace vkcompute

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/vulkan/runtime/graph/ops/impl/SdpaCoopmat.h>

#include <executorch/backends/vulkan/runtime/graph/ops/DynamicDispatchNode.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Common.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/linear/qw/wmma/WmmaLinear.h>

#include <string>

namespace vkcompute {

namespace {

constexpr uint32_t kSdpaVendorIdAmd = 0x1002;
// VK_DRIVER_ID_MESA_RADV
constexpr uint32_t kSdpaDriverIdMesaRadv = 3;

// One shader variant of sdpa_coopmat_prefill.yaml.
struct Variant {
  const char* name;
  uint32_t head_dim;
  uint32_t tile_m;
  uint32_t tile_n;
  uint32_t subgroup_size;
};

constexpr Variant kVariants[] = {
    {"d64_t32x32s32", 64, 32, 32, 32},
    {"d128_t16x64s32", 128, 16, 64, 32},
};

// The context capacity of the packed copies is a multiple of the largest
// tile_n, so that the last block of a context never ends past them.
constexpr int32_t kContextAlign = 64;

const Variant* variant_for(ComputeGraph* graph, const ValueRef q) {
  const uint32_t head_dim = graph->size_at<uint32_t>(-1, q);
  for (const Variant& v : kVariants) {
    if (v.head_dim == head_dim) {
      return &v;
    }
  }
  return nullptr;
}

// AMD on RADV with 16x16x16 fp16 cooperative matrices accumulating in fp32.
// Keyed by vendor, driver and properties, like the linear families
// (CoopmatFamily.h).
bool device_supported(ComputeGraph* graph, const uint32_t subgroup_size) {
  const CoopmatDeviceKey device = coopmat_device_key(graph);
  if (device.vendor_id != kSdpaVendorIdAmd ||
      device.driver_id != kSdpaDriverIdMesaRadv || !device.coopmat ||
      !device.vulkan_memory_model || !device.full_subgroups ||
      !device.subgroup_size_control || !device.compute_required_subgroup_size ||
      subgroup_size < device.min_subgroup_size ||
      subgroup_size > device.max_subgroup_size) {
    return false;
  }
  for (const CoopmatShape& s : device.coopmat_shapes) {
    if (s.m == 16 && s.n == 16 && s.k == 16 &&
        s.ab == CoopmatComponentType::kFp16 &&
        s.result == CoopmatComponentType::kFp32) {
      return true;
    }
  }
  return false;
}

// Resize args of both nodes: [q, input_pos_symint].

vkapi::ShaderInfo pick_prefill_shader(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)args;
  const Variant* v = variant_for(graph, resize_args.at(0));
  return VK_KERNEL_FROM_STR(
      std::string("sdpa_coopmat_prefill_") + v->name + "_buffer_half");
}

// One workgroup (a subgroup) per WG_TILE_M rows of a query head.
GlobalWorkGrid pick_prefill_gwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)shader;
  (void)args;
  const ValueRef q = resize_args.at(0);
  const Variant* v = variant_for(graph, q);
  const LocalWorkGroup lwg(v->subgroup_size, 1u, 1u);
  if (!sdpa_coopmat_serves_step(graph, q)) {
    return GlobalWorkGrid({0u, 0u, 0u}, kTiledWorkGrid, lwg);
  }
  return GlobalWorkGrid(
      {v->subgroup_size,
       utils::div_up(graph->size_at<uint32_t>(-3, q), v->tile_m),
       graph->size_at<uint32_t>(-2, q)},
      kTiledWorkGrid,
      lwg);
}

// One invocation per 4 x 4 block of (context, head_dim). The context is rounded
// up to whole blocks of the prefill kernel; the shader zeroes the excess.
GlobalWorkGrid pick_pack_gwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)shader;
  const ValueRef q = resize_args.at(0);
  const LocalWorkGroup lwg(8u, 8u, 1u);
  if (!sdpa_coopmat_serves_step(graph, q)) {
    return GlobalWorkGrid({0u, 0u, 0u}, kTiledWorkGrid, lwg);
  }
  const uint32_t tile_n = variant_for(graph, q)->tile_n;
  const ValueRef v_cache = args.at(1).refs.at(1);
  const uint32_t context_len = graph->size_at<uint32_t>(-3, q) +
      static_cast<uint32_t>(graph->read_symint(resize_args.at(1)));
  return GlobalWorkGrid(
      {utils::div_up(context_len, tile_n) * tile_n / 4u,
       graph->size_at<uint32_t>(-1, v_cache) / 4u,
       graph->size_at<uint32_t>(-2, v_cache)},
      kTiledWorkGrid,
      lwg);
}

void resize_prefill_node(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  graph->virtual_resize(
      args.at(0).refs.at(0), graph->sizes_of(resize_args.at(0)));
}

} // namespace

bool sdpa_coopmat_supported(
    ComputeGraph& graph,
    const ValueRef q,
    const ValueRef k_cache,
    const ValueRef v_cache,
    const ValueRef input_pos_symint,
    const ValueRef out) {
  const Variant* variant = variant_for(&graph, q);
  if (variant == nullptr || !is_valid(input_pos_symint) ||
      !device_supported(&graph, variant->subgroup_size)) {
    return false;
  }
  for (const ValueRef t : {q, k_cache, v_cache, out}) {
    if (graph.dtype_of(t) != vkapi::kHalf ||
        !graph.is_contiguous_buffer_tensor(t)) {
      return false;
    }
  }
  return graph.size_at<int64_t>(-2, q) % graph.size_at<int64_t>(-2, k_cache) ==
      0;
}

bool sdpa_coopmat_serves_step(ComputeGraph* graph, const ValueRef q) {
  const Variant* v = variant_for(graph, q);
  return v != nullptr && graph->size_at<uint32_t>(-3, q) >= v->tile_m;
}

void add_sdpa_coopmat_nodes(
    ComputeGraph& graph,
    const ValueRef q,
    const ValueRef k_cache,
    const ValueRef v_cache,
    const ValueRef input_pos_symint,
    const float scale_val,
    const ValueRef out) {
  const int32_t head_dim = graph.size_at<int32_t>(-1, q);
  const int32_t num_q_heads = graph.size_at<int32_t>(-2, q);
  const int32_t num_kv_heads = graph.size_at<int32_t>(-2, k_cache);
  const int32_t context_capacity =
      utils::div_up(graph.size_at<int32_t>(-3, k_cache), kContextAlign) *
      kContextAlign;

  const std::vector<int64_t> packed_sizes = {
      1, num_kv_heads, head_dim, context_capacity};
  TmpTensor packed_k(
      &graph, packed_sizes, vkapi::kHalf, utils::kBuffer, utils::kWidthPacked);
  TmpTensor packed_v(
      &graph, packed_sizes, vkapi::kHalf, utils::kBuffer, utils::kWidthPacked);
  const ValueRef kt = packed_k;
  const ValueRef vt = packed_v;

  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      VK_KERNEL_FROM_STR("sdpa_coopmat_pack_kv_buffer_half"),
      pick_pack_gwg,
      pick_required_lwg,
      // Inputs and Outputs
      {{{kt, vt}, vkapi::kWrite}, {{k_cache, v_cache}, vkapi::kRead}},
      // Shader param buffers
      {graph.sizes_ubo(q),
       graph.sizes_ubo(v_cache),
       graph.get_or_create_int_param_buffer(input_pos_symint)},
      // Push Constants
      {},
      // Specialization Constants
      {context_capacity},
      // Resize Args
      {q, input_pos_symint},
      // Resizing Logic
      nullptr));

  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      pick_prefill_shader,
      pick_prefill_gwg,
      pick_required_lwg,
      // Inputs and Outputs
      {{out, vkapi::kWrite}, {{q, kt, vt}, vkapi::kRead}},
      // Shader param buffers
      {graph.sizes_ubo(q),
       graph.sizes_ubo(k_cache),
       graph.get_or_create_int_param_buffer(input_pos_symint)},
      // Push Constants
      {},
      // Specialization Constants
      {scale_val, num_q_heads * head_dim, context_capacity},
      // Resize Args
      {q, input_pos_symint},
      // Resizing Logic
      resize_prefill_node));
}

} // namespace vkcompute

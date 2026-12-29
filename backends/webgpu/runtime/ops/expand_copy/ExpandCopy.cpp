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
#include <executorch/backends/webgpu/runtime/ops/TensorMeta.h>
#include <executorch/backends/webgpu/runtime/ops/expand_copy/expand_copy_wgsl.h>

#include <webgpu/webgpu.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

// The target sizes: an IntList, or a ValueList when they hold SymInts (read
// live).
std::vector<int64_t> target_sizes(const WebGPUGraph& g, int size_id) {
  if (g.get_value_type(size_id) == WebGPUGraph::ValueType::IntList) {
    return g.get_int_list(size_id);
  }
  std::vector<int64_t> sizes;
  for (int id : g.get_value_list(size_id)) {
    sizes.push_back(
        g.get_value_type(id) == WebGPUGraph::ValueType::SymInt
            ? static_cast<int64_t>(g.read_symint(id))
            : g.get_int(id));
  }
  return sizes;
}

// Expanded dims of `in_dims` (right-aligned) to `sizes`, where -1 keeps the
// input dim; mirrors torch.Tensor.expand. Returns false (with `why`) when the
// sizes do not expand the input.
bool try_expanded_dims(
    const std::vector<int64_t>& in_dims,
    const std::vector<int64_t>& sizes,
    std::vector<int64_t>& out,
    const char*& why) {
  if (sizes.size() < in_dims.size()) {
    why = "target rank below input";
    return false;
  }
  const size_t offset = sizes.size() - in_dims.size();
  out.assign(sizes.size(), 0);
  for (size_t d = 0; d < sizes.size(); d++) {
    int64_t s = sizes[d];
    if (d < offset) {
      if (s < 0) {
        why = "-1 for a new leading dim";
        return false;
      }
    } else {
      const int64_t in_d = in_dims[d - offset];
      if (s == -1) {
        s = in_d;
      } else if (in_d != 1 && in_d != s) {
        why = "input dim is neither 1 nor the target";
        return false;
      }
    }
    out[d] = s;
  }
  return true;
}

std::vector<int64_t> expanded_dims(
    const std::vector<int64_t>& in_dims,
    const std::vector<int64_t>& sizes) {
  std::vector<int64_t> out;
  const char* why = "";
  if (!try_expanded_dims(in_dims, sizes, out, why)) {
    throw std::runtime_error(std::string("WebGPU expand_copy: ") + why);
  }
  return out;
}

struct ExpandResize {
  int in_id;
  int out_id;
  int size_id;
  size_t dispatch_idx;
  uint32_t wg_size;
  bool is_bool;
  WGPUBuffer out_meta_buf;
  WGPUBuffer in_meta_buf;
};

uint32_t expand_threads(const TensorMeta& out_meta, bool is_bool) {
  return is_bool ? (out_meta.numel + 3u) / 4u : out_meta.numel;
}

void apply_expand_dims(
    WebGPUGraph& g,
    const ExpandResize& r,
    const std::vector<int64_t>& od) {
  g.set_cur_dims(r.out_id, od);
  WebGPUTensor out_live;
  out_live.dims = od;
  WebGPUTensor in_live;
  in_live.dims = g.cur_dims(r.in_id);
  TensorMeta out_meta;
  TensorMeta in_meta;
  fill_tensor_meta(out_live, &out_meta);
  fill_tensor_meta_broadcast(in_live, out_meta.ndim, &in_meta);
  g.write_params(r.out_meta_buf, 0, &out_meta, sizeof(TensorMeta));
  g.write_params(r.in_meta_buf, 0, &in_meta, sizeof(TensorMeta));
  const utils::WgCount wgc = utils::compute_2d_workgroup_count(
      g.device(),
      expand_threads(out_meta, r.is_bool),
      r.wg_size,
      "expand_copy(resize)");
  g.dispatch_at(r.dispatch_idx).workgroup_count_x = wgc.x;
  g.dispatch_at(r.dispatch_idx).workgroup_count_y = wgc.y;
}

void resize_expand(WebGPUGraph& g, const ExpandResize& r) {
  apply_expand_dims(
      g, r, expanded_dims(g.cur_dims(r.in_id), target_sizes(g, r.size_id)));
}

// SymInt hooks run before tensor hooks, so a dynamic input may still hold its
// previous dims here; skip then, and its own resize re-runs resize_expand.
void resize_expand_on_symint(WebGPUGraph& g, const ExpandResize& r) {
  std::vector<int64_t> od;
  const char* why = "";
  if (try_expanded_dims(
          g.cur_dims(r.in_id), target_sizes(g, r.size_id), od, why)) {
    apply_expand_dims(g, r, od);
  }
}

// out coord -> in coord; size-1 in-dims broadcast via clamp (mirrors mul).
// args: [self, size, implicit, out]. 4-byte (fp32 / int32) and byte-packed
// bool elements; target sizes may be -1 (keep the input dim) or SymInts, and
// the output, metadata and dispatch follow the live sizes on resize.
void expand_copy_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int in_id = args.at(0);
  const int size_id = args.at(1);
  const int out_id = args.at(args.size() - 1);

  if (graph.get_value_type(in_id) != WebGPUGraph::ValueType::Tensor ||
      graph.get_value_type(out_id) != WebGPUGraph::ValueType::Tensor) {
    throw std::runtime_error("expand_copy: in/out arg is not a tensor");
  }
  const auto size_type = graph.get_value_type(size_id);
  if (size_type != WebGPUGraph::ValueType::IntList &&
      size_type != WebGPUGraph::ValueType::ValueList) {
    throw std::runtime_error("WebGPU expand_copy: size is not an int list");
  }

  WGPUDevice device = graph.device();
  const auto& in_tensor = graph.get_tensor(in_id);
  const auto& out_tensor = graph.get_tensor(out_id);
  const bool is_bool = in_tensor.is_bool;
  const size_t elem_size = is_bool ? 1u : 4u;
  if (in_tensor.is_bool != out_tensor.is_bool ||
      in_tensor.elem_size != elem_size || out_tensor.elem_size != elem_size) {
    throw std::runtime_error(
        "WebGPU expand_copy: only 4-byte or bool elements of one dtype");
  }

  // The serialized (max) output shape must be the expand of the max input,
  // with each SymInt target at its max.
  std::vector<int64_t> sizes;
  if (size_type == WebGPUGraph::ValueType::IntList) {
    sizes = graph.get_int_list(size_id);
  } else {
    const auto& ids = graph.get_value_list(size_id);
    for (size_t d = 0; d < ids.size() && d < out_tensor.dims.size(); d++) {
      sizes.push_back(
          graph.get_value_type(ids[d]) == WebGPUGraph::ValueType::SymInt
              ? out_tensor.dims[d]
              : graph.get_int(ids[d]));
    }
  }
  if (sizes.size() != out_tensor.dims.size() ||
      expanded_dims(in_tensor.dims, sizes) != out_tensor.dims) {
    throw std::runtime_error(
        "WebGPU expand_copy: output shape is not the expanded input");
  }

  TensorMeta out_meta;
  TensorMeta in_meta;
  fill_tensor_meta(out_tensor, &out_meta);
  fill_tensor_meta_broadcast(in_tensor, out_meta.ndim, &in_meta);
  if (out_tensor.nbytes != static_cast<size_t>(out_meta.numel) * elem_size ||
      in_tensor.nbytes != static_cast<size_t>(in_meta.numel) * elem_size) {
    throw std::runtime_error("expand_copy: operand byte size mismatch");
  }
  if (out_meta.numel >
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    throw std::runtime_error(
        "WebGPU expand_copy: element count exceeds the flattened 2D dispatch "
        "limit");
  }

  uint32_t wg_size =
      utils::clamp_workgroup_size(device, kExpandCopyWorkgroupSizeX);
  utils::WgCount workgroup_count = utils::compute_2d_workgroup_count(
      device, expand_threads(out_meta, is_bool), wg_size, "expand_copy");

  WGPUConstantEntry wg_size_constant = {};
  wg_size_constant.key = {"wg_size", WGPU_STRLEN};
  wg_size_constant.value = static_cast<double>(wg_size);

  WGPUBuffer out_meta_buf = graph.create_params_buffer(out_meta);
  WGPUBuffer in_meta_buf = graph.create_params_buffer(in_meta);

  auto padded = [](size_t nbytes) { return (nbytes + 3) & ~size_t(3); };
  utils::ComputePipelineBundle bundle = utils::make_compute_pipeline(
      device,
      kExpandCopyWGSL,
      {
          {0,
           WGPUBufferBindingType_ReadOnlyStorage,
           in_tensor.buffer,
           padded(in_tensor.nbytes)},
          {1,
           WGPUBufferBindingType_Storage,
           out_tensor.buffer,
           padded(out_tensor.nbytes)},
          {2, WGPUBufferBindingType_Uniform, out_meta_buf, sizeof(TensorMeta)},
          {3, WGPUBufferBindingType_Uniform, in_meta_buf, sizeof(TensorMeta)},
      },
      &wg_size_constant,
      1,
      is_bool ? "main_bool" : "main");

  const size_t dispatch_idx = graph.add_dispatch_2d(
      bundle.pipeline, bundle.bind_group, workgroup_count.x, workgroup_count.y);

  // Fires when the input resizes, and on each target SymInt for an input of
  // fixed shape.
  const ExpandResize resize = {
      in_id,
      out_id,
      size_id,
      dispatch_idx,
      wg_size,
      is_bool,
      out_meta_buf,
      in_meta_buf};
  graph.add_tensor_resize_hook(in_id, &resize_expand, resize);
  if (size_type == WebGPUGraph::ValueType::ValueList) {
    for (int id : graph.get_value_list(size_id)) {
      if (graph.get_value_type(id) == WebGPUGraph::ValueType::SymInt) {
        graph.add_resize_hook(id, &resize_expand_on_symint, resize);
      }
    }
  }
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(aten.expand_copy.default, expand_copy_impl);
}

} // namespace executorch::backends::webgpu

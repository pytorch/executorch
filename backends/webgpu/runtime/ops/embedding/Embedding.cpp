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
#include <executorch/backends/webgpu/runtime/ops/embedding/embedding_wgsl.h>

#include <webgpu/webgpu.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

struct EmbeddingParams {
  uint32_t num_elements;
  uint32_t dim;
  uint32_t _pad[2];
};

// aten.embedding: out[row, :] = weight[indices[row], :] (fp32 weight, i32 idx).
void embedding_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int weight_id = args.at(0);
  const int indices_id = args.at(1);
  const int out_id = args.at(args.size() - 1);

  WGPUDevice device = graph.device();
  const auto& weight = graph.get_tensor(weight_id);
  const auto& indices = graph.get_tensor(indices_id);
  const auto& out = graph.get_tensor(out_id);

  if (weight.buffer == nullptr || indices.buffer == nullptr ||
      out.buffer == nullptr) {
    throw std::runtime_error("embedding: null buffer binding");
  }
  if (weight.dims.size() != 2) {
    throw std::runtime_error("embedding: weight must be 2D [vocab, dim]");
  }
  const uint32_t dim = static_cast<uint32_t>(weight.dims[1]);
  if (dim == 0) {
    throw std::runtime_error("embedding: dim == 0");
  }
  const size_t out_numel = out.nbytes / sizeof(float);
  // Index is the int32 downcast of the int64 indices (mirror index op).
  const size_t index_numel = indices.nbytes / sizeof(int32_t);
  if (out.nbytes != out_numel * sizeof(float) ||
      weight.nbytes % sizeof(float) != 0 ||
      indices.nbytes != index_numel * sizeof(int32_t)) {
    throw std::runtime_error(
        "embedding: fp32 weight/out + i32 indices required");
  }
  if (out_numel != index_numel * dim) {
    throw std::runtime_error("embedding: out numel != num_indices * dim");
  }
  std::vector<int64_t> expected_out = indices.dims;
  expected_out.push_back(dim);
  if (out.dims != expected_out) {
    throw std::runtime_error("embedding: out shape != indices shape + [dim]");
  }

  uint32_t num_elements = static_cast<uint32_t>(out_numel);
  uint32_t wg_size =
      utils::clamp_workgroup_size(device, kEmbeddingWorkgroupSizeX);
  utils::WgCount workgroup_count = utils::compute_2d_workgroup_count(
      device, num_elements, wg_size, "embedding");

  WGPUConstantEntry wg_size_constant = {};
  wg_size_constant.key = {"wg_size", WGPU_STRLEN};
  wg_size_constant.value = static_cast<double>(wg_size);

  EmbeddingParams params = {};
  params.num_elements = num_elements;
  params.dim = dim;
  WGPUBuffer uniform_buffer = graph.create_params_buffer(params);

  utils::ComputePipelineBundle bundle = utils::make_compute_pipeline(
      device,
      kEmbeddingWGSL,
      {
          {0,
           WGPUBufferBindingType_ReadOnlyStorage,
           weight.buffer,
           weight.nbytes},
          {1,
           WGPUBufferBindingType_ReadOnlyStorage,
           indices.buffer,
           indices.nbytes},
          {2, WGPUBufferBindingType_Storage, out.buffer, out.nbytes},
          {3,
           WGPUBufferBindingType_Uniform,
           uniform_buffer,
           sizeof(EmbeddingParams)},
      },
      &wg_size_constant,
      1);

  const size_t dispatch_idx = graph.add_dispatch(
      {bundle.pipeline,
       bundle.bind_group,
       workgroup_count.x,
       "",
       workgroup_count.y});

  // Dynamic shapes: the output is the live indices shape + [dim].
  graph.add_tensor_resize_hook(
      indices_id,
      [indices_id, out_id, dim, wg_size, dispatch_idx, uniform_buffer](
          WebGPUGraph& g) {
        std::vector<int64_t> od = g.cur_dims(indices_id);
        od.push_back(dim);
        g.set_cur_dims(out_id, od);
        EmbeddingParams p = {};
        p.num_elements = static_cast<uint32_t>(utils::numel_of(od));
        p.dim = dim;
        g.write_params(uniform_buffer, 0, &p, sizeof(p));
        const utils::WgCount wgc = utils::compute_2d_workgroup_count(
            g.device(), p.num_elements, wg_size, "embedding(resize)");
        g.dispatch_at(dispatch_idx).workgroup_count_x = wgc.x;
        g.dispatch_at(dispatch_idx).workgroup_count_y = wgc.y;
      });
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(aten.embedding.default, embedding_impl);
}

} // namespace executorch::backends::webgpu

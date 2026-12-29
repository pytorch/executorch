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
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_eq_int_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_eq_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_ge_int_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_ge_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_gt_int_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_gt_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_le_int_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_le_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_lt_int_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_lt_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_ne_int_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/compare_ne_wgsl.h>
#include <executorch/backends/webgpu/runtime/ops/boolean_op/logical_not_wgsl.h>

#include <webgpu/webgpu.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

// Shared uniform for the byte-packed-bool op family. The scalar fields are
// unused (0) for the scalar-less (unary) logical_not variant; int_scalar and
// float_compare are read by the int32-input compare variants only.
struct BoolOpParams {
  uint32_t num_elements;
  float scalar;
  int32_t int_scalar;
  uint32_t float_compare;
};
static_assert(sizeof(BoolOpParams) == 16, "BoolOpParams must be 16 bytes");

// An Int scalar compares an int32 input in int32; a Double one compares it in
// fp32, as PyTorch promotes an integer tensor against a float scalar.
BoolOpParams
read_scalar(WebGPUGraph& graph, int id, bool int_input, const char* op_name) {
  BoolOpParams p = {};
  if (graph.get_value_type(id) == WebGPUGraph::ValueType::Double) {
    p.scalar = static_cast<float>(graph.get_double(id));
    p.float_compare = 1u;
    return p;
  }
  if (graph.get_value_type(id) == WebGPUGraph::ValueType::Int) {
    const int64_t v = graph.get_int(id);
    p.scalar = static_cast<float>(v);
    if (!int_input) {
      return p;
    }
    if (v < std::numeric_limits<int32_t>::min() ||
        v > std::numeric_limits<int32_t>::max()) {
      throw std::runtime_error(
          std::string(op_name) + ": int scalar is outside int32 range");
    }
    p.int_scalar = static_cast<int32_t>(v);
    return p;
  }
  throw std::runtime_error(std::string(op_name) + ": scalar is not int/double");
}

// Dispatch a byte-packed-bool op (scalar compares + logical_not): read an input
// buffer, write a u32 output packing 4 bool bytes per word, one thread per word
// (no inter-thread write race). The caller validates dtypes/shapes and supplies
// `numel` (logical element count = prod(dims)), the scalar params (0 when
// unused), and the per-variant shader from boolean_op.yaml.
void dispatch_bool_op(
    WebGPUGraph& graph,
    int self_id,
    int out_id,
    uint32_t numel,
    BoolOpParams params,
    const char* wgsl,
    uint32_t wg_size_x,
    const char* op_name) {
  WGPUDevice device = graph.device();
  const auto& self_tensor = graph.get_tensor(self_id);
  const auto& out_tensor = graph.get_tensor(out_id);

  // The output (and logical_not's packed-bool input) is a u32 array; round the
  // binding up to whole words even when the byte count isn't a multiple of 4.
  const size_t self_bind_size = (self_tensor.nbytes + 3) & ~size_t(3);
  const size_t out_bind_size = (out_tensor.nbytes + 3) & ~size_t(3);
  const uint32_t n_words = (numel + 3u) / 4u;

  uint32_t wg_size = utils::clamp_workgroup_size(device, wg_size_x);
  const utils::WgCount workgroup_count =
      utils::compute_2d_workgroup_count(device, n_words, wg_size, op_name);

  WGPUConstantEntry wg_size_constant = {};
  wg_size_constant.key = {"wg_size", WGPU_STRLEN};
  wg_size_constant.value = static_cast<double>(wg_size);

  params.num_elements = numel;
  WGPUBuffer params_buf =
      utils::make_uniform(device, &params, sizeof(BoolOpParams));
  graph.add_uniform_buffer_bytes(sizeof(BoolOpParams));

  utils::ComputePipelineBundle bundle = utils::make_compute_pipeline(
      device,
      wgsl,
      {
          {0,
           WGPUBufferBindingType_ReadOnlyStorage,
           self_tensor.buffer,
           self_bind_size},
          {1, WGPUBufferBindingType_Storage, out_tensor.buffer, out_bind_size},
          {2, WGPUBufferBindingType_Uniform, params_buf, sizeof(BoolOpParams)},
      },
      &wg_size_constant,
      1);

  const size_t dispatch_idx = graph.add_dispatch_2d(
      bundle.pipeline, bundle.bind_group, workgroup_count.x, workgroup_count.y);

  WGPUBuffer p_buf = params_buf;
  auto resize =
      [self_id, out_id, params, wg_size, dispatch_idx, p_buf, op_name](
          WebGPUGraph& g) {
        const auto& d = g.cur_dims(self_id);
        uint32_t n = 1u;
        for (auto x : d) {
          n *= static_cast<uint32_t>(x);
        }
        g.set_cur_dims(out_id, d);
        BoolOpParams p = params;
        p.num_elements = n;
        g.write_params(p_buf, 0, &p, sizeof(p));
        const uint32_t nw = (n + 3u) / 4u;
        const utils::WgCount wgc =
            utils::compute_2d_workgroup_count(g.device(), nw, wg_size, op_name);
        g.dispatch_at(dispatch_idx).workgroup_count_x = wgc.x;
        g.dispatch_at(dispatch_idx).workgroup_count_y = wgc.y;
      };
  graph.add_tensor_resize_hook(self_id, resize);

  graph.own_uniform_buffer(params_buf);
}

// cmp(self[i], scalar) -> byte-packed bool. args: [self, scalar, out]. An
// fp32 self uses `wgsl`, an int32 self (int64 inputs are downcast) `wgsl_int`.
void compare_dispatch(
    WebGPUGraph& graph,
    const std::vector<int>& args,
    const char* wgsl,
    const char* wgsl_int,
    uint32_t wg_size_x,
    const char* op_name) {
  const int self_id = args.at(0);
  const int out_id = args.at(args.size() - 1);
  const auto& self_tensor = graph.get_tensor(self_id);
  const auto& out_tensor = graph.get_tensor(out_id);
  const BoolOpParams params =
      read_scalar(graph, args.at(1), self_tensor.is_int, op_name);
  if (self_tensor.buffer == nullptr || out_tensor.buffer == nullptr) {
    throw std::runtime_error(std::string(op_name) + ": null buffer binding");
  }
  if (self_tensor.is_bool || self_tensor.elem_size != 4 ||
      self_tensor.nbytes % sizeof(float) != 0) {
    throw std::runtime_error(
        std::string(op_name) + ": self is not fp32 or int32");
  }
  const uint32_t numel =
      static_cast<uint32_t>(self_tensor.nbytes / sizeof(float));
  if (out_tensor.nbytes != static_cast<size_t>(numel)) {
    throw std::runtime_error(
        std::string(op_name) + ": out is not a 1-byte (bool) tensor");
  }
  dispatch_bool_op(
      graph,
      self_id,
      out_id,
      numel,
      params,
      self_tensor.is_int ? wgsl_int : wgsl,
      wg_size_x,
      op_name);
}

void eq_scalar_impl(WebGPUGraph& g, const std::vector<int>& a) {
  compare_dispatch(
      g,
      a,
      kCompareEqWGSL,
      kCompareEqIntWGSL,
      kCompareEqWorkgroupSizeX,
      "eq.Scalar");
}
void ne_scalar_impl(WebGPUGraph& g, const std::vector<int>& a) {
  compare_dispatch(
      g,
      a,
      kCompareNeWGSL,
      kCompareNeIntWGSL,
      kCompareNeWorkgroupSizeX,
      "ne.Scalar");
}
void le_scalar_impl(WebGPUGraph& g, const std::vector<int>& a) {
  compare_dispatch(
      g,
      a,
      kCompareLeWGSL,
      kCompareLeIntWGSL,
      kCompareLeWorkgroupSizeX,
      "le.Scalar");
}
void ge_scalar_impl(WebGPUGraph& g, const std::vector<int>& a) {
  compare_dispatch(
      g,
      a,
      kCompareGeWGSL,
      kCompareGeIntWGSL,
      kCompareGeWorkgroupSizeX,
      "ge.Scalar");
}
void lt_scalar_impl(WebGPUGraph& g, const std::vector<int>& a) {
  compare_dispatch(
      g,
      a,
      kCompareLtWGSL,
      kCompareLtIntWGSL,
      kCompareLtWorkgroupSizeX,
      "lt.Scalar");
}
void gt_scalar_impl(WebGPUGraph& g, const std::vector<int>& a) {
  compare_dispatch(
      g,
      a,
      kCompareGtWGSL,
      kCompareGtIntWGSL,
      kCompareGtWorkgroupSizeX,
      "gt.Scalar");
}

// logical_not: byte-packed bool -> byte-packed bool. args: [self, out].
void logical_not_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int self_id = args.at(0);
  const int out_id = args.at(args.size() - 1);

  const auto& self_tensor = graph.get_tensor(self_id);
  const auto& out_tensor = graph.get_tensor(out_id);
  if (self_tensor.buffer == nullptr || out_tensor.buffer == nullptr) {
    throw std::runtime_error("logical_not: null buffer binding");
  }
  if (out_tensor.nbytes != self_tensor.nbytes) {
    throw std::runtime_error("logical_not: self/out byte-size mismatch");
  }
  const uint32_t numel = static_cast<uint32_t>(self_tensor.nbytes);
  dispatch_bool_op(
      graph,
      self_id,
      out_id,
      numel,
      BoolOpParams{},
      kLogicalNotWGSL,
      kLogicalNotWorkgroupSizeX,
      "logical_not");
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(aten.eq.Scalar, eq_scalar_impl);
  WEBGPU_REGISTER_OP(aten.ne.Scalar, ne_scalar_impl);
  WEBGPU_REGISTER_OP(aten.le.Scalar, le_scalar_impl);
  WEBGPU_REGISTER_OP(aten.ge.Scalar, ge_scalar_impl);
  WEBGPU_REGISTER_OP(aten.lt.Scalar, lt_scalar_impl);
  WEBGPU_REGISTER_OP(aten.gt.Scalar, gt_scalar_impl);
  WEBGPU_REGISTER_OP(aten.logical_not.default, logical_not_impl);
}

} // namespace executorch::backends::webgpu

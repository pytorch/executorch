/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/wmma/Conv2dWmma.h>

#include <executorch/backends/vulkan/runtime/graph/ops/DynamicDispatchNode.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Common.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/Convolution.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/winograd/Conv2dWinograd.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/linear/qw/wmma/WmmaLinear.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/utils/KernelUtils.h>
#include <executorch/backends/vulkan/runtime/graph/ops/utils/ShaderNameUtils.h>

#include <limits>
#include <optional>

namespace vkcompute {

namespace {

// maxComputeWorkgroupSubgroups, which the Adapter does not expose.
uint32_t max_workgroup_subgroups(vkapi::Adapter* adapter) {
#ifdef VK_EXT_subgroup_size_control
  if (adapter->supports_subgroup_size_control()) {
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT size_control{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT,
        nullptr};
    VkPhysicalDeviceProperties2 properties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &size_control};
    vkGetPhysicalDeviceProperties2(adapter->physical_handle(), &properties);
    return size_control.maxComputeWorkgroupSubgroups;
  }
#endif /* VK_EXT_subgroup_size_control */
  return 0;
}

Conv2dWmmaLimits conv2d_wmma_limits(ComputeGraph& graph) {
  vkapi::Adapter* adapter = graph.context()->adapter_ptr();
  const utils::uvec3 max_count = adapter->max_compute_workgroup_count();
  Conv2dWmmaLimits limits;
  limits.max_wg_invocations = adapter->max_compute_workgroup_invocations();
  limits.max_wg_size_x = adapter->max_compute_workgroup_size()[0];
  limits.max_wg_subgroups = max_workgroup_subgroups(adapter);
  limits.max_wg_count = {max_count[0], max_count[1], max_count[2]};
  limits.max_buffer_bytes = adapter->max_buffer_numel();
  return limits;
}

// The two values of a stride, padding or dilation list, if both lie in
// [min, INT32_MAX].
std::optional<std::array<int64_t, 2>>
int_pair(ComputeGraph& graph, const ValueRef list, const int64_t min) {
  const auto values = graph.get_int_list(list);
  if (values->size() != 2) {
    return std::nullopt;
  }
  for (const int64_t v : *values) {
    if (v < min || v > std::numeric_limits<int32_t>::max()) {
      return std::nullopt;
    }
  }
  return std::array<int64_t, 2>{values->at(0), values->at(1)};
}

// The shape of a convolution the kernels implement, or std::nullopt; the
// requirements that do not depend on the variant.
std::optional<Conv2dWmmaShape> conv2d_wmma_shape(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args) {
  const ValueRef in = args.at(0);
  const ValueRef weight_data = args.at(1);
  const ValueRef bias = args.at(2);
  const ValueRef out = args.back();

  if (!graph.float16_buffers_enabled() || !graph.val_is_tref(weight_data) ||
      graph.dtype_of(in) != vkapi::kHalf ||
      graph.dtype_of(out) != vkapi::kHalf ||
      graph.dtype_of(weight_data) != vkapi::kHalf) {
    return std::nullopt;
  }
  if (graph.get_bool(args.at(6)) || graph.get_int(args.at(8)) != 1) {
    return std::nullopt;
  }
  for (const ValueRef tensor : {in, out}) {
    if (graph.storage_type_of(tensor) != utils::kTexture3D ||
        !graph.is_standard_channels_packed_texture_tensor(tensor)) {
      return std::nullopt;
    }
  }
  const std::vector<int64_t> in_sizes = graph.sizes_of(in);
  const std::vector<int64_t> out_sizes = graph.sizes_of(out);
  const std::vector<int64_t> weight_sizes = graph.sizes_of(weight_data);
  if (in_sizes.size() != 4 || out_sizes.size() != 4 ||
      weight_sizes.size() != 4 || in_sizes.at(0) != 1 ||
      weight_sizes.at(1) != in_sizes.at(1) ||
      weight_sizes.at(0) != out_sizes.at(1)) {
    return std::nullopt;
  }
  // get_conv2d_method() of Conv2d.cpp classifies a groups-1 convolution with a
  // [1, 1, kH, kW] weight as depthwise; it keeps the depthwise kernels.
  if (weight_sizes.at(0) == 1 && weight_sizes.at(1) == 1) {
    return std::nullopt;
  }
  if (graph.val_is_not_none(bias) &&
      (!graph.val_is_tref(bias) || graph.dtype_of(bias) != vkapi::kHalf ||
       graph.sizes_of(bias) != std::vector<int64_t>{weight_sizes.at(0)})) {
    return std::nullopt;
  }

  const auto stride = int_pair(graph, args.at(3), 1);
  const auto padding = int_pair(graph, args.at(4), 0);
  const auto dilation = int_pair(graph, args.at(5), 1);
  if (!stride || !padding || !dilation) {
    return std::nullopt;
  }
  // The shader computes the input position of a tap in int32: at most
  // (out - 1) * stride + (kernel - 1) * dilation before the padding is
  // subtracted.
  for (const size_t d : {0u, 1u}) {
    const int64_t last_tap = (weight_sizes.at(2 + d) - 1) * dilation->at(d);
    if (last_tap > std::numeric_limits<int32_t>::max() ||
        (out_sizes.at(2 + d) - 1) * stride->at(d) + last_tap >
            std::numeric_limits<int32_t>::max()) {
      return std::nullopt;
    }
  }

  Conv2dWmmaShape shape;
  shape.in_channels = weight_sizes.at(1);
  shape.out_channels = weight_sizes.at(0);
  shape.kernel_h = weight_sizes.at(2);
  shape.kernel_w = weight_sizes.at(3);
  shape.out_pixels = out_sizes.at(2) * out_sizes.at(3);
  shape.stride_1_padding_0 = *stride == std::array<int64_t, 2>{1, 1} &&
      *padding == std::array<int64_t, 2>{0, 0};
  shape.dilation_1 = *dilation == std::array<int64_t, 2>{1, 1};
  return shape;
}

// The variant of a conv2d_wmma kernel, from its name with the dtype suffix.
const Conv2dWmmaVariant& variant_of(const vkapi::ShaderInfo& shader) {
  const std::string& name = shader.kernel_name;
  const Conv2dWmmaVariant* variant =
      conv2d_wmma_variant(name.substr(0, name.rfind('_')));
  VK_CHECK_COND(variant != nullptr, "Not a conv2d_wmma kernel: ", name);
  return *variant;
}

// One work group per output tile. The x extent is multiplied by the work group
// size because the framework divides it by the local size.
GlobalWorkGrid pick_conv2d_wmma_gwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)resize_args;
  const ValueRef out = args.at(0).refs.at(0);
  const Conv2dWmmaVariant& variant = variant_of(shader);
  const std::array<uint32_t, 3> wg_count = conv2d_wmma_wg_count(
      variant,
      graph->size_at<int64_t>(-3, out),
      graph->size_at<int64_t>(-2, out) * graph->size_at<int64_t>(-1, out),
      graph->context()->adapter_ptr()->max_compute_workgroup_count()[1]);
  const uint32_t wg_size = variant.wg_size();
  return GlobalWorkGrid(
      {wg_count[0] * wg_size, wg_count[1], wg_count[2]},
      kTiledWorkGrid,
      LocalWorkGroup(wg_size, 1u, 1u));
}

LocalWorkGroup pick_conv2d_wmma_lwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const GlobalWorkGrid& gwg,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)graph;
  (void)gwg;
  (void)args;
  (void)resize_args;
  return LocalWorkGroup(variant_of(shader).wg_size(), 1u, 1u);
}

void resize_conv2d_wmma_node(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  const ValueRef out = args.at(0).refs.at(0);
  const ValueRef in = args.at(1).refs.at(0);
  const ValueRef weight_data = resize_args.at(0);
  const ValueRef stride = resize_args.at(1);
  const ValueRef padding = resize_args.at(2);
  const ValueRef dilation = resize_args.at(3);

  const std::vector<int64_t> in_sizes = graph->sizes_of(in);
  const size_t ndim = in_sizes.size();
  // The kernel computes one batch of the weight's input channels; with other
  // sizes it would leave part of the output unwritten.
  VK_CHECK_COND(
      ndim == 4 && in_sizes.at(0) == 1 &&
          in_sizes.at(1) == graph->sizes_of(weight_data).at(1),
      "conv2d_wmma requires batch 1 and the input channels of its weight");
  std::vector<int64_t> new_out_sizes(ndim);
  new_out_sizes.at(ndim - 4) = in_sizes.at(ndim - 4);
  new_out_sizes.at(ndim - 3) = graph->sizes_of(weight_data).at(0);
  // The last arg is read only as an optional ceil_mode; a non-bool ValueRef
  // resolves to false.
  const std::vector<int64_t> new_out_sizes_hw = calc_out_sizes_hw(
      *graph,
      in_sizes,
      weight_data,
      /*kernel_size_only=*/false,
      {stride, padding, dilation, dilation},
      /*transposed=*/false);
  new_out_sizes.at(ndim - 2) = new_out_sizes_hw.at(0);
  new_out_sizes.at(ndim - 1) = new_out_sizes_hw.at(1);

  graph->virtual_resize(out, new_out_sizes);
  check_conv2d_residual_on_resize(graph, out, resize_args);
}

// Packs the weight into the 4OC x 4IC blocked FP16 buffer of
// pack_conv2d_wmma_weight.glsl, with `packed_k4` rows.
ValueRef prepack_conv2d_wmma_weight(
    ComputeGraph& graph,
    const ValueRef weight_data,
    const int64_t packed_k4) {
  const std::vector<int64_t> weight_sizes = graph.sizes_of(weight_data);
  const int64_t n4 = utils::div_up_4(weight_sizes.at(0));

  const ValueRef packed_weight = graph.add_tensor(
      {packed_k4, n4 * 16}, vkapi::kHalf, utils::kBuffer, utils::kWidthPacked);

  const GlobalWorkGrid gwg(
      {utils::safe_downcast<uint32_t>(n4),
       utils::safe_downcast<uint32_t>(packed_k4),
       1u},
      kTiledWorkGrid);

  const utils::ivec4 dims0{
      utils::safe_downcast<int32_t>(weight_sizes.at(0)),
      utils::safe_downcast<int32_t>(weight_sizes.at(1)),
      utils::safe_downcast<int32_t>(weight_sizes.at(2)),
      utils::safe_downcast<int32_t>(weight_sizes.at(3))};
  const utils::ivec4 dims1{utils::safe_downcast<int32_t>(packed_k4), 0, 0, 0};

  graph.prepack_nodes().emplace_back(new PrepackNode(
      graph,
      VK_KERNEL(pack_conv2d_wmma_weight_half),
      gwg,
      graph.create_lwg(gwg),
      weight_data,
      packed_weight,
      {},
      {},
      {PushConstantDataInfo(&dims0, sizeof(dims0)),
       PushConstantDataInfo(&dims1, sizeof(dims1))}));
  return packed_weight;
}

} // namespace

bool conv2d_wmma_variant_usable(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args,
    const Conv2dWmmaVariant& variant) {
  const std::optional<Conv2dWmmaShape> shape = conv2d_wmma_shape(graph, args);
  return shape.has_value() &&
      conv2d_wmma_variant_fits(
             coopmat_device_key(&graph),
             conv2d_wmma_limits(graph),
             *shape,
             variant);
}

void add_conv2d_wmma_node(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args,
    const Conv2dEpilogue& epilogue,
    const Conv2dWmmaVariant& variant) {
  const ValueRef in = args.at(0);
  const ValueRef weight_data = args.at(1);
  const ValueRef bias = args.at(2);
  const ValueRef stride = args.at(3);
  const ValueRef padding = args.at(4);
  const ValueRef dilation = args.at(5);
  const ValueRef out = args.back();

  const std::optional<Conv2dWmmaShape> shape = conv2d_wmma_shape(graph, args);
  VK_CHECK_COND(shape.has_value());

  const ValueRef packed_weight = prepack_conv2d_wmma_weight(
      graph, weight_data, conv2d_wmma_packed_k4(variant, *shape));
  const ValueRef packed_bias = prepack_biases(
      graph,
      bias,
      weight_data,
      /*transposed=*/false,
      utils::kTexture2D,
      utils::kWidthPacked);
  const ValueRef packed_scale = prepack_conv2d_residual_scale(
      graph, epilogue, weight_data, /*transposed=*/false);
  const Conv2dEpilogueArgs epilogue_args(
      epilogue, in, packed_bias, packed_scale);

  const auto stride_list = graph.get_int_list(stride);
  const auto padding_list = graph.get_int_list(padding);
  const auto dilation_list = graph.get_int_list(dilation);
  const utils::ivec4 stride_padding{
      utils::safe_downcast<int32_t>(stride_list->at(0)),
      utils::safe_downcast<int32_t>(stride_list->at(1)),
      utils::safe_downcast<int32_t>(padding_list->at(0)),
      utils::safe_downcast<int32_t>(padding_list->at(1))};
  const Conv2dEpilogueParams epilogue_params =
      create_conv2d_epilogue_params(epilogue, /*f16_epilogue=*/true);

  vkapi::SpecVarList spec_vars;
  append_conv2d_epilogue_spec_vars(spec_vars, epilogue);
  spec_vars.append(
      vkapi::SpecVar(utils::safe_downcast<uint32_t>(shape->in_channels)));
  spec_vars.append(
      vkapi::SpecVar(utils::safe_downcast<uint32_t>(shape->kernel_h)));
  spec_vars.append(
      vkapi::SpecVar(utils::safe_downcast<uint32_t>(shape->kernel_w)));
  spec_vars.append(
      vkapi::SpecVar(utils::safe_downcast<uint32_t>(dilation_list->at(0))));
  spec_vars.append(
      vkapi::SpecVar(utils::safe_downcast<uint32_t>(dilation_list->at(1))));

  std::string kernel_name = variant.kernel_base;
  add_dtype_suffix(kernel_name, vkapi::kHalf);

  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      VK_KERNEL_FROM_STR(kernel_name),
      pick_conv2d_wmma_gwg,
      pick_conv2d_wmma_lwg,
      // Inputs and Outputs
      {{out, vkapi::kWrite},
       {{in,
         packed_weight,
         packed_bias,
         epilogue_args.residual,
         epilogue_args.scale},
        vkapi::kRead}},
      // Shader params buffers
      {graph.sizes_ubo(in), graph.sizes_ubo(out)},
      // Push Constants
      {PushConstantDataInfo(&stride_padding, sizeof(stride_padding)),
       PushConstantDataInfo(&epilogue_params, sizeof(epilogue_params))},
      // Specialization Constants
      spec_vars,
      // Resize Args
      {weight_data, stride, padding, dilation, epilogue.residual},
      // Resizing Logic
      resize_conv2d_wmma_node));
}

bool try_add_conv2d_wmma_node(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args,
    const Conv2dEpilogue& epilogue) {
  const CoopmatDeviceKey device = coopmat_device_key(&graph);
  if (conv2d_wmma_family(device) == Conv2dWmmaFamily::kNone) {
    return false;
  }
  const std::optional<Conv2dWmmaShape> shape = conv2d_wmma_shape(graph, args);
  if (!shape.has_value()) {
    return false;
  }
  const Conv2dWmmaVariant* variant =
      select_conv2d_wmma_variant(device, conv2d_wmma_limits(graph), *shape);
  if (variant == nullptr) {
    return false;
  }
  // A convolution the existing routing gives to Winograd keeps it.
  const Kernel2dParams kernel_params = create_kernel2d_params(
      graph,
      args.at(1),
      /*kernel_size_only = */ false,
      args.at(3),
      args.at(4),
      args.at(5));
  if (pick_conv2d_winograd_config(
          graph,
          args.at(0),
          args.at(1),
          args.back(),
          kernel_params,
          graph.get_bool(args.at(6)),
          graph.get_int(args.at(8)))) {
    return false;
  }
  add_conv2d_wmma_node(graph, args, epilogue, *variant);
  return true;
}

} // namespace vkcompute

// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/wmma/Conv2dWmma.h>
#include <executorch/backends/vulkan/test/ops/benchmark_v2/framework/RouteRegistry.h>
#include <executorch/backends/vulkan/test/ops/benchmark_v2/operators/convolution/Conv2dRouteCommon.h>

namespace vkcompute::shader_profiling {
using namespace convolution;
namespace {

// Route "wmma": the cooperative-matrix conv2d kernel named by the "variant"
// option (a shader of conv2d_wmma.yaml without its dtype suffix), whatever the
// family rules select for the shape. Unsupported where the device or the
// convolution cannot run that variant.
Json build_conv2d_wmma(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args,
    const Json& options) {
  check_options(options, {"variant"});
  if (!options.contains("variant") || !options.at("variant").is_string()) {
    throw std::invalid_argument("The wmma route requires a variant name");
  }
  const std::string name = options.at("variant");
  const Conv2dWmmaVariant* variant = conv2d_wmma_variant(name);
  if (variant == nullptr) {
    throw std::invalid_argument("Unknown conv2d_wmma variant: " + name);
  }
  if (args.size() != 10u && args.size() != 12u && args.size() != 17u) {
    throw std::invalid_argument(
        "Convolution route received wrong argument count");
  }
  supported(
      graph.dim_of(args[0]) == 4 &&
          conv2d_wmma_variant_usable(graph, args, *variant),
      "The device or the convolution cannot run " + name);
  add_conv2d_wmma_node(
      graph, args, conv2d_epilogue_from_args(graph, args), *variant);
  return selected("wmma", options);
}

REGISTER_OPERATOR_ROUTES {
  REGISTER_OPERATOR_ROUTE(aten.convolution.default, wmma, build_conv2d_wmma);
  REGISTER_OPERATOR_ROUTE(
      et_vk.conv_with_clamp.default, wmma, build_conv2d_wmma);
  REGISTER_OPERATOR_ROUTE(et_vk.conv2d.with_epilogue, wmma, build_conv2d_wmma);
}

} // namespace
} // namespace vkcompute::shader_profiling

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/Common.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Staging.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/GemmCommon.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/linear/Linear.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/linear/LinearCoopmat.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/matmul/MatMul.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/utils/ScalarUtils.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/utils/TensorUtils.h>

#include <executorch/backends/vulkan/runtime/graph/ops/utils/ShaderNameUtils.h>

#include <memory>

namespace vkcompute {

struct LinearIntParams final {
  int32_t weight_B;
};

struct LinearBiasParams final {
  float alpha;
  float beta;
};

namespace {

// Split-K GEMV local size: output blocks x K splits. Must match GEMV_LANES and
// GEMV_SPLITS in linear_vec_gemv.glsl.
constexpr uint32_t kGemvLanes = 64;
constexpr uint32_t kGemvSplits = 4;

/*
 * The GEMV reads one weight panel per output tile, so wider outputs read more
 * weight streams at once. On Mali-G715 and Adreno 750 and 840, the GEMV was
 * faster than the texture-weight route for outputs whose rows of weights
 * (N elements) take at most this many bytes, and up to 2.8x slower beyond.
 */
constexpr int64_t kGemvMaxWeightRowBytes = 6144;

// Rows per invocation of the weight panel variants of linear_vec.
constexpr uint32_t kPanelTileM = 2;

/*
 * The 16-channel tile reads half as many input texels per multiply-add as the
 * 8-channel tile, but the 8-channel tile fits twice as many invocations in the
 * Mali register file. On Mali-G715 the Half 16-channel tile was faster for
 * outputs of at least 1536 channels, and for long-row inputs with at least 512
 * input and output channels; the 8-channel tile was faster for the other
 * shapes, and for every Float shape. Buffer activations only use the 8-channel
 * tile.
 */
constexpr int64_t kWideTileMinN = 1536;
constexpr int64_t kWideTileMinRows = 1024;
constexpr int64_t kWideTileMinNK = 512;

/*
 * On Adreno, inputs of 2 to kAdrenoMaxFewRows rows leave most of each work
 * group of the weight panel variants idle, and Float inputs of more than one
 * row are faster with texture weights, as were buffer inputs on Adreno 840; all
 * keep the texture-weight route.
 */
constexpr int64_t kAdrenoMaxFewRows = 32;

/*
 * On Mali-G715, the weight panel variants were faster than the texture-weight
 * route for buffer inputs of more than one row only with rows of at most this
 * many elements; at 2048 they were up to 1.17x slower, and the gap grew with K.
 */
constexpr int64_t kBufferPanelMaxK = 1536;

/*
 * On Adreno, input fetches limit the weight panel variants. The
 * interleaved-rows variant computes 4 rows x 16 channels per invocation, and
 * its work groups span several output tiles that share input fetches; inputs
 * with long rows need more of them. It is used for outputs of at least
 * kInterleavedRowsMinN channels and kInterleavedRowsMinOutputs elements;
 * smaller outputs leave too few invocations to fill the GPU.
 */
constexpr uint32_t kInterleavedRowsTileM = 4;
constexpr int64_t kInterleavedRowsMinN = 256;
constexpr int64_t kInterleavedRowsMinOutputs = int64_t(1) << 18;
constexpr int64_t kInterleavedRowsLongK = 512;

/*
 * Half weight panel variants accumulate in FP16, whose error grows with K. For
 * K above this, multi-row inputs use the interleaved-rows or 8-channel panel
 * variants that accumulate in FP32. With uniform random data, FP16
 * accumulation gave an output rel-RMS error of 6.8e-3 at K = 4096 and 1.3e-2
 * at K = 14336.
 */
constexpr int64_t kMaxFp16AccumulationK = 4096;

int64_t rows_of(ComputeGraph& graph, const ValueRef tensor) {
  return graph.size_at<int64_t>(-2, tensor) *
      graph.size_at<int64_t>(-3, tensor);
}

bool use_fp32_accumulation(
    ComputeGraph& graph,
    const ValueRef input,
    const ValueRef out) {
  return graph.dtype_of(out) == vkapi::kHalf &&
      graph.size_at<int64_t>(-1, input) > kMaxFp16AccumulationK;
}

bool use_interleaved_rows(ComputeGraph& graph, const ValueRef out) {
  const int64_t N = graph.size_at<int64_t>(-1, out);
  return graph.device_is_adreno() && graph.dtype_of(out) == vkapi::kHalf &&
      graph.dim_of(out) == 2 &&
      graph.storage_type_of(out) == utils::kTexture3D &&
      N >= kInterleavedRowsMinN &&
      graph.size_at<int64_t>(-2, out) * N >= kInterleavedRowsMinOutputs;
}

utils::uvec3 interleaved_rows_lwg(ComputeGraph& graph, const ValueRef input) {
  return graph.size_at<int64_t>(-1, input) >= kInterleavedRowsLongK
      ? utils::uvec3{8u, 16u, 1u}
      : utils::uvec3{16u, 4u, 1u};
}

/*
 * Output blocks per weight panel for the weight panel route, or 0 if linear
 * uses the texture-weight route. The weight panel route packs weights into a
 * buffer of panels, each contiguous over K, so that each invocation reads its
 * panel sequentially; on Mali this is much faster than fetching weight texels.
 * GPUs other than Adreno follow the Mali policy.
 */
int32_t pick_linear_weight_tile_n4(
    ComputeGraph& graph,
    const ValueRef input,
    const ValueRef weight_data,
    const ValueRef out) {
  // A panel-packed node can resize to the 256-invocation GEMV.
  if (graph.context()->adapter_ptr()->max_compute_workgroup_invocations() <
      kGemvLanes * kGemvSplits) {
    return 0;
  }
  const int64_t rows = rows_of(graph, input);
  // Outputs of one row per batch use the GEMV, also for batched inputs.
  const bool gemv = graph.size_at<int64_t>(-2, input) == 1;
  if (graph.device_is_adreno() && !gemv &&
      (graph.dtype_of(out) != vkapi::kHalf || graph.is_buffer_storage(out) ||
       rows <= kAdrenoMaxFewRows)) {
    return 0;
  }
  // Half weight panels are buffers, and Half panel variants accumulate in FP16.
  if (graph.dtype_of(out) == vkapi::kHalf && !graph.float16_buffers_enabled()) {
    return 0;
  }
  if (graph.dim_of(input) > 3 || graph.sizes_of(weight_data).size() != 2) {
    return 0;
  }
  if (graph.storage_type_of(input) != graph.storage_type_of(out) ||
      graph.storage_type_of(out) == utils::kTexture2D ||
      graph.packed_dim_of(input) != WHCN::kWidthDim ||
      graph.packed_dim_of(out) != WHCN::kWidthDim) {
    return 0;
  }
  if (graph.is_texture_storage(out) &&
      (!graph.has_standard_axis_map(input) ||
       !graph.has_standard_axis_map(out))) {
    return 0;
  }
  const std::vector<int64_t> weight_sizes = graph.sizes_of(weight_data);
  const int64_t N = weight_sizes.at(0);
  const int64_t K = weight_sizes.at(1);
  if (!gemv && graph.is_buffer_storage(out) && K > kBufferPanelMaxK) {
    return 0;
  }
  const int64_t element_size =
      static_cast<int64_t>(vkapi::element_size(graph.dtype_of(out)));
  if (gemv && N * element_size > kGemvMaxWeightRowBytes) {
    return 0;
  }
  // On Adreno 750 and 840, 16-channel panels made the GEMV of single-row
  // inputs up to 2.6x faster; each lane group reads longer runs of weights.
  if (gemv && graph.device_is_adreno()) {
    return 4;
  }
  if (use_interleaved_rows(graph, out)) {
    return 4;
  }
  if (!gemv && use_fp32_accumulation(graph, input, out)) {
    return 2;
  }
  if (graph.dtype_of(out) != vkapi::kHalf || graph.is_buffer_storage(out)) {
    return 2;
  }
  if (N >= kWideTileMinN ||
      (rows >= kWideTileMinRows && N >= kWideTileMinNK &&
       K >= kWideTileMinNK)) {
    return 4;
  }
  return 2;
}

} // namespace

vkapi::ShaderInfo pick_linear_shader(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  const ValueRef out = args.at(0).refs.at(0);
  const ValueRef input = args.at(1).refs.at(0);
  const ValueRef packed_weight = args.at(1).refs.at(1);
  bool has_bias = graph->get_bool(resize_args.at(1));
  const int64_t weight_tile_n4 = graph->get_int(resize_args.at(2));
  if (weight_tile_n4 > 0) {
    const bool gemv = graph->size_at<uint32_t>(-2, out) == 1u;
    const bool interleaved_rows = graph->get_bool(resize_args.at(3));
    std::string kernel_name = gemv ? "linear_vec_gemv" : "linear_vec";
    kernel_name.reserve(kShaderNameReserve);
    if (!gemv && interleaved_rows) {
      kernel_name += "_panel_r4n16";
      kernel_name += use_fp32_accumulation(*graph, input, out) ? "_acc32" : "";
    } else if (!gemv) {
      kernel_name += weight_tile_n4 == 4 ? "_panel_n16" : "_panel_n8";
      kernel_name += use_fp32_accumulation(*graph, input, out) ? "_acc32" : "";
    }
    add_storage_type_suffix(kernel_name, graph->storage_type_of(out));
    if (!gemv) {
      add_storage_type_suffix(kernel_name, utils::kBuffer);
    }
    add_dtype_suffix(kernel_name, graph->dtype_of(out));
    return VK_KERNEL_FROM_STR(kernel_name);
  }
  uint32_t tile_m = pick_matmul_tile_m(graph, out);

  const std::string base = "linear_vec";

  std::string kernel_name;
  if (has_bias) {
    kernel_name = tile_m <= 1 ? base + "_bias_tile_row_1"
        : tile_m <= 2         ? base + "_bias_tile_row_2"
                              : base + "_bias";
  } else {
    kernel_name = tile_m <= 1 ? base + "_tile_row_1"
        : tile_m <= 2         ? base + "_tile_row_2"
                              : base;
  }
  kernel_name.reserve(kShaderNameReserve);
  add_storage_type_suffix(kernel_name, graph->storage_type_of(out));
  add_storage_type_suffix(kernel_name, graph->storage_type_of(packed_weight));
  add_dtype_suffix(kernel_name, graph->dtype_of(out));
  return VK_KERNEL_FROM_STR(kernel_name);
}

GlobalWorkGrid pick_linear_gwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)shader;
  const ValueRef out = args.at(0).refs.at(0);
  uint32_t N = graph->size_at<uint32_t>(-1, out);
  uint32_t M = graph->size_at<uint32_t>(-2, out);
  uint32_t B = graph->dim_of(out) >= 3 ? graph->size_at<uint32_t>(-3, out) : 1;
  const int64_t weight_tile_n4 = graph->get_int(resize_args.at(2));
  if (weight_tile_n4 > 0 && M == 1u) {
    return GlobalWorkGrid(
        {utils::align_up(utils::div_up_4(N), kGemvLanes), kGemvSplits, B},
        kExplicitWorkGrid);
  }
  if (graph->get_bool(resize_args.at(3))) {
    const utils::uvec3 lwg =
        interleaved_rows_lwg(*graph, args.at(1).refs.at(0));
    return GlobalWorkGrid(
        {utils::div_up(M, kInterleavedRowsTileM * lwg[0]) * lwg[0],
         utils::align_up(utils::div_up(utils::div_up_4(N), 4u), lwg[1]),
         1u},
        kExplicitWorkGrid);
  }
  if (weight_tile_n4 > 0) {
    return GlobalWorkGrid(
        {utils::div_up(M, kPanelTileM),
         utils::div_up(utils::div_up_4(N), uint32_t(weight_tile_n4)),
         B},
        kTiledWorkGrid);
  }
  uint32_t tile_m = pick_matmul_tile_m(graph, out);
  return GlobalWorkGrid(
      {utils::div_up_4(N), utils::div_up(M, tile_m), B}, kTiledWorkGrid);
}

/*
 * Weight panel work groups put row tiles on x, so a warp shares one or two
 * weight panels and reads 16 to 32 input rows. Each warp reads its rows of a
 * buffer input from separate cache lines; on Mali-G715, 16 rows per warp was
 * the only width that sped up every swept Float buffer shape.
 */
LocalWorkGroup pick_linear_lwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const GlobalWorkGrid& gwg,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  const int64_t weight_tile_n4 = graph->get_int(resize_args.at(2));
  if (weight_tile_n4 == 0) {
    return pick_xy_square_lwg(graph, shader, gwg, args, resize_args);
  }
  const ValueRef out = args.at(0).refs.at(0);
  if (graph->size_at<uint32_t>(-2, out) == 1u) {
    return LocalWorkGroup(kGemvLanes, kGemvSplits, 1u);
  }
  if (graph->get_bool(resize_args.at(3))) {
    const utils::uvec3 lwg =
        interleaved_rows_lwg(*graph, args.at(1).refs.at(0));
    return LocalWorkGroup(lwg[0], lwg[1], lwg[2]);
  }
  const uint32_t max_x =
      weight_tile_n4 == 4 || graph->is_buffer_storage(out) ? 8u : 32u;
  uint32_t x = 1u;
  while (x < max_x && x < gwg[0]) {
    x *= 2u;
  }
  return LocalWorkGroup(x, 8u, 1u);
}

void add_linear_tiled_node(
    ComputeGraph& graph,
    const ValueRef input,
    const ValueRef packed_weight,
    const ValueRef packed_bias,
    bool has_bias,
    const ValueRef out,
    int32_t weight_B,
    float alpha,
    float beta,
    int32_t weight_tile_n4) {
  VK_CHECK_COND(graph.packed_dim_of(input) == WHCN::kWidthDim);
  VK_CHECK_COND(
      weight_tile_n4 == 0 || weight_tile_n4 == 2 || weight_tile_n4 == 4);
  // The weight panel variants add the bias without scaling.
  VK_CHECK_COND(weight_tile_n4 == 0 || (alpha == 1.0f && beta == 1.0f));
  VK_CHECK_COND(graph.packed_dim_of(out) == WHCN::kWidthDim);
  std::vector<int64_t> out_sizes = graph.sizes_of(out);
  int32_t orig_N = utils::safe_downcast<int32_t>(out_sizes.back());

  LinearIntParams int_params{weight_B};
  LinearBiasParams bias_params{alpha, beta};
  ValueRef has_bias_ref = graph.add_scalar(has_bias);
  ValueRef orig_N_ref = graph.add_scalar(static_cast<int64_t>(orig_N));
  ValueRef weight_tile_n4_ref =
      graph.add_scalar(static_cast<int64_t>(weight_tile_n4));
  // Picked once, for the sizes at build time. Resizing can shrink the output
  // below the interleaved-rows thresholds, and no other 16-channel panel
  // variant accumulates in FP32.
  ValueRef interleaved_rows_ref =
      graph.add_scalar(weight_tile_n4 == 4 && use_interleaved_rows(graph, out));

  // The weight panel variants always bind a bias, so that one variant serves
  // both cases; without a bias, a dummy tensor fills the binding.
  const bool bind_bias = has_bias || weight_tile_n4 > 0;
  std::unique_ptr<TmpTensor> dummy_bias;
  ValueRef bias = packed_bias;
  if (bind_bias && !has_bias) {
    dummy_bias = std::make_unique<TmpTensor>(
        &graph,
        std::vector<int64_t>{1},
        graph.dtype_of(out),
        graph.storage_type_of(out),
        utils::kWidthPacked);
    bias = dummy_bias->vref;
  }

  std::vector<ValueRef> read_inputs = {input, packed_weight};
  if (bind_bias) {
    read_inputs.push_back(bias);
  }

  std::vector<PushConstantDataInfo> push_constants = {
      PushConstantDataInfo(&int_params, sizeof(LinearIntParams)),
  };
  if (bind_bias) {
    push_constants.push_back(
        PushConstantDataInfo(&bias_params, sizeof(LinearBiasParams)));
  }

  vkapi::ParamsBindList shader_params = {
      graph.sizes_ubo(input), graph.sizes_ubo(out)};
  if (bind_bias) {
    shader_params.append(graph.sizes_ubo(bias));
  }

  // Resizing never adds batches.
  const bool single_batch =
      graph.dim_of(out) < 3 || graph.size_at<int64_t>(-3, out) == 1;
  vkapi::SpecVarList spec_vars;
  if (weight_tile_n4 > 0) {
    spec_vars = {has_bias, single_batch, weight_tile_n4};
  }

  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      pick_linear_shader,
      pick_linear_gwg,
      pick_linear_lwg,
      // Inputs and Outputs
      {{out, vkapi::kWrite}, {read_inputs, vkapi::kRead}},
      // Shader params buffers
      shader_params,
      // Push Constants
      push_constants,
      // Specialization Constants
      spec_vars,
      // Resize Args
      {orig_N_ref, has_bias_ref, weight_tile_n4_ref, interleaved_rows_ref},
      // Resizing Logic
      resize_linear_node));
}

void linear_packed_weight(
    ComputeGraph& graph,
    const std::vector<ValueRef>& args) {
  ValueRef input = args.at(0);
  ValueRef weight_data = args.at(1);
  ValueRef bias = args.at(2);
  ValueRef out = args.at(3);

  bool has_bias = graph.val_is_not_none(bias);
  // Coopmat shader has no partial-tile / K-tail handling: the store overruns
  // unless M and N are multiples of the output tile, and the K-loop reads past
  // the end unless K is a multiple of TILE_K. Fall back to the tiled shader
  // when alignment is not met.
  // TODO: remove this guard once the coopmat shader gains partial-tile +
  // K-tail bounds checking.
  auto input_sizes = graph.sizes_of(input);
  auto out_sizes_vec = graph.sizes_of(out);
  int64_t M =
      input_sizes.size() >= 2 ? input_sizes.at(input_sizes.size() - 2) : 1;
  int64_t K = input_sizes.back();
  int64_t N = out_sizes_vec.back();
  bool use_coopmat = is_coopmat_eligible(graph, out, M, N, K);
  const int32_t weight_tile_n4 = use_coopmat
      ? 0
      : pick_linear_weight_tile_n4(graph, input, weight_data, out);

  ValueRef packed_weight = prepack_fp_linear_weight(
      graph,
      weight_data,
      /*is_transposed=*/true,
      /*B=*/1,
      /*force_buffer=*/use_coopmat || weight_tile_n4 > 0,
      weight_tile_n4);

  ValueRef packed_bias = kDummyValueRef;
  if (has_bias) {
    // passthrough=false: always actually-prepack so the bias matches the
    // shader's expected storage/layout. The coopmat shader binds t_bias as
    // a buffer scalar array, and a passthrough on a texture-backed bias
    // would land us on a descriptor-type mismatch.
    packed_bias = prepack_standard(
        graph,
        bias,
        graph.storage_type_of(out),
        utils::kWidthPacked,
        /*passthrough=*/false);
  }

  if (use_coopmat) {
    add_linear_coopmat_node(
        graph, input, packed_weight, packed_bias, has_bias, out);
  } else {
    add_linear_tiled_node(
        graph,
        input,
        packed_weight,
        packed_bias,
        has_bias,
        out,
        /*weight_B=*/1,
        /*alpha=*/1.0f,
        /*beta=*/1.0f,
        weight_tile_n4);
  }
}

REGISTER_OPERATORS {
  VK_REGISTER_OP(aten.linear.default, linear_packed_weight);
}

} // namespace vkcompute

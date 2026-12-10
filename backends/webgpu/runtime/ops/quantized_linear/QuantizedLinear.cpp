/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/webgpu/runtime/WebGPUDevice.h>
#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>
#include <executorch/backends/webgpu/runtime/WebGPUShaderRegistry.h>
#include <executorch/backends/webgpu/runtime/WebGPUUtils.h>
#include <executorch/backends/webgpu/runtime/ops/OperatorRegistry.h>

#include <webgpu/webgpu.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

// Uniform layout matching the WGSL Params struct (16-byte aligned, 32 bytes).
struct Q4gswParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t K_packed;
  uint32_t group_size;
  uint32_t padded_N;
  uint32_t has_bias;
  uint32_t _pad;
};
static_assert(sizeof(Q4gswParams) == 32, "Q4gswParams must be 32 bytes");

// Register-tile dims; MUST match TM/TN in q4gsw_linear.wgsl.
constexpr int64_t kQ4gswTileM = 4;
constexpr int64_t kQ4gswTileN = 4;

// Shmem-GEMM tile dims; MUST match WG_M/WG_N in q4gsw_linear_gemm_shmem.wgsl.
constexpr int64_t kQ4gswShmemTileM = 32;
constexpr int64_t kQ4gswShmemTileN = 32;
// Prefill route: shmem GEMM wins large K/N; the square 2048^2 (q/o proj,
// N=2048) also wins on shmem (+~50% Canary, 10-warm/50-run; the earlier -27%
// did not reproduce), so route it via a lower N threshold while k/v (N=512)
// stays on register-tiled.
constexpr uint32_t kQ4gswShmemMinDim = 4096u;
constexpr uint32_t kQ4gswShmemNMinDim = 2048u;

// steel GEMM: 64x64 tile, 256 threads (16x16), fixed wg (no override).
constexpr uint32_t kQ4gswSteelTile = 64u;
constexpr uint32_t kQ4gswSteelBK = 16u;
constexpr uint32_t kQ4gswSteelBK64 = 64u;
constexpr uint32_t kQ4gswSteelInvocations = 256u;

constexpr const char* kQ4gswLinearShader = "q4gsw_linear";
constexpr const char* kQ4gswBicolShader = "q4gsw_linear_coop4_bicol";
constexpr const char* kQ4gswRows8Shader = "q4gsw_gemv_rows8";
constexpr const char* kQ4gswR16Shader = "q4gsw_gemv_r16";
constexpr const char* kQ4gswSg4Shader = "q4gsw_gemv_sg4";
// Small static M (a few tokens): the subgroup GEMV over 4-token tiles.
constexpr const char* kQ4gswSmallMShader = "q4gsw_gemv_sg4_m4";
constexpr uint32_t kQ4gswSmallMTokens = 4u;
constexpr const char* kQ4gswSmallM8Shader = "q4gsw_gemv_sg4_m8";
constexpr const char* kQ4gswSteelSplitkShader =
    "q4gsw_linear_gemm_steel_splitk";
constexpr const char* kQ4gswSteelHalfPwdqSplitkShader =
    "q4gsw_linear_gemm_steel_half_pwdq_splitk";
constexpr const char* kQ4gswSplitkReduceShader = "q4gsw_splitk_reduce";
// Split-K steel: used while the 64x64 tile grid is below the target workgroup
// count, with at most kQ4gswSplitkMaxSlices K slices of at least
// kQ4gswSplitkMinChunk.
constexpr uint32_t kQ4gswSplitkMaxSlices = 8u;
constexpr uint32_t kQ4gswSplitkMinChunk = 256u;
// K slices are a multiple of every GEMM's K step (steel 16, gemm2 32).
constexpr uint32_t kQ4gswSplitkChunkAlign = 64u;
// gemm2: int4 prefill GEMM with a 64x128 or 128x128 tile
// (WEBGPU_Q4_GEMM=steel|64x128|128x128).
constexpr uint32_t kQ4gswGemm2BK = 32u;
constexpr const char* kQ4gswGemmDefault = "64x128";
// Short-M route tile (q4gsw_gemm2_32x128_*_splitk) and default max live M
// (WEBGPU_Q4_SHORT_MAX).
constexpr uint32_t kQ4gswShortTileM = 32u;
constexpr uint32_t kQ4gswShortDefaultMax = 64u;
constexpr const char* kQ4gswShortShaderH = "q4gsw_gemm2_32x128_h_splitk";
constexpr const char* kQ4gswShortShaderF = "q4gsw_gemm2_32x128_f_splitk";
constexpr uint32_t kQ4gswShortStorageH = 10240u;
constexpr uint32_t kQ4gswShortStorageF = 20480u;
struct Gemm2Variant {
  const char* name;
  uint32_t tile_m;
  const char* shader_h;
  const char* shader_h_splitk;
  const char* shader_f;
  const char* shader_f_splitk;
  uint32_t storage_h;
  uint32_t storage_f;
};
constexpr Gemm2Variant kGemm2Variants[] = {
    {"64x128",
     64u,
     "q4gsw_gemm2_64x128_h",
     "q4gsw_gemm2_64x128_h_splitk",
     "q4gsw_gemm2_64x128_f",
     "q4gsw_gemm2_64x128_f_splitk",
     12288u,
     24576u},
    {"128x128",
     128u,
     "q4gsw_gemm2_128x128_h",
     "q4gsw_gemm2_128x128_h_splitk",
     "q4gsw_gemm2_128x128_f",
     "q4gsw_gemm2_128x128_f_splitk",
     16384u,
     32768u},
};
constexpr uint32_t kQ4gswSplitkDefaultTarget = 512u;
constexpr uint32_t kQ4gswSplitkDefaultMaxM = 256u;
// Upper bound on the partials scratch ([slices, M, N] f32); fewer slices when
// it would exceed it.
constexpr uint64_t kQ4gswSplitkMaxScratchBytes = 16ull << 20;
constexpr uint32_t kQ4gswSmallMMax = 16u;
// Dynamic-shape graphs: live M in [2, this] runs the small-M kernel
// (WEBGPU_Q4_SMALL_M_MAX); the lower bound applies when the split-K steel route
// is recorded (it is faster above it).
constexpr uint32_t kQ4gswSmallMDynamicMax = 64u;
constexpr uint32_t kQ4gswSmallMDynamicMaxWithSplitk = 24u;
constexpr uint32_t kQ4gswSmallMDynamicMaxWithShort = 8u;
constexpr const char* kQ4gswSg8Shader = "q4gsw_gemv_sg8";
constexpr uint32_t kQ4gswRows8Invocations = 256u;
constexpr const char* kQ4gswShmemShader = "q4gsw_linear_gemm_shmem";
constexpr const char* kQ4gswSteelShader = "q4gsw_linear_gemm_steel";
constexpr const char* kQ4gswSteelHalfShader = "q4gsw_linear_gemm_steel_half";
constexpr const char* kQ4gswSteelHalfPwdqShader =
    "q4gsw_linear_gemm_steel_half_pwdq";
constexpr const char* kQ4gswSteelHalfPwdqF16accShader =
    "q4gsw_linear_gemm_steel_half_pwdq_f16acc";
constexpr const char* kQ4gswSteelBk64Shader = "q4gsw_steel_bk64";

// One workgroup per (tile_m x tile_n) tile, no grid-stride: throw when the tile
// count would exceed the 1D dispatch limit. Shared by the steel + shmem GEMM
// routes; `kind` names the route in the error message.
uint32_t tiled_wg_count(
    WGPUDevice device,
    uint32_t m,
    uint32_t n,
    int64_t tile_m,
    int64_t tile_n,
    const char* op_name,
    const char* kind) {
  const int64_t total_wgs =
      utils::div_up<int64_t>(m, tile_m) * utils::div_up<int64_t>(n, tile_n);
  if (total_wgs > static_cast<int64_t>(utils::queried_max_workgroups(device))) {
    throw std::runtime_error(
        std::string("WebGPU ") + op_name + ": " + kind +
        " tile count exceeds the 1D dispatch limit");
  }
  return static_cast<uint32_t>(total_wgs);
}

// steel needs 256-thread workgroups; fail-closed (query ok AND >=256).
bool steel_supported(WGPUDevice device) {
  WGPULimits limits = {};
  return wgpuDeviceGetLimits(device, &limits) == WGPUStatus_Success &&
      limits.maxComputeInvocationsPerWorkgroup >= kQ4gswSteelInvocations;
}

// M == 1 GEMV kernel. sg4 / sg8 / r16 / rows8 load one vec4<u32> (32 weights)
// at a time, so they need whole 32-weight groups and 16-byte aligned rows;
// otherwise bicol. sg4 / sg8 (subgroup reductions) are the default when the
// device has subgroups of a fixed size; r16 otherwise.
// WEBGPU_Q4_GEMV=bicol|rows8|r16|sg overrides the choice; sg<R>:<G> (e.g.
// sg8:64) forces R rows per thread and row groups of G threads for every shape.
struct GemvKernel {
  const char* shader;
  const char* label;
  uint32_t rows_per_wg;
  bool fixed_wg;
  // Pipeline-overridable constant of the shader other than wg_size, if any.
  const char* const_key = nullptr;
  uint32_t const_value = 0u;
};

constexpr uint32_t kQ4gswSgInvocations = 256u;

// Subgroup GEMV for this shape, or nullptr fields when not eligible. Row-group
// width and rows per thread were picked on a discrete GPU: the 128k-row LM head
// wants many rows per workgroup, a long K wants wide row groups.
GemvKernel select_sg_gemv(
    WGPUDevice device,
    uint32_t N,
    uint32_t K,
    uint32_t padded_N,
    uint32_t forced_rpt,
    uint32_t forced_rg) {
  const WebGPUContext* ctx = get_default_webgpu_context();
  const uint32_t sg =
      ctx != nullptr && ctx->subgroups_supported ? ctx->subgroup_size : 0u;
  WGPULimits limits = {};
  if (sg < 4u || sg > 128u || (sg & (sg - 1u)) != 0u || padded_N % 4u != 0u ||
      wgpuDeviceGetLimits(device, &limits) != WGPUStatus_Success ||
      limits.maxComputeInvocationsPerWorkgroup < kQ4gswSgInvocations ||
      limits.maxComputeWorkgroupSizeX < kQ4gswSgInvocations) {
    return {nullptr, nullptr, 0u, true};
  }
  uint32_t rpt = 4u;
  uint32_t rg = 128u;
  if (N >= 32768u) {
    rpt = 8u;
    rg = 32u;
  } else if (K < 4096u && N >= 4096u) {
    rpt = 8u;
    rg = 64u;
  }
  if (forced_rpt == 4u || forced_rpt == 8u) {
    rpt = forced_rpt;
  }
  if (forced_rg == 32u || forced_rg == 64u || forced_rg == 128u ||
      forced_rg == 256u) {
    rg = forced_rg;
  }
  rg = std::max(rg, sg);
  const uint32_t rows = (kQ4gswSgInvocations / rg) * rpt;
  if (rpt == 8u) {
    return {kQ4gswSg8Shader, "linear_q4gsw_gemv_sg8", rows, true, "RG", rg};
  }
  return {kQ4gswSg4Shader, "linear_q4gsw_gemv_sg4", rows, true, "RG", rg};
}

GemvKernel select_gemv(
    WGPUDevice device,
    uint32_t N,
    uint32_t K,
    uint32_t gs,
    uint32_t K_packed,
    uint32_t padded_N) {
  static const std::string mode = [] {
    const char* v = std::getenv("WEBGPU_Q4_GEMV");
    return std::string(v != nullptr ? v : "");
  }();
  const GemvKernel bicol = {
      kQ4gswBicolShader, "linear_q4gsw_coop4_bicol", 2u, false};
  if (mode == "bicol" || K % 32u != 0u || gs % 32u != 0u ||
      K_packed * 2u != K) {
    return bicol;
  }
  if (mode == "rows8") {
    WGPULimits limits = {};
    if (wgpuDeviceGetLimits(device, &limits) != WGPUStatus_Success ||
        limits.maxComputeInvocationsPerWorkgroup < kQ4gswRows8Invocations) {
      return bicol;
    }
    return {kQ4gswRows8Shader, "linear_q4gsw_gemv_rows8", 8u, true};
  }
  if (mode.empty() || mode.rfind("sg", 0) == 0) {
    uint32_t forced_rpt = 0u;
    uint32_t forced_rg = 0u;
    const size_t colon = mode.find(':');
    if (colon != std::string::npos && colon > 2u) {
      forced_rpt =
          static_cast<uint32_t>(std::strtoul(mode.c_str() + 2, nullptr, 10));
      forced_rg = static_cast<uint32_t>(
          std::strtoul(mode.c_str() + colon + 1, nullptr, 10));
    }
    const GemvKernel sg =
        select_sg_gemv(device, N, K, padded_N, forced_rpt, forced_rg);
    if (sg.shader != nullptr) {
      return sg;
    }
  }
  return {kQ4gswR16Shader, "linear_q4gsw_gemv_r16", 16u, true};
}

bool steel_bk64_eligible(
    WGPUDevice device,
    uint32_t K,
    uint32_t N,
    uint32_t group_size,
    bool has_bias) {
  WGPULimits limits = {};
  if (wgpuDeviceGetLimits(device, &limits) != WGPUStatus_Success) {
    return false;
  }
  const WebGPUContext* context = get_default_webgpu_context();
  return utils::is_q4gsw_bk64_eligible(
      K,
      N,
      group_size,
      has_bias,
      context != nullptr && context->shader_f16_supported,
      limits.maxComputeInvocationsPerWorkgroup,
      limits.maxComputeWorkgroupStorageSize);
}

// Not grid-strided: 0 (fall back) when K%BK != 0 or over the 1D dispatch limit.
uint32_t
steel_workgroup_count(WGPUDevice device, uint32_t m, uint32_t n, uint32_t K) {
  if (K % kQ4gswSteelBK != 0u) {
    return 0u;
  }
  const uint64_t total =
      static_cast<uint64_t>((m + kQ4gswSteelTile - 1u) / kQ4gswSteelTile) *
      static_cast<uint64_t>((n + kQ4gswSteelTile - 1u) / kQ4gswSteelTile);
  const uint32_t max_count = utils::queried_max_workgroups(device);
  return (total == 0u || total > max_count) ? 0u : static_cast<uint32_t>(total);
}

uint32_t steel_bk64_workgroup_count(
    WGPUDevice device,
    uint32_t m,
    uint32_t n,
    uint32_t K) {
  if (K % kQ4gswSteelBK64 != 0u) {
    return 0u;
  }
  return steel_workgroup_count(device, m, n, K);
}

// Workgroup count for a linear_q4gsw dispatch (bicol GEMV / shmem GEMM / tiled
// GEMM), with the range/limit guards shared by the build-time path and the
// resize hook. use_gemv/use_shmem_gemm are the build-time routing decision (the
// shader/pipeline is fixed at build); the resize hook re-runs this with live m.
uint32_t compute_q4gsw_workgroup_count(
    WGPUDevice device,
    bool use_gemv,
    bool use_bk64,
    bool use_steel,
    bool use_shmem_gemm,
    uint32_t m,
    uint32_t n,
    uint32_t K,
    uint32_t wg_size,
    uint32_t gemv_rows,
    const char* op_name,
    uint32_t steel_tile_m = kQ4gswSteelTile,
    uint32_t steel_tile_n = kQ4gswSteelTile) {
  if (use_gemv) {
    // GEMV (M == 1): gemv_rows output columns per workgroup (bicol 2, rows8 8),
    // grid-strided over the column blocks.
    const uint64_t pairs =
        (static_cast<uint64_t>(n) + gemv_rows - 1u) / gemv_rows;
    if (pairs == 0u || pairs > UINT32_MAX) {
      throw std::runtime_error(
          std::string("WebGPU ") + op_name + ": N/2 out of range");
    }
    const uint32_t wgc =
        utils::clamp_workgroup_count(device, static_cast<uint32_t>(pairs));
    if (wgc == 0u) {
      throw std::runtime_error(
          std::string("WebGPU ") + op_name + ": zero GEMV dispatch");
    }
    return wgc;
  }
  if (use_bk64) {
    const uint32_t count = steel_bk64_workgroup_count(device, m, n, K);
    if (count == 0u) {
      throw std::runtime_error(
          std::string("WebGPU ") + op_name + ": invalid BK64 dispatch");
    }
    return count;
  }
  if (use_steel) {
    // steel: one workgroup per tile (64x64, or the gemm2 tile). Over-limit
    // THROWS here -- unlike the build-time steel_workgroup_count, which returns
    // 0 so the caller falls back to shmem/tiled. The routed kernel is baked
    // into the pipeline at build, so the resize path cannot switch kernels for
    // a larger live M.
    return tiled_wg_count(
        device, m, n, steel_tile_m, steel_tile_n, op_name, "steel GEMM");
  }
  if (use_shmem_gemm) {
    // shmem GEMM: one workgroup per tile.
    return tiled_wg_count(
        device,
        m,
        n,
        kQ4gswShmemTileM,
        kQ4gswShmemTileN,
        op_name,
        "shmem GEMM");
  }
  const int64_t total_tiles = utils::div_up<int64_t>(m, kQ4gswTileM) *
      utils::div_up<int64_t>(n, kQ4gswTileN);
  if (total_tiles > static_cast<int64_t>(UINT32_MAX)) {
    throw std::runtime_error(
        std::string("WebGPU ") + op_name +
        ": tile count exceeds the 1D dispatch limit");
  }
  return utils::compute_1d_workgroup_count(
      device, static_cast<uint32_t>(total_tiles), wg_size, op_name);
}

struct Q4gswExecutionState {
  Q4gswParams params;
  std::vector<int64_t> output_dims;
  size_t active_route;
  utils::WgCount active_grid;
  // Grids of the active route's dispatches (the split-K route has two).
  std::vector<utils::WgCount> route_grids;
};

// Optional routes appended to a dynamic q4gsw route group (SIZE_MAX = not
// recorded).
struct Q4gswExtraRoutes {
  size_t small_route = SIZE_MAX;
  uint32_t small_rows = 0u;
  uint32_t small_tokens = 4u;
  uint32_t small_max = 0u;
  size_t splitk_route = SIZE_MAX;
  uint32_t splitk_slices = 0u; // max K slices the scratch was sized for
  uint32_t splitk_target = 0u;
  uint32_t splitk_max_m = 0u;
  // Tile of the prefill GEMM (steel 64x64, gemm2 64x128 or 128x128).
  uint32_t gemm_tile_m = kQ4gswSteelTile;
  uint32_t gemm_tile_n = kQ4gswSteelTile;
  // Short-M route: split-K gemm2 with a 32-row tile for live M <= short_max
  // (always followed by the slice reduce, even with one slice).
  size_t short_route = SIZE_MAX;
  uint32_t short_slices = 0u;
  uint32_t short_max = 0u;
};

// K slice length for split-K at live m with a tile_m x tile_n tile, or 0 when
// the plain grid already reaches the target workgroup count (or K is too short
// to split).
uint32_t q4gsw_splitk_chunk(
    uint32_t tile_m,
    uint32_t tile_n,
    uint32_t max_slices,
    uint32_t target,
    uint32_t m,
    uint32_t N,
    uint32_t K) {
  const uint32_t tiles =
      ((m + tile_m - 1u) / tile_m) * ((N + tile_n - 1u) / tile_n);
  if (tiles >= target) {
    return 0u;
  }
  uint32_t slices = std::min(max_slices, (target + tiles - 1u) / tiles);
  slices = std::min(slices, K / kQ4gswSplitkMinChunk);
  if (slices < 2u) {
    return 0u;
  }
  const uint32_t chunk =
      ((K + slices - 1u) / slices + kQ4gswSplitkChunkAlign - 1u) /
      kQ4gswSplitkChunkAlign * kQ4gswSplitkChunkAlign;
  return (K + chunk - 1u) / chunk >= 2u ? chunk : 0u;
}

constexpr size_t kQ4gswBicolRoute = 0;
constexpr size_t kQ4gswBk64Route = 1;
constexpr size_t kQ4gswPrefillRoute = 2;
// 2-route (bicol + prefill) layout, used when the BK64 route is not recorded:
// the prefill dispatch sits at index 1, not kQ4gswPrefillRoute (the 3-route 2).
constexpr size_t kQ4gswPrefillRoute2Way = 1;

Q4gswExecutionState make_q4gsw_execution_state(
    WGPUDevice device,
    const std::vector<int64_t>& input_dims,
    uint32_t max_m,
    uint32_t K,
    uint32_t N,
    uint32_t K_packed,
    uint32_t gs,
    uint32_t padded_N,
    uint32_t has_bias,
    uint32_t wg_size,
    bool use_single_gemv,
    bool use_dual_route,
    bool record_bk64_route,
    bool bk64_eligible,
    bool prefill_use_steel,
    bool prefill_use_shmem_gemm,
    const Q4gswExtraRoutes& extra) {
  if (input_dims.empty()) {
    throw std::runtime_error("WebGPU linear_q4gsw(resize): empty input dims");
  }
  const uint64_t numel = utils::numel_of(input_dims);
  if (numel % static_cast<uint64_t>(K) != 0u) {
    throw std::runtime_error(
        "WebGPU linear_q4gsw(resize): live input numel not a multiple of K");
  }
  const uint64_t live_m = numel / static_cast<uint64_t>(K);
  if (live_m == 0u) {
    throw std::runtime_error("WebGPU linear_q4gsw(resize): live M == 0");
  }
  if (live_m > max_m) {
    throw std::runtime_error(
        "WebGPU linear_q4gsw(resize): live M exceeds the build-time max");
  }
  const uint32_t m = static_cast<uint32_t>(live_m);
  const bool use_gemv = use_single_gemv || (use_dual_route && m == 1u);
  const bool use_bk64 = !use_gemv && bk64_eligible &&
      utils::is_q4gsw_bk64_live_m(m) &&
      steel_bk64_workgroup_count(device, m, N, K) > 0u;
  const uint32_t workgroup_count = compute_q4gsw_workgroup_count(
      device,
      use_gemv,
      use_bk64,
      !use_gemv && !use_bk64 && prefill_use_steel,
      !use_gemv && !use_bk64 && prefill_use_shmem_gemm,
      m,
      N,
      K,
      wg_size,
      select_gemv(device, N, K, gs, K_packed, padded_N).rows_per_wg,
      "linear_q4gsw(resize)",
      extra.gemm_tile_m,
      extra.gemm_tile_n);

  Q4gswExecutionState state = {};
  state.params.M = m;
  state.params.N = N;
  state.params.K = K;
  state.params.K_packed = K_packed;
  state.params.group_size = gs;
  state.params.padded_N = padded_N;
  state.params.has_bias = has_bias;
  state.output_dims = input_dims;
  state.output_dims.back() = static_cast<int64_t>(N);
  state.active_route = use_dual_route
      ? (use_gemv ? kQ4gswBicolRoute
                  : (record_bk64_route
                         ? (use_bk64 ? kQ4gswBk64Route : kQ4gswPrefillRoute)
                         : kQ4gswPrefillRoute2Way))
      : 0u;
  state.active_grid = {workgroup_count, 1u};
  state.route_grids = {state.active_grid};
  if (use_dual_route && !use_gemv) {
    if (extra.small_route != SIZE_MAX && m <= extra.small_max) {
      // Small live M: the multi-token GEMV.
      state.active_route = extra.small_route;
      state.active_grid = {
          utils::clamp_workgroup_count(
              device, (N + extra.small_rows - 1u) / extra.small_rows),
          (m + extra.small_tokens - 1u) / extra.small_tokens};
      state.route_grids = {state.active_grid};
    } else if (
        !use_bk64 && prefill_use_steel && extra.short_route != SIZE_MAX &&
        m <= extra.short_max) {
      // Short live M: split-K gemm2 with the 32-row tile, then the slice
      // reduce.
      uint32_t chunk = q4gsw_splitk_chunk(
          kQ4gswShortTileM,
          128u,
          extra.short_slices,
          extra.splitk_target,
          m,
          N,
          K);
      if (chunk == 0u) {
        chunk = K;
      }
      state.active_route = extra.short_route;
      state.params._pad = chunk;
      state.active_grid = {
          ((m + kQ4gswShortTileM - 1u) / kQ4gswShortTileM) *
              ((N + 127u) / 128u),
          (K + chunk - 1u) / chunk};
      const uint32_t vec4s = (m * N) / 4u;
      state.route_grids = {
          state.active_grid,
          {utils::clamp_workgroup_count(device, (vec4s + 255u) / 256u), 1u}};
    } else if (!use_bk64 && prefill_use_steel) {
      const uint32_t chunk =
          extra.splitk_route == SIZE_MAX || m > extra.splitk_max_m
          ? 0u
          : q4gsw_splitk_chunk(
                extra.gemm_tile_m,
                extra.gemm_tile_n,
                extra.splitk_slices,
                extra.splitk_target,
                m,
                N,
                K);
      if (chunk != 0u) {
        // Split-K steel (K slices on grid y), then the slice reduce.
        state.active_route = extra.splitk_route;
        state.params._pad = chunk;
        state.active_grid = {workgroup_count, (K + chunk - 1u) / chunk};
        const uint32_t vec4s = (m * N) / 4u;
        state.route_grids = {
            state.active_grid,
            {utils::clamp_workgroup_count(device, (vec4s + 255u) / 256u), 1u}};
      }
    }
  }
  return state;
}

struct Q4gswResizeContext {
  int in_id;
  int out_id;
  uint32_t max_m;
  uint32_t K;
  uint32_t N;
  uint32_t K_packed;
  uint32_t group_size;
  uint32_t padded_N;
  uint32_t has_bias;
  uint32_t wg_size;
  bool use_single_gemv;
  bool use_dual_route;
  bool record_bk64_route;
  bool bk64_eligible;
  bool prefill_use_steel;
  bool prefill_use_shmem_gemm;
  Q4gswExtraRoutes extra;
  size_t dispatch_idx;
  size_t route_group;
  WGPUBuffer params_buffer;
};

void resize_q4gsw(WebGPUGraph& graph, const Q4gswResizeContext& context) {
  const Q4gswExecutionState state = make_q4gsw_execution_state(
      graph.device(),
      graph.cur_dims(context.in_id),
      context.max_m,
      context.K,
      context.N,
      context.K_packed,
      context.group_size,
      context.padded_N,
      context.has_bias,
      context.wg_size,
      context.use_single_gemv,
      context.use_dual_route,
      context.record_bk64_route,
      context.bk64_eligible,
      context.prefill_use_steel,
      context.prefill_use_shmem_gemm,
      context.extra);
  graph.write_params(
      context.params_buffer, 0, &state.params, sizeof(state.params));
  if (context.use_dual_route) {
    graph.select_dispatch_route(
        context.route_group, state.active_route, state.route_grids);
  } else {
    auto& dispatch = graph.dispatch_at(context.dispatch_idx);
    dispatch.workgroup_count_x = state.active_grid.x;
    dispatch.workgroup_count_y = state.active_grid.y;
  }
  graph.set_cur_dims(context.out_id, state.output_dims);
}

// et_vk.linear_q4gsw args: [in, weight, scales, group_size, bias, out].
void q4gsw_linear_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int in_id = args.at(0);
  const int weight_id = args.at(1);
  const int scales_id = args.at(2);
  const int group_size_id = args.at(3);
  const int bias_id = args.at(4);
  const int out_id = args.at(5);

  WGPUDevice device = graph.device();

  const auto& in = graph.get_tensor(in_id);
  const auto& weight = graph.get_tensor(weight_id);
  const auto& scales = graph.get_tensor(scales_id);
  const auto& out = graph.get_tensor(out_id);

  if (in.dims.empty() || weight.dims.size() < 2 || scales.dims.size() < 2) {
    throw std::runtime_error("WebGPU linear_q4gsw: malformed input dims");
  }

  // Shapes from the tensors' own dims (no dtype field at runtime).
  const uint32_t K = static_cast<uint32_t>(in.dims.back());
  if (K == 0) {
    throw std::runtime_error("WebGPU linear_q4gsw: K == 0");
  }
  uint64_t in_numel = 1;
  for (int64_t d : in.dims) {
    in_numel *= static_cast<uint64_t>(d);
  }
  const uint32_t M = static_cast<uint32_t>(in_numel / K);
  if (in_numel % K != 0) {
    throw std::runtime_error(
        "WebGPU linear_q4gsw: input numel not a multiple of K");
  }
  const uint32_t N = static_cast<uint32_t>(weight.dims[0]);
  const uint32_t K_packed = static_cast<uint32_t>(weight.dims[1]);
  const uint32_t num_groups = static_cast<uint32_t>(scales.dims[0]);
  const uint32_t padded_N = static_cast<uint32_t>(scales.dims[1]);
  if (M == 0 || N == 0) {
    throw std::runtime_error("WebGPU linear_q4gsw: M or N == 0");
  }
  // int4 packing is 2 nibbles/byte, so K_packed must be ceil(K/2) (guards OOB).
  if (K_packed != (K + 1) / 2) {
    throw std::runtime_error("WebGPU linear_q4gsw: K_packed must be ceil(K/2)");
  }
  // Weight is read as array<u32>; a non-multiple-of-4 byte count over-reads.
  if ((static_cast<uint64_t>(N) * K_packed) % 4u != 0u) {
    throw std::runtime_error(
        "WebGPU linear_q4gsw: N*K_packed must be a multiple of 4 (u32-packed)");
  }

  // fp32-only byte-size guards (no runtime dtype); fp16 scales -> bail.
  const uint64_t scales_numel =
      static_cast<uint64_t>(num_groups) * static_cast<uint64_t>(padded_N);
  const uint64_t weight_numel =
      static_cast<uint64_t>(N) * static_cast<uint64_t>(K_packed);
  if (in.nbytes != in_numel * sizeof(float) ||
      out.nbytes != static_cast<uint64_t>(M) * N * sizeof(float) ||
      scales.nbytes != scales_numel * sizeof(float) ||
      weight.nbytes != weight_numel) {
    throw std::runtime_error(
        "WebGPU linear_q4gsw: fp32-only (byte-size mismatch)");
  }

  int64_t group_size = 0;
  if (graph.get_value_type(group_size_id) == WebGPUGraph::ValueType::Int) {
    group_size = graph.get_int(group_size_id);
  }
  if (group_size <= 0) {
    throw std::runtime_error("WebGPU linear_q4gsw: group_size <= 0");
  }
  // scales is indexed [(k/group_size)*padded_N + n]; guard the table bounds.
  const uint32_t gs = static_cast<uint32_t>(group_size);
  if (num_groups < (K + gs - 1u) / gs || padded_N < N) {
    throw std::runtime_error(
        "WebGPU linear_q4gsw: scales dims too small for K/N");
  }

  // Optional bias: real buffer if present, else a dummy for the fixed layout.
  uint32_t has_bias = 0;
  WGPUBuffer bias_buffer = nullptr;
  uint64_t bias_size = 4;
  if (graph.get_value_type(bias_id) == WebGPUGraph::ValueType::Tensor) {
    const auto& bias = graph.get_tensor(bias_id);
    if (bias.buffer == nullptr || bias.nbytes < N * sizeof(float)) {
      throw std::runtime_error(
          "WebGPU linear_q4gsw: bias present but null/undersized");
    }
    has_bias = 1;
    bias_buffer = bias.buffer;
    bias_size = bias.nbytes;
  }
  if (bias_buffer == nullptr) {
    bias_buffer = graph.create_scratch_buffer(4);
  }

  // M==1 -> bicol GEMV; M>1 -> BK64 for exact Llama projections/M values,
  // otherwise steel GEMM (preferred), shmem, or tiled.
  const uint32_t wg_size = utils::clamp_workgroup_size(
      device, get_webgpu_shader_info(kQ4gswLinearShader).workgroup_size_x);
  const bool bicol_eligible = K % 8u == 0u && gs % 8u == 0u;
  const GemvKernel gemv = select_gemv(device, N, K, gs, K_packed, padded_N);
  {
    // Logs each decode GEMV kernel once, the first time it is chosen.
    static std::set<std::string> logged;
    if (logged.insert(gemv.label).second) {
      const WebGPUContext* ctx = get_default_webgpu_context();
      ET_LOG(
          Info,
          "WebGPU q4gsw decode GEMV: %s (subgroups %d, size %u)",
          gemv.label,
          ctx != nullptr && ctx->subgroups_supported ? 1 : 0,
          ctx != nullptr ? ctx->subgroup_size : 0u);
    }
  }
  const bool use_rows8 = gemv.fixed_wg;
  // The small-M (multi-token GEMV) routes. Default off on Apple GPUs, where
  // they measured several times slower than the GEMMs at M = 20.
  // WEBGPU_Q4_SMALL_M=1 / 0 forces them on / off.
  static const bool small_m_enabled = [] {
    const char* v = std::getenv("WEBGPU_Q4_SMALL_M");
    if (v != nullptr) {
      return std::string(v) != "0";
    }
    const WebGPUContext* ctx = get_default_webgpu_context();
    const bool on = ctx == nullptr ||
        ctx->adapter_vendor.find("apple") == std::string::npos;
    if (!on) {
      ET_LOG(
          Info,
          "WebGPU q4gsw: small-M route off by default for adapter vendor '%s'",
          ctx->adapter_vendor.c_str());
    }
    return on;
  }();
  // 0 = unset (the default depends on whether split-K is recorded).
  static const uint32_t small_m_max_env = [] {
    const char* v = std::getenv("WEBGPU_Q4_SMALL_M_MAX");
    return v == nullptr ? 0u
                        : static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
  }();
  const bool small_m_max_set = std::getenv("WEBGPU_Q4_SMALL_M_MAX") != nullptr;
  // Token tile of the dynamic small-M route: 4 or 8 tokens per workgroup row.
  static const uint32_t small_m_tile = [] {
    const char* v = std::getenv("WEBGPU_Q4_SMALL_M_TILE");
    return v != nullptr && std::string(v) == "8" ? 8u : 4u;
  }();
  // Split-K steel for dynamic graphs: WEBGPU_Q4_SPLITK=0 disables it;
  // WEBGPU_Q4_SPLITK_TARGET is the workgroup count it aims for,
  // WEBGPU_Q4_SPLITK_MAX_M the largest live M it serves.
  static const bool splitk_enabled = [] {
    const char* v = std::getenv("WEBGPU_Q4_SPLITK");
    return v == nullptr || std::string(v) != "0";
  }();
  static const uint32_t splitk_target = [] {
    const char* v = std::getenv("WEBGPU_Q4_SPLITK_TARGET");
    return v == nullptr ? kQ4gswSplitkDefaultTarget
                        : static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
  }();
  static const uint32_t splitk_max_m = [] {
    const char* v = std::getenv("WEBGPU_Q4_SPLITK_MAX_M");
    return v == nullptr ? kQ4gswSplitkDefaultMaxM
                        : static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
  }();
  const char* gemv_shader_name = gemv.shader;
  const char* gemv_label = gemv.label;
  const bool use_gemv = M == 1u && bicol_eligible;
  const bool use_dual_route = utils::should_record_q4gsw_dual_route(
      M,
      bicol_eligible,
      graph.has_dynamic_shapes(),
      graph.config().record_q4gsw_decode_route);
  const bool bk64_eligible =
      steel_bk64_eligible(device, K, N, gs, has_bias != 0u);
  const bool record_bk64_route = use_dual_route && bk64_eligible && M >= 128u;
  const bool use_small_m = small_m_enabled && !use_dual_route && M >= 2u &&
      M <= kQ4gswSmallMMax && !graph.has_dynamic_shapes() &&
      gemv.const_key != nullptr && gemv.const_value >= 32u;
  const bool record_small_m_route = use_dual_route && small_m_enabled &&
      (!small_m_max_set || small_m_max_env >= 2u) &&
      gemv.const_key != nullptr && gemv.const_value >= 32u;
  const uint32_t small_m_rows =
      record_small_m_route ? (kQ4gswSgInvocations / gemv.const_value) * 4u : 0u;
  const bool use_bk64 = !use_gemv && bk64_eligible &&
      utils::is_q4gsw_bk64_live_m(M) &&
      steel_bk64_workgroup_count(device, M, N, K) > 0u;
  // GEMV (bicol) is a pow2 tree reduction; compute its size only when used.
  const uint32_t gemv_wg_size = (use_gemv || use_dual_route)
      ? utils::clamp_workgroup_size_pow2(
            device, get_webgpu_shader_info(kQ4gswBicolShader).workgroup_size_x)
      : 0u;
  // steel (256-thread) is the preferred M>1 prefill GEMM; 0 count = ineligible.
  const bool use_steel = !use_gemv && steel_supported(device) &&
      steel_workgroup_count(device, M, N, K) > 0u;
  // shmem GEMM is now a FALLBACK, not dead: steel shadows it whenever eligible,
  // so shmem only wins when steel is ineligible (K % 16 != 0, or a
  // <256-invocation device such as SwiftShader) and the shape still hits the
  // large K/N thresholds; otherwise the register-tiled path handles it.
  const bool use_shmem_gemm = !use_gemv && !use_steel &&
      (K >= kQ4gswShmemMinDim || N >= kQ4gswShmemNMinDim);
  const char* prefill_shader_name = use_steel ? kQ4gswSteelShader
      : use_shmem_gemm                        ? kQ4gswShmemShader
                                              : kQ4gswLinearShader;
  const char* shader_name = use_gemv ? gemv_shader_name
      : use_bk64                     ? kQ4gswSteelBk64Shader
      : use_steel                    ? kQ4gswSteelShader
      : use_shmem_gemm               ? kQ4gswShmemShader
                                     : kQ4gswLinearShader;
  // f16-multiply steel: only when the device negotiated shader-f16; else the
  // f32 steel kernel runs (fail-closed). Same bindings and tile.
  if (use_steel) {
    const WebGPUContext* ctx = get_default_webgpu_context();
    if (ctx != nullptr && ctx->shader_f16_supported) {
      // Packed-word dequant: bit-exact to the steel `half` kernel but loads
      // each u32 weight word once + hoists the per-column scale (half re-reads
      // them ~8x/~16x). Needs group_size % BK == 0 so the hoisted scale is
      // constant across the BK tile; else the per-nibble `half` kernel.
      prefill_shader_name = (gs % kQ4gswSteelBK == 0u)
          ? kQ4gswSteelHalfPwdqShader
          : kQ4gswSteelHalfShader;
      if (!use_bk64) {
        shader_name = prefill_shader_name;
      }
    }
  }
  // f16-accumulate: pwdq staging with an f16 register accumulator.
  // Lossy (f16 accumulate over K) -> opt-in via the enable_f16_accumulate_gemm
  // runtime spec (default off), gated on the negotiated shader-f16 feature and
  // group_size % BK == 0 (same hoisted-scale requirement as pwdq). Overrides
  // the f32-accumulate steel kernels.
  if (use_steel && graph.f16_accumulate_gemm() && (gs % kQ4gswSteelBK == 0u)) {
    const WebGPUContext* ctx = get_default_webgpu_context();
    if (ctx != nullptr && ctx->shader_f16_supported) {
      prefill_shader_name = kQ4gswSteelHalfPwdqF16accShader;
      if (!use_bk64) {
        shader_name = prefill_shader_name;
      }
    }
  }

  // gemm2 in place of steel (f32-accumulate steel kernels only; the opt-in
  // f16-accumulate and BK64 kernels keep steel).
  static const std::string gemm_choice = [] {
    const char* v = std::getenv("WEBGPU_Q4_GEMM");
    return std::string(v != nullptr ? v : kQ4gswGemmDefault);
  }();
  const Gemm2Variant* gemm2 = nullptr;
  const char* gemm2_splitk = nullptr;
  if (use_steel && K % kQ4gswGemm2BK == 0u && gs % kQ4gswGemm2BK == 0u &&
      N % 4u == 0u &&
      (prefill_shader_name == kQ4gswSteelHalfPwdqShader ||
       prefill_shader_name == kQ4gswSteelShader)) {
    const bool f16 = prefill_shader_name == kQ4gswSteelHalfPwdqShader;
    WGPULimits limits = {};
    const bool limits_ok =
        wgpuDeviceGetLimits(device, &limits) == WGPUStatus_Success;
    for (const Gemm2Variant& v : kGemm2Variants) {
      const char* shader = f16 ? v.shader_h : v.shader_f;
      const uint32_t storage = f16 ? v.storage_h : v.storage_f;
      if (gemm_choice == v.name && shader != nullptr && limits_ok &&
          limits.maxComputeWorkgroupStorageSize >= storage &&
          limits.maxComputeInvocationsPerWorkgroup >= 256u &&
          limits.maxComputeWorkgroupSizeX >= 256u) {
        gemm2 = &v;
        prefill_shader_name = shader;
        gemm2_splitk = f16 ? v.shader_h_splitk : v.shader_f_splitk;
        if (!use_bk64) {
          shader_name = prefill_shader_name;
        }
      }
    }
  }

  if (use_steel) {
    // Logs each prefill GEMM kernel once, the first time it is chosen.
    static std::set<std::string> logged_gemm;
    if (logged_gemm.insert(prefill_shader_name).second) {
      ET_LOG(Info, "WebGPU q4gsw prefill GEMM: %s", prefill_shader_name);
    }
  }
  const char* splitk_shader_name = nullptr;
  const char* short_shader_name = nullptr;
  Q4gswExtraRoutes extra;
  if (gemm2 != nullptr) {
    extra.gemm_tile_m = gemm2->tile_m;
    extra.gemm_tile_n = 128u;
  }
  {
    size_t next_route = record_bk64_route ? 3u : 2u;
    if (record_small_m_route) {
      extra.small_route = next_route++;
      extra.small_rows = small_m_rows;
      extra.small_tokens = small_m_tile;
    }
    const char* splitk_shader = gemm2 != nullptr ? gemm2_splitk
        : prefill_shader_name == kQ4gswSteelHalfPwdqShader
        ? kQ4gswSteelHalfPwdqSplitkShader
        : (prefill_shader_name == kQ4gswSteelShader ? kQ4gswSteelSplitkShader
                                                    : nullptr);
    const uint32_t col_tiles = (N + extra.gemm_tile_n - 1u) / extra.gemm_tile_n;
    const uint32_t cap_m = std::max(1u, std::min(splitk_max_m, M));
    const uint64_t slice_bytes =
        static_cast<uint64_t>(cap_m) * N * sizeof(float);
    const uint32_t slices = static_cast<uint32_t>(std::min<uint64_t>(
        std::min(
            kQ4gswSplitkMaxSlices,
            std::min(
                (splitk_target + col_tiles - 1u) / col_tiles,
                K / kQ4gswSplitkMinChunk)),
        kQ4gswSplitkMaxScratchBytes / slice_bytes));
    if (use_dual_route && use_steel && splitk_enabled &&
        splitk_shader != nullptr && N % 4u == 0u && slices >= 2u &&
        splitk_max_m >= 2u) {
      extra.splitk_route = next_route++;
      extra.splitk_slices = slices;
      extra.splitk_target = splitk_target;
      extra.splitk_max_m = std::min(splitk_max_m, M);
      splitk_shader_name = splitk_shader;
    }
    static const uint32_t short_max_env = [] {
      const char* v = std::getenv("WEBGPU_Q4_SHORT_MAX");
      return v == nullptr ? kQ4gswShortDefaultMax
                          : static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    }();
    if (gemm2 != nullptr && extra.splitk_route != SIZE_MAX &&
        short_max_env >= 2u) {
      const bool f16 = gemm2_splitk == gemm2->shader_h_splitk;
      WGPULimits limits = {};
      const uint32_t storage = f16 ? kQ4gswShortStorageH : kQ4gswShortStorageF;
      const uint32_t short_m = std::min(short_max_env, M);
      const uint64_t short_slice_bytes =
          static_cast<uint64_t>(short_m) * N * sizeof(float);
      const uint32_t short_slices = static_cast<uint32_t>(std::max<uint64_t>(
          1u,
          std::min<uint64_t>(
              std::min(
                  kQ4gswSplitkMaxSlices,
                  std::max(1u, K / kQ4gswSplitkMinChunk)),
              kQ4gswSplitkMaxScratchBytes / short_slice_bytes)));
      if (wgpuDeviceGetLimits(device, &limits) == WGPUStatus_Success &&
          limits.maxComputeWorkgroupStorageSize >= storage) {
        extra.short_route = next_route++;
        extra.short_slices = short_slices;
        extra.short_max = short_m;
        short_shader_name = f16 ? kQ4gswShortShaderH : kQ4gswShortShaderF;
      }
    }
    if (extra.small_route != SIZE_MAX) {
      extra.small_max = small_m_max_set    ? small_m_max_env
          : extra.short_route != SIZE_MAX  ? kQ4gswSmallMDynamicMaxWithShort
          : extra.splitk_route != SIZE_MAX ? kQ4gswSmallMDynamicMaxWithSplitk
                                           : kQ4gswSmallMDynamicMax;
    }
  }
  const Q4gswExecutionState initial_state = make_q4gsw_execution_state(
      device,
      in.dims,
      M,
      K,
      N,
      K_packed,
      gs,
      padded_N,
      has_bias,
      wg_size,
      use_gemv,
      use_dual_route,
      record_bk64_route,
      bk64_eligible,
      use_steel,
      use_shmem_gemm,
      extra);

  WGPUBuffer params_buffer = graph.create_params_buffer(initial_state.params);
  const std::vector<utils::BindingSpec> bindings = {
      {0, WGPUBufferBindingType_Storage, out.buffer, out.nbytes},
      {1, WGPUBufferBindingType_ReadOnlyStorage, in.buffer, in.nbytes},
      {2, WGPUBufferBindingType_ReadOnlyStorage, weight.buffer, weight.nbytes},
      {3, WGPUBufferBindingType_ReadOnlyStorage, scales.buffer, scales.nbytes},
      {4, WGPUBufferBindingType_ReadOnlyStorage, bias_buffer, bias_size},
      {5, WGPUBufferBindingType_Uniform, params_buffer, sizeof(Q4gswParams)},
  };
  auto make_bundle =
      [&](const char* source, bool fixed_wg, uint32_t override_wg_size) {
        const WGPUConstantEntry wg_size_constant =
            utils::make_wg_size_constant(override_wg_size);
        return utils::make_compute_pipeline(
            device,
            source,
            bindings,
            fixed_wg ? nullptr : &wg_size_constant,
            fixed_wg ? 0u : 1u);
      };
  auto make_shared_bundle =
      [&](const char* source,
          const utils::ComputePipelineBundle& shared_resources,
          bool fixed_wg,
          uint32_t override_wg_size) {
        const WGPUConstantEntry wg_size_constant =
            utils::make_wg_size_constant(override_wg_size);
        return utils::make_compute_pipeline(
            device,
            source,
            shared_resources,
            fixed_wg ? nullptr : &wg_size_constant,
            fixed_wg ? 0u : 1u);
      };

  // The GEMV pipeline: bicol takes wg_size, the subgroup kernels their
  // row-group width; r16 / rows8 take no constant.
  auto make_gemv_bundle = [&]() {
    WGPUConstantEntry constant = utils::make_wg_size_constant(gemv_wg_size);
    uint32_t count = use_rows8 ? 0u : 1u;
    if (gemv.const_key != nullptr) {
      constant.key = {gemv.const_key, WGPU_STRLEN};
      constant.value = static_cast<double>(gemv.const_value);
      count = 1u;
    }
    return utils::make_compute_pipeline(
        device,
        get_webgpu_shader_info(gemv_shader_name).source,
        bindings,
        count != 0u ? &constant : nullptr,
        count);
  };

  const bool fixed_prefill_wg = use_steel || use_shmem_gemm;
  const char* prefill_label = gemm2 != nullptr ? "linear_q4gsw_gemm2"
      : use_steel                              ? "linear_q4gsw_steel"
      : use_shmem_gemm                         ? "linear_q4gsw_shmem"
                                               : "linear_q4gsw_tiled";
  size_t dispatch_idx = 0;
  size_t route_group = 0;
  if (use_dual_route) {
    utils::ComputePipelineBundle bicol_bundle = make_gemv_bundle();
    const size_t bicol_idx = graph.add_dispatch(
        {bicol_bundle.pipeline,
         bicol_bundle.bind_group,
         initial_state.active_grid.x,
         gemv_label,
         initial_state.active_grid.y});
    size_t bk64_idx = 0;
    if (record_bk64_route) {
      utils::ComputePipelineBundle bk64_bundle = make_shared_bundle(
          get_webgpu_shader_info(kQ4gswSteelBk64Shader).source,
          bicol_bundle,
          true,
          0u);
      bk64_idx = graph.add_dispatch(
          {bk64_bundle.pipeline,
           bk64_bundle.bind_group,
           initial_state.active_grid.x,
           "linear_q4gsw_bk64",
           initial_state.active_grid.y});
    }
    utils::ComputePipelineBundle prefill_bundle = make_shared_bundle(
        get_webgpu_shader_info(prefill_shader_name).source,
        bicol_bundle,
        fixed_prefill_wg,
        wg_size);
    const size_t prefill_idx = graph.add_dispatch(
        {prefill_bundle.pipeline,
         prefill_bundle.bind_group,
         initial_state.active_grid.x,
         prefill_label,
         initial_state.active_grid.y});
    std::vector<utils::DispatchRange> routes = {{bicol_idx, bicol_idx + 1}};
    if (record_bk64_route) {
      routes.push_back({bk64_idx, bk64_idx + 1});
    }
    routes.push_back({prefill_idx, prefill_idx + 1});
    if (record_small_m_route) {
      WGPUConstantEntry constant = utils::make_wg_size_constant(0u);
      constant.key = {gemv.const_key, WGPU_STRLEN};
      constant.value = static_cast<double>(gemv.const_value);
      utils::ComputePipelineBundle small_bundle = utils::make_compute_pipeline(
          device,
          get_webgpu_shader_info(
              small_m_tile == 8u ? kQ4gswSmallM8Shader : kQ4gswSmallMShader)
              .source,
          bicol_bundle,
          &constant,
          1u);
      const size_t small_idx = graph.add_dispatch(
          {small_bundle.pipeline,
           small_bundle.bind_group,
           initial_state.active_grid.x,
           small_m_tile == 8u ? "linear_q4gsw_gemv_sg4_m8"
                              : "linear_q4gsw_gemv_sg4_m4",
           initial_state.active_grid.y});
      routes.push_back({small_idx, small_idx + 1});
    }
    // A split-K route: the K-slice kernel writing partials [slices, M, N] to
    // pooled scratch (released when this op is built; the two dispatches are
    // its only users), then the reduce.
    auto record_split_route = [&](const char* shader,
                                  uint64_t part_bytes,
                                  const char* label) {
      WebGPUGraph::ScopedScratch part(
          &graph, graph.acquire_scratch(part_bytes));
      std::vector<utils::BindingSpec> split_bindings = bindings;
      split_bindings[0] = {
          0, WGPUBufferBindingType_Storage, part.buf, part_bytes};
      utils::ComputePipelineBundle split_bundle = utils::make_compute_pipeline(
          device, get_webgpu_shader_info(shader).source, split_bindings);
      const size_t split_idx = graph.add_dispatch(
          {split_bundle.pipeline,
           split_bundle.bind_group,
           initial_state.active_grid.x,
           label,
           initial_state.active_grid.y});
      const std::vector<utils::BindingSpec> reduce_bindings = {
          {0, WGPUBufferBindingType_Storage, out.buffer, out.nbytes},
          {1, WGPUBufferBindingType_ReadOnlyStorage, part.buf, part_bytes},
          {2, WGPUBufferBindingType_ReadOnlyStorage, bias_buffer, bias_size},
          {3,
           WGPUBufferBindingType_Uniform,
           params_buffer,
           sizeof(Q4gswParams)},
      };
      utils::ComputePipelineBundle reduce_bundle = utils::make_compute_pipeline(
          device,
          get_webgpu_shader_info(kQ4gswSplitkReduceShader).source,
          reduce_bindings);
      graph.add_dispatch(
          {reduce_bundle.pipeline,
           reduce_bundle.bind_group,
           1u,
           "linear_q4gsw_splitk_reduce",
           1u});
      routes.push_back({split_idx, split_idx + 2});
    };
    if (extra.splitk_route != SIZE_MAX) {
      record_split_route(
          splitk_shader_name,
          static_cast<uint64_t>(extra.splitk_slices) * extra.splitk_max_m * N *
              sizeof(float),
          gemm2 != nullptr ? "linear_q4gsw_gemm2_splitk"
                           : "linear_q4gsw_steel_splitk");
    }
    if (extra.short_route != SIZE_MAX) {
      record_split_route(
          short_shader_name,
          static_cast<uint64_t>(extra.short_slices) * extra.short_max * N *
              sizeof(float),
          "linear_q4gsw_gemm2_short");
    }
    route_group = graph.register_dispatch_route_group(routes);
    graph.select_dispatch_route(
        route_group, initial_state.active_route, initial_state.route_grids);
  } else if (use_small_m) {
    WGPUConstantEntry constant = utils::make_wg_size_constant(0u);
    constant.key = {"RG", WGPU_STRLEN};
    constant.value = static_cast<double>(gemv.const_value);
    utils::ComputePipelineBundle bundle = utils::make_compute_pipeline(
        device,
        get_webgpu_shader_info(kQ4gswSmallMShader).source,
        bindings,
        &constant,
        1u);
    const uint32_t rows =
        (kQ4gswSgInvocations / gemv.const_value) * kQ4gswSmallMTokens;
    const uint32_t blocks =
        utils::clamp_workgroup_count(device, (N + rows - 1u) / rows);
    dispatch_idx = graph.add_dispatch(
        {bundle.pipeline,
         bundle.bind_group,
         blocks,
         "linear_q4gsw_gemv_sg4_m4",
         (M + kQ4gswSmallMTokens - 1u) / kQ4gswSmallMTokens});
    graph.add_tensor_resize_hook(
        in_id,
        [in_id, out_id, K, M, out_dims = initial_state.output_dims](
            WebGPUGraph& g) {
          if (utils::numel_of(g.cur_dims(in_id)) !=
              static_cast<uint64_t>(M) * K) {
            throw std::runtime_error(
                "WebGPU linear_q4gsw: small-M route needs a fixed M");
          }
          g.set_cur_dims(out_id, out_dims);
        });
    return;
  } else {
    const bool fixed_wg = use_bk64 || fixed_prefill_wg;
    utils::ComputePipelineBundle bundle = use_gemv
        ? make_gemv_bundle()
        : make_bundle(
              get_webgpu_shader_info(shader_name).source, fixed_wg, wg_size);
    dispatch_idx = graph.add_dispatch(
        {bundle.pipeline,
         bundle.bind_group,
         initial_state.active_grid.x,
         use_gemv ? gemv_label
                  : (use_bk64 ? "linear_q4gsw_bk64" : prefill_label),
         initial_state.active_grid.y});
  }

  // Dynamic shapes: recompute one shared Params block and select exactly one
  // writer. The prefill pipeline remains the route chosen from max M.
  const Q4gswResizeContext resize_context = {
      in_id,
      out_id,
      M,
      K,
      N,
      K_packed,
      gs,
      padded_N,
      has_bias,
      wg_size,
      use_gemv,
      use_dual_route,
      record_bk64_route,
      bk64_eligible,
      use_steel,
      use_shmem_gemm,
      extra,
      dispatch_idx,
      route_group,
      params_buffer};
  graph.add_tensor_resize_hook(in_id, [resize_context](WebGPUGraph& g) {
    resize_q4gsw(g, resize_context);
  });
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(et_vk.linear_q4gsw.default, q4gsw_linear_impl);
}

} // namespace executorch::backends::webgpu

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/linear/qw/wmma/CoopmatFamily.h>

namespace vkcompute {

namespace {

bool has_shape(
    const CoopmatDeviceKey& device,
    const uint32_t m,
    const uint32_t n,
    const uint32_t k,
    const CoopmatComponentType ab,
    const CoopmatComponentType result) {
  for (const CoopmatShape& s : device.coopmat_shapes) {
    if (s.m == m && s.n == n && s.k == k && s.ab == ab && s.result == result) {
      return true;
    }
  }
  return false;
}

// The pipeline sets the kernel's subgroup size as its required size, even
// when it is the default one.
bool subgroup_size_available(
    const CoopmatDeviceKey& device,
    const uint32_t size) {
  return device.subgroup_size_control &&
      device.compute_required_subgroup_size &&
      size >= device.min_subgroup_size && size <= device.max_subgroup_size;
}

//
// Intel Xe2 rows. MMA 8x16x16 / 8x16x32 (the only fp16 / int8 cooperative
// matrix shapes Xe2 exposes), subgroup 16.
//
// The 4w rows accumulate in fp16 at every K. Max |error| against the CPU
// reference (M = 256, 5 seeds, Arc B580): 0.12 at K = 8192, 0.13 at K = 9216
// and 0.23 at K = 14336 (Llama 3.1 8B down projection), vs. 0.008 for the
// NVIDIA fp32-accumulation row below and 0.77 for main's q4gsw GEMM on the
// same device at K = 14336.
//

// Weight-heavy projections run their workgroups in blocks of N tiles. The
// threshold lies between the largest shape where the blocked order is slower
// (K * N = 16.8e6) and the smallest where it is faster (21.2e6) on both the
// Arc B580 and the Arc Pro B70.
bool xe2_weight_heavy(const WmmaShape& s) {
  return s.K * s.N >= 20000000;
}

const std::vector<WmmaRow>& xe2_rows() {
  static const std::vector<WmmaRow> rows = {
      // 4w, texture3d: banded drain, 8 x 2 subgroups.
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_t128x128k16g82s16m8flib",
       {128, 128, 16, 8, 2, 16, 8},
       kWmmaTex3dTex2d,
       {18432, 0},
       nullptr,
       /*rowmajor_a=*/false,
       /*image_a=*/true},
      // 4w, buffer IO: 4 x 4 subgroups.
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_t128x128k16g44s16m8fl",
       {128, 128, 16, 4, 4, 16, 8},
       kWmmaBufTex2d,
       {0, 16384},
       nullptr},
      // 8da4w: texel-wise B staging and a full A thread map; blocked
      // workgroup order on weight-heavy projections, dispatch order elsewhere.
      {WmmaOp::kDq8caQ4gsw,
       "linear_dq8ca_q4gsw_wmma_t128x128k64g84s16m8n13",
       {128, 128, 64, 8, 4, 16, 8},
       kWmmaTex3dTex2d | kWmmaBufTex2d,
       {43520, 35328},
       xe2_weight_heavy},
      {WmmaOp::kDq8caQ4gsw,
       "linear_dq8ca_q4gsw_wmma_t128x128k64g84s16m8i",
       {128, 128, 64, 8, 4, 16, 8},
       kWmmaTex3dTex2d | kWmmaBufTex2d,
       {43520, 35328},
       nullptr},
  };
  return rows;
}

//
// NVIDIA rows. MMA 16x16x16 (fp16) / 16x16x32 (int8), subgroup 32,
// texture3d IO only.
//

// fp16 accumulation loses accuracy beyond K = 8192: fp32 accumulation there.
// Max |error| as for the Xe2 rows (Jetson Orin): 0.14 for the fp16 row at
// K = 8192; 0.008 for the fp32 row at K = 9216 and 14336.
bool nv_large_k(const WmmaShape& s) {
  return s.K > 8192;
}
bool nv_256(const WmmaShape& s) {
  return s.K <= 8192 && (s.M != 256 || s.N % 2048 == 0);
}
bool nv_default(const WmmaShape& s) {
  return s.K <= 8192;
}

const std::vector<WmmaRow>& nvidia_rows() {
  static const std::vector<WmmaRow> rows = {
      // 4w, K > 8192: fp32 accumulation, texel-wise B staging, drain in the
      // A tile.
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_bx_t128x128k32g42s32f32c",
       {128, 128, 32, 4, 2, 32, 16},
       kWmmaTex3dTex2d,
       {37888, 0},
       nv_large_k},
      // 4w, K <= 8192: N-major B in shared memory.
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_t256x128k16g42s32bt",
       {256, 128, 16, 4, 2, 32, 16},
       kWmmaTex3dTex2d,
       {45056, 0},
       nv_256},
      // 4w, K <= 8192, the remaining shapes (M not a multiple of 256, and
      // M = 256 at N % 2048 != 0).
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_t128x128k16g22s32",
       {128, 128, 16, 2, 2, 32, 16},
       kWmmaTex3dTex2d,
       {29184, 0},
       nv_default},
      // 8da4w: row-major int8 activations, 2 x 4 subgroups.
      {WmmaOp::kDq8caQ4gsw,
       "linear_dq8ca_q4gsw_wmma_rowmajor_t128x128k64g24s32mk32",
       {128, 128, 64, 2, 4, 32, 16},
       kWmmaTex3dTex2d,
       {35328, 0},
       nullptr,
       /*rowmajor_a=*/true},
  };
  return rows;
}

//
// AMD integrated GPU rows (RADV), 4w only. MMA 16x16x16 (fp16 with fp32
// accumulation), subgroup 32. Tuned on the Radeon 780M.
//

// 4w, texture3d: a 128-row tile that holds only 20 rows is about as fast as
// linear_q4gsw_tiled, the fallback for smaller M.
constexpr int64_t kRadvMinPartialM = 20;

// 4w, texture3d. An M that fills 256-row tiles runs linear_q4gsw_wmma_unrolled,
// whose variant follows N: from N = 1536 on, all workgroups that run at once
// share their input rows. Other M, and layers with few tiles, run the 128-row
// tiles of linear_q4gsw_wmma.
// Buffer IO has no row: after a resize to an unaligned M it would fall back to
// linear_q4gsw_tiled, which is slower here than the existing GEMM.
bool radv_n_4096_to_8192(const WmmaShape& s) {
  return s.N >= 4096 && s.N <= 8192;
}
bool radv_n_1536_to_4095(const WmmaShape& s) {
  return s.N >= 1536 && s.N < 4096;
}
// Fewer 256-row tiles leave most of the GPU idle.
bool radv_from_8_tiles(const WmmaShape& s) {
  return s.M * s.N >= 8 * 256 * 128;
}
bool radv_small_k(const WmmaShape& s) {
  return s.K < 3072;
}
bool radv_n_from_1024(const WmmaShape& s) {
  return s.N >= 1024;
}

const std::vector<WmmaRow>& radv_integrated_rows() {
  static const std::vector<WmmaRow> rows = {
      // 4w, texture3d, 256-row tiles.
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_unrolled_t256x128k32g24s32sl",
       {256, 128, 32, 2, 4, 32, 16},
       kWmmaTex3dTex2d,
       {61440, 0},
       radv_n_4096_to_8192},
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_unrolled_t256x128k32g24s32s",
       {256, 128, 32, 2, 4, 32, 16},
       kWmmaTex3dTex2d,
       {61440, 0},
       radv_n_1536_to_4095},
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_unrolled_t256x128k32g24s32",
       {256, 128, 32, 2, 4, 32, 16},
       kWmmaTex3dTex2d,
       {61440, 0},
       radv_from_8_tiles},
      // 4w, texture3d, 128-row tiles: N-major B in shared memory, drain in the
      // A tile.
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_t128x128k32g24s32btf32c",
       {128, 128, 32, 2, 4, 32, 16},
       kWmmaTex3dTex2d,
       {40960, 0},
       radv_small_k,
       /*rowmajor_a=*/false,
       /*image_a=*/false,
       kRadvMinPartialM},
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_t128x256k32g42s32btf32c",
       {128, 256, 32, 4, 2, 32, 16},
       kWmmaTex3dTex2d,
       {61440, 0},
       radv_n_from_1024,
       /*rowmajor_a=*/false,
       /*image_a=*/false,
       kRadvMinPartialM},
      // 4w, texture3d, the remaining shapes (K >= 3072 with a narrow N or an N
      // that is not a multiple of 256).
      {WmmaOp::kQ4gsw,
       "linear_q4gsw_wmma_t128x128k32g24s32btf32c",
       {128, 128, 32, 2, 4, 32, 16},
       kWmmaTex3dTex2d,
       {40960, 0},
       nullptr,
       /*rowmajor_a=*/false,
       /*image_a=*/false,
       kRadvMinPartialM},
  };
  return rows;
}

} // namespace

CoopmatFamily coopmat_family(const CoopmatDeviceKey& device) {
  if (!device.coopmat || !device.int8_coopmat || !device.full_subgroups ||
      !device.vulkan_memory_model) {
    return CoopmatFamily::kNone;
  }
  using T = CoopmatComponentType;
  if (device.vendor_id == kVendorIdIntel &&
      device.driver_id == kDriverIdIntelMesa &&
      has_shape(device, 8, 16, 16, T::kFp16, T::kFp16) &&
      has_shape(device, 8, 16, 32, T::kSint8, T::kSint32) &&
      subgroup_size_available(device, 16)) {
    return CoopmatFamily::kXe2;
  }
  if (device.vendor_id == kVendorIdNvidia &&
      device.driver_id == kDriverIdNvidiaProprietary &&
      has_shape(device, 16, 16, 16, T::kFp16, T::kFp16) &&
      has_shape(device, 16, 16, 16, T::kFp16, T::kFp32) &&
      has_shape(device, 16, 16, 32, T::kSint8, T::kSint32) &&
      subgroup_size_available(device, 32)) {
    return CoopmatFamily::kNvidia;
  }
  if (device.vendor_id == kVendorIdAmd &&
      device.driver_id == kDriverIdMesaRadv && device.integrated_gpu &&
      has_shape(device, 16, 16, 16, T::kFp16, T::kFp32) &&
      has_shape(device, 16, 16, 16, T::kSint8, T::kSint32) &&
      subgroup_size_available(device, 32)) {
    return CoopmatFamily::kRadvIntegrated;
  }
  return CoopmatFamily::kNone;
}

const char* coopmat_family_name(const CoopmatFamily family) {
  switch (family) {
    case CoopmatFamily::kXe2:
      return "xe2";
    case CoopmatFamily::kNvidia:
      return "nvidia";
    case CoopmatFamily::kRadvIntegrated:
      return "radv_integrated";
    case CoopmatFamily::kNone:
      break;
  }
  return "none";
}

const std::vector<WmmaRow>& coopmat_family_rows(const CoopmatFamily family) {
  static const std::vector<WmmaRow> kNoRows;
  switch (family) {
    case CoopmatFamily::kXe2:
      return xe2_rows();
    case CoopmatFamily::kNvidia:
      return nvidia_rows();
    case CoopmatFamily::kRadvIntegrated:
      return radv_integrated_rows();
    case CoopmatFamily::kNone:
      break;
  }
  return kNoRows;
}

bool wmma_row_fits(
    const CoopmatDeviceKey& device,
    const WmmaShape& shape,
    const WmmaRow& row) {
  const WmmaTile& tile = row.tile;
  if (shape.op != row.op) {
    return false;
  }
  // The kernels are built without bias and read no leading dim.
  if (shape.has_bias || shape.gemv || shape.batch != 1 || !shape.half) {
    return false;
  }
  if (!device.coopmat) {
    return false;
  }
  if (shape.op == WmmaOp::kDq8caQ4gsw) {
    if (!device.int8_coopmat) {
      return false;
    }
    const WmmaInt8Layout want =
        row.rowmajor_a ? WmmaInt8Layout::kRowMajor : WmmaInt8Layout::k4H4W;
    if (shape.int8_layout != WmmaInt8Layout::kAny &&
        shape.int8_layout != want) {
      return false;
    }
  }
  // The pipeline requires the kernel's subgroup size.
  if (!subgroup_size_available(device, tile.subgroup_size)) {
    return false;
  }
  // One IO_STORAGE parameter covers input and output.
  uint8_t combo = 0;
  if (shape.output == WmmaStorage::kBuffer &&
      shape.input == WmmaStorage::kBuffer &&
      shape.weight == WmmaStorage::kTexture2D) {
    combo = kWmmaBufTex2d;
  } else if (
      shape.output == WmmaStorage::kTexture3D &&
      shape.input == WmmaStorage::kTexture3D && shape.io_width_packed &&
      shape.weight == WmmaStorage::kTexture2D) {
    combo = kWmmaTex3dTex2d;
  }
  if ((combo & row.storages) == 0) {
    return false;
  }
  // A kernel over the shared-memory limit must not reach pipeline creation.
  if ((combo == kWmmaTex3dTex2d
           ? row.shared_bytes.texture3d
           : row.shared_bytes.buffer) > device.max_shared_bytes) {
    return false;
  }
  WmmaShape sel = shape;
  if (shape.op == WmmaOp::kQ4gsw && combo == kWmmaTex3dTex2d &&
      shape.M >= row.min_partial_m) {
    sel.M = (shape.M + kWmmaPartialTileM - 1) / kWmmaPartialTileM *
        kWmmaPartialTileM;
  }
  if (!sel.ignore_alignment &&
      (sel.M % tile.m != 0 || sel.N % tile.n != 0 || sel.K % tile.k != 0 ||
       sel.group_size % tile.k != 0)) {
    return false;
  }
  return row.shape_ok == nullptr || row.shape_ok(sel);
}

std::optional<WmmaChoice> select_wmma_kernel(
    const CoopmatDeviceKey& device,
    const WmmaShape& shape) {
  for (const WmmaRow& row : coopmat_family_rows(coopmat_family(device))) {
    if (wmma_row_fits(device, shape, row)) {
      return WmmaChoice{row.kernel_base, row.tile, row.rowmajor_a, row.image_a};
    }
  }
  return std::nullopt;
}

std::optional<WmmaTile> wmma_tile_for_kernel(const std::string& kernel_name) {
  for (const CoopmatFamily family :
       {CoopmatFamily::kXe2,
        CoopmatFamily::kNvidia,
        CoopmatFamily::kRadvIntegrated}) {
    for (const WmmaRow& row : coopmat_family_rows(family)) {
      const std::string base(row.kernel_base);
      if (kernel_name.size() > base.size() &&
          kernel_name.compare(0, base.size(), base) == 0 &&
          kernel_name[base.size()] == '_') {
        return row.tile;
      }
    }
  }
  return std::nullopt;
}

} // namespace vkcompute

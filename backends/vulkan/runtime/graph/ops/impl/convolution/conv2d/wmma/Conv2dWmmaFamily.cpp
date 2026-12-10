/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/wmma/Conv2dWmmaFamily.h>

#include <algorithm>
#include <limits>

namespace vkcompute {

namespace {

bool has_fp16_shape(
    const CoopmatDeviceKey& device,
    const uint32_t m,
    const uint32_t n,
    const uint32_t k,
    const CoopmatComponentType result) {
  for (const CoopmatShape& s : device.coopmat_shapes) {
    if (s.m == m && s.n == n && s.k == k &&
        s.ab == CoopmatComponentType::kFp16 && s.result == result) {
      return true;
    }
  }
  return false;
}

// The kernels declare a required subgroup size and are cooperative-matrix
// modules below SPIR-V 1.6 (see CoopmatDeviceKey).
bool subgroup_size_available(
    const CoopmatDeviceKey& device,
    const uint32_t size) {
  return device.coopmat && device.subgroup_size_control &&
      device.compute_required_subgroup_size && device.full_subgroups &&
      device.vulkan_memory_model && size >= device.min_subgroup_size &&
      size <= device.max_subgroup_size;
}

//
// Variants. Columns: name, MMA m/n/k, tile m/n/k, subgroup grid x/y, subgroup
// size, FRAG_LAYOUT, TAP_UNIFORM.
//

constexpr const char* kSg32 = "conv2d_wmma_t32x64k32g21s32f32a";
constexpr const char* kSg32U = "conv2d_wmma_t32x64k32g21s32f32au";
constexpr const char* kSg16U = "conv2d_wmma_t32x64k16g42s16m8flf32au";

const std::vector<Conv2dWmmaVariant>& variants() {
  static const std::vector<Conv2dWmmaVariant> rows = {
      {kSg32, 16, 16, 16, 32, 64, 32, 2, 1, 32, false, false},
      {kSg32U, 16, 16, 16, 32, 64, 32, 2, 1, 32, false, true},
      {kSg16U, 8, 16, 16, 32, 64, 16, 4, 2, 16, true, true},
  };
  return rows;
}

//
// Rules. Columns: kind, K range, N range, M range, divisor of in_channels,
// dilation 1 only, variant. Ranges are [min, max).
//

constexpr Conv2dWmmaKind kPw = Conv2dWmmaKind::kPointwise;
constexpr Conv2dWmmaKind kOther = Conv2dWmmaKind::kOther;

const std::vector<Conv2dWmmaRule>& amd_rules() {
  static const std::vector<Conv2dWmmaRule> rules = {
      {kPw, 32, 3072, 24, 1536, 0, 1536, 32, false, kSg32U},
      {kPw, 32, 3072, 24, 768, 0, 1024, 1, false, kSg32},
      {kOther, 128, 12288, 48, 1536, 24, 65536, 32, false, kSg32U},
      {kOther, 128, 1536, 64, 256, 512, 16384, 1, false, kSg32},
  };
  return rules;
}

const std::vector<Conv2dWmmaRule>& xe2_rules() {
  static const std::vector<Conv2dWmmaRule> rules = {
      {kOther, 64, 24576, 32, 3072, 24, 65536, 16, false, kSg16U},
      {kPw, 32, 3072, 24, 3072, 0, 6144, 16, false, kSg16U},
  };
  return rules;
}

const std::vector<Conv2dWmmaRule>& nvidia_rules() {
  static const std::vector<Conv2dWmmaRule> rules = {
      {kOther, 64, 12288, 48, 3072, 24, 1024, 32, false, kSg32U},
      {kPw, 128, 3072, 48, 3072, 0, 6144, 1, false, kSg32},
      {kOther, 24, 1536, 32, 384, 512, 65536, 1, false, kSg32},
  };
  return rules;
}

bool rule_matches(const Conv2dWmmaRule& rule, const Conv2dWmmaShape& shape) {
  return (rule.kind == Conv2dWmmaKind::kPointwise) == shape.pointwise() &&
      shape.K() >= rule.k_min && shape.K() < rule.k_max &&
      shape.N() >= rule.n_min && shape.N() < rule.n_max &&
      shape.M() >= rule.m_min && shape.M() < rule.m_max &&
      shape.in_channels % rule.in_channels_divisor == 0 &&
      (!rule.dilation_1_only || shape.dilation_1);
}

} // namespace

Conv2dWmmaFamily conv2d_wmma_family(const CoopmatDeviceKey& device) {
  const CoopmatComponentType fp32 = CoopmatComponentType::kFp32;
  if (device.vendor_id == kVendorIdAmd &&
      device.driver_id == kDriverIdMesaRadv &&
      has_fp16_shape(device, 16, 16, 16, fp32) &&
      subgroup_size_available(device, 32)) {
    return Conv2dWmmaFamily::kAmd;
  }
  if (device.vendor_id == kVendorIdIntel &&
      device.driver_id == kDriverIdIntelMesa &&
      has_fp16_shape(device, 8, 16, 16, fp32) &&
      subgroup_size_available(device, 16)) {
    return Conv2dWmmaFamily::kXe2;
  }
  if (device.vendor_id == kVendorIdNvidia &&
      device.driver_id == kDriverIdNvidiaProprietary &&
      has_fp16_shape(device, 16, 16, 16, fp32) &&
      subgroup_size_available(device, 32)) {
    return Conv2dWmmaFamily::kNvidia;
  }
  return Conv2dWmmaFamily::kNone;
}

const char* conv2d_wmma_family_name(const Conv2dWmmaFamily family) {
  switch (family) {
    case Conv2dWmmaFamily::kAmd:
      return "amd";
    case Conv2dWmmaFamily::kXe2:
      return "xe2";
    case Conv2dWmmaFamily::kNvidia:
      return "nvidia";
    default:
      return "none";
  }
}

uint32_t Conv2dWmmaVariant::shared_bytes() const {
  // conv2d_wmma.glsl: one pool of uvec4 (8 fp16) holding two A and two B
  // tiles, then the fp32 result tile.
  const uint32_t a_slice =
      frag_layout ? tile_m * (tile_k / 8) : tile_m * ((tile_k + 8) / 8);
  const uint32_t b_slice =
      frag_layout ? tile_k * (tile_n / 8) : tile_k * ((tile_n + 8) / 8);
  const uint32_t pool_ab = 2 * a_slice + 2 * b_slice;
  const uint32_t pool_c = tile_m * tile_n / 4;
  return 16 * std::max(pool_ab, pool_c);
}

const std::vector<Conv2dWmmaVariant>& conv2d_wmma_variants() {
  return variants();
}

const Conv2dWmmaVariant* conv2d_wmma_variant(const std::string& kernel_base) {
  for (const Conv2dWmmaVariant& variant : variants()) {
    if (kernel_base == variant.kernel_base) {
      return &variant;
    }
  }
  return nullptr;
}

int64_t conv2d_wmma_packed_k4(
    const Conv2dWmmaVariant& variant,
    const Conv2dWmmaShape& shape) {
  const int64_t k4 =
      shape.kernel_h * shape.kernel_w * ((shape.in_channels + 3) / 4);
  const int64_t step_k4 = variant.tile_k / 4;
  return (k4 + step_k4 - 1) / step_k4 * step_k4;
}

std::array<uint32_t, 3> conv2d_wmma_wg_count(
    const Conv2dWmmaVariant& variant,
    const int64_t out_channels,
    const int64_t out_pixels,
    const uint32_t max_wg_count_y) {
  const int64_t n_tiles = (out_channels + variant.tile_n - 1) / variant.tile_n;
  const int64_t m_tiles = (out_pixels + variant.tile_m - 1) / variant.tile_m;
  const int64_t y =
      std::max<int64_t>(std::min<int64_t>(m_tiles, max_wg_count_y), 1);
  const int64_t z = (m_tiles + y - 1) / y;
  const int64_t max = std::numeric_limits<uint32_t>::max();
  return {
      static_cast<uint32_t>(std::min(n_tiles, max)),
      static_cast<uint32_t>(y),
      static_cast<uint32_t>(std::min(z, max))};
}

bool conv2d_wmma_variant_fits(
    const CoopmatDeviceKey& device,
    const Conv2dWmmaLimits& limits,
    const Conv2dWmmaShape& shape,
    const Conv2dWmmaVariant& variant) {
  if (!has_fp16_shape(
          device,
          variant.mma_m,
          variant.mma_n,
          variant.mma_k,
          CoopmatComponentType::kFp32) ||
      !subgroup_size_available(device, variant.subgroup_size)) {
    return false;
  }
  if (variant.wg_size() > limits.max_wg_invocations ||
      variant.wg_size() > limits.max_wg_size_x ||
      variant.sg_grid_x * variant.sg_grid_y > limits.max_wg_subgroups ||
      variant.shared_bytes() > device.max_shared_bytes) {
    return false;
  }
  if (shape.in_channels < 1 || shape.out_channels < 1 || shape.out_pixels < 1 ||
      shape.kernel_h < 1 || shape.kernel_w < 1) {
    return false;
  }
  if (variant.tap_uniform && shape.in_channels % variant.tile_k != 0) {
    return false;
  }
  // The shaders index the packed weight (16 values per row and output-channel
  // texel) and the pixels with 32-bit values.
  const int64_t int32_max = std::numeric_limits<int32_t>::max();
  const int64_t n4 = (shape.out_channels + 3) / 4;
  const int64_t packed_k4 = conv2d_wmma_packed_k4(variant, shape);
  if (packed_k4 > int32_max / 16 / n4 || shape.out_pixels > int32_max ||
      static_cast<uint64_t>(packed_k4 * n4) * 32 > limits.max_buffer_bytes) {
    return false;
  }
  // The weight prepack dispatches one invocation per row and texel.
  if (n4 > limits.max_wg_count[0] || packed_k4 > limits.max_wg_count[1]) {
    return false;
  }
  const std::array<uint32_t, 3> wg_count = conv2d_wmma_wg_count(
      variant, shape.out_channels, shape.out_pixels, limits.max_wg_count[1]);
  return wg_count[0] <= limits.max_wg_count[0] &&
      wg_count[2] <= limits.max_wg_count[2];
}

const std::vector<Conv2dWmmaRule>& conv2d_wmma_rules(
    const Conv2dWmmaFamily family) {
  static const std::vector<Conv2dWmmaRule> none;
  switch (family) {
    case Conv2dWmmaFamily::kAmd:
      return amd_rules();
    case Conv2dWmmaFamily::kXe2:
      return xe2_rules();
    case Conv2dWmmaFamily::kNvidia:
      return nvidia_rules();
    default:
      return none;
  }
}

const Conv2dWmmaVariant* select_conv2d_wmma_variant(
    const std::vector<Conv2dWmmaRule>& rules,
    const CoopmatDeviceKey& device,
    const Conv2dWmmaLimits& limits,
    const Conv2dWmmaShape& shape) {
  for (const Conv2dWmmaRule& rule : rules) {
    if (!rule_matches(rule, shape)) {
      continue;
    }
    const Conv2dWmmaVariant* variant = conv2d_wmma_variant(rule.kernel_base);
    if (variant != nullptr &&
        conv2d_wmma_variant_fits(device, limits, shape, *variant)) {
      return variant;
    }
  }
  return nullptr;
}

const Conv2dWmmaVariant* select_conv2d_wmma_variant(
    const CoopmatDeviceKey& device,
    const Conv2dWmmaLimits& limits,
    const Conv2dWmmaShape& shape) {
  return select_conv2d_wmma_variant(
      conv2d_wmma_rules(conv2d_wmma_family(device)), device, limits, shape);
}

} // namespace vkcompute

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Cooperative-matrix architecture families for the FP16 conv2d (groups 1,
// batch 1, glsl/convolution/conv2d/wmma/conv2d_wmma.glsl).
//
// A device belongs to a family by its vendor ID, its driver ID and a property
// signature, never by its name, as for the linear families (CoopmatFamily.h,
// whose CoopmatDeviceKey is the key here too). Each family has a few kernel
// variants and an ordered list of rules over the convolution shape; the first
// rule that fits selects its variant. A device that matches no family, and a
// shape no rule of its family accepts, keep the existing conv2d routing.
//
// Pure C++ (no Vulkan or ComputeGraph types), so it can be tested on a host
// without a GPU. Conv2dWmma.cpp fills the device key, the limits and the shape
// from the graph.

#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/linear/qw/wmma/CoopmatFamily.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vkcompute {

constexpr uint32_t kVendorIdAmd = 0x1002;
// VK_DRIVER_ID_MESA_RADV
constexpr uint32_t kDriverIdMesaRadv = 3;

// All three families need fp16 A and B with an fp32 result at subgroup scope
// (the rules select fp32-accumulator variants only), and the logical-device
// state the linear families need. The keys do not separate the generation a
// family was developed on from other generations of the vendor with the same
// signature.
enum class Conv2dWmmaFamily {
  kNone,
  // AMD on RADV: 16x16x16, subgroup size 32 can be required. Developed on the
  // Radeon 780M.
  kAmd,
  // Intel Xe2 on the Mesa driver: 8x16x16, subgroup size 16 can be required.
  // Developed on the Arc B580.
  kXe2,
  // NVIDIA proprietary driver: 16x16x16, subgroup size 32. Developed on the
  // RTX 4070 Ti SUPER.
  kNvidia,
};

// The only keying point. kNone keeps the existing routing.
Conv2dWmmaFamily conv2d_wmma_family(const CoopmatDeviceKey& device);

const char* conv2d_wmma_family_name(Conv2dWmmaFamily family);

// One shader variant of conv2d_wmma.yaml; the two must stay in sync.
struct Conv2dWmmaVariant {
  const char* kernel_base; // shader name without the dtype suffix
  uint32_t mma_m;
  uint32_t mma_n;
  uint32_t mma_k;
  uint32_t tile_m; // output pixels per work group
  uint32_t tile_n; // output channels per work group
  uint32_t tile_k; // gathered input values per K step
  uint32_t sg_grid_x;
  uint32_t sg_grid_y;
  uint32_t subgroup_size;
  bool acc_fp32; // ACC_FP32
  bool frag_layout; // FRAG_LAYOUT
  bool tap_uniform; // TAP_UNIFORM: in_channels % tile_k == 0

  uint32_t wg_size() const {
    return sg_grid_x * sg_grid_y * subgroup_size;
  }
  // The shared memory the shader declares.
  uint32_t shared_bytes() const;
};

// Every variant of conv2d_wmma.yaml.
const std::vector<Conv2dWmmaVariant>& conv2d_wmma_variants();

// The variant named `kernel_base`, or nullptr.
const Conv2dWmmaVariant* conv2d_wmma_variant(const std::string& kernel_base);

struct Conv2dWmmaShape {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_h = 1;
  int64_t kernel_w = 1;
  int64_t out_pixels = 0; // output height * width when the graph is built
  bool stride_1_padding_0 = false;
  bool dilation_1 = false;

  // The GEMM dimensions the rules test.
  int64_t K() const {
    return in_channels * kernel_h * kernel_w;
  }
  int64_t N() const {
    return out_channels;
  }
  int64_t M() const {
    return out_pixels;
  }
  bool pointwise() const {
    return kernel_h == 1 && kernel_w == 1 && stride_1_padding_0;
  }
};

// Device limits a variant's dispatch is checked against, beyond those of the
// CoopmatDeviceKey.
struct Conv2dWmmaLimits {
  uint32_t max_wg_invocations = 0; // maxComputeWorkGroupInvocations
  uint32_t max_wg_size_x = 0; // maxComputeWorkGroupSize[0]
  uint32_t max_wg_subgroups = 0; // maxComputeWorkgroupSubgroups
  std::array<uint32_t, 3> max_wg_count = {0, 0, 0}; // maxComputeWorkGroupCount
  uint64_t max_buffer_bytes = 0; // maxStorageBufferRange
};

// Rows of the packed weight (4 K values each): the K axis of `shape` rounded
// up to a whole number of the variant's K steps.
int64_t conv2d_wmma_packed_k4(
    const Conv2dWmmaVariant& variant,
    const Conv2dWmmaShape& shape);

// Work groups of a dispatch over `out_pixels` pixels: x counts channel tiles,
// and the pixel tiles fill y up to `max_wg_count_y` and continue in z.
std::array<uint32_t, 3> conv2d_wmma_wg_count(
    const Conv2dWmmaVariant& variant,
    int64_t out_channels,
    int64_t out_pixels,
    uint32_t max_wg_count_y);

// Whether `variant` can run `shape` on the device: its cooperative-matrix
// shape and subgroup size, the work group, shared memory, buffer and dispatch
// limits, and its shape requirement.
bool conv2d_wmma_variant_fits(
    const CoopmatDeviceKey& device,
    const Conv2dWmmaLimits& limits,
    const Conv2dWmmaShape& shape,
    const Conv2dWmmaVariant& variant);

// Which convolutions a rule covers. kPointwise: 1x1 kernel, stride 1, padding
// 0. kOther: every other one. kOtherKernel1x1: those of kOther with a 1x1
// kernel (strided or padded).
enum class Conv2dWmmaKind { kPointwise, kOther, kOtherKernel1x1 };

constexpr int64_t kConv2dWmmaNoMax = INT64_MAX;

// One rule: the shapes with min <= value < max for K, N and M (see
// Conv2dWmmaShape) select `kernel_base`, or the existing routing where it is
// null.
struct Conv2dWmmaRule {
  Conv2dWmmaKind kind;
  int64_t k_min;
  int64_t k_max;
  int64_t n_min;
  int64_t n_max;
  int64_t m_min;
  int64_t m_max;
  int64_t in_channels_divisor; // in_channels % divisor == 0
  bool dilation_1_only;
  const char* kernel_base;
};

// The rules of a family, in order (empty for kNone).
const std::vector<Conv2dWmmaRule>& conv2d_wmma_rules(Conv2dWmmaFamily family);

// The variant of the first rule of `rules` that matches `shape` and whose
// variant fits, or nullptr for the existing routing (a matching rule without a
// variant, or no rule).
const Conv2dWmmaVariant* select_conv2d_wmma_variant(
    const std::vector<Conv2dWmmaRule>& rules,
    const CoopmatDeviceKey& device,
    const Conv2dWmmaLimits& limits,
    const Conv2dWmmaShape& shape);

// The same over the rules of the device's family (nullptr without a family).
const Conv2dWmmaVariant* select_conv2d_wmma_variant(
    const CoopmatDeviceKey& device,
    const Conv2dWmmaLimits& limits,
    const Conv2dWmmaShape& shape);

} // namespace vkcompute

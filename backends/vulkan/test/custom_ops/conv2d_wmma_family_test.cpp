// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// Host-only tests of the conv2d cooperative-matrix families
// (Conv2dWmmaFamily.h): the family key, the variant rows against
// conv2d_wmma.yaml and conv2d_wmma.glsl, the dispatch geometry and limits, and
// the rule selection. No GPU needed.
//
// The selection tests use their own rule lists, and the tests of the family
// rule tables check their structure only, so none of them depends on the
// thresholds in the tables.

#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/wmma/Conv2dWmmaFamily.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace vkcompute {
namespace {

using T = CoopmatComponentType;
using WgCount = std::array<uint32_t, 3>;

// VkDriverId values used below.
constexpr uint32_t kDriverAmdProprietary = 1;
constexpr uint32_t kDriverIntelWindows = 5;
constexpr uint32_t kDriverMesaLlvmpipe = 13;
constexpr uint32_t kDriverMesaNvk = 24;

constexpr int64_t kAny = kConv2dWmmaNoMax;
constexpr Conv2dWmmaKind kPw = Conv2dWmmaKind::kPointwise;
constexpr Conv2dWmmaKind kOther = Conv2dWmmaKind::kOther;
constexpr Conv2dWmmaKind kOther1x1 = Conv2dWmmaKind::kOtherKernel1x1;

CoopmatDeviceKey base_key(const uint32_t sg_min, const uint32_t sg_max) {
  CoopmatDeviceKey d;
  d.min_subgroup_size = sg_min;
  d.max_subgroup_size = sg_max;
  d.subgroup_size_control = true;
  d.compute_required_subgroup_size = true;
  d.full_subgroups = true;
  d.vulkan_memory_model = true;
  d.coopmat = true;
  d.int8_coopmat = true;
  d.max_shared_bytes = 32768;
  return d;
}

// Keys as an AMD RDNA3 device under RADV, an Intel Xe2 device under Mesa and
// an NVIDIA device under the proprietary driver report them.
CoopmatDeviceKey amd_key(const uint32_t driver = kDriverIdMesaRadv) {
  CoopmatDeviceKey d = base_key(32, 64);
  d.vendor_id = kVendorIdAmd;
  d.driver_id = driver;
  d.coopmat_shapes = {
      {16, 16, 16, T::kFp16, T::kFp16},
      {16, 16, 16, T::kFp16, T::kFp32},
      {16, 16, 16, T::kSint8, T::kSint32}};
  return d;
}

CoopmatDeviceKey xe2_key(const uint32_t driver = kDriverIdIntelMesa) {
  CoopmatDeviceKey d = base_key(8, 32);
  d.vendor_id = kVendorIdIntel;
  d.driver_id = driver;
  d.coopmat_shapes = {
      {8, 16, 16, T::kFp16, T::kFp16},
      {8, 16, 16, T::kFp16, T::kFp32},
      {8, 16, 32, T::kSint8, T::kSint32}};
  return d;
}

CoopmatDeviceKey nvidia_key(
    const uint32_t driver = kDriverIdNvidiaProprietary) {
  CoopmatDeviceKey d = base_key(32, 32);
  d.vendor_id = kVendorIdNvidia;
  d.driver_id = driver;
  d.coopmat_shapes = {
      {16, 16, 16, T::kFp16, T::kFp16},
      {16, 8, 16, T::kFp16, T::kFp16},
      {16, 16, 16, T::kFp16, T::kFp32},
      {16, 16, 32, T::kSint8, T::kSint32}};
  return d;
}

// Mesa llvmpipe (lavapipe): 8x8x8 shapes only, fixed subgroup 8.
CoopmatDeviceKey llvmpipe_key() {
  CoopmatDeviceKey d = base_key(8, 8);
  d.vendor_id = 0x10005;
  d.driver_id = kDriverMesaLlvmpipe;
  d.coopmat_shapes = {
      {8, 8, 8, T::kFp16, T::kFp16},
      {8, 8, 8, T::kFp16, T::kFp32},
      {8, 8, 8, T::kSint8, T::kSint32}};
  return d;
}

std::vector<CoopmatDeviceKey> family_keys() {
  return {amd_key(), xe2_key(), nvidia_key()};
}

// Limits no variant and none of the shapes below reaches.
Conv2dWmmaLimits wide_limits() {
  Conv2dWmmaLimits l;
  l.max_wg_invocations = 1024;
  l.max_wg_size_x = 1024;
  l.max_wg_subgroups = 128;
  l.max_wg_count = {65535, 65535, 65535};
  l.max_buffer_bytes = uint64_t(1) << 32;
  return l;
}

// stride_1_padding_0 makes a 1x1 kernel pointwise.
Conv2dWmmaShape conv_shape(
    const int64_t in_channels,
    const int64_t out_channels,
    const int64_t kernel,
    const int64_t out_pixels,
    const bool stride_1_padding_0 = true,
    const bool dilation_1 = true) {
  Conv2dWmmaShape s;
  s.in_channels = in_channels;
  s.out_channels = out_channels;
  s.kernel_h = kernel;
  s.kernel_w = kernel;
  s.out_pixels = out_pixels;
  s.stride_1_padding_0 = stride_1_padding_0;
  s.dilation_1 = dilation_1;
  return s;
}

// A shape every variant accepts (in_channels is a multiple of every tile_k).
Conv2dWmmaShape probe_shape() {
  return conv_shape(64, 64, 1, 4096);
}

bool fits(
    const CoopmatDeviceKey& d,
    const Conv2dWmmaVariant& v,
    const Conv2dWmmaShape& s = probe_shape(),
    const Conv2dWmmaLimits& l = wide_limits()) {
  return conv2d_wmma_variant_fits(d, l, s, v);
}

// The family key `variant` runs on.
CoopmatDeviceKey key_of(const Conv2dWmmaVariant& variant) {
  for (const CoopmatDeviceKey& d : family_keys()) {
    if (fits(d, variant)) {
      return d;
    }
  }
  ADD_FAILURE() << variant.kernel_base << " fits no family key";
  return CoopmatDeviceKey{};
}

Conv2dWmmaRule rule(const Conv2dWmmaKind kind, const char* kernel_base) {
  return {kind, 0, kAny, 0, kAny, 0, kAny, 1, false, kernel_base};
}

const char* name_of(const Conv2dWmmaVariant* variant) {
  return variant == nullptr ? "(none)" : variant->kernel_base;
}

TEST(Conv2dWmmaFamilyTest, FamilyKey) {
  EXPECT_EQ(conv2d_wmma_family(amd_key()), Conv2dWmmaFamily::kAmd);
  EXPECT_EQ(conv2d_wmma_family(xe2_key()), Conv2dWmmaFamily::kXe2);
  EXPECT_EQ(conv2d_wmma_family(nvidia_key()), Conv2dWmmaFamily::kNvidia);

  EXPECT_STREQ(conv2d_wmma_family_name(Conv2dWmmaFamily::kAmd), "amd");
  EXPECT_STREQ(conv2d_wmma_family_name(Conv2dWmmaFamily::kXe2), "xe2");
  EXPECT_STREQ(conv2d_wmma_family_name(Conv2dWmmaFamily::kNvidia), "nvidia");
  EXPECT_STREQ(conv2d_wmma_family_name(Conv2dWmmaFamily::kNone), "none");

  // Same silicon under another driver: no family.
  EXPECT_EQ(
      conv2d_wmma_family(amd_key(kDriverAmdProprietary)),
      Conv2dWmmaFamily::kNone);
  EXPECT_EQ(
      conv2d_wmma_family(xe2_key(kDriverIntelWindows)),
      Conv2dWmmaFamily::kNone);
  EXPECT_EQ(
      conv2d_wmma_family(nvidia_key(kDriverMesaNvk)), Conv2dWmmaFamily::kNone);

  // Unlike the linear families, the key has no int8 shape, and the fp16 shape
  // with an fp16 result is not part of it.
  for (const CoopmatDeviceKey& base : family_keys()) {
    CoopmatDeviceKey d = base;
    d.int8_coopmat = false;
    d.coopmat_shapes.erase(
        std::remove_if(
            d.coopmat_shapes.begin(),
            d.coopmat_shapes.end(),
            [](const CoopmatShape& s) { return s.result != T::kFp32; }),
        d.coopmat_shapes.end());
    ASSERT_EQ(d.coopmat_shapes.size(), 1u);
    EXPECT_EQ(conv2d_wmma_family(d), conv2d_wmma_family(base));
  }
}

// A device without a family has no rules, and no shape selects a variant on
// it.
void expect_no_family(const std::string& what, const CoopmatDeviceKey& d) {
  EXPECT_EQ(conv2d_wmma_family(d), Conv2dWmmaFamily::kNone) << what;
  EXPECT_TRUE(conv2d_wmma_rules(conv2d_wmma_family(d)).empty()) << what;
  for (const int64_t kernel : {1, 3}) {
    for (const int64_t channels : {16, 64, 256, 1024}) {
      for (const int64_t pixels : {1, 64, 1024, 65536}) {
        for (const bool stride_1_padding_0 : {true, false}) {
          const Conv2dWmmaShape s = conv_shape(
              channels, channels, kernel, pixels, stride_1_padding_0);
          EXPECT_EQ(select_conv2d_wmma_variant(d, wide_limits(), s), nullptr)
              << what << " K " << s.K() << " M " << s.M();
        }
      }
    }
  }
}

TEST(Conv2dWmmaFamilyTest, UnmatchedKeys) {
  // llvmpipe has cooperative matrices, but neither a family shape nor a family
  // subgroup size: no variant runs on it, not even when named.
  expect_no_family("llvmpipe", llvmpipe_key());
  for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
    EXPECT_FALSE(fits(llvmpipe_key(), v)) << v.kernel_base;
  }
  expect_no_family("no device", CoopmatDeviceKey{});

  for (const CoopmatDeviceKey& base : family_keys()) {
    const std::string family =
        conv2d_wmma_family_name(conv2d_wmma_family(base));
    ASSERT_NE(family, "none");

    // The fp16 shape with an fp32 result.
    CoopmatDeviceKey d = base;
    d.coopmat_shapes.erase(
        std::remove_if(
            d.coopmat_shapes.begin(),
            d.coopmat_shapes.end(),
            [](const CoopmatShape& s) {
              return s.ab == T::kFp16 && s.result == T::kFp32;
            }),
        d.coopmat_shapes.end());
    expect_no_family(family + " without the fp16 shape with fp32 result", d);
    d = base;
    for (CoopmatShape& s : d.coopmat_shapes) {
      s.k = 8;
    }
    expect_no_family(family + " with another fp16 shape", d);

    // What the logical device must enable. Without it no variant runs, not
    // even when named.
    std::vector<std::pair<std::string, CoopmatDeviceKey>> missing;
    d = base;
    d.coopmat = false;
    missing.emplace_back("no cooperative matrix", d);
    d = base;
    d.subgroup_size_control = false;
    missing.emplace_back("no subgroup size control", d);
    d = base;
    d.compute_required_subgroup_size = false;
    missing.emplace_back("no compute-stage required subgroup size", d);
    d = base;
    d.full_subgroups = false;
    missing.emplace_back("full subgroups not enabled", d);
    d = base;
    d.vulkan_memory_model = false;
    missing.emplace_back("Vulkan memory model not enabled", d);
    // Neither 8 nor 64 is the subgroup size of a family.
    for (const uint32_t size : {8u, 64u}) {
      d = base;
      d.min_subgroup_size = size;
      d.max_subgroup_size = size;
      missing.emplace_back("subgroup size " + std::to_string(size), d);
    }
    for (const auto& [what, key] : missing) {
      expect_no_family(family + ": " + what, key);
      for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
        EXPECT_FALSE(fits(key, v))
            << family << ": " << what << ", " << v.kernel_base;
      }
    }
  }
}

TEST(Conv2dWmmaFamilyTest, VariantLookup) {
  std::set<std::string> names;
  for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
    EXPECT_TRUE(names.insert(v.kernel_base).second)
        << v.kernel_base << " defined twice";
    EXPECT_EQ(conv2d_wmma_variant(v.kernel_base), &v);
    // The dispatched shader carries a dtype suffix the row does not.
    EXPECT_EQ(
        conv2d_wmma_variant(std::string(v.kernel_base) + "_half"), nullptr);

    // Each subgroup computes a whole number of cooperative matrices, and a K
    // step is a whole number of them and of shared memory words.
    EXPECT_EQ(v.wg_size(), v.sg_grid_x * v.sg_grid_y * v.subgroup_size);
    EXPECT_EQ(v.tile_m % (v.sg_grid_y * v.mma_m), 0u) << v.kernel_base;
    EXPECT_EQ(v.tile_n % (v.sg_grid_x * v.mma_n), 0u) << v.kernel_base;
    EXPECT_EQ(v.tile_k % v.mma_k, 0u) << v.kernel_base;
    EXPECT_EQ(v.tile_k % 8, 0u) << v.kernel_base;
    EXPECT_EQ(v.tile_n % 8, 0u) << v.kernel_base;

    // Every variant runs on a family device.
    EXPECT_NE(conv2d_wmma_family(key_of(v)), Conv2dWmmaFamily::kNone);
  }
  EXPECT_FALSE(names.empty());
  EXPECT_EQ(conv2d_wmma_variant(""), nullptr);
  EXPECT_EQ(conv2d_wmma_variant("conv2d_wmma"), nullptr);
}

TEST(Conv2dWmmaFamilyTest, PackedWeightRows) {
  for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
    // Rows of 4 K values, a whole number of K steps.
    const int64_t step = v.tile_k / 4;
    EXPECT_EQ(conv2d_wmma_packed_k4(v, conv_shape(1, 8, 1, 1)), step);
    EXPECT_EQ(conv2d_wmma_packed_k4(v, conv_shape(v.tile_k, 8, 1, 1)), step);
    EXPECT_EQ(
        conv2d_wmma_packed_k4(v, conv_shape(v.tile_k + 1, 8, 1, 1)), 2 * step);
    for (const int64_t in_channels : {1, 3, 4, 5, 18, 32, 200}) {
      for (const int64_t kernel : {1, 3, 5}) {
        // Each tap holds in_channels rounded up to a multiple of 4.
        const int64_t k4 = kernel * kernel * ((in_channels + 3) / 4);
        const int64_t packed =
            conv2d_wmma_packed_k4(v, conv_shape(in_channels, 8, kernel, 1));
        EXPECT_EQ(packed % step, 0) << v.kernel_base;
        EXPECT_GE(packed, k4) << v.kernel_base;
        EXPECT_LT(packed - k4, step) << v.kernel_base;
      }
    }
  }
}

TEST(Conv2dWmmaFamilyTest, WorkGroupCount) {
  for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
    const int64_t tn = v.tile_n;
    const int64_t tm = v.tile_m;
    // One work group covers up to tile_n channels of up to tile_m pixels.
    EXPECT_EQ(conv2d_wmma_wg_count(v, 1, 1, 65535), (WgCount{1, 1, 1}));
    EXPECT_EQ(conv2d_wmma_wg_count(v, tn, tm, 65535), (WgCount{1, 1, 1}));
    EXPECT_EQ(
        conv2d_wmma_wg_count(v, tn + 1, tm + 1, 65535), (WgCount{2, 2, 1}));
    EXPECT_EQ(
        conv2d_wmma_wg_count(v, 5 * tn, 7 * tm, 65535), (WgCount{5, 7, 1}));

    // The pixel tiles fill y up to the device's limit and continue in z; the
    // shader numbers them y + z * (y count) and skips the ones past the last.
    EXPECT_EQ(conv2d_wmma_wg_count(v, tn, 4 * tm, 4), (WgCount{1, 4, 1}));
    EXPECT_EQ(conv2d_wmma_wg_count(v, tn, 4 * tm + 1, 4), (WgCount{1, 4, 2}));
    EXPECT_EQ(conv2d_wmma_wg_count(v, tn, 8 * tm, 4), (WgCount{1, 4, 2}));
    EXPECT_EQ(conv2d_wmma_wg_count(v, tn, 9 * tm, 4), (WgCount{1, 4, 3}));
    EXPECT_EQ(
        conv2d_wmma_wg_count(v, tn, 65535 * tm, 65535), (WgCount{1, 65535, 1}));
    EXPECT_EQ(
        conv2d_wmma_wg_count(v, tn, 65535 * tm + 1, 65535),
        (WgCount{1, 65535, 2}));

    for (const uint32_t max_y : {1u, 2u, 3u, 7u, 65535u}) {
      for (const int64_t m_tiles :
           {1, 2, 3, 6, 7, 8, 13, 14, 15, 65535, 65536, 131071}) {
        for (const int64_t partial : {0, 1}) {
          const int64_t pixels = m_tiles * tm - partial * (tm - 1);
          const WgCount c = conv2d_wmma_wg_count(v, tn, pixels, max_y);
          const int64_t y = c[1];
          const int64_t z = c[2];
          EXPECT_GE(y, 1);
          EXPECT_LE(y, max_y);
          // Every pixel tile has a work group and no z layer is empty.
          EXPECT_GE(y * z, m_tiles) << m_tiles << " tiles, y limit " << max_y;
          EXPECT_LT(y * (z - 1), m_tiles)
              << m_tiles << " tiles, y limit " << max_y;
        }
      }
    }
  }
}

TEST(Conv2dWmmaFamilyTest, VariantFitsLimits) {
  const int64_t int32_max = std::numeric_limits<int32_t>::max();
  for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
    SCOPED_TRACE(v.kernel_base);
    const CoopmatDeviceKey key = key_of(v);
    const Conv2dWmmaShape shape = probe_shape();
    ASSERT_TRUE(fits(key, v));

    // The cooperative-matrix shape with the accumulator's result type; the
    // other result type is not needed.
    const T result = v.acc_fp32 ? T::kFp32 : T::kFp16;
    for (const T removed : {T::kFp16, T::kFp32}) {
      CoopmatDeviceKey d = key;
      d.coopmat_shapes.erase(
          std::remove_if(
              d.coopmat_shapes.begin(),
              d.coopmat_shapes.end(),
              [&](const CoopmatShape& s) {
                return s.ab == T::kFp16 && s.result == removed;
              }),
          d.coopmat_shapes.end());
      EXPECT_EQ(fits(d, v), removed != result);
    }

    // The required subgroup size.
    CoopmatDeviceKey d = key;
    d.min_subgroup_size = v.subgroup_size;
    d.max_subgroup_size = v.subgroup_size;
    EXPECT_TRUE(fits(d, v));
    d.min_subgroup_size = 2 * v.subgroup_size;
    d.max_subgroup_size = 2 * v.subgroup_size;
    EXPECT_FALSE(fits(d, v));
    d.min_subgroup_size = v.subgroup_size / 2;
    d.max_subgroup_size = v.subgroup_size / 2;
    EXPECT_FALSE(fits(d, v));

    // Shared memory.
    d = key;
    d.max_shared_bytes = v.shared_bytes();
    EXPECT_TRUE(fits(d, v));
    d.max_shared_bytes = v.shared_bytes() - 1;
    EXPECT_FALSE(fits(d, v));

    // The work group: its invocations, its x size and its subgroups.
    Conv2dWmmaLimits l = wide_limits();
    l.max_wg_invocations = v.wg_size();
    l.max_wg_size_x = v.wg_size();
    l.max_wg_subgroups = v.sg_grid_x * v.sg_grid_y;
    EXPECT_TRUE(fits(key, v, shape, l));
    l.max_wg_invocations = v.wg_size() - 1;
    EXPECT_FALSE(fits(key, v, shape, l));
    l = wide_limits();
    l.max_wg_size_x = v.wg_size() - 1;
    EXPECT_FALSE(fits(key, v, shape, l));
    l = wide_limits();
    l.max_wg_subgroups = v.sg_grid_x * v.sg_grid_y - 1;
    EXPECT_FALSE(fits(key, v, shape, l));

    // The shape itself.
    for (const Conv2dWmmaShape& empty :
         {conv_shape(0, 64, 1, 4096),
          conv_shape(64, 0, 1, 4096),
          conv_shape(64, 64, 0, 4096),
          conv_shape(64, 64, 1, 0)}) {
      EXPECT_FALSE(fits(key, v, empty));
    }
    // A tap-uniform variant needs whole K steps of channels per tap.
    EXPECT_TRUE(fits(key, v, conv_shape(v.tile_k, 64, 3, 4096)));
    EXPECT_EQ(
        fits(key, v, conv_shape(v.tile_k + 4, 64, 3, 4096)), !v.tap_uniform);
    EXPECT_EQ(fits(key, v, conv_shape(3, 64, 3, 4096)), !v.tap_uniform);

    // The packed weight: one buffer of 32 bytes per row and output-channel
    // texel, prepacked by one invocation each.
    const int64_t n4 = (shape.out_channels + 3) / 4;
    const int64_t packed_k4 = conv2d_wmma_packed_k4(v, shape);
    l = wide_limits();
    l.max_buffer_bytes = packed_k4 * n4 * 32;
    EXPECT_TRUE(fits(key, v, shape, l));
    l.max_buffer_bytes -= 1;
    EXPECT_FALSE(fits(key, v, shape, l));
    l = wide_limits();
    l.max_wg_count[0] = n4;
    EXPECT_TRUE(fits(key, v, shape, l));
    l.max_wg_count[0] = n4 - 1;
    EXPECT_FALSE(fits(key, v, shape, l));
    l = wide_limits();
    l.max_wg_count[1] = packed_k4;
    EXPECT_TRUE(fits(key, v, shape, l));
    l.max_wg_count[1] = packed_k4 - 1;
    EXPECT_FALSE(fits(key, v, shape, l));

    // The dispatch: the pixel tiles that do not fit in y must fit in z.
    l = wide_limits();
    l.max_wg_count = {65535, 64, 3};
    EXPECT_TRUE(fits(key, v, conv_shape(64, 64, 1, 64 * 3 * v.tile_m), l));
    EXPECT_FALSE(fits(key, v, conv_shape(64, 64, 1, 64 * 3 * v.tile_m + 1), l));
    l.max_wg_count = {0, 65535, 65535};
    EXPECT_FALSE(fits(key, v, shape, l));

    // 32-bit indices: 16 weight values per row and output-channel texel, and
    // the pixels.
    l = wide_limits();
    l.max_wg_count = {uint32_t(int32_max), uint32_t(int32_max), 65535};
    l.max_buffer_bytes = std::numeric_limits<uint64_t>::max();
    // 8192 output-channel texels: 16376 rows index below 2^31, 16384 do not.
    EXPECT_TRUE(fits(key, v, conv_shape(4 * 16376, 4 * 8192, 1, 4096), l));
    EXPECT_FALSE(fits(key, v, conv_shape(4 * 16384, 4 * 8192, 1, 4096), l));
    EXPECT_TRUE(fits(key, v, conv_shape(64, 64, 1, int32_max), l));
    EXPECT_FALSE(fits(key, v, conv_shape(64, 64, 1, int32_max + 1), l));
  }
}

// A device key with a variant that runs on it, another one where the device
// has one, and a variant that does not run on it.
struct SelectionCase {
  CoopmatDeviceKey key;
  const Conv2dWmmaVariant* fit = nullptr;
  const Conv2dWmmaVariant* other_fit = nullptr;
  const Conv2dWmmaVariant* unfit = nullptr;
};

std::vector<SelectionCase> selection_cases() {
  std::vector<SelectionCase> cases;
  for (const CoopmatDeviceKey& key : family_keys()) {
    SelectionCase c;
    c.key = key;
    for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
      if (!fits(key, v)) {
        c.unfit = &v;
      } else if (c.fit == nullptr) {
        c.fit = &v;
      } else if (c.other_fit == nullptr) {
        c.other_fit = &v;
      }
    }
    EXPECT_NE(c.fit, nullptr);
    EXPECT_NE(c.unfit, nullptr);
    if (c.fit != nullptr && c.unfit != nullptr) {
      cases.push_back(c);
    }
  }
  EXPECT_EQ(cases.size(), family_keys().size());
  return cases;
}

const Conv2dWmmaVariant* select(
    const std::vector<Conv2dWmmaRule>& rules,
    const SelectionCase& c,
    const Conv2dWmmaShape& shape = probe_shape()) {
  return select_conv2d_wmma_variant(rules, c.key, wide_limits(), shape);
}

TEST(Conv2dWmmaFamilyTest, FirstMatchingRuleSelects) {
  for (const SelectionCase& c : selection_cases()) {
    const char* fit = c.fit->kernel_base;
    EXPECT_EQ(select({}, c), nullptr);
    EXPECT_EQ(select({rule(kPw, fit)}, c), c.fit);
    // A rule of another kind is not a match.
    EXPECT_EQ(select({rule(kOther, fit)}, c), nullptr);
    EXPECT_EQ(select({rule(kOther, nullptr), rule(kPw, fit)}, c), c.fit);
    if (c.other_fit != nullptr) {
      const char* other = c.other_fit->kernel_base;
      EXPECT_EQ(select({rule(kPw, fit), rule(kPw, other)}, c), c.fit);
      EXPECT_EQ(select({rule(kPw, other), rule(kPw, fit)}, c), c.other_fit);
    }
  }
}

// A matching rule without a variant ends the search: the shape keeps the
// existing routing even where a later rule matches it.
TEST(Conv2dWmmaFamilyTest, RuleWithoutVariantKeepsExistingRouting) {
  for (const SelectionCase& c : selection_cases()) {
    const char* fit = c.fit->kernel_base;
    EXPECT_EQ(select({rule(kPw, nullptr), rule(kPw, fit)}, c), nullptr);
    EXPECT_EQ(select({rule(kPw, fit), rule(kPw, nullptr)}, c), c.fit);
    // Only where it matches.
    Conv2dWmmaRule narrow = rule(kPw, nullptr);
    narrow.n_max = 128;
    const std::vector<Conv2dWmmaRule> rules = {narrow, rule(kPw, fit)};
    EXPECT_EQ(select(rules, c, conv_shape(64, 127, 1, 4096)), nullptr);
    EXPECT_EQ(select(rules, c, conv_shape(64, 128, 1, 4096)), c.fit);
  }
}

// A matching rule whose variant cannot run the shape on the device is passed
// over.
TEST(Conv2dWmmaFamilyTest, RuleWhoseVariantDoesNotFitFallsThrough) {
  for (const SelectionCase& c : selection_cases()) {
    const char* fit = c.fit->kernel_base;
    const char* unfit = c.unfit->kernel_base;
    EXPECT_EQ(select({rule(kPw, unfit)}, c), nullptr);
    EXPECT_EQ(select({rule(kPw, unfit), rule(kPw, fit)}, c), c.fit);
    EXPECT_EQ(
        select({rule(kPw, unfit), rule(kPw, nullptr), rule(kPw, fit)}, c),
        nullptr);
    // A name that is no variant.
    EXPECT_EQ(select({rule(kPw, "conv2d_wmma"), rule(kPw, fit)}, c), c.fit);

    // Not fitting by a device limit or by the shape.
    SelectionCase small = c;
    small.key.max_shared_bytes = c.fit->shared_bytes() - 1;
    EXPECT_EQ(select({rule(kPw, fit)}, small), nullptr);
    for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
      if (!v.tap_uniform || !fits(c.key, v)) {
        continue;
      }
      const std::vector<Conv2dWmmaRule> rules = {
          rule(kOther, v.kernel_base), rule(kOther, nullptr)};
      EXPECT_EQ(select(rules, c, conv_shape(v.tile_k, 64, 3, 4096)), &v);
      EXPECT_EQ(
          select(rules, c, conv_shape(v.tile_k + 4, 64, 3, 4096)), nullptr);
    }
  }
}

TEST(Conv2dWmmaFamilyTest, RuleRanges) {
  const SelectionCase c = selection_cases().front();
  const char* fit = c.fit->kernel_base;
  // K in [128, 512), N in [64, 256), M in [100, 1000): min inclusive, max
  // exclusive.
  const std::vector<Conv2dWmmaRule> rules = {
      {kPw, 128, 512, 64, 256, 100, 1000, 1, false, fit}};
  const auto selects = [&](const int64_t k, const int64_t n, const int64_t m) {
    return select(rules, c, conv_shape(k, n, 1, m)) == c.fit;
  };
  EXPECT_TRUE(selects(128, 64, 100));
  EXPECT_TRUE(selects(448, 255, 999));
  EXPECT_FALSE(selects(64, 64, 100));
  EXPECT_FALSE(selects(512, 64, 100));
  EXPECT_FALSE(selects(128, 63, 100));
  EXPECT_FALSE(selects(128, 256, 100));
  EXPECT_FALSE(selects(128, 64, 99));
  EXPECT_FALSE(selects(128, 64, 1000));

  // K counts the kernel taps: 3x3 over 64 channels is 576.
  const std::vector<Conv2dWmmaRule> taps = {
      {kOther, 576, 577, 0, kAny, 0, kAny, 1, false, fit}};
  EXPECT_EQ(select(taps, c, conv_shape(64, 64, 3, 4096)), c.fit);
  EXPECT_EQ(select(taps, c, conv_shape(128, 64, 3, 4096)), nullptr);
}

TEST(Conv2dWmmaFamilyTest, RuleKinds) {
  const SelectionCase c = selection_cases().front();
  const char* fit = c.fit->kernel_base;
  const Conv2dWmmaShape pointwise = conv_shape(64, 64, 1, 4096);
  // A 1x1 kernel with a stride or a padding.
  const Conv2dWmmaShape strided_1x1 = conv_shape(64, 64, 1, 4096, false);
  const Conv2dWmmaShape spatial = conv_shape(64, 64, 3, 4096);
  // A 3x3 kernel is not pointwise whatever its stride and padding.
  const Conv2dWmmaShape spatial_valid = conv_shape(64, 64, 3, 4096, true);
  ASSERT_TRUE(pointwise.pointwise());
  ASSERT_FALSE(strided_1x1.pointwise());
  ASSERT_FALSE(spatial_valid.pointwise());

  const auto selects = [&](const Conv2dWmmaKind kind,
                           const Conv2dWmmaShape& s) {
    return select({rule(kind, fit)}, c, s) == c.fit;
  };
  EXPECT_TRUE(selects(kPw, pointwise));
  EXPECT_FALSE(selects(kPw, strided_1x1));
  EXPECT_FALSE(selects(kPw, spatial));
  EXPECT_FALSE(selects(kPw, spatial_valid));

  EXPECT_FALSE(selects(kOther, pointwise));
  EXPECT_TRUE(selects(kOther, strided_1x1));
  EXPECT_TRUE(selects(kOther, spatial));
  EXPECT_TRUE(selects(kOther, spatial_valid));

  EXPECT_FALSE(selects(kOther1x1, pointwise));
  EXPECT_TRUE(selects(kOther1x1, strided_1x1));
  EXPECT_FALSE(selects(kOther1x1, spatial));
}

TEST(Conv2dWmmaFamilyTest, RuleChannelDivisorAndDilation) {
  const SelectionCase c = selection_cases().front();
  // A variant that takes any channel count, so only the rule decides.
  const Conv2dWmmaVariant* any_channels = nullptr;
  for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
    if (!v.tap_uniform && fits(c.key, v)) {
      any_channels = &v;
    }
  }
  ASSERT_NE(any_channels, nullptr);
  Conv2dWmmaRule r = rule(kOther, any_channels->kernel_base);
  r.in_channels_divisor = 24;
  EXPECT_EQ(select({r}, c, conv_shape(48, 64, 3, 4096)), any_channels);
  EXPECT_EQ(select({r}, c, conv_shape(32, 64, 3, 4096)), nullptr);

  r = rule(kOther, any_channels->kernel_base);
  const Conv2dWmmaShape dilated = conv_shape(64, 64, 3, 4096, false, false);
  EXPECT_EQ(select({r}, c, dilated), any_channels);
  r.dilation_1_only = true;
  EXPECT_EQ(select({r}, c, dilated), nullptr);
  EXPECT_EQ(select({r}, c, conv_shape(64, 64, 3, 4096)), any_channels);
}

// The rule tables of the families: only their structure, not their thresholds.
TEST(Conv2dWmmaFamilyTest, FamilyRulesNameVariantsOfTheFamily) {
  EXPECT_TRUE(conv2d_wmma_rules(Conv2dWmmaFamily::kNone).empty());
  for (const CoopmatDeviceKey& key : family_keys()) {
    const Conv2dWmmaFamily family = conv2d_wmma_family(key);
    const std::string name = conv2d_wmma_family_name(family);
    const std::vector<Conv2dWmmaRule>& rules = conv2d_wmma_rules(family);
    EXPECT_FALSE(rules.empty()) << name;
    size_t with_variant = 0;
    for (size_t i = 0; i < rules.size(); ++i) {
      const Conv2dWmmaRule& r = rules[i];
      SCOPED_TRACE(name + " rule " + std::to_string(i));
      EXPECT_LE(0, r.k_min);
      EXPECT_LT(r.k_min, r.k_max);
      EXPECT_LE(0, r.n_min);
      EXPECT_LT(r.n_min, r.n_max);
      EXPECT_LE(0, r.m_min);
      EXPECT_LT(r.m_min, r.m_max);
      EXPECT_GE(r.in_channels_divisor, 1);
      if (r.kernel_base == nullptr) {
        continue;
      }
      ++with_variant;
      const Conv2dWmmaVariant* v = conv2d_wmma_variant(r.kernel_base);
      ASSERT_NE(v, nullptr) << r.kernel_base;
      // The family key promises the fp32 result shape only, and the variant
      // must run on the family's devices.
      EXPECT_TRUE(v->acc_fp32) << r.kernel_base;
      EXPECT_TRUE(fits(key, *v)) << r.kernel_base;
    }
    EXPECT_GT(with_variant, 0u) << name;
  }
}

#ifdef CONV2D_WMMA_FAMILY_TEST_GLSL_DIR
using Params = std::map<std::string, std::string>;

std::string read_file(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string trim(const std::string& s) {
  const size_t b = s.find_first_not_of(' ');
  const size_t e = s.find_last_not_of(" \r");
  return b == std::string::npos ? "" : s.substr(b, e - b + 1);
}

// The shader variants of a template yaml with their parameters, expanded as
// gen_vulkan_spv.py does for the subset of the format conv2d_wmma.yaml uses:
// defaults, a template-level generate_variant_forall of VALUE lists, and
// variants of scalar parameters. The forall suffixes are appended to NAME.
std::map<std::string, Params> yaml_variants(const std::string& text) {
  Params defaults;
  std::vector<std::pair<std::string, std::vector<std::string>>> forall;
  std::vector<std::pair<std::string, Params>> variants;
  std::string section;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);) {
    const std::string t = trim(line);
    if (t.empty() || t[0] == '#') {
      continue;
    }
    const size_t indent = line.find_first_not_of(' ');
    if (indent == 0) {
      continue; // the template name
    }
    if (indent == 2) {
      section = t;
      continue;
    }
    const size_t colon = t.find(':');
    EXPECT_NE(colon, std::string::npos) << line;
    const std::string key = trim(t.substr(0, colon));
    const std::string value = trim(t.substr(colon + 1));
    if (section == "parameter_names_with_default_values:") {
      defaults[key] = value;
    } else if (section == "generate_variant_forall:") {
      if (indent == 4) {
        forall.emplace_back(key, std::vector<std::string>{});
      } else {
        EXPECT_EQ(key, "- VALUE") << line;
        forall.back().second.push_back(value);
      }
    } else if (section == "shader_variants:") {
      if (key == "- NAME") {
        variants.emplace_back(value, Params{});
      } else {
        EXPECT_NE(key, "generate_variant_forall") << "not supported";
        variants.back().second[key] = value;
      }
    }
  }
  std::map<std::string, Params> out;
  for (const auto& [name, overrides] : variants) {
    std::vector<std::pair<std::string, Params>> expanded = {{name, defaults}};
    for (const auto& [k, v] : overrides) {
      EXPECT_EQ(defaults.count(k), 1u) << name << " sets unknown " << k;
      expanded.front().second[k] = v;
    }
    for (const auto& [key, values] : forall) {
      EXPECT_EQ(overrides.count(key), 0u) << "not supported";
      std::vector<std::pair<std::string, Params>> next;
      for (const auto& [n, params] : expanded) {
        for (const std::string& v : values) {
          Params p = params;
          p[key] = v;
          next.emplace_back(n + "_" + v, p);
        }
      }
      expanded = std::move(next);
    }
    for (const auto& [n, params] : expanded) {
      EXPECT_EQ(out.count(n), 0u) << "variant " << n << " defined twice";
      out[n] = params;
    }
  }
  return out;
}

const std::string kTemplateDir =
    std::string(CONV2D_WMMA_FAMILY_TEST_GLSL_DIR) + "/convolution/conv2d/wmma/";

std::map<std::string, Params> shader_variants() {
  const std::string contents = read_file(kTemplateDir + "conv2d_wmma.yaml");
  EXPECT_FALSE(contents.empty()) << "cannot read conv2d_wmma.yaml";
  return yaml_variants(contents);
}

uint32_t u32(const Params& p, const char* key) {
  const auto it = p.find(key);
  EXPECT_NE(it, p.end()) << key;
  return it == p.end() ? 0u : static_cast<uint32_t>(std::stoul(it->second));
}

bool flag(const Params& p, const char* key) {
  const auto it = p.find(key);
  EXPECT_NE(it, p.end()) << key;
  return it != p.end() && it->second == "true";
}

// Every row is a variant of conv2d_wmma.yaml built with the row's tile
// geometry, subgroup size and flags, and every variant has a row. A
// mismatched SG_GRID_* or SUBGROUP_SIZE gives a wrong work group size; a
// mismatched tile, a wrong grid and wrong outputs; a mismatched flag, a wrong
// shared memory size or an unchecked shape requirement.
TEST(Conv2dWmmaFamilyTest, VariantsMatchShaderYaml) {
  const auto variants = shader_variants();
  ASSERT_FALSE(variants.empty());
  EXPECT_EQ(variants.size(), conv2d_wmma_variants().size());
  for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
    SCOPED_TRACE(v.kernel_base);
    // The kernels are fp16 only.
    const auto it = variants.find(std::string(v.kernel_base) + "_half");
    ASSERT_NE(it, variants.end()) << "no shader variant";
    const Params& p = it->second;
    EXPECT_EQ(p.at("DTYPE"), "half");
    EXPECT_EQ(u32(p, "MMA_M"), v.mma_m);
    EXPECT_EQ(u32(p, "MMA_N"), v.mma_n);
    EXPECT_EQ(u32(p, "MMA_K"), v.mma_k);
    EXPECT_EQ(u32(p, "WG_TILE_M"), v.tile_m);
    EXPECT_EQ(u32(p, "WG_TILE_N"), v.tile_n);
    EXPECT_EQ(u32(p, "WG_TILE_K"), v.tile_k);
    EXPECT_EQ(u32(p, "SG_GRID_X"), v.sg_grid_x);
    EXPECT_EQ(u32(p, "SG_GRID_Y"), v.sg_grid_y);
    EXPECT_EQ(u32(p, "SUBGROUP_SIZE"), v.subgroup_size);
    EXPECT_EQ(flag(p, "ACC_FP32"), v.acc_fp32);
    EXPECT_EQ(flag(p, "FRAG_LAYOUT"), v.frag_layout);
    EXPECT_EQ(flag(p, "TAP_UNIFORM"), v.tap_uniform);

    // The name spells the parameters as the yaml describes.
    std::string name = "conv2d_wmma_t" + p.at("WG_TILE_M") + "x" +
        p.at("WG_TILE_N") + "k" + p.at("WG_TILE_K") + "g" + p.at("SG_GRID_X") +
        p.at("SG_GRID_Y") + "s" + p.at("SUBGROUP_SIZE");
    name += u32(p, "MMA_M") == 8 ? "m8" : "";
    name += flag(p, "FRAG_LAYOUT") ? "fl" : "";
    name += flag(p, "ACC_FP32") ? "f32" : "";
    name += flag(p, "ASYNC_A") ? "a" : "";
    name += flag(p, "TAP_UNIFORM") ? "u" : "";
    EXPECT_EQ(name, v.kernel_base);
  }
}

// Evaluates the unsigned constant expressions conv2d_wmma.glsl sizes its
// shared memory with: literals, names, parentheses, * / % + -, and a > b ? c
// : d.
class ConstExpr {
 public:
  ConstExpr(
      const std::string& text,
      const std::map<std::string, uint64_t>& names)
      : s_(text), names_(names) {}

  // False where the expression uses an unknown name or another syntax.
  bool eval(uint64_t& value) {
    value = select();
    skip();
    return ok_ && i_ == s_.size();
  }

 private:
  void skip() {
    while (i_ < s_.size() && s_[i_] == ' ') {
      ++i_;
    }
  }
  bool eat(const char c) {
    skip();
    if (i_ < s_.size() && s_[i_] == c) {
      ++i_;
      return true;
    }
    return false;
  }
  void expect(const char c) {
    ok_ = eat(c) && ok_;
  }
  uint64_t primary() {
    if (eat('(')) {
      const uint64_t v = select();
      expect(')');
      return v;
    }
    const size_t begin = i_;
    while (
        i_ < s_.size() &&
        (std::isalnum(static_cast<unsigned char>(s_[i_])) || s_[i_] == '_')) {
      ++i_;
    }
    const std::string token = s_.substr(begin, i_ - begin);
    if (token.empty()) {
      ok_ = false;
      return 0;
    }
    if (std::isdigit(static_cast<unsigned char>(token[0]))) {
      size_t digits = 0;
      const uint64_t v = std::stoull(token, &digits);
      ok_ = ok_ && (digits == token.size() || token.substr(digits) == "u");
      return v;
    }
    const auto it = names_.find(token);
    ok_ = ok_ && it != names_.end();
    return it == names_.end() ? 0 : it->second;
  }
  uint64_t product() {
    uint64_t v = primary();
    for (;;) {
      if (eat('*')) {
        v *= primary();
      } else if (eat('/') || eat('%')) {
        const bool divide = s_[i_ - 1] == '/';
        const uint64_t d = primary();
        ok_ = ok_ && d != 0;
        v = d == 0 ? 0 : divide ? v / d : v % d;
      } else {
        return v;
      }
    }
  }
  uint64_t sum() {
    uint64_t v = product();
    for (;;) {
      if (eat('+')) {
        v += product();
      } else if (eat('-')) {
        v -= product();
      } else {
        return v;
      }
    }
  }
  uint64_t select() {
    const uint64_t a = sum();
    if (!eat('>')) {
      return a;
    }
    const uint64_t b = sum();
    expect('?');
    const uint64_t c = select();
    expect(':');
    const uint64_t d = select();
    return a > b ? c : d;
  }

  const std::string& s_;
  const std::map<std::string, uint64_t>& names_;
  size_t i_ = 0;
  bool ok_ = true;
};

// Bytes of the shared variables the template declares when built with
// `params`: follows the #ifdef blocks of the template's flags and its
// `const uint NAME = <expression>;` definitions, those that depend on the
// convolution (specialization constants) being left undefined.
uint64_t declared_shared_bytes(const std::string& glsl, const Params& params) {
  std::map<std::string, uint64_t> names;
  // Whether each enclosing preprocessor block is compiled.
  std::vector<bool> blocks;
  const auto active = [&]() {
    return std::all_of(
        blocks.begin(), blocks.end(), [](const bool b) { return b; });
  };
  uint64_t bytes = 0;
  size_t declarations = 0;
  std::istringstream in(glsl);
  for (std::string line; std::getline(in, line);) {
    std::string t = trim(line);
    if (t.rfind("#ifdef ", 0) == 0) {
      // The template defines a flag's macro where the yaml sets the flag.
      const auto it = params.find(trim(t.substr(7)));
      EXPECT_NE(it, params.end()) << line;
      blocks.push_back(it != params.end() && it->second == "true");
    } else if (t.rfind("#if", 0) == 0) {
      // No other conditional of the template holds a declaration read here.
      blocks.push_back(false);
    } else if (t.rfind("#else", 0) == 0) {
      EXPECT_FALSE(blocks.empty()) << line;
      blocks.back() = !blocks.back();
    } else if (t.rfind("#endif", 0) == 0) {
      EXPECT_FALSE(blocks.empty()) << line;
      blocks.pop_back();
    }
    if (t.empty() || t[0] == '#' || t.back() != ';' || !active()) {
      continue;
    }
    t.pop_back();
    // ${NAME} is the yaml parameter NAME.
    for (size_t at = t.find("${"); at != std::string::npos; at = t.find("${")) {
      const size_t end = t.find('}', at);
      const auto it = params.find(t.substr(at + 2, end - at - 2));
      EXPECT_NE(it, params.end()) << line;
      t.replace(at, end - at + 1, it == params.end() ? "0" : it->second);
    }
    uint64_t value = 0;
    if (t.rfind("const uint ", 0) == 0) {
      const size_t eq = t.find(" = ");
      if (eq != std::string::npos &&
          ConstExpr(t.substr(eq + 3), names).eval(value)) {
        names[t.substr(11, eq - 11)] = value;
      }
    } else if (t.rfind("shared ", 0) == 0) {
      // One array of uvec4 (16 bytes each).
      ++declarations;
      const size_t open = t.find('[');
      EXPECT_EQ(t.rfind("shared uvec4 ", 0), 0u) << line;
      EXPECT_EQ(t.back(), ']') << line;
      EXPECT_TRUE(
          open != std::string::npos &&
          ConstExpr(t.substr(open + 1, t.size() - open - 2), names).eval(value))
          << "cannot evaluate " << line;
      bytes += 16 * value;
    }
  }
  EXPECT_TRUE(blocks.empty());
  EXPECT_EQ(declarations, 1u);
  return bytes;
}

// The shared memory a row is checked against the device limit with equals
// what its shader declares.
TEST(Conv2dWmmaFamilyTest, SharedBytesMatchShader) {
  const auto variants = shader_variants();
  const std::string glsl = read_file(kTemplateDir + "conv2d_wmma.glsl");
  ASSERT_FALSE(glsl.empty()) << "cannot read conv2d_wmma.glsl";
  std::set<uint64_t> sizes;
  for (const Conv2dWmmaVariant& v : conv2d_wmma_variants()) {
    const auto it = variants.find(std::string(v.kernel_base) + "_half");
    ASSERT_NE(it, variants.end()) << v.kernel_base;
    const uint64_t declared = declared_shared_bytes(glsl, it->second);
    EXPECT_GT(declared, 0u) << v.kernel_base;
    EXPECT_EQ(v.shared_bytes(), declared) << v.kernel_base;
    sizes.insert(declared);
  }
  // The variants do not all declare the same size, so the comparison above
  // tells them apart.
  EXPECT_GT(sizes.size(), 1u);
}
#endif // CONV2D_WMMA_FAMILY_TEST_GLSL_DIR

} // namespace
} // namespace vkcompute

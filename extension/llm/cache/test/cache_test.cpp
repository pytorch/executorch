/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/cache/cache.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/extension/llm/cache/kv_codec.h>
#include <executorch/extension/llm/cache/sequence_cache.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <executorch/runtime/core/error.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/test/utils/DeathTest.h>
#include <gtest/gtest.h>

using executorch::extension::llm::cache::BatchControl;
using executorch::extension::llm::cache::Cache;
using executorch::extension::llm::cache::CacheBuilder;
using executorch::extension::llm::cache::CacheConfig;
using executorch::extension::llm::cache::CacheFactory;
using executorch::extension::llm::cache::CacheGeometry;
using executorch::extension::llm::cache::CacheRegistry;
using executorch::extension::llm::cache::CellCache;
using executorch::extension::llm::cache::CellStep;
using executorch::extension::llm::cache::CellStepper;
using executorch::extension::llm::cache::InstallGuard;
using executorch::extension::llm::cache::SequenceControl;
using executorch::extension::llm::cache::SequencePlanner;
namespace kind = executorch::extension::llm::cache::kind;
using executorch::extension::llm::cache::LayerGeometry;
using executorch::extension::llm::cache::LayerPolicy;
using executorch::extension::llm::cache::SequenceCache;
using executorch::runtime::BackendOptions;
using executorch::runtime::Error;

namespace {
std::string installed_key(const InstallGuard& guard) {
  BackendOptions<1> options;
  if (guard.set_option(options) != Error::Ok) {
    return {};
  }
  const char* key = nullptr;
  if (options.get_option(
          executorch::extension::llm::cache::kCacheKeyOption, key) !=
      Error::Ok) {
    return {};
  }
  return key;
}

LayerGeometry flat_layer() {
  return LayerGeometry{LayerPolicy{LayerPolicy::Kind::Flat, 0}, 2, 8};
}
LayerGeometry ring_layer(int window) {
  return LayerGeometry{LayerPolicy{LayerPolicy::Kind::Ring, window}, 2, 8};
}
CacheConfig config(int capacity) {
  return CacheConfig{capacity, 0};
}

struct UnsupportedFace {
  static constexpr const char* kFaceName = "test.UnsupportedFace";
};
} // namespace

// Initializes the ExecuTorch PAL so the ET adapter's error paths (which ET_LOG)
// can run.
class CacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(CacheTest, GeometryDefaultsToNonDFlash) {
  const CacheGeometry geometry{{flat_layer()}};
  EXPECT_FALSE(geometry.dflash_block_size.has_value());
  EXPECT_TRUE(valid(geometry));
}

TEST_F(CacheTest, GeometryAcceptsNonnegativeDFlashBlockSize) {
  for (int block_size : {0, 1, 4}) {
    const CacheGeometry geometry{{flat_layer(), ring_layer(4)}, block_size};
    ASSERT_TRUE(geometry.dflash_block_size.has_value());
    EXPECT_EQ(*geometry.dflash_block_size, block_size);
    EXPECT_TRUE(valid(geometry));
    EXPECT_TRUE(valid(geometry, config(8)));
  }
}

TEST_F(CacheTest, GeometryRejectsNegativeDFlashBlockSize) {
  const CacheGeometry geometry{{flat_layer()}, -1};
  EXPECT_FALSE(valid(geometry));
  EXPECT_FALSE(valid(geometry, config(8)));
}

TEST_F(CacheTest, PerLayerStorageDefaultsAndValidation) {
  using executorch::extension::llm::cache::KVStorage;
  CacheGeometry geometry{{flat_layer(), flat_layer()}};
  geometry.layers[0].head_dim = geometry.layers[1].head_dim = 128;
  CacheConfig cfg = config(64);
  EXPECT_EQ(cfg.storage_for(0), KVStorage::FP32);
  EXPECT_FALSE(cfg.uses_quantized_storage());
  cfg.layer_storage = {KVStorage::FP32, KVStorage::Q4_1};
  EXPECT_TRUE(valid(geometry, cfg));
  EXPECT_TRUE(cfg.uses_quantized_storage());
  EXPECT_EQ(cfg.storage_for(1), KVStorage::Q4_1);
  cfg.layer_storage.pop_back();
  EXPECT_FALSE(valid(geometry, cfg));
  cfg.layer_storage.push_back(KVStorage::Q4_1);
  cfg.layer_storage[1] = static_cast<KVStorage>(99);
  EXPECT_FALSE(valid(geometry, cfg));
  cfg.layer_storage[1] = KVStorage::Q4_GS32_ZPF16;
  EXPECT_TRUE(valid(geometry, cfg));
  EXPECT_TRUE(cfg.uses_quantized_storage());
  cfg.layer_storage[1] = KVStorage::Q4_1;
  cfg.kv_quant_impl = executorch::extension::llm::cache::KVQuantImpl::Emulated;
  EXPECT_TRUE(valid(geometry, cfg));
  cfg.kv_quant_impl =
      static_cast<executorch::extension::llm::cache::KVQuantImpl>(7);
  EXPECT_FALSE(valid(geometry, cfg));
  cfg.kv_quant_impl = executorch::extension::llm::cache::KVQuantImpl::Auto;
  geometry.layers[1].head_dim = 48;
  EXPECT_FALSE(valid(geometry, cfg));
}

TEST_F(CacheTest, FullAttentionStorageSkipsWindowedLayers) {
  using executorch::extension::llm::cache::full_attention_storage;
  using executorch::extension::llm::cache::KVStorage;
  const CacheGeometry geometry{{ring_layer(4), flat_layer(), ring_layer(2)}};
  EXPECT_EQ(
      full_attention_storage(geometry, KVStorage::Q4_1),
      (std::vector<KVStorage>{
          KVStorage::FP32, KVStorage::Q4_1, KVStorage::FP32}));
}

// Q4_1 rows hold ggml's block_q4_1 bytes: FP16 scale, FP16 minimum, then value
// j in the low nibble of byte j and value j + 16 in its high nibble.
TEST_F(CacheTest, Q4_1CodecPacksAndRoundsLikeBlockQ4_1) {
  using executorch::extension::llm::cache::decode_row;
  using executorch::extension::llm::cache::encode_row;
  using executorch::extension::llm::cache::encoded_row_bytes;
  using executorch::extension::llm::cache::KVStorage;
  constexpr int kDim = 32;
  ASSERT_EQ(encoded_row_bytes(KVStorage::Q4_1, 128), 80u);
  EXPECT_FALSE(encoded_row_bytes(KVStorage::Q4_1, 48));
  EXPECT_FALSE(encoded_row_bytes(KVStorage::FP32, 32));

  // Range 0..15: scale 1 and minimum 0, so every value is its own code.
  std::array<float, kDim> row{};
  for (int j = 0; j < kDim; ++j) {
    row[j] = static_cast<float>(j % 16);
  }
  row[5] = 2.5f; // A tie rounds half up.
  std::array<uint8_t, 20> bytes{};
  std::array<float, kDim> out{};
  encode_row(KVStorage::Q4_1, row.data(), bytes.data(), kDim);
  EXPECT_EQ(bytes[0], 0x00); // FP16 1.0 = 0x3c00, little-endian.
  EXPECT_EQ(bytes[1], 0x3c);
  EXPECT_EQ(bytes[2], 0x00); // FP16 0.0.
  EXPECT_EQ(bytes[3], 0x00);
  for (int j = 0; j < 16; ++j) {
    const int lo = j == 5 ? 3 : j;
    EXPECT_EQ(bytes[4 + j], lo | (j << 4)) << j;
  }
  decode_row(KVStorage::Q4_1, bytes.data(), out.data(), kDim);
  for (int j = 0; j < kDim; ++j) {
    EXPECT_EQ(out[j], j == 5 ? 3.0f : row[j]) << j;
  }

  // A constant row has scale 0: every code is 0 and the minimum comes back.
  row.fill(-3.5f);
  encode_row(KVStorage::Q4_1, row.data(), bytes.data(), kDim);
  decode_row(KVStorage::Q4_1, bytes.data(), out.data(), kDim);
  for (int j = 0; j < 16; ++j) {
    EXPECT_EQ(bytes[4 + j], 0) << j;
  }
  for (const float x : out) {
    EXPECT_EQ(x, -3.5f);
  }
}

// Q4_GS32_ZPF16 rows: all head_dim / 2 code bytes first (value 2m in the low
// nibble of byte m), then each group's FP16 scale and FP16 zero point. Ties
// round to even.
TEST_F(CacheTest, Q4Gs32Zpf16CodecPacksAndRoundsToEven) {
  using executorch::extension::llm::cache::decode_row;
  using executorch::extension::llm::cache::encode_row;
  using executorch::extension::llm::cache::encoded_row_bytes;
  using executorch::extension::llm::cache::KVStorage;
  constexpr int kDim = 32;
  ASSERT_EQ(encoded_row_bytes(KVStorage::Q4_GS32_ZPF16, 128), 80u);
  EXPECT_FALSE(encoded_row_bytes(KVStorage::Q4_GS32_ZPF16, 48));

  // Range 0..15: scale fp16(15 * fl32(1/15)) = 1 and zero point 0, so every
  // value is its own code; 2.5 is a tie and rounds to 2.
  std::array<float, kDim> row{};
  for (int j = 0; j < kDim; ++j) {
    row[j] = static_cast<float>(j % 16);
  }
  row[5] = 2.5f;
  std::array<uint8_t, 20> bytes{};
  std::array<float, kDim> out{};
  encode_row(KVStorage::Q4_GS32_ZPF16, row.data(), bytes.data(), kDim);
  const std::array<uint8_t, 20> expected = {
      16, 50,  36,  118, 152, 186, 220,  254,  16,   50,
      84, 118, 152, 186, 220, 254, 0x00, 0x3c, 0x00, 0x00};
  EXPECT_EQ(bytes, expected);
  decode_row(KVStorage::Q4_GS32_ZPF16, bytes.data(), out.data(), kDim);
  for (int j = 0; j < kDim; ++j) {
    EXPECT_EQ(out[j], j == 5 ? 2.0f : row[j]) << j;
  }

  // A constant group takes its span from |max|; every code is 0 and the zero
  // point carries the value.
  row.fill(-3.5f);
  encode_row(KVStorage::Q4_GS32_ZPF16, row.data(), bytes.data(), kDim);
  const std::array<uint8_t, 4> pair = {0x77, 0x33, 0x80, 0xcb};
  for (int j = 0; j < 16; ++j) {
    EXPECT_EQ(bytes[j], 0) << j;
  }
  for (int j = 0; j < 4; ++j) {
    EXPECT_EQ(bytes[16 + j], pair[j]) << j;
  }
  decode_row(KVStorage::Q4_GS32_ZPF16, bytes.data(), out.data(), kDim);
  for (const float x : out) {
    EXPECT_EQ(x, -3.5f);
  }
}

// NVFP4 rows: all head_dim / 2 code bytes first (value 2m in the low nibble of
// byte m), then one E4M3 scale per group of 16. Ties round to even, codes
// saturate at 6, a negative value keeps its sign, and a group whose scale
// rounds to 0 stores +0 codes.
TEST_F(CacheTest, NVFP4CodecPacksAndRoundsToEven) {
  using executorch::extension::llm::cache::decode_row;
  using executorch::extension::llm::cache::encode_row;
  using executorch::extension::llm::cache::encoded_row_bytes;
  using executorch::extension::llm::cache::KVStorage;
  constexpr int kDim = 48;
  ASSERT_EQ(encoded_row_bytes(KVStorage::NVFP4, 128), 72u);
  EXPECT_FALSE(encoded_row_bytes(KVStorage::NVFP4, 40));

  // Group 0: amax 6 gives scale 1, so the values are their own E2M1 inputs.
  // Group 1: every value tiny and negative, so the scale is 0 and the codes +0.
  // Group 2: past 6 * 448 the scale saturates at 448 and the codes at 6.
  std::array<float, kDim> row = {
      0.0f,
      0.25f,
      0.5f,
      0.75f,
      1.0f,
      1.25f,
      1.5f,
      1.75f,
      2.0f,
      2.5f,
      3.0f,
      3.5f,
      4.0f,
      5.0f,
      6.0f,
      -0.1f};
  for (int j = 16; j < 32; ++j) {
    row[j] = -1e-9f;
  }
  for (int j = 32; j < kDim; ++j) {
    row[j] = j % 2 == 0 ? 3000.0f : -3000.0f;
  }
  std::array<uint8_t, 27> bytes{};
  ASSERT_TRUE(encode_row(KVStorage::NVFP4, row.data(), bytes.data(), kDim));
  const std::array<uint8_t, 27> expected = {
      0x00, 0x21, 0x22, 0x43, 0x44, 0x65, 0x66, 0x87, 0,
      0,    0,    0,    0,    0,    0,    0,    0xF7, 0xF7,
      0xF7, 0xF7, 0xF7, 0xF7, 0xF7, 0xF7, 0x38, 0x00, 0x7E};
  EXPECT_EQ(bytes, expected);
  std::array<float, kDim> out{};
  ASSERT_TRUE(decode_row(KVStorage::NVFP4, bytes.data(), out.data(), kDim));
  const std::array<float, 16> group0 = {
      0.0f,
      0.0f,
      0.5f,
      1.0f,
      1.0f,
      1.0f,
      1.5f,
      2.0f,
      2.0f,
      2.0f,
      3.0f,
      4.0f,
      4.0f,
      4.0f,
      6.0f,
      -0.0f};
  for (int j = 0; j < 16; ++j) {
    EXPECT_EQ(out[j], group0[j]) << j;
    EXPECT_EQ(std::signbit(out[j]), std::signbit(group0[j])) << j;
    EXPECT_EQ(out[16 + j], 0.0f) << j;
    EXPECT_FALSE(std::signbit(out[16 + j])) << j;
    EXPECT_EQ(out[32 + j], j % 2 == 0 ? 2688.0f : -2688.0f) << j;
  }
}

// Each storage type's row facts sit with the type itself.
TEST_F(CacheTest, StorageTraitsDescribeEachType) {
  using executorch::extension::llm::cache::fills_storage_groups;
  using executorch::extension::llm::cache::kv_storage_traits;
  using executorch::extension::llm::cache::KVStorage;
  ASSERT_TRUE(kv_storage_traits(KVStorage::FP32));
  EXPECT_STREQ(kv_storage_traits(KVStorage::FP32)->name, "fp32");
  EXPECT_EQ(kv_storage_traits(KVStorage::FP32)->group_size, 1);
  EXPECT_EQ(kv_storage_traits(KVStorage::FP32)->group_bytes, 0);
  for (const KVStorage storage : {KVStorage::Q4_GS32_ZPF16, KVStorage::Q4_1}) {
    ASSERT_TRUE(kv_storage_traits(storage));
    EXPECT_EQ(kv_storage_traits(storage)->group_size, 32);
    EXPECT_EQ(kv_storage_traits(storage)->group_bytes, 20);
    EXPECT_TRUE(fills_storage_groups(storage, 64));
    EXPECT_FALSE(fills_storage_groups(storage, 48));
  }
  EXPECT_STREQ(
      kv_storage_traits(KVStorage::Q4_GS32_ZPF16)->name, "q4_gs32_zpf16");
  EXPECT_STREQ(kv_storage_traits(KVStorage::Q4_1)->name, "q4_1");
  ASSERT_TRUE(kv_storage_traits(KVStorage::NVFP4));
  EXPECT_STREQ(kv_storage_traits(KVStorage::NVFP4)->name, "nvfp4");
  EXPECT_EQ(kv_storage_traits(KVStorage::NVFP4)->group_size, 16);
  EXPECT_EQ(kv_storage_traits(KVStorage::NVFP4)->group_bytes, 9);
  EXPECT_TRUE(fills_storage_groups(KVStorage::NVFP4, 48));
  EXPECT_FALSE(fills_storage_groups(KVStorage::NVFP4, 40));
  EXPECT_TRUE(fills_storage_groups(KVStorage::FP32, 48));
  EXPECT_FALSE(kv_storage_traits(static_cast<KVStorage>(99)));
  EXPECT_FALSE(fills_storage_groups(static_cast<KVStorage>(99), 64));
}

// A group far from 0 with a tiny span would need a zero point beyond FP16's
// range; it takes a larger scale instead and decodes to finite values.
TEST_F(CacheTest, Q4Gs32Zpf16FarNarrowGroupStaysFinite) {
  using executorch::extension::llm::cache::decode_row;
  using executorch::extension::llm::cache::encode_row;
  using executorch::extension::llm::cache::KVStorage;
  constexpr int kDim = 32;
  std::array<float, kDim> row{};
  for (int j = 0; j < kDim; ++j) {
    row[j] = 1.0f + 3e-6f * static_cast<float>(j);
  }
  std::array<uint8_t, 20> bytes{};
  std::array<float, kDim> out{};
  encode_row(KVStorage::Q4_GS32_ZPF16, row.data(), bytes.data(), kDim);
  const uint16_t zp_bits = static_cast<uint16_t>(bytes[18] | (bytes[19] << 8));
  EXPECT_NE(zp_bits & 0x7c00, 0x7c00) << "zero point is inf or NaN";
  decode_row(KVStorage::Q4_GS32_ZPF16, bytes.data(), out.data(), kDim);
  for (int j = 0; j < kDim; ++j) {
    EXPECT_TRUE(std::isfinite(out[j])) << j;
    // BF16 decoding rounds to 2^-8 near 1.
    EXPECT_NEAR(out[j], row[j], 0x1p-8f) << j;
  }
}

// Groups the reference must handle without undefined behavior: a Q4_1 range
// so small its reciprocal overflows stores code 0 and decodes to its minimum,
// and a NaN anywhere in a Q4_GS32_ZPF16 group makes the whole group NaN.
TEST_F(CacheTest, CodecsHandleDegenerateGroups) {
  using executorch::extension::llm::cache::decode_row;
  using executorch::extension::llm::cache::encode_row;
  using executorch::extension::llm::cache::KVStorage;
  constexpr int kDim = 32;
  std::array<uint8_t, 20> bytes{};
  std::array<float, kDim> out{};

  std::array<float, kDim> tiny{};
  tiny[7] = 1e-38f;
  ASSERT_TRUE(encode_row(KVStorage::Q4_1, tiny.data(), bytes.data(), kDim));
  ASSERT_TRUE(decode_row(KVStorage::Q4_1, bytes.data(), out.data(), kDim));
  for (const float x : out) {
    EXPECT_EQ(x, 0.0f);
  }

  // Q4_1's extrema skip NaN, as ggml's do: the NaN codes to the minimum.
  for (const int at : {0, 5, 31}) {
    SCOPED_TRACE(at);
    std::array<float, kDim> ones;
    ones.fill(1.0f);
    ones[at] = NAN;
    ASSERT_TRUE(encode_row(KVStorage::Q4_1, ones.data(), bytes.data(), kDim));
    ASSERT_TRUE(decode_row(KVStorage::Q4_1, bytes.data(), out.data(), kDim));
    for (const float x : out) {
      EXPECT_EQ(x, 1.0f);
    }
  }

  // Q4_GS32_ZPF16 turns a group holding a NaN into NaNs.
  for (const int at : {0, 5, 31}) {
    SCOPED_TRACE(at);
    std::array<float, kDim> row{};
    for (int j = 0; j < kDim; ++j) {
      row[j] = static_cast<float>(j);
    }
    row[at] = NAN;
    ASSERT_TRUE(
        encode_row(KVStorage::Q4_GS32_ZPF16, row.data(), bytes.data(), kDim));
    ASSERT_TRUE(
        decode_row(KVStorage::Q4_GS32_ZPF16, bytes.data(), out.data(), kDim));
    for (const float x : out) {
      EXPECT_TRUE(std::isnan(x));
    }
  }
  EXPECT_FALSE(encode_row(KVStorage::FP32, tiny.data(), bytes.data(), kDim));
  EXPECT_FALSE(decode_row(KVStorage::Q4_1, bytes.data(), out.data(), 48));
}

// ---- Flat policy -----------------------------------------------------------

// A row of several groups encodes each group as it encodes alone: Q4_1 puts
// the blocks back to back; Q4_GS32_ZPF16 puts every group's codes first, then
// every group's scale and zero point.
TEST_F(CacheTest, RowsOfSeveralGroupsEncodeEachGroupInPlace) {
  using executorch::extension::llm::cache::decode_row;
  using executorch::extension::llm::cache::encode_row;
  using executorch::extension::llm::cache::encoded_row_bytes;
  using executorch::extension::llm::cache::KVStorage;
  constexpr int kGroups = 4;
  constexpr int kDim = 32 * kGroups;
  std::vector<float> row(kDim);
  for (int j = 0; j < kDim; ++j) {
    // Each group has its own range and offset.
    const int g = j / 32;
    row[j] = 0.37f * (g + 1) * static_cast<float>((j * 7) % 32) - 3.0f * g;
  }
  for (const auto storage : {KVStorage::Q4_1, KVStorage::Q4_GS32_ZPF16}) {
    SCOPED_TRACE(static_cast<int>(storage));
    std::vector<uint8_t> blocks, codes, pairs;
    std::vector<float> want_values;
    for (int g = 0; g < kGroups; ++g) {
      std::vector<uint8_t> one(encoded_row_bytes(storage, 32).value());
      ASSERT_TRUE(encode_row(storage, row.data() + 32 * g, one.data(), 32));
      blocks.insert(blocks.end(), one.begin(), one.end());
      codes.insert(codes.end(), one.begin(), one.begin() + 16);
      pairs.insert(pairs.end(), one.begin() + 16, one.end());
      std::vector<float> back(32);
      ASSERT_TRUE(decode_row(storage, one.data(), back.data(), 32));
      want_values.insert(want_values.end(), back.begin(), back.end());
    }
    std::vector<uint8_t> want = blocks;
    if (storage == KVStorage::Q4_GS32_ZPF16) {
      want = codes;
      want.insert(want.end(), pairs.begin(), pairs.end());
    }
    std::vector<uint8_t> bytes(encoded_row_bytes(storage, kDim).value());
    ASSERT_TRUE(encode_row(storage, row.data(), bytes.data(), kDim));
    EXPECT_EQ(bytes, want);
    std::vector<float> values(kDim);
    ASSERT_TRUE(decode_row(storage, bytes.data(), values.data(), kDim));
    EXPECT_EQ(values, want_values);
  }
}
TEST_F(CacheTest, FlatPlanAppendsAndReadsAllHistory) {
  SequenceCache cache(CacheGeometry{{flat_layer()}}, config(8));

  auto p0 = cache.plan(/*layer=*/0, /*position=*/0, /*T=*/4); // prefill
  ASSERT_TRUE(p0.has_value());
  EXPECT_EQ(p0->n_write, 1);
  EXPECT_EQ(p0->write[0].start, 0);
  EXPECT_EQ(p0->write[0].len, 4);
  EXPECT_EQ(p0->n_read, 1);
  EXPECT_EQ(p0->read[0].start, 0);
  EXPECT_EQ(p0->read[0].len, 4);
  EXPECT_EQ(p0->read_base_pos, 0);
  cache.commit(*p0); // accept the prefill step

  auto p1 = cache.plan(0, 4, 1); // decode
  ASSERT_TRUE(p1.has_value());
  EXPECT_EQ(p1->write[0].start, 4);
  EXPECT_EQ(p1->read[0].len, 5);
}

// ---- Ring policy: wrap, eviction, read base position -----------------------

TEST_F(CacheTest, RingPlanWrapsAndEvicts) {
  // window 4, max_write unset -> defaults to window -> ring of 2*4 - 1 = 7.
  SequenceCache cache(CacheGeometry{{ring_layer(4)}}, config(100));

  // Prefill chunk of 4 at position 0: one write run, reads [0,4), no wrap.
  auto p0 = cache.plan(0, 0, 4);
  ASSERT_TRUE(p0.has_value());
  EXPECT_EQ(p0->n_write, 1);
  EXPECT_EQ(p0->write[0].start, 0);
  EXPECT_EQ(p0->write[0].len, 4);
  EXPECT_EQ(p0->n_read, 1);
  EXPECT_EQ(p0->read[0].start, 0);
  EXPECT_EQ(p0->read[0].len, 4);
  EXPECT_EQ(p0->read_base_pos, 0);
  cache.commit(*p0);

  // Decode at position 7: write wraps to slot 0 (7 % 7); the read window
  // [4,8) wraps the ring -> phys [4,6] then [0,0]. Positions 0-3 evicted.
  auto p1 = cache.plan(0, 7, 1);
  ASSERT_TRUE(p1.has_value());
  EXPECT_EQ(p1->n_write, 1);
  EXPECT_EQ(p1->write[0].start, 0);
  EXPECT_EQ(p1->write[0].len, 1);
  EXPECT_EQ(p1->n_read, 2);
  EXPECT_EQ(p1->read[0].start, 4);
  EXPECT_EQ(p1->read[0].len, 3);
  EXPECT_EQ(p1->read[1].start, 0);
  EXPECT_EQ(p1->read[1].len, 1);
  EXPECT_EQ(p1->read_base_pos, 4); // oldest retained is logical position 4

  // A step larger than max_write would overrun the ring -> rejected.
  EXPECT_FALSE(cache.plan(0, 0, 5).has_value());
}

// ---- Mixed flat/ring: one shared length across layers ----------------------

TEST_F(CacheTest, MixedFlatRingShareOneLength) {
  SequenceCache cache(
      CacheGeometry{{flat_layer(), ring_layer(4)}}, config(100));

  // Same step drives both layers (T <= window); commit once.
  auto p = cache.plan(0, 0, 3);
  ASSERT_TRUE(p.has_value());
  ASSERT_TRUE(cache.plan(1, 0, 3).has_value());
  cache.commit(*p);

  // Length advanced once (not per layer): length == 3.
  EXPECT_TRUE(cache.can_extend(97));
  EXPECT_FALSE(cache.can_extend(98));
}

// ---- Admission / rewind ----------------------------------------------------

TEST_F(CacheTest, CanExtendBoundedByCapacity) {
  SequenceCache cache(CacheGeometry{{flat_layer()}}, config(2));
  EXPECT_TRUE(cache.can_extend(2));
  auto p = cache.plan(0, 0, 2);
  ASSERT_TRUE(p.has_value());
  cache.commit(*p);
  EXPECT_FALSE(cache.can_extend(1));
  EXPECT_FALSE(cache.plan(0, 2, 1).has_value()); // exceeds capacity
}

TEST_F(CacheTest, FlatRewindsFreelyToZero) {
  SequenceCache cache(CacheGeometry{{flat_layer()}}, config(8));
  auto p = cache.plan(0, 0, 5);
  ASSERT_TRUE(p.has_value());
  cache.commit(*p);
  EXPECT_TRUE(cache.rewind(0)); // flat retains all history
  EXPECT_FALSE(cache.rewind(1)); // cannot grow
  cache.clear();
  EXPECT_TRUE(cache.can_extend(8));
}

TEST_F(CacheTest, RewindBoundedByRingWindow) {
  SequenceCache cache(
      CacheGeometry{{flat_layer(), ring_layer(4)}}, config(100));
  // Advance length to 10 in chunks of 2 (<= window).
  for (int pos = 0; pos < 10; pos += 2) {
    auto p = cache.plan(0, pos, 2);
    ASSERT_TRUE(p.has_value());
    ASSERT_TRUE(cache.plan(1, pos, 2).has_value());
    cache.commit(*p);
  }
  // ring(4) has evicted everything older than 10 - 4 = 6.
  EXPECT_FALSE(cache.rewind(5)); // older than the ring retains
  EXPECT_TRUE(cache.rewind(6)); // exactly the floor
  EXPECT_FALSE(cache.rewind(11)); // cannot grow
}

TEST_F(CacheTest, RewindFloorHoldsAcrossSuccessiveRewinds) {
  // window 4, max_write 1 -> a ring of 4 slots holding the newest 4 positions.
  CacheConfig cfg = config(100);
  cfg.max_write = 1;
  SequenceCache cache(CacheGeometry{{ring_layer(4)}}, cfg);
  for (int pos = 0; pos < 10; ++pos) {
    auto p = cache.plan(0, pos, 1);
    ASSERT_TRUE(p.has_value());
    cache.commit(*p);
  }
  // The ring holds 6..9, so 9 is the oldest target a step can continue from.
  ASSERT_TRUE(cache.rewind(9));
  // That rewind freed no slot, so 8 is as unreachable as it was before.
  EXPECT_FALSE(cache.rewind(8));
}

TEST_F(CacheTest, FaceRecoveryReturnsSameObject) {
  SequenceCache cache(CacheGeometry{{flat_layer()}}, config(4));
  Cache* base = &cache;
  ASSERT_NE(base->as<SequenceControl>(), nullptr);
  ASSERT_NE(base->as<SequencePlanner>(), nullptr);
  EXPECT_EQ(base->as<UnsupportedFace>(), nullptr);
  EXPECT_TRUE(base->as<SequenceControl>()->can_extend(4));
  auto plan = base->as<SequencePlanner>()->plan(0, 0, 1);
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->read[0].len, 1);
}

TEST_F(CacheTest, NullFaceIdsNeverMatch) {
  using executorch::extension::llm::cache::same_face;
  EXPECT_FALSE(same_face(nullptr, nullptr));
  EXPECT_FALSE(same_face(nullptr, SequenceControl::kFaceName));
  EXPECT_FALSE(same_face(SequenceControl::kFaceName, nullptr));
}

TEST_F(CacheTest, LiveGuardsDoNotCollideOnKeys) {
  auto a =
      std::make_shared<SequenceCache>(CacheGeometry{{flat_layer()}}, config(4));
  auto b =
      std::make_shared<SequenceCache>(CacheGeometry{{flat_layer()}}, config(4));
  InstallGuard ga(a);
  InstallGuard gb(b);

  const std::string a_key = installed_key(ga);
  const std::string b_key = installed_key(gb);
  ASSERT_FALSE(a_key.empty());
  ASSERT_FALSE(b_key.empty());
  EXPECT_NE(a_key, b_key);
  // Both entries are live: neither guard displaced the other.
  EXPECT_EQ(CacheRegistry::global().get(a_key).get(), a.get());
  EXPECT_EQ(CacheRegistry::global().get(b_key).get(), b.get());
}

TEST_F(CacheTest, BuilderBuildsRegisteredKindElseError) {
  // Its own factory: a builder registered into the global one would
  // outlive this test and be visible to every case after it.
  CacheFactory reg;
  EXPECT_EQ(
      reg.register_builder(
          "TestBackend",
          kind::kSingle,
          [](const CacheGeometry& geometry, const CacheConfig& cfg) {
            return std::static_pointer_cast<Cache>(
                std::make_shared<SequenceCache>(geometry, cfg));
          }),
      Error::Ok);

  CacheGeometry geometry{{flat_layer()}};
  CacheConfig cfg = config(32);
  auto cache = reg.build("TestBackend", kind::kSingle, geometry, cfg);
  ASSERT_TRUE(cache.ok());
  EXPECT_EQ(cache.get()->as<SequenceControl>()->capacity(), 32);

  EXPECT_EQ(
      reg.build("TestBackend", "missing", geometry, cfg).error(),
      Error::NotFound);

  EXPECT_EQ(
      reg.build("TestBackend", kind::kSingle, CacheGeometry{}, cfg).error(),
      Error::InvalidArgument);
  EXPECT_EQ(
      reg.build("TestBackend", kind::kSingle, geometry, CacheConfig{0, 0})
          .error(),
      Error::InvalidArgument);
}

TEST_F(CacheTest, BuilderRegistrationRejectsInvalidEntries) {
  CacheFactory factory;
  CacheGeometry geometry{{flat_layer()}};
  CacheConfig cfg = config(32);

  EXPECT_EQ(
      factory.register_builder("TestBackend", "empty", CacheBuilder{}),
      Error::InvalidArgument);
  EXPECT_EQ(
      factory.build("TestBackend", "empty", geometry, cfg).error(),
      Error::NotFound);

  EXPECT_EQ(
      factory.register_builder(
          "TestBackend",
          "duplicate",
          [](const CacheGeometry& geometry, const CacheConfig& config) {
            return std::static_pointer_cast<Cache>(
                std::make_shared<SequenceCache>(geometry, config));
          }),
      Error::Ok);
  EXPECT_EQ(
      factory.register_builder(
          "TestBackend",
          "duplicate",
          [](const CacheGeometry&, const CacheConfig&) {
            return std::shared_ptr<Cache>{};
          }),
      Error::InvalidArgument);
  auto original = factory.build("TestBackend", "duplicate", geometry, cfg);
  ASSERT_TRUE(original.ok());
  EXPECT_NE(original.get()->as<SequenceControl>(), nullptr);
}

TEST_F(CacheTest, BuilderReturningNullIsAnError) {
  CacheFactory factory;
  EXPECT_EQ(
      factory.register_builder(
          "TestBackend",
          "null",
          [](const CacheGeometry&, const CacheConfig&) {
            return std::shared_ptr<Cache>{};
          }),
      Error::Ok);
  EXPECT_EQ(
      factory
          .build(
              "TestBackend", "null", CacheGeometry{{flat_layer()}}, config(32))
          .error(),
      Error::Internal);
}

TEST_F(CacheTest, NullCacheCannotBeInstalled) {
  ET_EXPECT_DEATH(
      { InstallGuard guard{std::shared_ptr<Cache>{}}; },
      "Cannot install a null cache");
}

TEST_F(CacheTest, GuardInstallsOnCtorErasesOnDtor) {
  auto cache =
      std::make_shared<SequenceCache>(CacheGeometry{{flat_layer()}}, config(4));
  std::string key;
  {
    InstallGuard guard(cache);
    key = installed_key(guard);
    ASSERT_FALSE(key.empty());
    // Publishing is the guard's alone, since CacheRegistry::install is
    // private: an entry cannot outlive its owner or be clobbered.
    EXPECT_NE(CacheRegistry::global().get(key), nullptr);
    // The published entry is the same object the caller still holds.
    EXPECT_EQ(CacheRegistry::global().get(key).get(), cache.get());
    EXPECT_TRUE(cache->as<SequenceControl>()->can_extend(4));
  }
  EXPECT_EQ(CacheRegistry::global().get(key), nullptr);
  // The guard held only the registry entry; the cache outlives it.
  EXPECT_TRUE(cache->as<SequenceControl>()->can_extend(4));
}

TEST_F(CacheTest, AcquiredCacheOutlivesRegistryEntry) {
  std::weak_ptr<Cache> weak;
  std::shared_ptr<Cache> acquired;
  std::string key;
  {
    auto cache = std::make_shared<SequenceCache>(
        CacheGeometry{{flat_layer()}}, config(4));
    weak = cache;
    InstallGuard guard(cache);
    key = installed_key(guard);
    ASSERT_FALSE(key.empty());
    acquired = CacheRegistry::global().get(key);
    ASSERT_NE(acquired, nullptr);
    cache.reset();
  }

  EXPECT_EQ(CacheRegistry::global().get(key), nullptr);
  ASSERT_FALSE(weak.expired());
  EXPECT_TRUE(acquired->as<SequenceControl>()->can_extend(4));
  acquired.reset();
  EXPECT_TRUE(weak.expired());
}

// ---- Cell layout -----------------------------------------------------------

namespace {
// One sequence's tokens in a step: `length` of them from `start_pos` onward.
struct SeqTokens {
  int32_t seq_id;
  int32_t start_pos;
  int length;
};

// The per-token arrays a step is made of.
struct StepArgs {
  std::vector<int32_t> seq_ids;
  std::vector<int32_t> positions;
};

// Lay a step's sequences on one token axis, building the two arrays together
// so they cannot fall out of alignment.
StepArgs flatten_step(std::initializer_list<SeqTokens> sequences) {
  StepArgs args;
  for (const SeqTokens& t : sequences) {
    for (int i = 0; i < t.length; ++i) {
      args.seq_ids.push_back(t.seq_id);
      args.positions.push_back(t.start_pos + i);
    }
  }
  return args;
}

// A cell cache and the two faces a caller holds: the runner drives the verbs,
// the backend places each step.
struct Cells {
  explicit Cells(
      int capacity,
      std::vector<LayerGeometry> layers = {flat_layer(), flat_layer()})
      : cache(CacheGeometry{std::move(layers)}, config(capacity)),
        ctl(cache.as<BatchControl>()),
        stepper(cache.as<CellStepper>()) {}

  // Ids come from the cache, so a test names sequences by allocating them.
  // Unlike the face's, this one unwraps and fails the test if none is free.
  int32_t seq_new() {
    const auto id = ctl->seq_new();
    EXPECT_TRUE(id) << "no free sequence id";
    return id ? *id : -1;
  }

  // One layer of an already-declared step.
  const CellStep* place(int layer, std::vector<int32_t> positions) {
    return stepper->place_step(
        layer, positions.data(), static_cast<int>(positions.size()));
  }

  // A whole single-layer step: declare it, then place it. A nullptr from here
  // is the placement's refusal -- admission failing is a test failure.
  const CellStep* step(
      std::vector<int32_t> seq_ids,
      std::vector<int32_t> positions) {
    EXPECT_TRUE(ctl->declare_step(seq_ids)) << "the step was not admitted";
    return place(/*layer=*/0, positions);
  }

  const CellStep* step(StepArgs args) {
    return step(std::move(args.seq_ids), std::move(args.positions));
  }

  CellCache cache;
  BatchControl* ctl;
  CellStepper* stepper;
};

// The mask row for query `i`, as a string of '.' and '1'.
std::string row(const CellStep& step, int i) {
  EXPECT_EQ(
      step.mask_bits.size(),
      static_cast<size_t>(step.length) * static_cast<size_t>(step.read_len));
  if (step.mask_bits.empty()) {
    return {};
  }
  std::string out(step.read_len, '.');
  for (int j = 0; j < step.read_len; ++j) {
    out[j] = step.mask_bits[i * step.read_len + j] ? '1' : '.';
  }
  return out;
}
} // namespace

TEST_F(CacheTest, CellSingleSequenceAttendsItsOwnPrefix) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  // seq 0 places 4 tokens at 0..3
  const auto* prefill = c.step(flatten_step({{s0, 0, 4}}));
  ASSERT_NE(prefill, nullptr);
  EXPECT_EQ(prefill->read_len, 4);
  EXPECT_EQ(prefill->cells, (std::vector<int32_t>{0, 1, 2, 3}));
  EXPECT_EQ(row(*prefill, 0), "1...");
  EXPECT_EQ(row(*prefill, 3), "1111");

  const auto* decode = c.step(flatten_step({{s0, 4, 1}})); // one more at 4
  ASSERT_NE(decode, nullptr);
  EXPECT_EQ(decode->cells, (std::vector<int32_t>{4}));
  EXPECT_EQ(row(*decode, 0), "11111"); // the whole history it owns
}

TEST_F(CacheTest, CellSecondSequenceForcesAnExplicitMask) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  const int32_t s1 = c.seq_new();
  c.step(flatten_step({{s0, 0, 4}})); // seq 0 places 4 tokens at 0..3

  const auto* step =
      // seq 1 places 2 at positions seq 0 also holds
      c.step(flatten_step({{s1, 0, 2}}));
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(step->read_len, 6);
  EXPECT_EQ(step->cells, (std::vector<int32_t>{4, 5}));
  // sequence 1 sees none of sequence 0's cells, though they share positions
  EXPECT_EQ(row(*step, 0), "....1.");
  EXPECT_EQ(row(*step, 1), "....11");
}

TEST_F(CacheTest, CellBatchedPrefillKeepsSequencesApart) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  const int32_t s1 = c.seq_new();

  // One step, two prefills of different lengths on a single token axis.
  const auto* step = c.step(flatten_step({{s0, 0, 3}, {s1, 0, 2}}));
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(step->cells, (std::vector<int32_t>{0, 1, 2, 3, 4}));
  EXPECT_EQ(step->read_len, 5);

  EXPECT_EQ(row(*step, 0), "1...."); // seq 0 causally over its own three
  EXPECT_EQ(row(*step, 1), "11...");
  EXPECT_EQ(row(*step, 2), "111..");
  EXPECT_EQ(row(*step, 3), "...1."); // seq 1 sees none of seq 0's, though
  EXPECT_EQ(row(*step, 4), "...11"); // they hold the same positions
}

TEST_F(CacheTest, CellDecodeAndPrefillShareOneStep) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  c.step(flatten_step({{s0, 0, 2}})); // an existing conversation at 0..1

  // Continuous batching: s0 decodes while s1 arrives and prefills.
  const int32_t s1 = c.seq_new();
  const auto* step = c.step(flatten_step({{s0, 2, 1}, {s1, 0, 2}}));
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(step->cells, (std::vector<int32_t>{2, 3, 4}));

  EXPECT_EQ(row(*step, 0), "111.."); // s0's decode sees its own history
  EXPECT_EQ(row(*step, 1), "...1."); // s1 starts from nothing
  EXPECT_EQ(row(*step, 2), "...11");
  EXPECT_EQ(c.ctl->pos(s0), 3);
  EXPECT_EQ(c.ctl->pos(s1), 2);
}

TEST_F(CacheTest, CellExtendsIsCheckedPerSequence) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  const int32_t s1 = c.seq_new();
  c.step(flatten_step({{s0, 0, 1}, {s1, 0, 1}})); // both at position 0

  // One sequence advancing does not license another to repeat: the check is
  // against what each sequence itself already holds.
  EXPECT_EQ(c.step({s0, s1}, {1, 0}), nullptr);
  EXPECT_NE(c.step(flatten_step({{s0, 1, 1}, {s1, 1, 1}})), nullptr);
}

TEST_F(CacheTest, CellPlacementIsSharedByEveryLayerOfTheStep) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  const int32_t s1 = c.seq_new();
  const auto args = flatten_step({{s0, 0, 1}, {s1, 0, 1}});
  ASSERT_TRUE(c.ctl->declare_step(args.seq_ids));

  const auto* first = c.place(0, args.positions); // layer 0 places the cells
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(c.place(1, args.positions), first); // later layers reuse them
  EXPECT_EQ(c.place(0, args.positions), first); // re-serving repeats the step
  EXPECT_EQ(c.cache.free_cells(), 14); // placed once, not once per layer
}

TEST_F(CacheTest, CellForkSharesCellsAndEvictionRefcounts) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  c.step(flatten_step({{s0, 0, 4}})); // seq 0 places 4 tokens at 0..3

  ASSERT_EQ(c.cache.free_cells(), 12); // the four it placed, out of sixteen

  const auto s1 = c.ctl->seq_clone(s0, std::nullopt);
  ASSERT_TRUE(s1);
  EXPECT_EQ(c.cache.free_cells(), 12); // no cell, no byte copied
  EXPECT_EQ(c.ctl->pos(*s1), 4);

  c.ctl->seq_rm(s0);
  EXPECT_EQ(c.ctl->pos(s0), 0);
  EXPECT_EQ(c.ctl->pos(*s1), 4); // the fork still owns them
  EXPECT_EQ(c.cache.free_cells(), 12); // so nothing is reclaimed yet

  c.ctl->seq_rm(*s1);
  EXPECT_EQ(c.cache.free_cells(), 16);
  EXPECT_EQ(c.cache.used_end(), 0); // the extent comes back too
}

TEST_F(CacheTest, CellSeqNewHandsOutIdsUntilTheyAreReleased) {
  Cells c(16);
  const auto a = c.ctl->seq_new();
  const auto b = c.ctl->seq_new();
  ASSERT_TRUE(a && b);
  EXPECT_NE(*a, *b);
  EXPECT_EQ(c.ctl->max_seqs(), CellCache::kMaxSeqs); // one bit each

  // Reserved before it holds anything, so the next call cannot hand it out.
  EXPECT_EQ(c.ctl->pos(*a), 0);
  EXPECT_NE(*c.ctl->seq_new(), *a);

  // Removing everything a sequence holds returns its id, whether or not it
  // ever held a slot.
  ASSERT_TRUE(c.ctl->seq_rm(*a));
  EXPECT_EQ(*c.ctl->seq_new(), *a);

  // An id nobody was handed does not start a sequence.
  EXPECT_FALSE(c.ctl->declare_step({40}));

  while (c.ctl->seq_new()) {
  }
  EXPECT_FALSE(c.ctl->seq_new()); // every id is now in use

  c.ctl->clear();
  EXPECT_EQ(*c.ctl->seq_new(), 0);
}

TEST_F(CacheTest, CellForkCanShareAPrefixOnly) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  c.step(flatten_step({{s0, 0, 4}})); // positions 0..3

  const auto s1 = c.ctl->seq_clone(s0, /*upto=*/2); // positions 0..1 only
  ASSERT_TRUE(s1);
  EXPECT_EQ(c.ctl->pos(*s1), 2);
  EXPECT_EQ(c.ctl->pos(s0), 4); // the source keeps all of its own
  EXPECT_EQ(c.cache.free_cells(), 12); // still no cell copied

  // Removing the source frees only what the fork does not share.
  ASSERT_TRUE(c.ctl->seq_rm(s0));
  EXPECT_EQ(c.cache.free_cells(), 14);
  EXPECT_EQ(c.ctl->pos(*s1), 2);
}

TEST_F(CacheTest, CellWindowAndSequenceBothNarrowTheMask) {
  // The two mask bounds together: a query sees only its own sequence, and only
  // inside its window.
  Cells c(16, {ring_layer(2), ring_layer(2)});
  const int32_t s0 = c.seq_new();
  const int32_t s1 = c.seq_new();
  c.step(flatten_step({{s0, 0, 3}})); // seq 0 at 0..2
  const auto* step = c.step(flatten_step({{s1, 0, 1}, {s0, 3, 1}}));
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(step->read_len, 5);

  // Seq 1 holds only its own new cell, and its window reaches no further.
  EXPECT_EQ(row(*step, 0), "...1.");
  // Seq 0 at position 3 sees positions 2 and 3 -- cells 2 and 4 -- but not its
  // own cells 0 and 1, which the window excludes.
  EXPECT_EQ(row(*step, 1), "..1.1");
}

TEST_F(CacheTest, CellVerbBetweenLayersInvalidatesTheStep) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  c.step(flatten_step({{s0, 0, 2}}));

  ASSERT_TRUE(c.ctl->declare_step({s0}));
  ASSERT_NE(c.place(0, {2}), nullptr);
  // A verb rebuilds the table under the step: the placement no longer stands
  // and the remaining layers are refused.
  ASSERT_TRUE(c.ctl->rewind(s0, 1));
  EXPECT_EQ(c.place(1, {2}), nullptr);
}

TEST_F(CacheTest, CellEndedStepIsNotReServed) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  ASSERT_NE(c.step(flatten_step({{s0, 0, 2}})), nullptr);
  ASSERT_NE(c.place(1, {0, 1}), nullptr); // another layer of the same forward

  c.cache.end_step();
  EXPECT_EQ(c.place(0, {0, 1}), nullptr); // a later forward must declare
  c.cache.abandon_step(); // nothing placed, so nothing to give back
  EXPECT_EQ(c.ctl->pos(s0), 2);
}

TEST_F(CacheTest, CellAbandonedStepGivesBackItsCells) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  const int32_t s1 = c.seq_new();
  c.step(flatten_step({{s0, 0, 3}}));
  c.cache.end_step();
  ASSERT_NE(c.step(flatten_step({{s0, 3, 1}, {s1, 0, 2}})), nullptr);

  c.cache.abandon_step();
  EXPECT_EQ(c.ctl->pos(s0), 3);
  EXPECT_EQ(c.ctl->pos(s1), 0);
  EXPECT_EQ(c.cache.free_cells(), 13);
  // The same step runs again once declared.
  EXPECT_NE(c.step(flatten_step({{s0, 3, 1}, {s1, 0, 2}})), nullptr);
}

TEST_F(CacheTest, CellRewindDropsTheTail) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  c.step(flatten_step({{s0, 0, 5}})); // seq 0 places 5 tokens at 0..4

  EXPECT_FALSE(c.ctl->rewind(s0, 6)); // cannot grow
  EXPECT_TRUE(c.ctl->rewind(s0, 2)); // drop positions 2 onwards
  EXPECT_EQ(c.ctl->pos(s0), 2);
  EXPECT_EQ(c.cache.free_cells(), 14);
  EXPECT_TRUE(c.ctl->rewind(s0, 0)); // a windowed layer retains nothing here
  EXPECT_EQ(c.cache.free_cells(), 16);
}

TEST_F(CacheTest, CellRefillingHolesKeepsTheMaskOnPositions) {
  Cells c(16);
  const int32_t s0 = c.seq_new(), s1 = c.seq_new();
  c.step(flatten_step({{s0, 0, 2}, {s1, 0, 2}})); // cells 0,1 to s0; 2,3 to s1
  c.ctl->seq_rm(s0); // free the lowest cells, leaving holes at 0 and 1

  // The new tokens take those holes, so the sequence's cells no longer ascend
  // with its positions -- the mask keys off pos/owners, never the index.
  const auto* step = c.step(flatten_step({{s1, 2, 2}}));
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(step->cells, (std::vector<int32_t>{0, 1}));
  // cells 0,1 hold positions 2,3; cells 2,3 hold 0,1
  EXPECT_EQ(row(*step, 0), "1.11"); // query at 2 sees 0, 1 and itself
  EXPECT_EQ(row(*step, 1), "1111"); // query at 3 sees all of them
}

TEST_F(CacheTest, CellRejectsAPositionASequenceStillHolds) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  c.step(flatten_step({{s0, 0, 4}})); // seq 0 places 4 tokens at 0..3
  c.ctl->rewind(s0, 3); // free the newest cell

  // A step only extends its sequences. Writing 0 again would leave seq 0 with
  // two cells for one token and a window that is no longer a causal prefix.
  EXPECT_EQ(c.step({s0}, {0}), nullptr);
  // nor may its own tokens descend
  EXPECT_EQ(c.step({s0, s0}, {5, 4}), nullptr);
  // nor skip: a span is a consecutive run, as it is for a private history
  EXPECT_EQ(c.step({s0}, {4}), nullptr);
  EXPECT_EQ(c.step({s0, s0}, {3, 5}), nullptr);
  EXPECT_NE(c.step({s0}, {3}), nullptr); // the position it just freed is fine

  // A refusal places nothing, so the declaration stands and the same step can
  // be placed again with corrected positions.
  ASSERT_TRUE(c.ctl->declare_step({s0}));
  EXPECT_EQ(c.place(0, {0}), nullptr);
  EXPECT_NE(c.place(0, {4}), nullptr);
}

TEST_F(CacheTest, CellWindowBoundsEachQueryByPosition) {
  {
    Cells c(16, {ring_layer(4)});
    // span 3 < window 4: the last query still sees position 0.
    EXPECT_EQ(row(*c.step(flatten_step({{c.seq_new(), 0, 4}})), 3), "1111");
  }
  {
    Cells c(16, {ring_layer(3)});
    // span 3 == window 3: position 0 is one too old for the query at 3.
    EXPECT_EQ(row(*c.step(flatten_step({{c.seq_new(), 0, 4}})), 3), ".111");
  }
  {
    Cells c(16, {ring_layer(2)});
    // Decoded one at a time, so the window slides: the query at 5 keeps only
    // position 4 beside itself.
    const int32_t s = c.seq_new();
    for (int32_t p = 0; p < 5; ++p) {
      ASSERT_NE(c.step({s}, {p}), nullptr);
    }
    EXPECT_EQ(row(*c.step({s}, {5}), 0), "....11");
  }
  {
    Cells c(16, {ring_layer(8)});
    // A window wider than the history hides nothing.
    const int32_t s = c.seq_new();
    for (int32_t p = 0; p < 5; ++p) {
      ASSERT_NE(c.step({s}, {p}), nullptr);
    }
    EXPECT_EQ(row(*c.step({s}, {5}), 0), "111111");
  }
}

TEST_F(CacheTest, CellLayersSharingAWindowShareAStep) {
  // gemma-style: one flat layer beside two windowed ones. The placement is
  // shared, the step is per policy -- so the flat layer keeps the whole prefix
  // while the windowed pair gets one banded step between them.
  Cells c(16, {flat_layer(), ring_layer(2), ring_layer(2)});
  const int32_t s0 = c.seq_new();
  const auto args = flatten_step({{s0, 0, 4}});
  ASSERT_TRUE(c.ctl->declare_step(args.seq_ids));

  const auto* flat = c.place(0, args.positions);
  const auto* windowed = c.place(1, args.positions);
  ASSERT_NE(flat, nullptr);
  ASSERT_NE(windowed, nullptr);
  EXPECT_EQ(row(*flat, 2), "111."); // the flat layer keeps position 0
  EXPECT_EQ(row(*windowed, 2), ".11."); // the windowed one drops it

  EXPECT_EQ(c.place(2, args.positions), windowed); // same window, same step
  EXPECT_EQ(c.cache.free_cells(), 12); // placed once for all three layers
}

TEST_F(CacheTest, CellStepProtocolIsEnforced) {
  Cells c(4);
  const int32_t s0 = c.seq_new();
  const std::vector<int32_t> seqs{s0, s0};
  EXPECT_FALSE(c.ctl->declare_step({})); // no tokens
  EXPECT_FALSE(c.ctl->declare_step({s0, s0, s0, s0, s0})); // 5 tokens, 4 cells
  EXPECT_FALSE(
      c.ctl->declare_step({CellCache::kMaxSeqs})); // seq id past the last bit
  // The verbs report a bad sequence rather than doing nothing quietly.
  EXPECT_FALSE(c.ctl->seq_clone(CellCache::kMaxSeqs, std::nullopt));
  EXPECT_FALSE(c.ctl->seq_clone(s0 + 30, std::nullopt)); // src holds nothing
  EXPECT_FALSE(c.ctl->seq_rm(-1));

  EXPECT_EQ(c.place(0, {0, 1}), nullptr); // no declaration
  ASSERT_TRUE(c.ctl->declare_step(seqs));
  EXPECT_EQ(c.place(0, {0}), nullptr); // token count disagrees
  ASSERT_NE(c.place(0, {0, 1}), nullptr); // 2 tokens, as declared

  EXPECT_EQ(c.place(0, {2, 3}), nullptr); // a second step, no declare_step

  EXPECT_EQ(c.place(-1, {0, 1}), nullptr); // layers outside the model
  EXPECT_EQ(c.place(2, {0, 1}), nullptr);
}

TEST_F(CacheTest, CellClearReturnsEveryCell) {
  Cells c(4);
  const int32_t s0 = c.seq_new();
  EXPECT_EQ(c.cache.capacity(), 4);
  EXPECT_EQ(c.cache.free_cells(), 4);

  c.step(flatten_step({{s0, 0, 3}}));
  EXPECT_EQ(c.cache.free_cells(), 1);
  EXPECT_FALSE(c.ctl->declare_step({s0, s0})); // one cell left
  EXPECT_EQ(c.ctl->pos(s0), 3);

  c.ctl->clear();
  EXPECT_EQ(c.cache.free_cells(), 4);
  EXPECT_EQ(c.cache.used_end(), 0);
  EXPECT_EQ(c.ctl->pos(s0), 0);
  EXPECT_EQ(c.place(0, {0}), nullptr); // and the step went with it
}

TEST_F(CacheTest, KvSharedLayerReservesIdempotently) {
  // A KV-shared layer re-serves its donor's id with the same tokens: the repeat
  // returns the donor's step and claims no new cells. A re-serve with different
  // tokens is a new step that never declared, and is refused.
  Cells c(16, {flat_layer(), flat_layer()});
  const int32_t s0 = c.seq_new();
  const auto args = flatten_step({{s0, 0, 3}});
  ASSERT_TRUE(c.ctl->declare_step(args.seq_ids));
  const auto* donor = c.place(0, args.positions);
  ASSERT_NE(donor, nullptr);
  const int free_after_place = c.cache.free_cells();
  EXPECT_EQ(c.place(0, args.positions), donor); // same tokens -> same step
  EXPECT_EQ(c.cache.free_cells(), free_after_place); // no new cells claimed
  EXPECT_EQ(c.place(0, {7, 8, 9}), nullptr); // different tokens, never declared
}

TEST_F(CacheTest, DFlashCellRowsUseOwnerOrderAndPerQueryWindow) {
  CacheGeometry geometry{{flat_layer(), ring_layer(2), ring_layer(2)}};
  geometry.dflash_block_size = 2;
  CellCache cache(geometry, config(32));
  const int32_t a = *cache.seq_new(), b = *cache.seq_new();
  // b is first despite its larger id; context lengths are unequal.
  const auto args = flatten_step({{b, 0, 5}, {a, 0, 3}});
  ASSERT_TRUE(cache.declare_step(args.seq_ids));
  const auto* flat = cache.place_step(0, args.positions.data(), 8);
  const auto* windowed = cache.place_step(1, args.positions.data(), 8);
  ASSERT_NE(flat, nullptr);
  ASSERT_NE(windowed, nullptr);
  EXPECT_EQ(flat->query_rows, (std::vector<int32_t>{3, 4, 6, 7}));
  EXPECT_EQ(windowed->query_rows, flat->query_rows);
  EXPECT_EQ(flat->cells, (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
  EXPECT_EQ(row(*flat, 3), "11111...");
  EXPECT_EQ(row(*flat, 4), "11111...");
  EXPECT_EQ(row(*flat, 6), ".....111");
  // Strict distance < 2: the oldest context key is outside every query window.
  EXPECT_EQ(row(*windowed, 3), "..111...");
  EXPECT_EQ(row(*windowed, 4), "...11...");
  EXPECT_EQ(row(*windowed, 6), ".....111");
  EXPECT_EQ(row(*windowed, 7), "......11");
  EXPECT_EQ(cache.place_step(2, args.positions.data(), 8), windowed);
  EXPECT_EQ(cache.free_cells(), 24);
}

namespace {
class QueryRowsCellCache : public CellCache {
 public:
  QueryRowsCellCache(const CacheGeometry& geometry, const CacheConfig& cfg)
      : CellCache(geometry, cfg) {
    mask_query_rows_only();
  }
};
} // namespace

TEST_F(CacheTest, DFlashQueryOnlyMaskIsTheFullMasksQueryRows) {
  // Two steps, the second after each owner's block is rewound, so the pool
  // has holes; on a flat and a windowed layer the query-only mask must be
  // the full mask's query rows.
  CacheGeometry geometry{{flat_layer(), ring_layer(2)}};
  geometry.dflash_block_size = 2;
  CellCache full(geometry, config(32));
  QueryRowsCellCache compact(geometry, config(32));
  const auto run = [](CellCache& cache) {
    std::vector<CellStep> steps;
    const int32_t a = *cache.seq_new(), b = *cache.seq_new();
    const auto forward = [&](const StepArgs& args) {
      EXPECT_TRUE(cache.declare_step(args.seq_ids));
      for (int layer = 0; layer < 2; ++layer) {
        const CellStep* step = cache.place_step(
            layer,
            args.positions.data(),
            static_cast<int>(args.positions.size()));
        EXPECT_NE(step, nullptr);
        if (step != nullptr) {
          steps.push_back(*step);
        }
      }
      cache.end_step();
    };
    forward(flatten_step({{b, 0, 5}, {a, 0, 3}}));
    EXPECT_TRUE(cache.rewind(b, 3));
    EXPECT_TRUE(cache.rewind(a, 1));
    forward(flatten_step({{a, 1, 3}, {b, 3, 4}}));
    return steps;
  };
  const std::vector<CellStep> want = run(full);
  const std::vector<CellStep> got = run(compact);
  ASSERT_EQ(got.size(), want.size());
  for (size_t s = 0; s < got.size(); ++s) {
    EXPECT_FALSE(want[s].query_rows_only);
    EXPECT_TRUE(got[s].query_rows_only);
    EXPECT_EQ(got[s].query_rows, want[s].query_rows);
    EXPECT_EQ(got[s].read_len, want[s].read_len);
    std::vector<uint8_t> selected;
    for (const int32_t row : want[s].query_rows) {
      const auto* bits = want[s].mask_bits.data() + row * want[s].read_len;
      selected.insert(selected.end(), bits, bits + want[s].read_len);
    }
    EXPECT_EQ(got[s].mask_bits, selected) << "step " << s;
  }
}

// Without the opt-in, a DFlash step keeps a mask row for every token, each
// the mask's definition over the cells the steps hold, holes included: an
// engine that does not opt in sees the masks it saw before.
TEST_F(CacheTest, DFlashDefaultMaskHasARowPerToken) {
  CacheGeometry geometry{{flat_layer(), ring_layer(2)}};
  geometry.dflash_block_size = 2;
  CellCache cache(geometry, config(32));
  const int32_t a = *cache.seq_new(), b = *cache.seq_new();
  // The sequence and position each held cell stores.
  std::map<int32_t, std::pair<int32_t, int32_t>> held;
  const auto forward = [&](const StepArgs& args) {
    const int n = static_cast<int>(args.positions.size());
    ASSERT_TRUE(cache.declare_step(args.seq_ids));
    for (const int window : {0, 2}) {
      const CellStep* step =
          cache.place_step(window == 0 ? 0 : 1, args.positions.data(), n);
      ASSERT_NE(step, nullptr);
      for (int i = 0; window == 0 && i < n; ++i) {
        held[step->cells[i]] = {args.seq_ids[i], args.positions[i]};
      }
      EXPECT_FALSE(step->query_rows_only);
      std::vector<uint8_t> expected(static_cast<size_t>(n) * step->read_len, 0);
      for (int i = 0; i < n; ++i) {
        for (const auto& [cell, key] : held) {
          const auto& [seq, pos] = key;
          const int32_t query = args.positions[i];
          if (seq == args.seq_ids[i] &&
              (window == 0 || (pos > query - window && pos - query < window))) {
            expected[static_cast<size_t>(i) * step->read_len + cell] = 1;
          }
        }
      }
      EXPECT_EQ(step->mask_bits, expected) << "window " << window;
    }
    cache.end_step();
  };
  forward(flatten_step({{b, 0, 5}, {a, 0, 3}}));
  EXPECT_TRUE(cache.rewind(b, 3));
  EXPECT_TRUE(cache.rewind(a, 1));
  for (auto it = held.begin(); it != held.end();) {
    const auto& [seq, pos] = it->second;
    if ((seq == b && pos >= 3) || (seq == a && pos >= 1)) {
      it = held.erase(it);
    } else {
      ++it;
    }
  }
  forward(flatten_step({{a, 1, 3}, {b, 3, 4}}));
}

// This test exercises the experimental cell-cache API by design.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
TEST_F(CacheTest, DFlashCellStrictWindowMatchesAbsolutePositions) {
  for (const int window : {1, 3, 8}) {
    for (const int block : {1, 4, 16}) {
      CacheGeometry geometry{{ring_layer(window)}};
      geometry.dflash_block_size = block;
      CellCache cache(geometry, config(128));
      const int32_t a = *cache.seq_new(), b = *cache.seq_new();
      const auto args =
          flatten_step({{b, 0, 3 * window + block}, {a, 0, block}});
      ASSERT_TRUE(cache.declare_step(args.seq_ids));
      const auto* step = cache.place_step(
          0, args.positions.data(), static_cast<int>(args.positions.size()));
      ASSERT_NE(step, nullptr);
      for (const int query : step->query_rows) {
        std::string expected(step->read_len, '.');
        for (size_t key = 0; key < args.positions.size(); ++key) {
          const int delta = args.positions[query] - args.positions[key];
          if (args.seq_ids[query] == args.seq_ids[key] && delta > -window &&
              delta < window) {
            expected[step->cells[key]] = '1';
          }
        }
        EXPECT_EQ(row(*step, query), expected)
            << "window=" << window << " block=" << block << " query=" << query;
      }
    }
  }
}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

TEST_F(CacheTest, DFlashCellRejectsMalformedGroupingWithoutPlacement) {
  CacheGeometry geometry{{flat_layer()}};
  geometry.dflash_block_size = 2;
  CellCache cache(geometry, config(16));
  const int32_t a = *cache.seq_new(), b = *cache.seq_new();
  ASSERT_TRUE(cache.declare_step({b, b, a, a}));
  EXPECT_FALSE(cache.declare_step({a, a, b, b, a, a}));
  EXPECT_FALSE(cache.declare_step({a, a, b}));
  EXPECT_FALSE(cache.declare_step({a, -1}));
  const int32_t wrong[] = {0, 1, 0, 2};
  EXPECT_EQ(cache.place_step(0, wrong, 4), nullptr);
  EXPECT_EQ(cache.place_step(0, wrong, 3), nullptr);
  EXPECT_EQ(cache.place_step(0, nullptr, 4), nullptr);
  EXPECT_EQ(cache.free_cells(), 16);
  EXPECT_EQ(cache.pos(a), 0);
  EXPECT_EQ(cache.pos(b), 0);
  const int32_t positions[] = {0, 1, 0, 1};
  ASSERT_NE(cache.place_step(0, positions, 4), nullptr);
  EXPECT_EQ(cache.free_cells(), 12);
}

TEST_F(CacheTest, DFlashCellRewindRetainsContextAndReusesTemporaryHoles) {
  CacheGeometry geometry{{flat_layer()}};
  geometry.dflash_block_size = 2;
  CellCache cache(geometry, config(16));
  const int32_t a = *cache.seq_new(), b = *cache.seq_new();
  auto args = flatten_step({{b, 0, 5}, {a, 0, 3}});
  ASSERT_TRUE(cache.declare_step(args.seq_ids));
  ASSERT_NE(cache.place_step(0, args.positions.data(), 8), nullptr);
  ASSERT_TRUE(cache.rewind(b, cache.pos(b) - 2));
  ASSERT_TRUE(cache.rewind(a, cache.pos(a) - 2));
  EXPECT_EQ(cache.pos(b), 3);
  EXPECT_EQ(cache.pos(a), 1);
  EXPECT_EQ(cache.free_cells(), 12);
  const auto fork = cache.seq_clone(b, std::nullopt);
  ASSERT_TRUE(fork);
  args = flatten_step({{a, 1, 2}, {*fork, 3, 2}});
  ASSERT_TRUE(cache.declare_step(args.seq_ids));
  const auto* step = cache.place_step(0, args.positions.data(), 4);
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(step->cells, (std::vector<int32_t>{3, 4, 6, 7}));
  EXPECT_EQ(step->query_rows, (std::vector<int32_t>{0, 1, 2, 3}));
  EXPECT_EQ(row(*step, 0), "...111..");
  EXPECT_EQ(row(*step, 2), "111...11");
  ASSERT_TRUE(cache.seq_rm(a));
  EXPECT_EQ(*cache.seq_new(), a);
}

TEST_F(CacheTest, DFlashZeroWarmupSelectsOneQueryPerOwnerAndPersistsContext) {
  CacheGeometry geometry{{flat_layer(), ring_layer(2)}};
  geometry.dflash_block_size = 0;
  CellCache cache(geometry, config(16));
  const int32_t a = *cache.seq_new(), b = *cache.seq_new();
  const auto args = flatten_step({{b, 0, 4}, {a, 0, 1}});
  ASSERT_TRUE(cache.declare_step(args.seq_ids));
  const auto* step = cache.place_step(1, args.positions.data(), 5);
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(step->query_rows, (std::vector<int32_t>{3, 4}));
  EXPECT_EQ(row(*step, 3), "..11.");
  EXPECT_EQ(row(*step, 4), "....1");
  EXPECT_EQ(cache.pos(b), 4);
  EXPECT_EQ(cache.pos(a), 1);
}

TEST_F(CacheTest, DFlashGeometryRejectsNegativeBlocksAndUnknownPolicy) {
  CacheGeometry geometry{{flat_layer()}};
  geometry.dflash_block_size = -1;
  EXPECT_FALSE(executorch::extension::llm::cache::valid(geometry));
  geometry.dflash_block_size = 0;
  EXPECT_TRUE(executorch::extension::llm::cache::valid(geometry));
  geometry.layers[0].policy.kind = static_cast<LayerPolicy::Kind>(42);
  EXPECT_FALSE(executorch::extension::llm::cache::valid(geometry));
}

TEST_F(CacheTest, CellRejectedDeclarationLeavesTheLastOneStanding) {
  Cells c(16);
  const int32_t s0 = c.seq_new();
  ASSERT_TRUE(c.ctl->declare_step({s0}));
  EXPECT_FALSE(c.ctl->declare_step({CellCache::kMaxSeqs})); // past the bitset
  EXPECT_FALSE(c.ctl->declare_step({s0 + 5})); // never handed out
  EXPECT_NE(c.place(0, {0}), nullptr);
}

TEST_F(CacheTest, SingleSessionCellCacheRingsWindowedLayersCausal) {
  CacheGeometry geometry{{flat_layer(), ring_layer(4)}};
  CacheConfig cfg = config(32);
  cfg.max_seqs = 1;
  cfg.max_write = 4;
  CellCache cache(geometry, cfg);

  EXPECT_EQ(cache.ring_rows(), (std::vector<int>{0, 8}));
  EXPECT_EQ(cache.max_seqs(), 1);
  const auto seq = cache.seq_new();
  ASSERT_TRUE(seq.has_value());
  EXPECT_EQ(cache.seq_new(), std::nullopt);
  EXPECT_EQ(cache.seq_clone(*seq, std::nullopt), std::nullopt);

  // Oversized step (> min_ring_slack_ + 1 = 5) is refused without advancing.
  {
    const std::vector<int32_t> too_many(6, *seq);
    const std::vector<int32_t> pos{0, 1, 2, 3, 4, 5};
    ASSERT_TRUE(cache.declare_step(too_many));
    EXPECT_EQ(cache.place_step(1, pos.data(), 6), nullptr);
    EXPECT_EQ(cache.pos(*seq), 0);
  }

  // Step through positions 0..15 in chunks of 4, crossing wrap-around at 8.
  for (int start = 0; start < 16; start += 4) {
    const std::vector<int32_t> seq_ids(4, *seq);
    const std::vector<int32_t> positions{
        start, start + 1, start + 2, start + 3};
    ASSERT_TRUE(cache.declare_step(seq_ids));

    const auto* flat_step = cache.place_step(0, positions.data(), 4);
    ASSERT_NE(flat_step, nullptr);
    EXPECT_EQ(flat_step->read_len, start + 4);
    for (int i = 0; i < 4; ++i) {
      std::string expected(flat_step->read_len, '.');
      for (int k = 0; k <= start + i; ++k) {
        expected[k] = '1';
      }
      EXPECT_EQ(row(*flat_step, i), expected);
    }

    const auto* ring_step = cache.place_step(1, positions.data(), 4);
    ASSERT_NE(ring_step, nullptr);
    EXPECT_EQ(ring_step->read_len, 8);
    EXPECT_FALSE(ring_step->query_rows_only);
    for (int i = 0; i < 4; ++i) {
      const int tok_pos = start + i;
      EXPECT_EQ(ring_step->cells[i], tok_pos % 8);
      std::string expected(8, '.');
      const int oldest = std::max(0, tok_pos - 3);
      for (int kp = oldest; kp <= tok_pos; ++kp) {
        expected[kp % 8] = '1';
      }
      EXPECT_EQ(row(*ring_step, i), expected) << "tok_pos=" << tok_pos;
    }
    cache.end_step();
  }

  // Rewind beyond ring slack (4) is rejected; within slack succeeds.
  EXPECT_EQ(cache.pos(*seq), 16);
  EXPECT_FALSE(cache.rewind(*seq, 11));
  EXPECT_TRUE(cache.rewind(*seq, 12));
  EXPECT_EQ(cache.pos(*seq), 12);
}

TEST_F(CacheTest, SingleSessionDFlashCellCacheRingsWindowedLayersNonCausal) {
  struct CompactDFlashCellCache : public CellCache {
    CompactDFlashCellCache(const CacheGeometry& g, const CacheConfig& c)
        : CellCache(g, c) {
      mask_query_rows_only();
    }
  };

  CacheGeometry geometry{{ring_layer(4)}};
  geometry.dflash_block_size = 3;
  CacheConfig cfg = config(32);
  cfg.max_seqs = 1;
  cfg.max_write = 4;

  for (const bool compact : {false, true}) {
    SCOPED_TRACE(compact ? "query_rows_only" : "full_mask");
    std::unique_ptr<CellCache> owned = compact
        ? std::unique_ptr<CellCache>(
              std::make_unique<CompactDFlashCellCache>(geometry, cfg))
        : std::make_unique<CellCache>(geometry, cfg);
    CellCache& cache = *owned;

    EXPECT_EQ(cache.ring_rows(), (std::vector<int>{8}));
    EXPECT_EQ(cache.max_seqs(), 1);
    const auto seq = cache.seq_new();
    ASSERT_TRUE(seq.has_value());
    EXPECT_EQ(cache.seq_new(), std::nullopt);
    EXPECT_EQ(cache.seq_clone(*seq, std::nullopt), std::nullopt);

    // 2 context tokens + 3 draft block tokens = 5 (<= slack + 1 = 5), then
    // rewind the 3 draft tokens; repeat 6 times to cross wrap-around cleanly.
    for (int iter = 0; iter < 6; ++iter) {
      const int start = iter * 2;
      const std::vector<int32_t> seq_ids(5, *seq);
      const std::vector<int32_t> positions{
          start, start + 1, start + 2, start + 3, start + 4};
      ASSERT_TRUE(cache.declare_step(seq_ids));
      const auto* step = cache.place_step(0, positions.data(), 5);
      ASSERT_NE(step, nullptr);
      EXPECT_EQ(step->read_len, 8);
      EXPECT_EQ(step->query_rows, (std::vector<int32_t>{2, 3, 4}));
      EXPECT_EQ(step->query_rows_only, compact);
      EXPECT_EQ(
          step->mask_bits.size(),
          static_cast<size_t>(compact ? 3 * 8 : 5 * 8));
      for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(step->cells[i], positions[i] % 8);
      }
      const int max_pos = positions.back();
      for (size_t q = 0; q < step->query_rows.size(); ++q) {
        const int query_row = step->query_rows[q];
        const int tok_pos = positions[query_row];
        const int oldest = std::max(0, tok_pos - 3);
        const int newest = std::min(max_pos, tok_pos + 3);
        std::string expected(8, '.');
        for (int kp = oldest; kp <= newest; ++kp) {
          expected[kp % 8] = '1';
        }
        const int mask_idx = compact ? static_cast<int>(q) : query_row;
        const uint8_t* bits = step->mask_bits.data() + mask_idx * 8;
        std::string actual;
        actual.reserve(8);
        for (int j = 0; j < 8; ++j) {
          actual.push_back(bits[j] ? '1' : '.');
        }
        EXPECT_EQ(actual, expected)
            << "iter=" << iter << " query_row=" << query_row;
      }
      cache.end_step();
      ASSERT_TRUE(cache.rewind(*seq, start + 2));
      EXPECT_EQ(cache.pos(*seq), start + 2);
    }
  }
}

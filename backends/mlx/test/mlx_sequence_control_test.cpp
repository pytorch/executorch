/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Direct, op-level SequenceControl tests; requires Apple Silicon / Metal.
#include "MLXBatchedCache.h"
#include "MLXCellCache.h"
#include "MLXSequenceCache.h"
#include "backend_options.h"
#include "utils.h"

#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/kv_codec.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ::executorch::backends::mlx;
namespace cache = ::executorch::extension::llm::cache;
using ::mlx::core::array;

namespace {

std::vector<float> random_rows(size_t n, uint32_t seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> rows(n);
  for (float& x : rows) {
    x = dist(gen);
  }
  return rows;
}

// Rows of `dim` values rounded through kv_codec.h's reference for `storage`.
std::vector<float> codec_reference(
    cache::KVStorage storage,
    const std::vector<float>& rows,
    int dim) {
  std::vector<float> out(rows.size());
  std::vector<uint8_t> bytes(cache::encoded_row_bytes(storage, dim).value());
  for (size_t r = 0; r < rows.size() / dim; ++r) {
    cache::encode_row(storage, rows.data() + r * dim, bytes.data(), dim);
    cache::decode_row(storage, bytes.data(), out.data() + r * dim, dim);
  }
  return out;
}

// Causal attention of [H, T, D] rows starting at position 0, computed in
// double: what a cache holding exactly `k` and `v` must return.
std::vector<float> reference_attention(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    int heads,
    int tokens,
    int dim,
    float scale) {
  std::vector<float> out(q.size());
  for (int h = 0; h < heads; ++h) {
    for (int t = 0; t < tokens; ++t) {
      std::vector<double> scores(t + 1);
      double top = -INFINITY;
      for (int u = 0; u <= t; ++u) {
        double dot = 0.0;
        for (int d = 0; d < dim; ++d) {
          dot += double{q[(h * tokens + t) * dim + d]} *
              k[(h * tokens + u) * dim + d];
        }
        scores[u] = dot * scale;
        top = std::max(top, scores[u]);
      }
      double total = 0.0;
      for (double& x : scores) {
        x = std::exp(x - top);
        total += x;
      }
      for (int d = 0; d < dim; ++d) {
        double acc = 0.0;
        for (int u = 0; u <= t; ++u) {
          acc += scores[u] * v[(h * tokens + u) * dim + d];
        }
        out[(h * tokens + t) * dim + d] = static_cast<float>(acc / total);
      }
    }
  }
  return out;
}

// Explicitly test-only: cell caches expose BatchControl in production. Owning
// the whole cache and exactly one live id makes free cells its extension
// budget.
class CellSequenceAdapter final : public cache::SequenceControl {
 public:
  explicit CellSequenceAdapter(const CacheArgs& args)
      : cell(args.geometry, args.config), id(cell.seq_new().value()) {}

  int capacity() const override {
    return cell.capacity();
  }
  bool can_extend(int n = 1) const override {
    return n >= 0 && n <= cell.free_cells();
  }
  bool rewind(int position) override {
    return cell.rewind(id, position);
  }
  void clear() override {
    cell.clear();
    id = cell.seq_new().value();
  }

  MLXCellCache cell;
  int32_t id;
};

enum class Implementation { Cell, Sequence };

class MLXSequenceControlTest : public ::testing::TestWithParam<Implementation> {
 protected:
  static constexpr int kHeads = 2;
  static constexpr int kDim = 8;
  static constexpr int kFloat = static_cast<int>(ScalarType::Float);
  cache::SequenceControl* control_ = nullptr;
  MLXCache* attention_ = nullptr;
  std::unique_ptr<CellSequenceAdapter> cell_;
  std::unique_ptr<MLXSequenceCache> sequence_;
  int layers_ = 0;

  CacheArgs config(bool mixed = false, int capacity = 16) {
    auto args = flat_config(capacity, mixed ? 2 : 1, kHeads, kDim, kFloat, 2);
    args.config.max_write = 3;
    if (mixed) {
      args.geometry.layers[1].policy = {cache::LayerPolicy::Kind::Ring, 3};
    }
    return args;
  }

  void create(const CacheArgs& args) {
    layers_ = static_cast<int>(args.geometry.layers.size());
    if (GetParam() == Implementation::Cell) {
      cell_ = std::make_unique<CellSequenceAdapter>(args);
      control_ = cell_.get();
      attention_ = &cell_->cell;
    } else {
      // The sequence cache implements both interfaces directly.
      sequence_ =
          std::make_unique<MLXSequenceCache>(args.geometry, args.config);
      control_ = sequence_.get();
      attention_ = sequence_.get();
    }
  }

  int length() const {
    return cell_ ? cell_->cell.pos(cell_->id) : sequence_->length();
  }

  bool admit(int n) {
    return cell_ ? cell_->cell.declare_step(
                       std::vector<int32_t>(static_cast<size_t>(n), cell_->id))
                 : sequence_->can_admit(n);
  }

  array values(const std::vector<float>& data) {
    using namespace ::mlx::core;
    const int n = static_cast<int>(data.size());
    return broadcast_to(array(data.data(), {1, 1, n, 1}), {1, kHeads, n, kDim});
  }

  // Zero Q/K makes each answer the arithmetic mean of visible values. Expected
  // means are independent of either cache's attention implementation.
  void forward(
      int position,
      const std::vector<float>& data,
      const std::vector<std::vector<float>>& expected,
      int queries = -1) {
    using namespace ::mlx::core;
    const int n = static_cast<int>(data.size());
    if (queries < 0) {
      queries = n;
    }
    ASSERT_EQ(expected.size(), static_cast<size_t>(layers_));
    if (cell_) {
      ASSERT_TRUE(cell_->cell.declare_step(
          std::vector<int32_t>(data.size(), cell_->id)));
    }
    std::vector<int32_t> positions(data.size());
    std::iota(positions.begin(), positions.end(), position);
    const auto q = zeros({1, kHeads, queries, kDim}, float32);
    const auto k = zeros({1, kHeads, n, kDim}, float32);
    for (int layer = 0; layer < layers_; ++layer) {
      SCOPED_TRACE(layer);
      const auto& means = expected[static_cast<size_t>(layer)];
      ASSERT_EQ(means.size(), static_cast<size_t>(queries));
      const auto out =
          attention_->attend(layer, positions, q, k, values(data), 1.0f, {});
      EXPECT_EQ(out.shape(), (Shape{1, kHeads, queries, kDim}));
      EXPECT_EQ(out.dtype(), float32);
      EXPECT_TRUE(allclose(out, values(means), 1e-5f));
    }
  }
};

TEST_P(MLXSequenceControlTest, NumericalPrefillDecodeAndWrappedMixedLayers) {
  for (bool mixed : {false, true}) {
    SCOPED_TRACE(mixed);
    create(config(mixed));
    auto check = [&](int position,
                     const std::vector<float>& data,
                     const std::vector<float>& flat,
                     const std::vector<float>& swa) {
      std::vector<std::vector<float>> expected{flat};
      if (mixed) {
        expected.push_back(swa);
      }
      forward(position, data, expected);
    };
    ASSERT_NO_FATAL_FAILURE(check(0, {1, 2, 3}, {1, 1.5f, 2}, {1, 1.5f, 2}));
    // The second chunk crosses the five-slot ring boundary, exercising both
    // wrapped writes and a multi-query sliding mask.
    ASSERT_NO_FATAL_FAILURE(check(3, {4, 5, 6}, {2.5f, 3, 3.5f}, {3, 4, 5}));
    ASSERT_NO_FATAL_FAILURE(check(6, {7}, {4}, {6}));
    EXPECT_EQ(length(), 7);
  }
}

TEST_P(MLXSequenceControlTest, CapacityBoundsAdmissionEvenForRingStorage) {
  create(ring_config(6, 2, 3, kHeads, kDim, kFloat));
  EXPECT_EQ(control_->capacity(), 6);
  EXPECT_TRUE(control_->can_extend(6));
  EXPECT_FALSE(control_->can_extend(-1));
  EXPECT_FALSE(control_->can_extend(7));
  EXPECT_FALSE(admit(7));
  ASSERT_NO_FATAL_FAILURE(forward(0, {1, 2, 3}, {{1, 1.5f, 2.5f}}));
  EXPECT_TRUE(control_->can_extend(3));
  EXPECT_FALSE(control_->can_extend(4));
  EXPECT_FALSE(admit(4));
  EXPECT_EQ(length(), 3);
  ASSERT_NO_FATAL_FAILURE(forward(3, {4, 5, 6}, {{3.5f, 4.5f, 5.5f}}));
  EXPECT_TRUE(control_->can_extend(0));
  EXPECT_FALSE(control_->can_extend());
  EXPECT_FALSE(admit(1));
  EXPECT_EQ(length(), 6);
  const auto q = ::mlx::core::zeros({1, kHeads, 1, kDim}, ::mlx::core::float32);
  EXPECT_ANY_THROW(attention_->attend(0, {6}, q, q, values({99}), 1.0f, {}));
  EXPECT_EQ(length(), 6);
  EXPECT_FALSE(control_->can_extend());
  ASSERT_TRUE(control_->rewind(5));
  EXPECT_TRUE(control_->can_extend());
  ASSERT_NO_FATAL_FAILURE(forward(5, {9}, {{7}}));
}

TEST_P(MLXSequenceControlTest, InvalidQueriesLeaveCacheUsable) {
  using namespace ::mlx::core;
  for (const auto& shape : std::vector<Shape>{
           {1, kHeads, 0, kDim},
           {1, kHeads, 1, kDim},
           {1, kHeads, 3, kDim},
           {1, kDim}}) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    create(config());
    ASSERT_NO_FATAL_FAILURE(forward(0, {1, 3}, {{1, 2}}));
    ASSERT_TRUE(admit(2));
    const auto q = zeros(shape, float32);
    const auto k = zeros({1, kHeads, 2, kDim}, float32);
    EXPECT_ANY_THROW(
        attention_->attend(0, {2, 3}, q, k, values({99, 99}), 1.0f, {}));
    ASSERT_EQ(length(), 2);
    EXPECT_TRUE(control_->can_extend(14));
    ASSERT_NO_FATAL_FAILURE(forward(2, {5, 7}, {{3, 4}}));
    EXPECT_EQ(length(), 4);
  }
}

TEST_P(MLXSequenceControlTest, InvalidPositionsLeaveCacheUsable) {
  using namespace ::mlx::core;
  for (const auto& positions : std::vector<std::vector<int32_t>>{
           {2, 3, 5}, {2, 2, 3}, {2, 3}, {2, 3, 4, 5}}) {
    SCOPED_TRACE(::testing::PrintToString(positions));
    create(config(true));
    ASSERT_NO_FATAL_FAILURE(forward(0, {1, 3}, {{1, 2}, {1, 2}}));
    ASSERT_TRUE(admit(3));
    const auto q = zeros({1, kHeads, 3, kDim}, float32);
    EXPECT_ANY_THROW(
        attention_->attend(0, positions, q, q, values({99, 99, 99}), 1.0f, {}));
    EXPECT_EQ(length(), 2);
    EXPECT_TRUE(control_->can_extend(14));
    ASSERT_NO_FATAL_FAILURE(forward(2, {5, 7, 9}, {{3, 4, 5}, {3, 5, 7}}));
    EXPECT_EQ(length(), 5);
  }
}

TEST_P(MLXSequenceControlTest, ZeroInitialCapacitySupportsPrefillAndGrowth) {
  auto args = config(true);
  args.config.initial_capacity = 0;
  create(args);
  EXPECT_EQ(length(), 0);
  EXPECT_EQ(control_->capacity(), 16);
  ASSERT_NO_FATAL_FAILURE(forward(0, {1, 2, 3}, {{1, 1.5f, 2}, {1, 1.5f, 2}}));
  EXPECT_EQ(length(), 3);
  ASSERT_NO_FATAL_FAILURE(forward(3, {4, 5, 6}, {{2.5f, 3, 3.5f}, {3, 4, 5}}));
  EXPECT_EQ(length(), 6);
  ASSERT_NO_FATAL_FAILURE(forward(6, {7, 8, 9}, {{4, 4.5f, 5}, {6, 7, 8}}));
  EXPECT_EQ(length(), 9);
  EXPECT_TRUE(control_->can_extend(7));
  EXPECT_FALSE(control_->can_extend(8));
}

TEST_P(MLXSequenceControlTest, WeightedAttentionMatchesIndependentReference) {
  using namespace ::mlx::core;
  const std::vector<float> queries{
      0.7f, -1.1f, 1.3f, -0.9f, 1.7f, 0.6f, -1.5f, 1.1f, -0.7f, 1.4f, -1.2f};
  const std::vector<float> keys{
      1.003f,
      -0.731f,
      0.219f,
      1.337f,
      -1.009f,
      0.583f,
      -0.417f,
      1.673f,
      0.907f,
      -1.219f,
      0.311f};
  const std::vector<float> vals{
      2.01f,
      -3.007f,
      5.003f,
      0.701f,
      -6.019f,
      4.031f,
      1.117f,
      -2.009f,
      7.013f,
      -4.007f,
      3.021f};
  for (auto dtype :
       {ScalarType::Float, ScalarType::Half, ScalarType::BFloat16}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    auto args = config(true);
    args.config.kv_dtype = static_cast<int>(dtype);
    create(args);
    const auto storage_dtype = dtype == ScalarType::Half ? float16
        : dtype == ScalarType::BFloat16                  ? bfloat16
                                                         : float32;
    // Only numeric conversion is shared with MLX, not cache state or attention.
    const auto rounded_keys = astype(
        astype(
            array(keys.data(), {static_cast<int>(keys.size())}), storage_dtype),
        float32);
    const auto rounded_vals = astype(
        astype(
            array(vals.data(), {static_cast<int>(vals.size())}), storage_dtype),
        float32);
    eval(rounded_keys, rounded_vals);
    const float* stored_keys = rounded_keys.data<float>();
    const float* stored_vals = rounded_vals.data<float>();
    int position = 0;
    // Small initial capacity and a five-slot ring exercise growth and wrapping.
    for (int count : {3, 3, 1, 3, 1}) {
      SCOPED_TRACE(position);
      ASSERT_TRUE(admit(count));
      std::vector<int32_t> positions(static_cast<size_t>(count));
      std::iota(positions.begin(), positions.end(), position);
      const auto chunk = [&](const std::vector<float>& data) {
        return values(std::vector<float>(
            data.begin() + position, data.begin() + position + count));
      };
      const auto q = chunk(queries), k = chunk(keys), v = chunk(vals);
      for (int layer = 0; layer < layers_; ++layer) {
        SCOPED_TRACE(layer);
        std::vector<float> expected;
        for (int p = position; p < position + count; ++p) {
          const int begin = layer == 0 ? 0 : std::max(0, p - 2);
          double weighted = 0, weights = 0;
          for (int j = begin; j <= p; ++j) {
            const double weight =
                std::exp(static_cast<double>(queries[p]) * stored_keys[j]);
            weighted += weight * stored_vals[j];
            weights += weight;
          }
          expected.push_back(static_cast<float>(weighted / weights));
        }
        // Repeated head dimensions with scale 1/D give exp(query * key).
        const auto out =
            attention_->attend(layer, positions, q, k, v, 1.0f / kDim, {});
        EXPECT_EQ(out.shape(), (Shape{1, kHeads, count, kDim}));
        EXPECT_EQ(out.dtype(), float32);
        EXPECT_TRUE(allclose(out, values(expected), 1e-5f));
      }
      position += count;
      EXPECT_EQ(length(), position);
    }
  }
}

TEST_P(MLXSequenceControlTest, HalfAndBFloat16StorageCastsBeforeAttention) {
  for (auto dtype : {ScalarType::Half, ScalarType::BFloat16}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    auto args = config();
    args.config.kv_dtype = static_cast<int>(dtype);
    create(args);
    // Exact round-to-nearest storage values, deliberately different from input.
    const float first = dtype == ScalarType::Half ? 1.0029296875f : 1.0f;
    const float second = dtype == ScalarType::Half ? 2.009765625f : 2.015625f;
    ASSERT_NO_FATAL_FAILURE(forward(0, {1.003f}, {{first}}));
    ASSERT_NO_FATAL_FAILURE(forward(1, {2.01f}, {{(first + second) / 2}}));
    EXPECT_EQ(length(), 2);
  }
}

// A quantized layer stores each K/V row rounded through its codec (MLX has no
// packed path, so Auto and Emulated agree): attention matches the reference
// over the codec's K and V.
TEST_P(MLXSequenceControlTest, EmulatedQuantizedStorageHoldsTheCodecValues) {
  using namespace ::mlx::core;
  constexpr int kDimQ = 32;
  constexpr int kTokens = 3;
  constexpr float kScale = 0.25f;
  const size_t n = kHeads * kTokens * kDimQ;
  const std::vector<float> q = random_rows(n, 5);
  const std::vector<float> k = random_rows(n, 7);
  const std::vector<float> v = random_rows(n, 11);
  for (const auto storage :
       {cache::KVStorage::Q4_1, cache::KVStorage::Q4_GS32_ZPF16}) {
    SCOPED_TRACE(static_cast<int>(storage));
    const std::vector<float> want = reference_attention(
        q,
        codec_reference(storage, k, kDimQ),
        codec_reference(storage, v, kDimQ),
        kHeads,
        kTokens,
        kDimQ,
        kScale);
    for (const auto impl :
         {cache::KVQuantImpl::Auto, cache::KVQuantImpl::Emulated}) {
      SCOPED_TRACE(static_cast<int>(impl));
      auto args = flat_config(16, 1, kHeads, kDimQ, kFloat, 2);
      args.config.max_write = kTokens;
      args.config.layer_storage = {storage};
      args.config.kv_quant_impl = impl;
      create(args);
      if (cell_) {
        ASSERT_TRUE(
            cell_->cell.declare_step(std::vector<int32_t>(kTokens, cell_->id)));
      }
      const Shape shape{1, kHeads, kTokens, kDimQ};
      // A malformed V is refused before the step takes any cell, so the same
      // step still runs afterwards.
      EXPECT_ANY_THROW(attention_->attend(
          0,
          {0, 1, 2},
          zeros(shape, float32),
          zeros(shape, float32),
          zeros({kHeads, kTokens, kDimQ}, float32),
          kScale,
          {}));
      const auto out = attention_->attend(
          0,
          {0, 1, 2},
          array(q.data(), shape),
          array(k.data(), shape),
          array(v.data(), shape),
          kScale,
          {});
      EXPECT_TRUE(allclose(out, array(want.data(), shape), 1e-4f));
    }
  }
}

// A fork keeps its parent's storage: a token appended to the fork is rounded
// like the parent's.
TEST(MLXSequenceCacheStorageTest, ForkKeepsQuantizedStorage) {
  using namespace ::mlx::core;
  constexpr int kHeads = 2;
  constexpr int kDimQ = 32;
  constexpr int kTokens = 4;
  constexpr float kScale = 0.25f;
  const size_t n = kHeads * kTokens * kDimQ;
  const std::vector<float> q = random_rows(n, 13);
  const std::vector<float> k = random_rows(n, 17);
  const std::vector<float> v = random_rows(n, 19);
  const cache::KVStorage storage = cache::KVStorage::Q4_1;
  const std::vector<float> want = reference_attention(
      q,
      codec_reference(storage, k, kDimQ),
      codec_reference(storage, v, kDimQ),
      kHeads,
      kTokens,
      kDimQ,
      kScale);
  auto args =
      flat_config(16, 1, kHeads, kDimQ, static_cast<int>(ScalarType::Float), 2);
  args.config.max_write = kTokens;
  args.config.layer_storage = {storage};
  MLXSequenceCache parent(args.geometry, args.config);
  const auto rows = [&](const std::vector<float>& x, int t0, int len) {
    std::vector<float> out;
    for (int h = 0; h < kHeads; ++h) {
      const auto at = x.begin() + (h * kTokens + t0) * kDimQ;
      out.insert(out.end(), at, at + len * kDimQ);
    }
    return array(out.data(), Shape{1, kHeads, len, kDimQ});
  };
  (void)parent.attend(
      0, {0, 1, 2}, rows(q, 0, 3), rows(k, 0, 3), rows(v, 0, 3), kScale, {});
  MLXSequenceCache fork(parent, 3);
  const auto out = fork.attend(
      0, {3}, rows(q, 3, 1), rows(k, 3, 1), rows(v, 3, 1), kScale, {});
  std::vector<float> last;
  for (int h = 0; h < kHeads; ++h) {
    const auto at = want.begin() + (h * kTokens + 3) * kDimQ;
    last.insert(last.end(), at, at + kDimQ);
  }
  EXPECT_TRUE(
      allclose(out, array(last.data(), Shape{1, kHeads, 1, kDimQ}), 1e-4f));
}

TEST_P(MLXSequenceControlTest, RewindAppendAndClearReuse) {
  create(config(true));
  ASSERT_NO_FATAL_FAILURE(forward(0, {1, 2, 3}, {{1, 1.5f, 2}, {1, 1.5f, 2}}));
  ASSERT_NO_FATAL_FAILURE(forward(3, {99}, {{26.25f}, {104.0f / 3}}));
  EXPECT_FALSE(control_->rewind(-1));
  EXPECT_FALSE(control_->rewind(5));
  EXPECT_EQ(length(), 4);
  ASSERT_TRUE(control_->rewind(2));
  EXPECT_EQ(length(), 2);
  ASSERT_NO_FATAL_FAILURE(
      forward(2, {7, 9}, {{10.0f / 3, 4.75f}, {10.0f / 3, 6}}));
  control_->clear();
  EXPECT_EQ(length(), 0);
  EXPECT_EQ(control_->capacity(), 16);
  EXPECT_TRUE(control_->can_extend(16));
  ASSERT_NO_FATAL_FAILURE(forward(0, {20, 40}, {{20, 30}, {20, 30}}));
  ASSERT_TRUE(control_->rewind(0));
  EXPECT_EQ(length(), 0);
  ASSERT_NO_FATAL_FAILURE(forward(0, {8}, {{8}, {8}}));
}

TEST_P(MLXSequenceControlTest, HistoricalOverwritePreservesLaterSuffix) {
  using namespace ::mlx::core;
  create(config(true));
  ASSERT_NO_FATAL_FAILURE(forward(0, {1, 2, 3}, {{1, 1.5f, 2}, {1, 1.5f, 2}}));
  ASSERT_NO_FATAL_FAILURE(forward(3, {4, 5, 6}, {{2.5f, 3, 3.5f}, {3, 4, 5}}));
  const auto q = zeros({1, kHeads, 1, kDim}, float32);
  if (cell_) {
    // Cell steps reject occupied positions; sequence policies allow overwrites.
    ASSERT_TRUE(cell_->cell.declare_step({cell_->id}));
    EXPECT_ANY_THROW(attention_->attend(0, {3}, q, q, values({20}), 1.0f, {}));
    EXPECT_EQ(length(), 6);
    ASSERT_NO_FATAL_FAILURE(forward(6, {7}, {{4}, {6}}));
    return;
  }

  // No rewind: both writes end before the committed frontier at six. Their
  // attention must exclude the later suffix without deleting it from storage.
  ASSERT_NO_FATAL_FAILURE(forward(3, {20}, {{6.5f}, {25.0f / 3}}));
  EXPECT_EQ(length(), 6);
  EXPECT_EQ(sequence_->reserved_length(), 6);
  EXPECT_EQ(sequence_->admission_growth(1), std::optional<int>(1));
  ASSERT_NO_FATAL_FAILURE(forward(4, {50}, {{76.0f / 5}, {73.0f / 3}}));
  EXPECT_EQ(length(), 6);
  EXPECT_EQ(sequence_->reserved_length(), 6);
  // The untouched value six still participates, alongside both replacements.
  ASSERT_NO_FATAL_FAILURE(forward(6, {7}, {{89.0f / 7}, {21}}));
  EXPECT_EQ(length(), 7);

  // The ring has now evicted this prefix. Rejecting an overwrite must leave
  // both the committed frontier and the remaining K/V usable.
  EXPECT_ANY_THROW(attention_->attend(1, {1}, q, q, values({99}), 1.0f, {}));
  EXPECT_EQ(length(), 7);
  EXPECT_EQ(sequence_->reserved_length(), 7);
  ASSERT_NO_FATAL_FAILURE(forward(7, {8}, {{97.0f / 8}, {7}}));
}

TEST_P(MLXSequenceControlTest, CellsRetainHistoryThatRingStorageEvicts) {
  create(ring_config(16, 3, 1, kHeads, kDim, kFloat));
  for (int p = 0; p < 7; ++p) {
    const float mean =
        p < 2 ? static_cast<float>(p + 2) / 2 : static_cast<float>(p);
    ASSERT_NO_FATAL_FAILURE(forward(p, {static_cast<float>(p + 1)}, {{mean}}));
  }
  // Cells narrow the attention mask without evicting historical K/V. The
  // sequence's three-slot ring lacks the prefix needed to resume at position 3.
  const bool retained = GetParam() == Implementation::Cell;
  ASSERT_EQ(control_->rewind(3), retained);
  EXPECT_EQ(length(), retained ? 3 : 7);
  if (retained) {
    ASSERT_NO_FATAL_FAILURE(forward(3, {9}, {{14.0f / 3}}));
  } else {
    ASSERT_TRUE(control_->rewind(6));
    ASSERT_NO_FATAL_FAILURE(forward(6, {9}, {{20.0f / 3}}));
  }
}

TEST_P(MLXSequenceControlTest, DFlashRejectsCellOrPersistsOnlyContext) {
  for (int block : {0, 2}) {
    SCOPED_TRACE(block);
    auto args = config(true, 4);
    args.geometry.dflash_block_size = block;
    args.geometry.layers[1].policy.window = 2;
    args.config.max_write = 4;
    if (GetParam() == Implementation::Cell) {
      try {
        MLXCellCache unsupported(args.geometry, args.config);
        FAIL() << "Cell construction accepted DFlash";
      } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "MLXCellCache: DFlash is unsupported");
      }
      continue;
    }
    create(args);
    const int queries = std::max(block, 1);
    auto step = [&](int position,
                    std::vector<float> context,
                    float temporary,
                    float flat_mean,
                    std::vector<float> swa_means) {
      if (block > 0) {
        context.insert(context.end(), {temporary, temporary + 100});
      }
      forward(
          position,
          context,
          {std::vector<float>(static_cast<size_t>(queries), flat_mean),
           std::move(swa_means)},
          queries);
    };
    ASSERT_NO_FATAL_FAILURE(step(
        0,
        {1, 3},
        100,
        block ? 76 : 2,
        block ? std::vector<float>{101, 150} : std::vector<float>{2}));
    EXPECT_EQ(length(), 2);
    ASSERT_NO_FATAL_FAILURE(step(
        2,
        {5, 7},
        300,
        block ? 716.0f / 6 : 4,
        block ? std::vector<float>{707.0f / 3, 350} : std::vector<float>{6}));
    EXPECT_EQ(length(), 4); // temporary tokens never consume capacity
    EXPECT_FALSE(control_->can_extend());
    EXPECT_FALSE(sequence_->can_admit(block + 1));
    control_->clear();
    EXPECT_EQ(length(), 0);
    EXPECT_TRUE(control_->can_extend(4));
    ASSERT_NO_FATAL_FAILURE(step(
        0,
        {9, 11},
        500,
        block ? 280 : 10,
        block ? std::vector<float>{1111.0f / 3, 550} : std::vector<float>{10}));
    EXPECT_EQ(length(), 2);
  }
}

TEST(
    MLXSequenceCacheStorageTest,
    AllocationGuardAcceptsLimitAndRejectsOverflow) {
  using namespace ::mlx::core;
  EXPECT_NO_THROW(check_allocation_bounded({65536, 65536}, uint8, "test"));
  EXPECT_THROW(
      check_allocation_bounded({65536, 65537}, uint8, "test"),
      std::runtime_error);
  EXPECT_THROW(
      check_allocation_bounded({1, 0}, uint8, "test"), std::runtime_error);
  EXPECT_THROW(
      check_allocation_bounded({1 << 30, 1 << 30, 4}, float32, "test"),
      std::runtime_error);
}

TEST(MLXSequenceCacheStorageTest, ReportsCheckedShapeForQuantizedFlatCache) {
  // The guard checks the logical K or V shape, not the smaller quantized one.
  // Construction writes no K/V, so neither capacity allocates its rows.
  constexpr int kSlotsAtLimit = 1 << 23; // 2 heads * 128 dims * 2 bytes
  auto args = flat_config(
      kSlotsAtLimit, 1, 2, 128, static_cast<int>(ScalarType::BFloat16));
  args.config.layer_storage = {cache::KVStorage::Q4_GS32_ZPF16};
  EXPECT_NO_THROW(MLXSequenceCache(args.geometry, args.config));

  args.config.capacity = kSlotsAtLimit + 1;
  try {
    MLXSequenceCache oversized(args.geometry, args.config);
    FAIL() << "Expected the checked K or V tensor to exceed the limit";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(
        e.what(),
        "sequence storage (K or V): checked bfloat16 shape=(1,2,8388609,128): "
        "4294967808 bytes > per-tensor limit 4294967296 bytes");
  }
}

TEST(MLXSequenceControlFactoryTest, InvalidConstructionIsRejected) {
  using namespace ::mlx::core;
  const auto valid_args =
      flat_config(8, 1, 1, 8, static_cast<int>(ScalarType::Float));
  for (bool empty_geometry : {true, false}) {
    SCOPED_TRACE(empty_geometry);
    auto args = valid_args;
    if (empty_geometry) {
      args.geometry.layers.clear();
    } else {
      args.config.initial_capacity = -1;
    }
    EXPECT_THROW(
        MLXSequenceCache(args.geometry, args.config), std::invalid_argument);
    const auto built = cache::CacheFactory::global().build(
        kMLXBackendId, cache::kind::kSingle, args.geometry, args.config);
    ASSERT_FALSE(built.ok());
    EXPECT_EQ(built.error(), executorch::runtime::Error::InvalidArgument);
  }
  auto built = cache::CacheFactory::global().build(
      kMLXBackendId,
      cache::kind::kSingle,
      valid_args.geometry,
      valid_args.config);
  ASSERT_TRUE(built.ok());
  auto* control = (*built)->as<cache::SequenceControl>();
  auto* attention = (*built)->as<MLXCache>();
  ASSERT_NE(control, nullptr);
  ASSERT_NE(attention, nullptr);
  EXPECT_EQ((*built)->as<cache::BatchControl>(), nullptr);
  EXPECT_EQ(control->capacity(), 8);
  const auto q = zeros({1, 1, 2, 8}, float32);
  const auto v = broadcast_to(array({2.0f, 6.0f}, {1, 1, 2, 1}), {1, 1, 2, 8});
  const auto expected =
      broadcast_to(array({2.0f, 4.0f}, {1, 1, 2, 1}), {1, 1, 2, 8});
  const auto out = attention->attend(0, {0, 1}, q, q, v, 1.0f, {});
  EXPECT_TRUE(allclose(out, expected, 1e-5f));
  EXPECT_TRUE(control->can_extend(6));
  EXPECT_FALSE(control->can_extend(7));
}

TEST(MLXSequenceControlFactoryTest, RejectsUnequalPersistentGrowth) {
  using namespace ::mlx::core;
  auto args = flat_config(8, 2, 1, 1, static_cast<int>(ScalarType::Float));
  args.config.max_write = 3;
  auto draft_geometry = args.geometry;
  draft_geometry.dflash_block_size = 2;
  for (int first_layer : {0, 1}) {
    SCOPED_TRACE(first_layer);
    MLXSequenceCache c(
        args.geometry,
        args.config,
        {std::make_shared<sequence::detail::Full>(),
         std::make_shared<sequence::detail::DFlash>(draft_geometry)});
    // Both factories individually admit three K/V tokens, but Full persists
    // three and DFlash persists one. Preflight must reject their disagreement.
    EXPECT_FALSE(c.admission_growth(3));
    EXPECT_FALSE(c.can_admit(3));
    EXPECT_EQ(c.length(), 0);
    EXPECT_EQ(c.reserved_length(), 0);

    const auto attend = [&](int layer, int kv_count) {
      std::vector<int32_t> positions(static_cast<size_t>(kv_count));
      std::iota(positions.begin(), positions.end(), 0);
      const auto q = zeros({1, 1, layer == 0 ? kv_count : 2, 1}, float32);
      const auto k = zeros({1, 1, kv_count, 1}, float32);
      return c.attend(
          layer, positions, q, k, ones({1, 1, kv_count, 1}, float32), 1.0f, {});
    };
    const int persistent = first_layer == 0 ? 3 : 1;
    const auto first = attend(first_layer, 3);
    EXPECT_TRUE(allclose(first, ones(first.shape(), float32), 1e-5f));
    EXPECT_EQ(c.length(), 0);
    EXPECT_EQ(c.reserved_length(), persistent);
    try {
      attend(1 - first_layer, 3);
      FAIL() << "Mismatched layer growth completed the forward";
    } catch (const std::invalid_argument& error) {
      EXPECT_STREQ(error.what(), "sequence: unequal persistent ends");
    }
    EXPECT_EQ(c.length(), 0);
    EXPECT_EQ(c.reserved_length(), persistent);
    EXPECT_FALSE(c.can_fork(persistent));
    EXPECT_FALSE(c.can_admit(1));

    // Matching persistent growth completes the existing partial forward. This
    // also checks that the rejected layer was not marked visited or published.
    const int second_layer = 1 - first_layer;
    const auto second =
        attend(second_layer, persistent + (second_layer == 1 ? 2 : 0));
    EXPECT_TRUE(allclose(second, ones(second.shape(), float32), 1e-5f));
    EXPECT_EQ(c.length(), persistent);
    EXPECT_EQ(c.reserved_length(), persistent);
    EXPECT_TRUE(c.can_fork(persistent));
    c.clear();
    EXPECT_EQ(c.length(), 0);
    EXPECT_EQ(c.reserved_length(), 0);
  }
}

// A runner can drop the KV cache after every delegate using it was destroyed,
// so deleting a factory-built cache must empty MLX's buffer cache.
TEST(MLXSequenceControlFactoryTest, DeletingCacheEmptiesBufferCache) {
  using namespace ::mlx::core;
  auto args = flat_config(512, 2, 4, 64, static_cast<int>(ScalarType::Float));
  args.config.max_write = 128;
  auto built = cache::CacheFactory::global().build(
      kMLXBackendId, cache::kind::kSingle, args.geometry, args.config);
  ASSERT_TRUE(built.ok());
  std::shared_ptr<cache::Cache> owner = std::move(*built);
  {
    auto* attention = owner->as<MLXCache>();
    ASSERT_NE(attention, nullptr);
    std::vector<int32_t> positions(128);
    std::iota(positions.begin(), positions.end(), 0);
    const auto x = ones({1, 4, 128, 64}, float32);
    for (int layer = 0; layer < 2; ++layer) {
      eval(attention->attend(layer, positions, x, x, x, 1.0f, {}));
    }
  }
  synchronize();
  ASSERT_GT(get_cache_memory(), 0u);
  owner.reset();
  EXPECT_EQ(get_cache_memory(), 0u);
}

class MLXSequenceStorageCloneTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Cached Metal buffers can be larger than requested. Disable reuse so
    // buffer_size assertions measure this clone's actual allocation request.
    cache_limit_ = ::mlx::core::set_cache_limit(0);
    ::mlx::core::clear_cache();
  }
  void TearDown() override {
    ::mlx::core::set_cache_limit(cache_limit_);
  }

 private:
  size_t cache_limit_ = 0;
};

TEST_F(
    MLXSequenceStorageCloneTest,
    FlatViewsPreserveSlackUnlessGrowthIsSmaller) {
  using namespace ::mlx::core;
  const struct {
    int keep, view_slots, grown_slots;
  } cases[] = {{1, 4, 4}, {4, 4, 8}, {7, 7, 14}, {8, 16, 16}, {11, 16, 16}};
  for (auto dtype :
       {ScalarType::Float, ScalarType::Half, ScalarType::BFloat16}) {
    for (int heads : {1, 2}) {
      SCOPED_TRACE(heads);
      for (const auto& test : cases) {
        const int keep = test.keep;
        SCOPED_TRACE(static_cast<int>(dtype));
        SCOPED_TRACE(keep);
        auto args = flat_config(32, 1, heads, 8, static_cast<int>(dtype), 4);
        args.config.max_write = 16;
        sequence::detail::Storage source(args.geometry.layers[0], args.config);
        const auto storage_dtype = resolve_dtype(static_cast<int8_t>(dtype));
        const auto keys = astype(
            reshape(arange(heads * 11 * 8, float32), {1, heads, 11, 8}),
            storage_dtype);
        const sequence::KV original{keys, negative(keys)};
        source.update(0, original, {});
        ASSERT_EQ(source.buffer_slots(), 16);
        const auto source_snapshot = source.read(0, 11, {});
        ASSERT_TRUE(source_snapshot);

        auto clone = source.clone(keep, 0);
        EXPECT_EQ(clone.length(), keep);
        EXPECT_EQ(clone.capacity(), 32);
        EXPECT_EQ(clone.max_write(), 16);
        EXPECT_EQ(clone.buffer_slots(), test.view_slots);
        EXPECT_THROW(source.clone(-1, 0), std::invalid_argument);
        EXPECT_THROW(source.clone(12, 0), std::invalid_argument);
        EXPECT_EQ(source.length(), 11);
        auto sibling = clone.clone(keep, 0);

        // The source graph and prefix views are still lazy. Mutate both owners
        // before evaluation, keeping the original allocation alive throughout.
        const auto replacement = full({1, heads, 1, 8}, 300, storage_dtype);
        source.update(0, sequence::KV{replacement, negative(replacement)}, {});
        const auto parent = source.read(0, 1, {});
        const auto appended = full({1, heads, 2, 8}, 400, storage_dtype);
        clone.update(keep, sequence::KV{appended, negative(appended)}, {});
        const int child_slots = test.grown_slots;
        EXPECT_EQ(clone.buffer_slots(), child_slots);

        const auto prefix = sequence::detail::tokens(keys, 0, keep, {});
        const auto snapshot = sibling.read(0, keep, {});
        ASSERT_TRUE(snapshot);
        EXPECT_TRUE(allclose(snapshot->k, prefix, 1e-5f));
        EXPECT_TRUE(allclose(snapshot->v, negative(prefix), 1e-5f));
        // A read-only child still shares the parent's original allocation.
        eval(source_snapshot->k, source_snapshot->v);
        EXPECT_EQ(
            snapshot->k.buffer().ptr(), source_snapshot->k.buffer().ptr());
        EXPECT_EQ(
            snapshot->v.buffer().ptr(), source_snapshot->v.buffer().ptr());
        const auto continued = clone.read(0, keep + 2, {});
        ASSERT_TRUE(continued);
        const auto expected = concatenate({prefix, appended}, 2);
        EXPECT_TRUE(allclose(continued->k, expected, 1e-5f));
        EXPECT_TRUE(allclose(continued->v, negative(expected), 1e-5f));
        // Check physical allocation after writing both sliced views and
        // unchanged views that preserve the parent's spare slots.
        const auto bytes = keys.nbytes() / 11 * child_slots;
        EXPECT_EQ(continued->k.buffer_size(), bytes);
        EXPECT_EQ(continued->v.buffer_size(), bytes);
        EXPECT_NE(continued->k.buffer().ptr(), snapshot->k.buffer().ptr());
        EXPECT_NE(continued->v.buffer().ptr(), snapshot->v.buffer().ptr());
        ASSERT_TRUE(parent);
        EXPECT_TRUE(allclose(parent->k, replacement, 1e-5f));
        EXPECT_TRUE(allclose(parent->v, negative(replacement), 1e-5f));
      }
    }
  }
}

TEST_F(MLXSequenceStorageCloneTest, GrowthComparisonRespectsCapacityLimit) {
  using namespace ::mlx::core;
  auto args = flat_config(13, 1, 1, 1, static_cast<int>(ScalarType::Float), 4);
  args.config.max_write = 13;
  sequence::detail::Storage source(args.geometry.layers[0], args.config);
  const auto values = reshape(arange(11, float32), {1, 1, 11, 1});
  source.update(0, sequence::KV{values, values}, {});
  ASSERT_EQ(source.buffer_slots(), 13);
  for (int keep : {6, 7, 11}) {
    SCOPED_TRACE(keep);
    auto clone = source.clone(keep, 0);
    EXPECT_EQ(clone.buffer_slots(), keep == 6 ? 6 : 13);
    const auto appended = full({1, 1, 2, 1}, 100, float32);
    clone.update(keep, sequence::KV{appended, appended}, {});
    EXPECT_EQ(clone.buffer_slots(), keep == 6 ? 12 : 13);
    const auto actual = clone.read(0, keep + 2, {});
    ASSERT_TRUE(actual);
    const auto expected = concatenate(
        {sequence::detail::tokens(values, 0, keep, {}), appended}, 2);
    EXPECT_TRUE(allclose(actual->k, expected, 1e-5f));
    EXPECT_TRUE(allclose(actual->v, expected, 1e-5f));
    const auto bytes = values.itemsize() * (keep == 6 ? 12 : 13);
    EXPECT_EQ(actual->k.buffer_size(), bytes);
    EXPECT_EQ(actual->v.buffer_size(), bytes);
  }
  const auto unchanged = source.read(0, 11, {});
  ASSERT_TRUE(unchanged);
  EXPECT_TRUE(allclose(unchanged->k, values, 1e-5f));
  EXPECT_TRUE(allclose(unchanged->v, values, 1e-5f));

  const auto tail = full({1, 1, 2, 1}, 100, float32);
  source.update(11, sequence::KV{tail, tail}, {});
  auto full_clone = source.clone(13, 0);
  EXPECT_EQ(full_clone.length(), 13);
  EXPECT_EQ(full_clone.buffer_slots(), 13);
  const auto full_snapshot = full_clone.read(0, 13, {});
  ASSERT_TRUE(full_snapshot);
  const auto full_expected = concatenate({values, tail}, 2);
  EXPECT_TRUE(allclose(full_snapshot->k, full_expected, 1e-5f));
  EXPECT_TRUE(allclose(full_snapshot->v, full_expected, 1e-5f));
}

TEST_F(
    MLXSequenceStorageCloneTest,
    KeepsAllocationFloorAndDropsEmptyCloneBuffers) {
  using namespace ::mlx::core;
  auto args = flat_config(16, 1, 1, 1, static_cast<int>(ScalarType::Float), 8);
  sequence::detail::Storage source(args.geometry.layers[0], args.config);
  const auto values = reshape(arange(4, float32), {1, 1, 4, 1});
  source.update(0, sequence::KV{values, values}, {});
  auto clone = source.clone(4, 0);
  EXPECT_EQ(clone.buffer_slots(), source.buffer_slots());
  auto empty = source.clone(0, 0);
  EXPECT_EQ(empty.length(), 0);
  EXPECT_EQ(empty.highwater(), 0);
  EXPECT_EQ(empty.buffer_slots(), 0);
  EXPECT_EQ(source.length(), 4);
  EXPECT_EQ(source.buffer_slots(), 8);
  empty.update(0, sequence::KV{values, values}, {});
  const auto actual = empty.read(0, 4, {});
  ASSERT_TRUE(actual);
  EXPECT_TRUE(allclose(actual->k, values, 1e-5f));
  EXPECT_TRUE(allclose(actual->v, values, 1e-5f));

  source.update(4, sequence::KV{values, values}, {});
  source.update(8, sequence::KV{values, values}, {});
  ASSERT_EQ(source.buffer_slots(), 16);
  // The next append fits within the floor, even though growth beyond that
  // floor would reach the parent's buffer size.
  auto below_floor = source.clone(4, 0);
  EXPECT_EQ(below_floor.buffer_slots(), 8);
  below_floor.update(4, sequence::KV{values, values}, {});
  EXPECT_EQ(below_floor.buffer_slots(), 8);
  const auto continued = below_floor.read(0, 8, {});
  ASSERT_TRUE(continued);
  const auto expected = concatenate({values, values}, 2);
  EXPECT_TRUE(allclose(continued->k, expected, 1e-5f));
  EXPECT_TRUE(allclose(continued->v, expected, 1e-5f));
  EXPECT_EQ(continued->k.buffer_size(), 2 * values.nbytes());
  EXPECT_EQ(continued->v.buffer_size(), 2 * values.nbytes());
}

TEST(MLXSequenceStorageTest, ClampsRingSlotsBeforeNarrowing) {
  auto args = ring_config(
      3,
      std::numeric_limits<int>::max(),
      2,
      1,
      128,
      static_cast<int>(ScalarType::Float));
  sequence::detail::Storage storage(args.geometry.layers[0], args.config);
  EXPECT_EQ(storage.slots(), 3);
}

TEST(MLXSequenceStorageTest, ShortHistoryBoundsRingAllocation) {
  // At 512 bytes per token, a window this wide would need more than 4 GiB.
  constexpr int kWindow = (1 << 23) + 1;
  auto args =
      ring_config(3, kWindow, 2, 1, 128, static_cast<int>(ScalarType::Float));
  const auto& layer = args.geometry.layers[0];
  sequence::detail::Storage storage(layer, args.config);
  const auto input = ::mlx::core::ones({1, 1, 1, 128});
  storage.update(0, sequence::KV{input, input}, {});
  EXPECT_EQ(storage.buffer_slots(), 3);

  args.config.capacity = kWindow;
  EXPECT_THROW(
      (sequence::detail::Storage{layer, args.config}), std::runtime_error);
}

TEST_F(
    MLXSequenceStorageCloneTest,
    PreservesWrappedMappingAndEvictionBoundary) {
  using namespace ::mlx::core;
  auto args = ring_config(32, 4, 1, 1, 1, static_cast<int>(ScalarType::Float));
  args.config.max_write = 3;
  sequence::detail::Storage source(args.geometry.layers[0], args.config);
  const auto write = [](sequence::detail::Storage& storage, int position) {
    const auto values =
        reshape(arange(position, position + 3, float32), {1, 1, 3, 1});
    storage.update(position, sequence::KV{values, negative(values)}, {});
  };
  for (int position = 0; position < 21; position += 3) {
    write(source, position);
  }
  ASSERT_EQ(source.slots(), 6);
  auto clone = source.clone(18, 15);
  EXPECT_EQ(clone.length(), 18);
  EXPECT_EQ(clone.highwater(), 21);
  EXPECT_EQ(clone.buffer_slots(), 6);
  EXPECT_FALSE(clone.retains(14, 18));
  EXPECT_THROW(source.clone(17, 14), std::invalid_argument);
  auto current = source.clone(21, 18);
  for (int position = 21; position < 30; position += 3) {
    write(source, position);
  }
  source.clear();
  const auto retained = clone.read(15, 18, {});
  ASSERT_TRUE(retained);
  const auto expected = reshape(arange(15, 18, float32), {1, 1, 3, 1});
  EXPECT_TRUE(allclose(retained->k, expected, 1e-5f));
  EXPECT_TRUE(allclose(retained->v, negative(expected), 1e-5f));
  write(clone, 18);
  const auto wrapped = clone.read(15, 21, {});
  ASSERT_TRUE(wrapped);
  const auto all = reshape(arange(15, 21, float32), {1, 1, 6, 1});
  EXPECT_TRUE(allclose(wrapped->k, all, 1e-5f));
  EXPECT_TRUE(allclose(wrapped->v, negative(all), 1e-5f));
  const auto untouched = current.read(15, 21, {});
  ASSERT_TRUE(untouched);
  EXPECT_TRUE(allclose(untouched->k, all, 1e-5f));
  EXPECT_TRUE(allclose(untouched->v, negative(all), 1e-5f));
}

// The MLX emulation against kv_codec.h's reference, value for value, on random
// rows and on rows whose Q4_GS32_ZPF16 codes fall on exact ties. The delegate
// builds MLX without its CPU backend, so this runs on the GPU.
TEST(MLXKVCodecTest, EmulatedStorageMatchesTheCodecReference) {
  using namespace ::mlx::core;
  constexpr int kDim = 64;
  const Device gpu(Device::gpu);
  std::vector<float> rows = random_rows(2 * 5 * kDim, 7);
  for (size_t i = 0; i < rows.size(); ++i) {
    // BF16 inputs, as the caches receive them.
    rows[i] =
        static_cast<float>(executorch::runtime::etensor::BFloat16(rows[i]));
  }
  for (int j = 0; j < kDim; ++j) {
    // Row 0: 0..15 then halves, so x / scale - zp hits .5 ties.
    rows[j] = j < 32 ? static_cast<float>(j % 16) : 0.5f * (j % 31);
  }
  for (int j = 0; j < 32; ++j) {
    // Row 1 opens with an F32 group far from 0 with a tiny span, whose zero
    // point needs the larger scale to fit FP16.
    rows[kDim + j] = 1.0f + 3e-6f * static_cast<float>(j);
  }
  for (const auto storage :
       {cache::KVStorage::Q4_1, cache::KVStorage::Q4_GS32_ZPF16}) {
    SCOPED_TRACE(static_cast<int>(storage));
    const std::vector<float> want = codec_reference(storage, rows, kDim);
    const array x(rows.data(), Shape{1, 2, 5, kDim});
    array y = contiguous(emulate_kv_storage(x, storage, gpu), false, gpu);
    eval(y);
    ASSERT_EQ(y.dtype(), float32);
    const float* got = y.data<float>();
    size_t mismatches = 0;
    size_t non_finite = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      mismatches += got[i] != want[i];
      non_finite += !std::isfinite(got[i]);
    }
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(non_finite, 0u);
  }
  const array x(rows.data(), Shape{1, 2, 5, kDim});
  EXPECT_EQ(emulate_kv_storage(x, cache::KVStorage::FP32, gpu).id(), x.id());
  EXPECT_THROW(
      emulate_kv_storage(x, static_cast<cache::KVStorage>(99), gpu),
      std::runtime_error);
}

// NaN inputs follow the reference too: Q4_1's extrema skip them, so a group
// of ones holding a NaN stays ones, while Q4_GS32_ZPF16 turns the group into
// NaNs; an all-NaN group decodes to NaNs in both.
TEST(MLXKVCodecTest, EmulatedStorageTreatsNaNLikeTheCodecReference) {
  using namespace ::mlx::core;
  constexpr int kDim = 64;
  const Device gpu(Device::gpu);
  std::vector<float> rows(2 * kDim, 1.0f);
  rows[7] = NAN;
  for (int j = 32; j < 64; ++j) {
    rows[j] = NAN;
  }
  for (int j = 0; j < kDim; ++j) {
    rows[kDim + j] = 0.25f * static_cast<float>(j % 17) - 1.0f;
  }
  rows[kDim] = NAN;
  for (const auto storage :
       {cache::KVStorage::Q4_1, cache::KVStorage::Q4_GS32_ZPF16}) {
    SCOPED_TRACE(static_cast<int>(storage));
    const std::vector<float> want = codec_reference(storage, rows, kDim);
    const array x(rows.data(), Shape{1, 1, 2, kDim});
    array y = contiguous(emulate_kv_storage(x, storage, gpu), false, gpu);
    eval(y);
    const float* got = y.data<float>();
    size_t mismatches = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const bool both_nan = std::isnan(got[i]) && std::isnan(want[i]);
      mismatches += !both_nan && got[i] != want[i];
    }
    EXPECT_EQ(mismatches, 0u);
  }
}

TEST(MLXSequenceControlFactoryTest, QuantizedStorageRefusesWhatItCannotStore) {
  // Quantized storage needs whole 32-value groups along head_dim.
  auto args = flat_config(8, 1, 2, 48, static_cast<int>(ScalarType::Float));
  for (const auto storage :
       {cache::KVStorage::Q4_1, cache::KVStorage::Q4_GS32_ZPF16}) {
    args.config.layer_storage = {storage};
    EXPECT_ANY_THROW(MLXSequenceCache(args.geometry, args.config));
    EXPECT_ANY_THROW(MLXCellCache(args.geometry, args.config));
  }
  args = flat_config(8, 1, 2, 32, static_cast<int>(ScalarType::Float));
  // A DFlash cache stays floating.
  args.geometry.dflash_block_size = 2;
  args.config.max_write = 4;
  args.config.layer_storage = {};
  EXPECT_NO_THROW(MLXSequenceCache(args.geometry, args.config));
  args.config.layer_storage = {cache::KVStorage::Q4_1};
  EXPECT_ANY_THROW(MLXSequenceCache(args.geometry, args.config));
}

TEST(MLXSequenceControlFactoryTest, StorageListNeedsOneEntryPerLayer) {
  auto args = flat_config(8, 1, 2, 32, static_cast<int>(ScalarType::Float));
  for (const auto& storage :
       {std::vector<cache::KVStorage>(2, cache::KVStorage::FP32),
        std::vector<cache::KVStorage>(2, cache::KVStorage::Q4_1)}) {
    args.config.layer_storage = storage;
    EXPECT_ANY_THROW(MLXSequenceCache(args.geometry, args.config));
    EXPECT_ANY_THROW(MLXCellCache(args.geometry, args.config));
    EXPECT_ANY_THROW(MLXBatchedCache(args.geometry, args.config));
  }
  args.config.layer_storage = {cache::KVStorage::FP32};
  EXPECT_NO_THROW(MLXSequenceCache(args.geometry, args.config));
  EXPECT_NO_THROW(MLXBatchedCache(args.geometry, args.config));
}

namespace {

// A StagedAttention that leaves the call to the cache's own attention.
std::optional<array> own_attention(const StagedView&, const array&) {
  return std::nullopt;
}

} // namespace

// The staged path attends as attend() does and publishes the same write, for
// one to three rows on full and ring layers (three rows wrap a five-slot ring
// within a call), and its view keeps position p in slot p % slots of a ring,
// slot p of a full layer.
TEST(MLXSequenceStagingTest, StagedAttentionMatchesAttend) {
  using namespace ::mlx::core;
  const int kFloat = static_cast<int>(ScalarType::Float);
  for (int window : {0, 3}) {
    for (int rows : {1, 2, 3}) {
      SCOPED_TRACE(window);
      SCOPED_TRACE(rows);
      auto args = window ? ring_config(32, window, 3, 1, 4, kFloat)
                         : flat_config(32, 1, 1, 4, kFloat, 4);
      MLXSequenceCache plain(args.geometry, args.config);
      MLXSequenceCache staged(args.geometry, args.config);
      for (int p = 0; p + rows <= 12; p += rows) {
        SCOPED_TRACE(p);
        std::vector<int32_t> positions(rows);
        std::iota(positions.begin(), positions.end(), p);
        const auto q = full({1, 1, rows, 4}, 0.1f * p, float32);
        const auto k = broadcast_to(
            reshape(arange(p, p + rows, float32), {1, 1, rows, 1}),
            {1, 1, rows, 4});
        const auto v = subtract(negative(k), array(1.0f));
        const auto expected = plain.attend(0, positions, q, k, v, 0.5f, {});
        std::optional<StagedView> seen;
        const auto out = staged.attend_staged(
            0,
            positions,
            q,
            k,
            v,
            0.5f,
            {},
            [&](const StagedView& view, const array&) {
              seen = view;
              return std::optional<array>();
            });
        ASSERT_TRUE(out && seen);
        EXPECT_EQ(seen->start, p);
        EXPECT_EQ(seen->window, window);
        EXPECT_EQ(seen->v.shape(), seen->k.shape());
        for (int r = 0; r < rows; ++r) {
          const int slot = window ? (p + r) % seen->k.shape(2) : p + r;
          EXPECT_TRUE(allclose(
              slice(seen->k, {0, 0, slot, 0}, {1, 1, slot + 1, 4}),
              full({1, 1, 1, 4}, static_cast<float>(p + r), float32),
              0.0f));
        }
        EXPECT_TRUE(allclose(*out, expected, 1e-5f));
        EXPECT_EQ(staged.length(), plain.length());
      }
    }
  }
}

// What a staged attention returns is the call's result, and the write is
// published as the cache's own attention would publish it.
TEST(MLXSequenceStagingTest, StagedAttentionResultIsTheCalls) {
  using namespace ::mlx::core;
  auto args = flat_config(16, 1, 1, 8, static_cast<int>(ScalarType::Float), 4);
  MLXSequenceCache plain(args.geometry, args.config);
  MLXSequenceCache staged(args.geometry, args.config);
  const auto x = ones({1, 1, 1, 8}, float32);
  const auto y = full({1, 1, 1, 8}, 3.0f, float32);
  const auto out = staged.attend_staged(
      0, {0}, x, x, x, 1.0f, {}, [&](const StagedView&, const array&) {
        return std::optional<array>(full({1, 1, 1, 8}, 42.0f, float32));
      });
  ASSERT_TRUE(out);
  EXPECT_TRUE(allclose(*out, full({1, 1, 1, 8}, 42.0f, float32), 0.0f));
  EXPECT_EQ(staged.length(), 1);
  plain.attend(0, {0}, x, x, x, 1.0f, {});
  EXPECT_TRUE(allclose(
      staged.attend(0, {1}, y, y, y, 1.0f, {}),
      plain.attend(0, {1}, y, y, y, 1.0f, {}),
      1e-5f));
}

// A staged attention that throws publishes nothing, so the call can be made
// again, and a layer that cannot stage declines without changing anything.
TEST(MLXSequenceStagingTest, FailedOrDeclinedStagingChangesNothing) {
  using namespace ::mlx::core;
  const int kFloat = static_cast<int>(ScalarType::Float);
  const auto x = ones({1, 1, 1, 8}, float32);
  auto args = flat_config(16, 2, 1, 8, kFloat, 4);
  MLXSequenceCache c(args.geometry, args.config);
  EXPECT_EQ(static_cast<cache::Cache&>(c).as<MLXCacheStaging>(), &c);
  EXPECT_THROW(
      c.attend_staged(
          0,
          {0},
          x,
          x,
          x,
          1.0f,
          {},
          [](const StagedView&, const array&) -> std::optional<array> {
            throw std::runtime_error("chain failed");
          }),
      std::runtime_error);
  EXPECT_EQ(c.reserved_length(), 0);
  for (int layer : {0, 1}) {
    ASSERT_TRUE(c.attend_staged(layer, {0}, x, x, x, 1.0f, {}, own_attention));
  }
  EXPECT_EQ(c.length(), 1);

  auto dflash_args = flat_config(16, 1, 1, 8, kFloat, 4);
  dflash_args.geometry.dflash_block_size = 2;
  dflash_args.config.max_write = 4;
  MLXSequenceCache dflash(dflash_args.geometry, dflash_args.config);
  EXPECT_FALSE(dflash.attend_staged(0, {0}, x, x, x, 1.0f, {}, own_attention));
  EXPECT_EQ(dflash.reserved_length(), 0);
}

// With emulated quantized storage, the staged view holds the rows attend()
// stores, rounded by the codec, so a chain attends over the cache's own K/V.
// With compressed storage (kv_quant_impl = auto, a full-attention layer) it
// holds their codes and parameters, which decode to the same rows.
TEST(MLXSequenceStagingTest, StagedViewHoldsTheStoredRows) {
  using namespace ::mlx::core;
  const int kFloat = static_cast<int>(ScalarType::Float);
  constexpr int kDimQ = 32;
  constexpr int kTokens = 3;
  const std::vector<float> rows = random_rows(kTokens * kDimQ, 13);
  const Shape shape{1, 1, kTokens, kDimQ};
  const array k(rows.data(), shape);
  const auto v = negative(k);
  const auto q = full(shape, 0.25f, float32);
  for (const auto storage :
       {cache::KVStorage::Q4_1, cache::KVStorage::Q4_GS32_ZPF16}) {
    for (const auto impl :
         {cache::KVQuantImpl::Emulated, cache::KVQuantImpl::Auto}) {
      SCOPED_TRACE(static_cast<int>(storage));
      SCOPED_TRACE(static_cast<int>(impl));
      auto args = flat_config(16, 1, 1, kDimQ, kFloat, 4);
      args.config.max_write = kTokens;
      args.config.layer_storage = {storage};
      args.config.kv_quant_impl = impl;
      MLXSequenceCache plain(args.geometry, args.config);
      MLXSequenceCache staged(args.geometry, args.config);
      const auto expected = plain.attend(0, {0, 1, 2}, q, k, v, 0.5f, {});
      // The first view offered; a compressed layer then offers the rows
      // its codes decode to.
      std::optional<StagedView> seen;
      const auto out = staged.attend_staged(
          0,
          {0, 1, 2},
          q,
          k,
          v,
          0.5f,
          {},
          [&](const StagedView& view, const array&) {
            if (!seen) {
              seen = view;
            }
            return std::optional<array>();
          });
      ASSERT_TRUE(out && seen);
      array stored = seen->k;
      if (impl == cache::KVQuantImpl::Auto) {
        ASSERT_EQ(seen->storage, static_cast<int8_t>(storage));
        ASSERT_EQ(seen->k.dtype(), uint8);
        ASSERT_EQ(seen->k.shape(3), kDimQ / 2);
        ASSERT_TRUE(seen->k_params && seen->v_params);
        ASSERT_EQ(seen->k_params->dtype(), float16);
        ASSERT_EQ(seen->k_params->shape(3), kDimQ / 16);
        EXPECT_TRUE(seen->rows_dtype == float32);
        stored = decompress_kv_storage(
            seen->k, *seen->k_params, storage, float32, Device::gpu);
      } else {
        ASSERT_EQ(seen->storage, 0);
        ASSERT_FALSE(seen->k_params);
      }
      const std::vector<float> want = codec_reference(storage, rows, kDimQ);
      EXPECT_TRUE(allclose(
          slice(stored, {0, 0, 0, 0}, {1, 1, kTokens, kDimQ}),
          array(want.data(), shape),
          0.0f));
      EXPECT_TRUE(allclose(*out, expected, 1e-5f));
    }
  }
}

// kv_quant_impl = auto compresses only the full-attention layers: a
// windowed layer's staged view holds floats rounded by the codec. A
// compressed layer that no chain takes the codes of offers the decoded rows.
TEST(MLXSequenceStagingTest, WindowedLayersStayEmulated) {
  using namespace ::mlx::core;
  constexpr int kDimQ = 32;
  auto args = flat_config(16, 2, 1, kDimQ, static_cast<int>(ScalarType::Float));
  args.geometry.layers[1].policy = {cache::LayerPolicy::Kind::Ring, 4};
  args.config.max_write = 4;
  args.config.layer_storage = {
      cache::KVStorage::Q4_GS32_ZPF16, cache::KVStorage::Q4_GS32_ZPF16};
  MLXSequenceCache cache(args.geometry, args.config);
  const Shape shape{1, 1, 2, kDimQ};
  const std::vector<float> rows = random_rows(2 * kDimQ, 3);
  const array k(rows.data(), shape);
  std::vector<int8_t> storage;
  for (int layer = 0; layer < 2; ++layer) {
    ASSERT_TRUE(cache.attend_staged(
        layer,
        {0, 1},
        k,
        k,
        k,
        1.0f,
        {},
        [&](const StagedView& view, const array&) {
          storage.push_back(view.storage);
          return std::optional<array>();
        }));
  }
  EXPECT_EQ(
      storage,
      (std::vector<int8_t>{
          static_cast<int8_t>(cache::KVStorage::Q4_GS32_ZPF16), 0, 0}));
}

// Compressed storage over several writes, a rewind, a fork and growth past
// its first allocation reads back what emulated storage does.
TEST(MLXSequenceCacheStorageTest, CompressedStorageReadsLikeEmulated) {
  using namespace ::mlx::core;
  const int kFloat = static_cast<int>(ScalarType::Float);
  constexpr int kHeads = 2;
  constexpr int kDimQ = 64;
  constexpr float kScale = 0.125f;
  const auto rows = [&](int tokens, uint32_t seed) {
    const std::vector<float> x = random_rows(kHeads * tokens * kDimQ, seed);
    return array(x.data(), Shape{1, kHeads, tokens, kDimQ});
  };
  for (const auto storage :
       {cache::KVStorage::Q4_1, cache::KVStorage::Q4_GS32_ZPF16}) {
    SCOPED_TRACE(static_cast<int>(storage));
    std::vector<std::unique_ptr<MLXSequenceCache>> caches;
    for (const auto impl :
         {cache::KVQuantImpl::Emulated, cache::KVQuantImpl::Auto}) {
      auto args = flat_config(64, 1, kHeads, kDimQ, kFloat, 4);
      args.config.max_write = 8;
      args.config.layer_storage = {storage};
      args.config.kv_quant_impl = impl;
      caches.push_back(
          std::make_unique<MLXSequenceCache>(args.geometry, args.config));
    }
    const auto both = [&](MLXSequenceCache& emulated,
                          MLXSequenceCache& compressed,
                          int position,
                          int tokens,
                          uint32_t seed) {
      std::vector<int32_t> positions(tokens);
      std::iota(positions.begin(), positions.end(), position);
      const array q = rows(tokens, seed), k = rows(tokens, seed + 1),
                  v = rows(tokens, seed + 2);
      const array want = emulated.attend(0, positions, q, k, v, kScale, {});
      const array got = compressed.attend(0, positions, q, k, v, kScale, {});
      EXPECT_TRUE(allclose(got, want, 0.0f)) << "at " << position;
    };
    MLXSequenceCache& emulated = *caches[0];
    MLXSequenceCache& compressed = *caches[1];
    both(emulated, compressed, 0, 3, 1);
    both(emulated, compressed, 3, 8, 11);
    ASSERT_TRUE(emulated.rewind(5) && compressed.rewind(5));
    both(emulated, compressed, 5, 1, 21);
    MLXSequenceCache emulated_fork(emulated, 6), compressed_fork(compressed, 6);
    both(emulated_fork, compressed_fork, 6, 8, 31);
    both(emulated_fork, compressed_fork, 14, 8, 41);
    both(emulated, compressed, 6, 2, 51);
  }
}

// Compressed planes grow, and a fork's view of them shrinks, through the
// emulated buffers' sizes: initial_capacity doubling, up to the capacity.
TEST(MLXSequenceCacheStorageTest, CompressedPlanesGrowLikeEmulatedBuffers) {
  using namespace ::mlx::core;
  const int kFloat = static_cast<int>(ScalarType::Float);
  constexpr int kDimQ = 32;
  for (const auto impl :
       {cache::KVQuantImpl::Emulated, cache::KVQuantImpl::Auto}) {
    SCOPED_TRACE(static_cast<int>(impl));
    auto args = flat_config(20, 1, 1, kDimQ, kFloat, 4);
    args.config.max_write = 8;
    args.config.layer_storage = {cache::KVStorage::Q4_GS32_ZPF16};
    args.config.kv_quant_impl = impl;
    MLXSequenceCache cache(args.geometry, args.config);
    const auto slots_after = [&](MLXSequenceCache& c, int position, int n) {
      std::vector<int32_t> positions(n);
      std::iota(positions.begin(), positions.end(), position);
      const std::vector<float> x = random_rows(n * kDimQ, position + 1);
      const array rows(x.data(), Shape{1, 1, n, kDimQ});
      int slots = 0;
      c.attend_staged(
          0,
          positions,
          rows,
          rows,
          rows,
          0.5f,
          {},
          [&](const StagedView& v, const array&) {
            if (slots == 0) {
              slots = v.k.shape(2);
            }
            return std::optional<array>();
          });
      return slots;
    };
    EXPECT_EQ(slots_after(cache, 0, 3), 4);
    EXPECT_EQ(slots_after(cache, 3, 6), 16);
    EXPECT_EQ(slots_after(cache, 9, 8), 20);
    EXPECT_EQ(slots_after(cache, 17, 3), 20);
    MLXSequenceCache fork(cache, 6);
    EXPECT_EQ(slots_after(fork, 6, 1), 12);
    MLXSequenceCache full(cache, 20);
    EXPECT_EQ(full.length(), 20);
  }
}

// decompress_kv_storage of compress_kv_storage's codes is the emulated
// storage, value for value (NaN where it is NaN), on the codec tests' rows.
TEST(MLXKVCodecTest, CompressedStorageDecodesToTheEmulatedValues) {
  using namespace ::mlx::core;
  constexpr int kDim = 64;
  const Device gpu(Device::gpu);
  std::vector<float> rows = random_rows(3 * 5 * kDim, 7);
  for (size_t i = 0; i < rows.size(); ++i) {
    rows[i] =
        static_cast<float>(executorch::runtime::etensor::BFloat16(rows[i]));
  }
  for (int j = 0; j < kDim; ++j) {
    rows[j] = j < 32 ? static_cast<float>(j % 16) : 0.5f * (j % 31);
  }
  for (int j = 0; j < 32; ++j) {
    rows[kDim + j] = 1.0f + 3e-6f * static_cast<float>(j);
    rows[2 * kDim + j] = 1.0f;
  }
  rows[2 * kDim + 7] = NAN;
  for (int j = 32; j < 64; ++j) {
    rows[3 * kDim + j] = NAN;
  }
  for (const auto storage :
       {cache::KVStorage::Q4_1, cache::KVStorage::Q4_GS32_ZPF16}) {
    SCOPED_TRACE(static_cast<int>(storage));
    const array x(rows.data(), Shape{1, 3, 5, kDim});
    const CompressedKV c = compress_kv_storage(x, storage, gpu);
    EXPECT_EQ(c.codes.shape(), (Shape{1, 3, 5, kDim / 2}));
    EXPECT_EQ(c.codes.dtype(), uint8);
    EXPECT_EQ(c.params.shape(), (Shape{1, 3, 5, kDim / 16}));
    EXPECT_EQ(c.params.dtype(), float16);
    array got = contiguous(
        decompress_kv_storage(c.codes, c.params, storage, float32, gpu),
        false,
        gpu);
    array want = contiguous(emulate_kv_storage(x, storage, gpu), false, gpu);
    eval(got, want);
    size_t mismatches = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const float a = got.data<float>()[i], b = want.data<float>()[i];
      mismatches += !(std::isnan(a) && std::isnan(b)) && a != b;
    }
    EXPECT_EQ(mismatches, 0u);
  }
  const array x(rows.data(), Shape{1, 3, 5, kDim});
  EXPECT_THROW(
      compress_kv_storage(x, cache::KVStorage::FP32, gpu), std::runtime_error);
}

// compress_kv_pair's one launch writes compress_kv_storage's bytes: the
// same codes, and the same parameters (NaN where they are NaN), for K and V of
// each input dtype, on random rows and on edge-case groups.
TEST(MLXKVCodecTest, OneLaunchCompressesLikeTheMLXOps) {
  using namespace ::mlx::core;
  const Device gpu(Device::gpu);
  const auto edge_groups = [](std::vector<float>& rows, size_t at) {
    const float tiny = std::numeric_limits<float>::denorm_min();
    std::vector<std::vector<float>> groups(16, std::vector<float>(32));
    for (int j = 0; j < 32; ++j) {
      const float f = static_cast<float>(j);
      groups[0][j] = 3.0f; // constant
      groups[1][j] = (j % 2) ? 0.0f : -0.0f; // signed zeros
      groups[2][j] = 0.5f * std::min(f, 30.0f); // code ties
      groups[3][j] = 1.0f + 3e-6f * f; // zero point past FP16
      groups[4][j] = 1e5f + static_cast<float>(j % 7); // large offset
      groups[5][j] = -6e4f + 3.9e3f * f; // wide range
      groups[6][j] = (f - 16.0f) * 2e37f; // range overflows FP32
      groups[7][j] = (f - 16.0f) * 64.0f * tiny; // subnormals
      groups[8][j] = (f - 16.0f) * 1e-30f; // scale below FP16's
      groups[9][j] = groups[10][j] = groups[11][j] = groups[12][j] =
          static_cast<float>(j % 5) - 2.0f;
      groups[13][j] = 0.25f * static_cast<float>(j % 17) - 1.0f;
      groups[14][j] = NAN;
      groups[15][j] = -1e-3f * f;
    }
    groups[9][3] = NAN;
    groups[10][5] = INFINITY;
    groups[11][7] = -INFINITY;
    groups[12][0] = INFINITY;
    groups[12][1] = -INFINITY;
    EXPECT_TRUE(std::isinf(groups[6][31] - groups[6][0]));
    for (const auto& g : groups) {
      std::copy(g.begin(), g.end(), rows.begin() + at);
      at += 32;
    }
  };
  const auto is_nan = [](uint16_t h) {
    return (h & 0x7c00) == 0x7c00 && (h & 0x03ff) != 0;
  };
  for (const Dtype dtype : {float32, bfloat16, float16}) {
    for (const Shape& shape :
         {Shape{1, 8, 1, 128}, Shape{1, 8, 16, 128}, Shape{1, 3, 5, 64}}) {
      SCOPED_TRACE(
          std::to_string(shape[2]) + " rows, dtype size " +
          std::to_string(dtype.size()));
      const size_t n = static_cast<size_t>(shape[1] * shape[2] * shape[3]);
      std::vector<float> kr = random_rows(n, 11), vr = random_rows(n, 12);
      for (size_t i = 0; i < n; ++i) {
        kr[i] *= (i / 32) % 3 == 0 ? 30.0f : 1.0f;
      }
      edge_groups(kr, 0);
      edge_groups(vr, n - 16 * 32);
      const array k = astype(array(kr.data(), shape), dtype, gpu);
      const array v = astype(array(vr.data(), shape), dtype, gpu);
      const auto [ck, cv] =
          compress_kv_pair(k, v, cache::KVStorage::Q4_GS32_ZPF16, gpu);
      const CompressedKV wk =
          compress_kv_storage(k, cache::KVStorage::Q4_GS32_ZPF16, gpu);
      const CompressedKV wv =
          compress_kv_storage(v, cache::KVStorage::Q4_GS32_ZPF16, gpu);
      for (const auto& [got, want] : {std::pair{ck, wk}, std::pair{cv, wv}}) {
        EXPECT_EQ(got.codes.shape(), want.codes.shape());
        EXPECT_EQ(got.codes.dtype(), uint8);
        EXPECT_EQ(got.params.shape(), want.params.shape());
        EXPECT_EQ(got.params.dtype(), float16);
        array gc = contiguous(got.codes, false, gpu);
        array wc = contiguous(want.codes, false, gpu);
        array gp = contiguous(view(got.params, uint16, gpu), false, gpu);
        array wp = contiguous(view(want.params, uint16, gpu), false, gpu);
        eval(gc, wc, gp, wp);
        size_t code_mismatches = 0, param_mismatches = 0;
        for (size_t i = 0; i < gc.size(); ++i) {
          code_mismatches += gc.data<uint8_t>()[i] != wc.data<uint8_t>()[i];
        }
        for (size_t i = 0; i < gp.size(); ++i) {
          const uint16_t a = gp.data<uint16_t>()[i];
          const uint16_t b = wp.data<uint16_t>()[i];
          param_mismatches += a != b && !(is_nan(a) && is_nan(b));
        }
        EXPECT_EQ(code_mismatches, 0u);
        EXPECT_EQ(param_mismatches, 0u);
      }
      // Group 2 quantizes at scale 1 and zero point 0, so its values k + 0.5
      // fall on ties between two codes.
      array kp = contiguous(view(wk.params, uint16, gpu), false, gpu);
      eval(kp);
      EXPECT_EQ(kp.data<uint16_t>()[4], uint16_t{0x3c00});
      EXPECT_EQ(kp.data<uint16_t>()[5], uint16_t{0});
    }
  }
  // Q4_1 takes the MLX ops.
  std::vector<float> rows = random_rows(3 * 5 * 64, 13);
  const array x(rows.data(), Shape{1, 3, 5, 64});
  const CompressedKV q1 =
      compress_kv_pair(x, x, cache::KVStorage::Q4_1, gpu).first;
  const CompressedKV w1 = compress_kv_storage(x, cache::KVStorage::Q4_1, gpu);
  EXPECT_TRUE(array_equal(q1.codes, w1.codes, gpu).item<bool>());
  EXPECT_TRUE(array_equal(q1.params, w1.params, true, gpu).item<bool>());
}

// decompress_kv_pair's one launch decodes decompress_kv_storage's values, for
// each output dtype and token range, over planes and over views of them.
TEST(MLXKVCodecTest, OneLaunchDecodesLikeTheMLXOps) {
  using namespace ::mlx::core;
  const Device gpu(Device::gpu);
  constexpr int kHeads = 3, kSlots = 70, kDim = 128;
  std::vector<float> kr = random_rows(kHeads * kSlots * kDim, 21);
  std::vector<float> vr = random_rows(kHeads * kSlots * kDim, 22);
  for (size_t i = 0; i < kr.size(); i += 32) {
    kr[i] *= (i / 32) % 3 == 0 ? 30.0f : 1.0f;
  }
  kr[5] = NAN;
  vr[40] = INFINITY;
  const Shape shape{1, kHeads, kSlots, kDim};
  const array k = astype(array(kr.data(), shape), bfloat16, gpu);
  const array v = astype(array(vr.data(), shape), bfloat16, gpu);
  const auto [pk, pv] =
      compress_kv_pair(k, v, cache::KVStorage::Q4_GS32_ZPF16, gpu);
  const auto view_of = [&](const CompressedKV& c, int slots) {
    const auto first = [&](const array& a) {
      Shape stop = a.shape();
      stop[2] = slots;
      return slice(a, Shape(4, 0), stop, gpu);
    };
    return CompressedKV{first(c.codes), first(c.params)};
  };
  for (const bool view : {false, true}) {
    const CompressedKV ck = view ? view_of(pk, kSlots - 7) : pk;
    const CompressedKV cv = view ? view_of(pv, kSlots - 7) : pv;
    const int slots = ck.codes.shape(2);
    for (const Dtype dtype : {bfloat16, float16, float32}) {
      for (const auto& [offset, n] :
           {std::pair{0, slots}, std::pair{9, 33}, std::pair{slots - 1, 1}}) {
        SCOPED_TRACE(
            std::to_string(view) + " " + std::to_string(offset) + "+" +
            std::to_string(n) + " dtype size " + std::to_string(dtype.size()));
        const auto [gk, gv] = decompress_kv_pair(
            ck, cv, offset, n, cache::KVStorage::Q4_GS32_ZPF16, dtype, gpu);
        const auto tokens = [&](const array& a) {
          Shape start(4, 0), stop = a.shape();
          start[2] = offset;
          stop[2] = offset + n;
          return slice(a, start, stop, gpu);
        };
        for (const auto& [got, plane] :
             {std::pair{gk, ck}, std::pair{gv, cv}}) {
          const array want = decompress_kv_storage(
              tokens(plane.codes),
              tokens(plane.params),
              cache::KVStorage::Q4_GS32_ZPF16,
              dtype,
              gpu);
          EXPECT_EQ(got.shape(), want.shape());
          EXPECT_EQ(got.dtype(), dtype);
          EXPECT_TRUE(array_equal(got, want, true, gpu).item<bool>());
        }
      }
    }
  }
  // Q4_1 takes the MLX ops.
  const auto [qk, qv] = compress_kv_pair(k, v, cache::KVStorage::Q4_1, gpu);
  const array got =
      decompress_kv_pair(qk, qv, 4, 20, cache::KVStorage::Q4_1, float32, gpu)
          .first;
  Shape start(4, 0), stop = qk.codes.shape(), pstop = qk.params.shape();
  start[2] = 4;
  stop[2] = pstop[2] = 24;
  const array want = decompress_kv_storage(
      slice(qk.codes, start, stop, gpu),
      slice(qk.params, start, pstop, gpu),
      cache::KVStorage::Q4_1,
      float32,
      gpu);
  EXPECT_TRUE(array_equal(got, want, true, gpu).item<bool>());
  // Parameters of another head count than the codes do not take the launch,
  // which indexes both with the codes' heads; the MLX ops refuse them.
  const CompressedKV fewer{
      pk.codes,
      slice(pk.params, Shape(4, 0), {1, kHeads - 1, kSlots, kDim / 16}, gpu)};
  EXPECT_ANY_THROW(decompress_kv_pair(
      fewer, fewer, 0, kSlots, cache::KVStorage::Q4_GS32_ZPF16, bfloat16, gpu));
}

INSTANTIATE_TEST_SUITE_P(
    Implementations,
    MLXSequenceControlTest,
    ::testing::Values(Implementation::Cell, Implementation::Sequence),
    [](const ::testing::TestParamInfo<Implementation>& info) {
      return info.param == Implementation::Cell ? "Cell" : "Sequence";
    });

} // namespace

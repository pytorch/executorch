/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests for the off-graph cache's built-in kernel chains (MLXCacheKernels.h):
// registration and binding, the chain a staged call matches, and a chain run
// by exec_update_and_attend over a staged write.
//
// Must run on Apple Silicon: MLX needs the Metal backend.

#include "MLXBatchedCache.h"
#include "MLXCacheKernels.h"
#include "MLXCellCache.h"
#include "MLXInterpreter.h"
#include "MLXKVCodec.h"
#include "MLXSequenceCache.h"
#include "utils.h"

#include <mlx/mlx.h>

#include <gtest/gtest.h>

#include <string>
#include <vector>

using namespace ::executorch::backends::mlx;
using ::mlx::core::array;
namespace cache = ::executorch::extension::llm::cache;

namespace {

constexpr int kDim = 4;
constexpr int kSlots = 8;
constexpr int8_t kFloat = static_cast<int8_t>(ScalarType::Float);
constexpr int8_t kHalf = static_cast<int8_t>(ScalarType::Half);
constexpr int8_t kBFloat16 = static_cast<int8_t>(ScalarType::BFloat16);
constexpr int8_t kInt = static_cast<int8_t>(ScalarType::Int);
// A compressed row's head dim: one group of 32, its codes 16 bytes (4 int32
// words) and its parameters 2 float16.
constexpr int kDimQ = 32;

// One launch, out = q + the staged key at the call's position, over a full
// layer of one KV head: q [1, 1, 1, kDim], K [1, 1, kSlots, kDim].
CacheAttentionKernel chain() {
  CacheKernelLaunch l;
  l.name = "q_plus_key";
  l.source =
      "uint i = thread_position_in_grid.x;\n"
      "out[i] = q[i] + k[pos[0] * 4 + i];\n";
  l.input_names = {"q", "k", "pos"};
  l.output_names = {"out"};
  l.inputs = {
      {CacheKernelSource::Q, exact_shape({kDim})},
      {CacheKernelSource::K, exact_shape({kSlots * kDim})},
      {CacheKernelSource::Positions, exact_shape({1})}};
  l.output_shapes = {exact_shape({kDim})};
  l.output_dtypes = {kFloat};
  l.grid = exact_grid({kDim, 1, 1});
  l.threadgroup = {kDim, 1, 1};
  CacheAttentionKernel k{};
  k.heads = 1;
  k.rows_lo = 1;
  k.rows_hi = 1;
  k.head_dim = kDim;
  k.q_dtype = kFloat;
  k.scale = 0.5f;
  k.groups = 1;
  k.slots_lo = kSlots;
  k.slots_hi = kSlots;
  k.kv_dtype = kFloat;
  k.window = 0;
  k.start_lo = 0;
  k.start_hi = kSlots - 1;
  k.launches = {l};
  k.result_launch = 0;
  k.result_index = 0;
  return k;
}

// Two launches: the first outputs a = 2q and b = the staged key at the call's
// position; the second reads them back as (b, a) and outputs (0, a - b), its
// second output the result.
CacheAttentionKernel two_launch_chain() {
  CacheAttentionKernel k = chain();
  CacheKernelLaunch split = k.launches[0];
  split.name = "split";
  split.source =
      "uint i = thread_position_in_grid.x;\n"
      "a[i] = 2 * q[i];\n"
      "b[i] = k[pos[0] * 4 + i];\n";
  split.output_names = {"a", "b"};
  split.output_shapes = {exact_shape({kDim}), exact_shape({kDim})};
  split.output_dtypes = {kFloat, kFloat};
  CacheKernelLaunch difference = split;
  difference.name = "difference";
  difference.source =
      "uint i = thread_position_in_grid.x;\n"
      "zero[i] = 0;\n"
      "out[i] = a[i] - b[i];\n";
  difference.input_names = {"b", "a"};
  difference.output_names = {"zero", "out"};
  difference.inputs = {
      {CacheKernelSource::Output, exact_shape({kDim}), 0, 1},
      {CacheKernelSource::Output, exact_shape({kDim}), 0, 0}};
  k.launches = {split, difference};
  k.result_launch = 1;
  k.result_index = 1;
  return k;
}

// chain(), shape-generic: one launch for rows in [1, 3] and any slot count,
// out row t = q row t + the staged key at the row's position.
CacheAttentionKernel generic_chain() {
  CacheAttentionKernel k = chain();
  auto& l = k.launches[0];
  l.source =
      "uint i = thread_position_in_grid.x;\n"
      "out[i] = q[i] + k[pos[i / 4] * 4 + i % 4];\n";
  l.inputs = {
      {CacheKernelSource::Q,
       [](int64_t rows, int64_t) -> std::vector<int32_t> {
         return {static_cast<int32_t>(rows * kDim)};
       }},
      {CacheKernelSource::K,
       [](int64_t, int64_t slots) -> std::vector<int32_t> {
         return {static_cast<int32_t>(slots * kDim)};
       }},
      {CacheKernelSource::Positions,
       [](int64_t rows, int64_t) -> std::vector<int32_t> {
         return {static_cast<int32_t>(rows)};
       }}};
  l.output_shapes = {[](int64_t rows, int64_t) -> std::vector<int32_t> {
    return {static_cast<int32_t>(rows * kDim)};
  }};
  l.grid = [](int64_t rows, int64_t) -> std::array<int32_t, 3> {
    return {static_cast<int32_t>(rows * kDim), 1, 1};
  };
  k.rows_lo = 1;
  k.rows_hi = 3;
  k.slots_lo = 1;
  k.slots_hi = 1 << 20;
  return k;
}

// One launch over a full layer of one KV head kept compressed in
// Q4_GS32_ZPF16, for q of `q_dtype`: out (int32) = what it reads of the
// call's position, K's codes as int32 words, then V's, then the bits of K's
// parameters and of V's.
CacheAttentionKernel compressed_chain(int8_t q_dtype) {
  CacheAttentionKernel k = chain();
  CacheKernelLaunch& l = k.launches[0];
  l.name = "staged_codes";
  l.source =
      "uint i = thread_position_in_grid.x;\n"
      "uint p = uint(pos[0]);\n"
      "int x = 0;\n"
      "if (i < 4) {\n"
      "  x = kc[p * 4 + i];\n"
      "} else if (i < 8) {\n"
      "  x = vc[p * 4 + i - 4];\n"
      "} else if (i < 10) {\n"
      "  x = as_type<ushort>(kp[p * 2 + i - 8]);\n"
      "} else if (i < 12) {\n"
      "  x = as_type<ushort>(vp[p * 2 + i - 10]);\n"
      "}\n"
      "out[i] = x;\n";
  l.input_names = {"kc", "kp", "vc", "vp", "pos"};
  l.inputs = {
      {CacheKernelSource::K, exact_shape({kSlots * 4}), 0, 0, kInt},
      {CacheKernelSource::KParams, exact_shape({kSlots * 2})},
      {CacheKernelSource::V, exact_shape({kSlots * 4}), 0, 0, kInt},
      {CacheKernelSource::VParams, exact_shape({kSlots * 2})},
      {CacheKernelSource::Positions, exact_shape({1})}};
  l.output_shapes = {exact_shape({kDimQ})};
  l.output_dtypes = {kInt};
  l.grid = exact_grid({kDimQ, 1, 1});
  l.threadgroup = {kDimQ, 1, 1};
  k.head_dim = kDimQ;
  k.q_dtype = q_dtype;
  k.kv_dtype = static_cast<int8_t>(ScalarType::Byte);
  k.kv_storage = static_cast<int8_t>(cache::KVStorage::Q4_GS32_ZPF16);
  return k;
}

} // namespace

// A generated source's registration adds its set to the backend's.
TEST(MLXCacheKernelRegistry, RegistersSets) {
  const size_t before = cache_kernel_sets().size();
  EXPECT_TRUE(register_cache_kernels({"test-target", "test-chip", {chain()}}));
  ASSERT_EQ(cache_kernel_sets().size(), before + 1);
  const auto& set = cache_kernel_sets().back();
  EXPECT_EQ(set.target, "test-target");
  EXPECT_EQ(set.chip, "test-chip");
  ASSERT_EQ(set.chains.size(), 1u);
  EXPECT_EQ(set.chains[0].launches[0].name, "q_plus_key");
  cache_kernel_sets().pop_back();
}

// A staged call matches a chain only at its q shape, dtype and scale, and
// storage of its window, slots, start range and dtype.
TEST(MLXCacheKernelMatch, ComparesEveryCallField) {
  using namespace ::mlx::core;
  const CacheAttentionKernel k = chain();
  const std::vector<const CacheAttentionKernel*> kernels{&k};
  const auto kv = zeros({1, 1, kSlots, kDim}, float32);
  const StagedView view{kv, kv, 3, 0};
  const auto q = zeros({1, 1, 1, kDim}, float32);
  EXPECT_EQ(ops::match_cache_kernel(kernels, view, q, 0.5f), &k);
  EXPECT_EQ(ops::match_cache_kernel(kernels, view, q, 0.25f), nullptr);
  EXPECT_EQ(
      ops::match_cache_kernel(
          kernels, view, zeros({1, 2, 1, kDim}, float32), 0.5f),
      nullptr);
  EXPECT_EQ(
      ops::match_cache_kernel(
          kernels, view, zeros({1, 1, 2, kDim}, float32), 0.5f),
      nullptr);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, view, astype(q, float16), 0.5f),
      nullptr);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, StagedView{kv, kv, 3, 4}, q, 0.5f),
      nullptr);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, StagedView{kv, kv, kSlots, 0}, q, 0.5f),
      nullptr);
  const auto half = astype(kv, float16);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, StagedView{half, half, 3, 0}, q, 0.5f),
      nullptr);
  const auto fewer = zeros({1, 1, kSlots - 1, kDim}, float32);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, StagedView{fewer, fewer, 3, 0}, q, 0.5f),
      nullptr);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, StagedView{kv, fewer, 3, 0}, q, 0.5f),
      nullptr);
}

// A chain over compressed K/V matches only a view of its storage format, of
// the head dim its codes hold two to a byte, whose rows decode to q's dtype.
TEST(MLXCacheKernelMatch, CompressedComparesStorageHeadDimAndDtype) {
  using namespace ::mlx::core;
  const CacheAttentionKernel k = compressed_chain(kFloat);
  const std::vector<const CacheAttentionKernel*> kernels{&k};
  const auto codes = zeros({1, 1, kSlots, kDimQ / 2}, uint8);
  const auto params = zeros({1, 1, kSlots, kDimQ / 16}, float16);
  const auto q = zeros({1, 1, 1, kDimQ}, float32);
  const auto compressed = [&](int8_t storage, std::optional<Dtype> rows) {
    return StagedView{codes, codes, 3, 0, storage, params, params, rows};
  };
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, compressed(1, float32), q, 0.5f), &k);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, compressed(2, float32), q, 0.5f),
      nullptr);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, StagedView{codes, codes, 3, 0}, q, 0.5f),
      nullptr);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, compressed(1, float16), q, 0.5f),
      nullptr);
  EXPECT_EQ(
      ops::match_cache_kernel(kernels, compressed(1, std::nullopt), q, 0.5f),
      nullptr);
  const auto narrow = zeros({1, 1, kSlots, kDimQ / 4}, uint8);
  EXPECT_EQ(
      ops::match_cache_kernel(
          kernels,
          StagedView{narrow, narrow, 3, 0, 1, params, params, float32},
          q,
          0.5f),
      nullptr);
}

// A shape-generic chain matches every row and slot count of its ranges.
TEST(MLXCacheKernelMatch, RangesOfRowsAndSlots) {
  using namespace ::mlx::core;
  const CacheAttentionKernel k = generic_chain();
  const std::vector<const CacheAttentionKernel*> kernels{&k};
  for (int slots : {1, kSlots, 100}) {
    const auto kv = zeros({1, 1, slots, kDim}, float32);
    for (int rows : {1, 2, 3}) {
      EXPECT_EQ(
          ops::match_cache_kernel(
              kernels,
              StagedView{kv, kv, 0, 0},
              zeros({1, 1, rows, kDim}, float32),
              0.5f),
          &k);
    }
    EXPECT_EQ(
        ops::match_cache_kernel(
            kernels,
            StagedView{kv, kv, 0, 0},
            zeros({1, 1, 4, kDim}, float32),
            0.5f),
        nullptr);
  }
}

namespace {

// One UpdateAndAttendNode of layer 0 at scale 0.5 over `cache`, with
// `kernels` bound.
template <class Cache>
struct Runner {
  Runner(Cache& cache, std::vector<const CacheAttentionKernel*> kernels)
      : cache(cache) {
    program.num_input_tensors = 4;
    program.num_output_tensors = 1;
    Instruction instr;
    instr.op = OpCode::UPDATE_AND_ATTEND;
    instr.node = UpdateAndAttendNode{
        Tid{0}, Tid{1}, Tid{2}, Tid{3}, Tid{4}, 0, 0.5f, std::nullopt};
    program.instruction_chains.push_back({instr});
    st.bind(program, constants, bufs);
    st.cache = &cache;
    st.staging = &cache;
    st.cache_kernels = std::move(kernels);
  }

  // `rows` rows from `start`: q h + 1 for query head h, and the key of row t
  // `key` + t, its value 7.
  array step(int start, float key, int heads = 1, int rows = 1) {
    using namespace ::mlx::core;
    st.reset();
    st.set_tensor(
        Tid{0},
        broadcast_to(
            reshape(arange(1, heads + 1, float32), {1, heads, 1, 1}),
            {1, heads, rows, kDim}));
    st.set_tensor(Tid{1}, by_row(key, rows));
    st.set_tensor(Tid{2}, full({1, 1, rows, kDim}, 7.0f, float32));
    st.set_tensor(
        Tid{3}, reshape(arange(start, start + rows, int64), {rows, 1}));
    Interpreter().run(program, st);
    const auto& out = st.tensors[st.tensor_index(Tid{4})].value();
    eval(out);
    return out;
  }

  // [1, 1, rows, kDim], row t holding `first` + t.
  static array by_row(float first, int rows) {
    using namespace ::mlx::core;
    return broadcast_to(
        reshape(add(arange(rows, float32), array(first)), {1, 1, rows, 1}),
        {1, 1, rows, kDim});
  }

  Cache& cache;
  MLXProgram program;
  ConstantData constants;
  MutableBufferData bufs;
  ExecutionState st;
};

// A full layer of kSlots slots, written up to max_write rows at a time.
MLXSequenceCache flat_cache(int max_write = 2) {
  auto args = flat_config(kSlots, 1, 1, kDim, kFloat, kSlots);
  args.config.max_write = max_write;
  return make_cache<MLXSequenceCache>(args);
}

array filled(float value) {
  return ::mlx::core::full({1, 1, 1, kDim}, value, ::mlx::core::float32);
}

// A full layer of kSlots slots of head dim kDimQ and rows of `dtype`, kept
// compressed in Q4_GS32_ZPF16.
MLXSequenceCache compressed_cache(int8_t dtype) {
  auto args = flat_config(kSlots, 1, 1, kDimQ, dtype, kSlots);
  args.config.max_write = 1;
  args.config.layer_storage = {cache::KVStorage::Q4_GS32_ZPF16};
  args.config.kv_quant_impl = cache::KVQuantImpl::Auto;
  return make_cache<MLXSequenceCache>(args);
}

// One row at `position` through r's UpdateAndAttendNode.
template <class Cache>
array attend_row(
    Runner<Cache>& r,
    int position,
    const array& q,
    const array& k,
    const array& v) {
  using namespace ::mlx::core;
  r.st.reset();
  r.st.set_tensor(Tid{0}, q);
  r.st.set_tensor(Tid{1}, k);
  r.st.set_tensor(Tid{2}, v);
  r.st.set_tensor(
      Tid{3}, reshape(arange(position, position + 1, int64), {1, 1}));
  Interpreter().run(r.program, r.st);
  const auto& out = r.st.tensors[r.st.tensor_index(Tid{4})].value();
  eval(out);
  return out;
}

// [1, 1, 1, kDimQ] of `dtype`, a ramp from `first` by `step`.
array ramp(float first, float step, ::mlx::core::Dtype dtype) {
  using namespace ::mlx::core;
  return astype(
      reshape(
          add(multiply(arange(kDimQ, float32), array(step)), array(first)),
          {1, 1, 1, kDimQ}),
      dtype);
}

} // namespace

// Init binds the chains a cache can run: a cache with the staging face runs
// those of the sets pinned for the device or that also run on it, a cache
// without it none.
TEST(MLXCacheKernelBind, BindsChainsTheCacheCanRun) {
  using ::executorch::extension::llm::cache::Cache;
  const std::vector<CacheKernelSet> sets{
      {"a", "this-chip", {chain(), two_launch_chain()}},
      {"b", "other-chip", {chain()}},
      {"c", "this-chip", {chain()}},
      {"d", "other-chip", {chain()}, {"third-chip", "this-chip"}}};
  auto sequence = flat_cache();
  auto* staging = static_cast<Cache&>(sequence).as<MLXCacheStaging>();
  EXPECT_EQ(staging, &sequence);
  ExecutionState st;
  ops::bind_cache_kernels(st, staging, sets, "this-chip");
  EXPECT_EQ(st.staging, &sequence);
  const std::vector<const CacheAttentionKernel*> expected{
      &sets[0].chains[0],
      &sets[0].chains[1],
      &sets[2].chains[0],
      &sets[3].chains[0]};
  EXPECT_EQ(st.cache_kernels, expected);
  ops::bind_cache_kernels(st, staging, sets, "third-chip");
  const std::vector<const CacheAttentionKernel*> third{&sets[3].chains[0]};
  EXPECT_EQ(st.cache_kernels, third);
  ops::bind_cache_kernels(st, staging, sets, "unknown");
  EXPECT_TRUE(st.cache_kernels.empty());
  ops::bind_cache_kernels(st, staging, sets, "");
  EXPECT_TRUE(st.cache_kernels.empty());

  auto args = flat_config(kSlots, 1, 1, kDim, kFloat, kSlots);
  args.config.max_write = 1;
  MLXCellCache cell(args.geometry, args.config);
  ops::bind_cache_kernels(
      st, static_cast<Cache&>(cell).as<MLXCacheStaging>(), sets, "this-chip");
  EXPECT_EQ(st.staging, nullptr);
  EXPECT_TRUE(st.cache_kernels.empty());
}

// exec_update_and_attend stages the write, runs the matching chain over the
// staged storage with the call's q and positions, and commits the write; a
// call no chain matches attends with the cache's own attention.
TEST(MLXCacheKernelRun, ChainReadsTheStagedWrite) {
  const CacheAttentionKernel k = chain();
  auto cache = flat_cache();
  Runner r(cache, {&k});
  for (int position : {0, 1, 2}) {
    const float key = 10.0f * (position + 1);
    EXPECT_TRUE(allclose(r.step(position, key), filled(1.0f + key), 1e-5f));
    EXPECT_EQ(cache.length(), position + 1);
  }
  std::get<UpdateAndAttendNode>(r.program.instruction_chains[0][0].node).scale =
      0.25f;
  EXPECT_TRUE(allclose(r.step(3, 40.0f), filled(7.0f), 1e-5f));
  EXPECT_EQ(cache.length(), 4);
}

// Over a sliding window's ring, a chain finds position p in slot p % slots,
// also once the ring has wrapped.
TEST(MLXCacheKernelRun, RingChainReadsWrappedSlots) {
  constexpr int kWindow = 3;
  CacheAttentionKernel k = chain();
  k.window = kWindow;
  k.slots_lo = kWindow;
  k.slots_hi = kWindow;
  k.start_hi = 15;
  k.launches[0].source =
      "uint i = thread_position_in_grid.x;\n"
      "out[i] = q[i] + k[(pos[0] % 3) * 4 + i];\n";
  k.launches[0].inputs[1].shape = exact_shape({kWindow * kDim});
  auto cache = make_cache<MLXSequenceCache>(
      ring_config(16, kWindow, 1, 1, kDim, kFloat));
  Runner r(cache, {&k});
  for (int position = 0; position < 7; ++position) {
    const float key = 10.0f * (position + 1);
    EXPECT_TRUE(allclose(r.step(position, key), filled(1.0f + key), 1e-5f));
  }
  EXPECT_EQ(cache.length(), 7);
}

// Over several rows and query heads per KV head, a chain reads q as [groups,
// heads per group * rows, head_dim], row j * rows + t holding head j at row
// t, and the positions of every row.
TEST(MLXCacheKernelRun, ChainReadsEveryRowAndHead) {
  using namespace ::mlx::core;
  CacheAttentionKernel k = chain();
  k.rows_lo = 2;
  k.rows_hi = 2;
  k.heads = 2;
  auto& l = k.launches[0];
  l.source =
      "uint i = thread_position_in_grid.x;\n"
      "uint t = (i / 4) % 2;\n"
      "out[i] = q[i] + k[pos[t] * 4 + i % 4];\n";
  l.grid = exact_grid({4 * kDim, 1, 1});
  l.threadgroup = {4 * kDim, 1, 1};
  l.output_shapes = {exact_shape({4 * kDim})};
  l.inputs[0].shape = exact_shape({4 * kDim});
  l.inputs[2].shape = exact_shape({2});
  auto cache = flat_cache();
  Runner r(cache, {&k});
  for (int start : {0, 2}) {
    const float key = 10.0f * (start + 1);
    const auto heads = reshape(arange(1, 3, float32), {1, 2, 1, 1});
    const auto expected = add(heads, Runner<MLXSequenceCache>::by_row(key, 2));
    EXPECT_TRUE(allclose(r.step(start, key, 2, 2), expected, 1e-5f));
    EXPECT_EQ(cache.length(), start + 2);
  }
}

// One shape-generic chain runs calls of every row count of its range, its
// shapes and grid evaluated at each call's rows and the storage's slots.
TEST(MLXCacheKernelRun, ShapeGenericChainRunsEveryRowCount) {
  using namespace ::mlx::core;
  const CacheAttentionKernel k = generic_chain();
  auto cache = flat_cache(3);
  Runner r(cache, {&k});
  int start = 0;
  for (int rows : {1, 3, 2}) {
    const float key = 10.0f * (start + 1);
    const auto expected =
        add(array(1.0f), Runner<MLXSequenceCache>::by_row(key, rows));
    EXPECT_TRUE(allclose(r.step(start, key, 1, rows), expected, 1e-5f));
    start += rows;
    EXPECT_EQ(cache.length(), start);
  }
}

// A step of two sequences stages each one's write for the chain, which runs
// over that sequence's storage with its own query row.
TEST(MLXCacheKernelRun, BatchedCacheStagesEachSequenceForTheChain) {
  using namespace ::mlx::core;
  const CacheAttentionKernel k = chain();
  auto args = flat_config(kSlots, 1, 1, kDim, kFloat, kSlots);
  args.config.max_write = 2;
  MLXBatchedCache cache(args.geometry, args.config);
  const int32_t a = cache.seq_new().value();
  const int32_t b = cache.seq_new().value();
  Runner r(cache, {&k});
  ASSERT_TRUE(cache.declare_step({a, b}));
  r.st.reset();
  r.st.set_tensor(Tid{0}, ones({1, 1, 2, kDim}, float32));
  r.st.set_tensor(Tid{1}, Runner<MLXBatchedCache>::by_row(10.0f, 2));
  r.st.set_tensor(Tid{2}, full({1, 1, 2, kDim}, 7.0f, float32));
  r.st.set_tensor(Tid{3}, zeros({2, 1}, int64));
  Interpreter().run(r.program, r.st);
  const auto& out = r.st.tensors[r.st.tensor_index(Tid{4})].value();
  // Each row is its query plus its own sequence's key at position 0.
  EXPECT_TRUE(allclose(
      out,
      add(ones({1, 1, 2, kDim}, float32),
          Runner<MLXBatchedCache>::by_row(10.0f, 2)),
      1e-5f));
  EXPECT_EQ(cache.pos(a), 1);
  EXPECT_EQ(cache.pos(b), 1);
}

// A step the batched cache does not stage, an owner with two spans, runs the
// cache's own attention though a chain is bound, as attend() would.
TEST(MLXCacheKernelRun, UnstagedBatchedStepFallsBackToAttend) {
  using namespace ::mlx::core;
  const CacheAttentionKernel k = chain();
  auto args = flat_config(kSlots, 1, 1, kDim, kFloat, kSlots);
  args.config.max_write = 2;
  MLXBatchedCache cache(args.geometry, args.config),
      plain(args.geometry, args.config);
  const int32_t a = cache.seq_new().value(), b = cache.seq_new().value();
  const int32_t pa = plain.seq_new().value(), pb = plain.seq_new().value();
  const auto rows = [](uint32_t seed) {
    return random::normal(
        {1, 1, 3, kDim}, float32, 0.0f, 1.0f, random::key(seed));
  };
  const array q = rows(1), keys = rows(2), values = rows(3);
  Runner r(cache, {&k});
  ASSERT_TRUE(cache.declare_step({a, b, a}));
  ASSERT_TRUE(plain.declare_step({pa, pb, pa}));
  r.st.reset();
  r.st.set_tensor(Tid{0}, q);
  r.st.set_tensor(Tid{1}, keys);
  r.st.set_tensor(Tid{2}, values);
  r.st.set_tensor(Tid{3}, reshape(astype(array({0, 0, 1}), int64), {3, 1}));
  Interpreter().run(r.program, r.st);
  const auto& out = r.st.tensors[r.st.tensor_index(Tid{4})].value();
  EXPECT_TRUE(allclose(
      out, plain.attend(0, {0, 0, 1}, q, keys, values, 0.5f, {}), 1e-5f));
  EXPECT_EQ(cache.pos(a), 2);
  EXPECT_EQ(cache.pos(b), 1);
}

// The batched cache stages a one-sequence step for the chain and publishes it
// to that sequence.
TEST(MLXCacheKernelRun, BatchedCacheStagesForTheChain) {
  const CacheAttentionKernel k = chain();
  auto args = flat_config(kSlots, 1, 1, kDim, kFloat, kSlots);
  args.config.max_write = 1;
  MLXBatchedCache cache(args.geometry, args.config);
  const int32_t id = cache.seq_new().value();
  Runner r(cache, {&k});
  for (int position : {0, 1, 2}) {
    ASSERT_TRUE(cache.declare_step({id}));
    const float key = 10.0f * (position + 1);
    EXPECT_TRUE(allclose(r.step(position, key), filled(1.0f + key), 1e-5f));
    EXPECT_EQ(cache.pos(id), position + 1);
  }
}

// A launch reads earlier launches' outputs by index, and the result is the
// output the chain names.
TEST(MLXCacheKernelRun, LaunchesReadEarlierOutputs) {
  const CacheAttentionKernel k = two_launch_chain();
  auto cache = flat_cache();
  Runner r(cache, {&k});
  for (int position : {0, 1}) {
    const float key = 10.0f * (position + 1);
    EXPECT_TRUE(allclose(r.step(position, key), filled(2.0f - key), 1e-5f));
  }
}

// Over a layer kept compressed, run_cache_kernel hands a chain the staged
// K and V codes, read as int32 words, and the K and V parameters, each from
// its own plane, at the call's position.
TEST(MLXCacheKernelRun, CompressedChainReadsCodesAndParameters) {
  using namespace ::mlx::core;
  const CacheAttentionKernel k = compressed_chain(kFloat);
  auto cache = compressed_cache(kFloat);
  Runner r(cache, {&k});
  const auto q = zeros({1, 1, 1, kDimQ}, float32);
  const auto words = [](const array& codes) {
    return reshape(view(codes, int32), {4});
  };
  const auto bits = [](const array& params) {
    return astype(reshape(view(params, uint16), {2}), int32);
  };
  for (int position : {0, 1, 2}) {
    const auto key = ramp(-3.0f + position, 0.25f, float32);
    const auto value = ramp(5.0f, -0.5f - position, float32);
    const array out = attend_row(r, position, q, key, value);
    const auto storage = cache::KVStorage::Q4_GS32_ZPF16;
    const CompressedKV kc = compress_kv_storage(key, storage, Device::gpu);
    const CompressedKV vc = compress_kv_storage(value, storage, Device::gpu);
    const auto want = concatenate(
        {words(kc.codes),
         words(vc.codes),
         bits(kc.params),
         bits(vc.params),
         zeros({kDimQ - 12}, int32)});
    EXPECT_TRUE(out.dtype() == int32);
    EXPECT_TRUE(array_equal(reshape(out, {kDimQ}), want).item<bool>());
    EXPECT_EQ(cache.length(), position + 1);
  }
}

// A chain over compressed K/V decodes them to q's dtype, the cache's own
// attention to the cache's. A BF16 q over a cache of another dtype attends
// as if no chain were bound: over an FP16 cache, a V of 65536 rounds to
// infinity in the cache's attention, which a chain decoding to BF16 would
// not reproduce.
TEST(MLXCacheKernelRun, CompressedChainServesOnlyACacheOfQsDtype) {
  using namespace ::mlx::core;
  const CacheAttentionKernel k = compressed_chain(kBFloat16);
  const auto q = full({1, 1, 1, kDimQ}, 0.5f, bfloat16);
  // The call's K/V come in q's dtype; the cache stores them in its own.
  const auto key = ramp(-3.0f, 0.25f, bfloat16);
  const auto value = full({1, 1, 1, kDimQ}, 65536.0f, bfloat16);
  for (const int8_t dtype : {kHalf, kBFloat16}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    auto bound = compressed_cache(dtype);
    auto unbound = compressed_cache(dtype);
    Runner with(bound, {&k});
    Runner without(unbound, {});
    const array out = attend_row(with, 0, q, key, value);
    const array own = attend_row(without, 0, q, key, value);
    if (dtype == kBFloat16) {
      EXPECT_TRUE(out.dtype() == int32);
    } else {
      EXPECT_TRUE(array_equal(out, own, /*equal_nan=*/true).item<bool>());
    }
  }
}

// A call whose chain fails while the write is staged fails, and leaves the
// cache as it was: the next call attends and publishes its write.
TEST(MLXCacheKernelRun, FailedChainLeavesTheCacheUnchanged) {
  CacheAttentionKernel k = chain();
  k.launches[0].inputs[0].shape = exact_shape({kDim + 1});
  auto cache = flat_cache();
  Runner r(cache, {&k});
  EXPECT_ANY_THROW(r.step(0, 10.0f));
  EXPECT_EQ(cache.length(), 0);
  r.st.cache_kernels.clear();
  EXPECT_TRUE(allclose(r.step(0, 10.0f), filled(7.0f), 1e-5f));
  EXPECT_EQ(cache.length(), 1);
}

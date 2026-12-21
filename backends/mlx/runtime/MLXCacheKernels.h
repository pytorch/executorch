/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Pinned attention kernel chains of the off-graph KV cache, built into the
// runtime. backends/mlx/helion/tools/generate_cache_kernels.py generates a
// source from a Helion target, and building the backend with that source
// (ET_MLX_CACHE_KERNEL_SOURCES) registers its chains when the backend loads.
// A program's UpdateAndAttendNodes run them on the chip they were pinned for:
// the .pte holds no kernels, and calls no chain matches attend with the
// cache's own attention.

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace executorch {
namespace backends {
namespace mlx {

// Where an input of a CacheKernelLaunch comes from: the call's q, the layer's
// staged K or V as stored (compressed storage: their codes), the parameters
// of compressed K or V, the call's positions (int64, [start, start + rows)),
// or output `index` of the chain's earlier launch `launch`.
enum class CacheKernelSource : int8_t {
  Q,
  K,
  V,
  Positions,
  Output,
  KParams,
  VParams
};

// A launch's shape or grid at a call's rows (q's) and its staged storage's
// slots: a chain serves a range of each with one kernel per launch.
using CacheKernelShape =
    std::function<std::vector<int32_t>(int64_t rows, int64_t slots)>;
using CacheKernelGrid =
    std::function<std::array<int32_t, 3>(int64_t rows, int64_t slots)>;

inline CacheKernelShape exact_shape(std::vector<int32_t> shape) {
  return [shape = std::move(shape)](int64_t, int64_t) { return shape; };
}

inline CacheKernelGrid exact_grid(std::array<int32_t, 3> grid) {
  return [grid](int64_t, int64_t) { return grid; };
}

struct CacheKernelInput {
  CacheKernelSource source;
  // The shape the launch reads it as: a reshape of what it comes from.
  CacheKernelShape shape;
  int32_t launch = 0;
  int32_t index = 0;
  // An ET ScalarType the launch reads the bytes of compressed K/V as (their
  // codes as int32 words), or -1 for their own dtype.
  int8_t view_dtype = -1;
};

// One mx.fast.metal_kernel launch of a chain.
struct CacheKernelLaunch {
  std::string_view name;
  std::string_view source;
  // Its header's parts, which it joins with blank lines: chains share most
  // of their headers' text.
  std::vector<std::string_view> header;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::vector<CacheKernelInput> inputs;
  std::vector<CacheKernelShape> output_shapes;
  std::vector<int8_t> output_dtypes; // ET ScalarType
  CacheKernelGrid grid;
  std::array<int32_t, 3> threadgroup;
};

// A chain the cache runs for a staged call when q is [1, heads, rows,
// head_dim] of dtype q_dtype at `scale` with rows in [rows_lo, rows_hi], the
// layer's window is `window` (0: full attention), its staged storage is [1,
// groups, slots, head_dim] of dtype kv_dtype with slots in [slots_lo,
// slots_hi], and the call starts in [start_lo, start_hi]. A chain for
// compressed storage (kv_storage, an ExecuTorch KVStorage other than FP32)
// reads its codes and parameters instead, whatever kv_dtype, and serves only
// a cache whose rows decode to q_dtype. The result is output result_index of
// launch result_launch, viewed as q.
struct CacheAttentionKernel {
  int32_t heads;
  int32_t rows_lo;
  int32_t rows_hi;
  int32_t head_dim;
  int8_t q_dtype; // ET ScalarType
  float scale;
  int32_t groups;
  int32_t slots_lo;
  int32_t slots_hi;
  int8_t kv_dtype; // ET ScalarType
  int32_t window;
  int32_t start_lo;
  int32_t start_hi;
  std::vector<CacheKernelLaunch> launches;
  int32_t result_launch;
  int32_t result_index;
  int8_t kv_storage = 0;
};

// The chains of one Helion target, pinned for the GPU whose Metal device name
// is `chip`; they run on the GPUs named in `also_runs_on` too.
struct CacheKernelSet {
  std::string_view target;
  std::string_view chip;
  std::vector<CacheAttentionKernel> chains;
  std::vector<std::string_view> also_runs_on = {};
};

inline std::vector<CacheKernelSet>& cache_kernel_sets() {
  static std::vector<CacheKernelSet> sets;
  return sets;
}

// Called by generated sources during static initialization.
inline bool register_cache_kernels(CacheKernelSet set) {
  cache_kernel_sets().push_back(std::move(set));
  return true;
}

} // namespace mlx
} // namespace backends
} // namespace executorch

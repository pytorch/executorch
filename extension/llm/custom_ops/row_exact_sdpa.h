/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

namespace executorch::extension::llm {

/** Most query rows a row-exact custom SDPA call processes one at a time. */
inline constexpr int64_t kMaxRowExactSdpaQueryRows = 8;

/**
 * While an instance is alive, custom SDPA calls with at most
 * kMaxRowExactSdpaQueryRows query rows that are causal or take an attention
 * mask, made on the thread that created it, process one query row per block.
 * Each row then matches, bit for bit, a one-row call at its position (with
 * that row of the mask), in a scope or not. This holds for float, bfloat16,
 * and int8-quantized inputs, as when verifying draft tokens against sequential
 * decoding or encoding several windows of a ring-buffer encoder in one call,
 * provided the call's own cache writes overwrite no entry its rows attend to:
 * a ring of C slots with a window of W takes at most C - W + 1 rows.
 * Those calls skip the blocked multi-row paths, such as the KleidiAI bf16
 * prefill GEMM, so they can be slower. On a BLAS build, float rows also assume
 * the BLAS result doesn't depend on the query's alignment, verified for MKL on
 * x86 and, end to end, for Eigen on arm64. Instances nest; destroy them on the
 * creating thread in reverse order.
 */
class RowExactSdpaScope {
 public:
  RowExactSdpaScope();
  ~RowExactSdpaScope();
  RowExactSdpaScope(const RowExactSdpaScope&) = delete;
  RowExactSdpaScope& operator=(const RowExactSdpaScope&) = delete;
  RowExactSdpaScope(RowExactSdpaScope&&) = delete;
  RowExactSdpaScope& operator=(RowExactSdpaScope&&) = delete;

  /** Whether a scope is alive on the calling thread. */
  static bool active();

 private:
  const bool previous_;
};

} // namespace executorch::extension::llm

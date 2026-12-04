/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

namespace executorch::backends::cuda {

// Shared identifiers for the CUDA backend. Included by the backend itself (to
// register) and by callers/runners (to route backend options and to ask
// CacheFactory for a builder), keeping the string literals in one place.

// Backend id under which the CUDA backend registers (see cuda_backend.cpp).
inline constexpr char kCudaBackendId[] = "CudaBackend";

// Per-load runtime spec: a comma-separated list of the methods whose CUDA
// graph replays return once they are enqueued on the calling thread's
// per-thread stream, instead of after they finish. The backend orders each
// replay after the previous replay of the same method, on any thread; the
// caller orders every host read of the outputs, and sees a replay's errors
// at its own synchronization. Ignored for methods without a CUDA graph, with
// an off-graph KV cache, or loaded for per-session mutable state.
inline constexpr char kAsyncReplayForMethod[] = "async_replay_for_method";

} // namespace executorch::backends::cuda

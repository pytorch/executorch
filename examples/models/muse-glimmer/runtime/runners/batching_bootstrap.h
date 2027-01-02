/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/examples/llm_server/cpp/multiplexed_worker.h>
#include <executorch/examples/models/muse-glimmer/runtime/backend_factory.h>
#include <executorch/extension/llm/serving/serving_runtime.h>
#include <gflags/gflags.h>
#include <pytorch/tokenizers/tokenizer.h>

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>

DECLARE_string(backend);
DECLARE_string(backend_dir);
DECLARE_bool(native_list_devices);
DECLARE_int32(max_inflight_requests);
DECLARE_uint64(max_input_frame_bytes);

namespace executorch::extension::llm {
namespace detail {
std::optional<std::chrono::milliseconds>
kv_column_compaction_delay_from_flags();
} // namespace detail

// Shared startup only: execution and scheduling remain in the generic runtime.
struct MuseGlimmerBatchingRuntime {
  std::unique_ptr<tokenizers::Tokenizer> tokenizer;
  MuseGlimmerBackend backend;
  std::unique_ptr<serving::ServingRuntime> runtime;
  std::optional<executorch::examples::llm_server::GenerationConstraintProvider>
      constraint_provider;
};
std::unique_ptr<MuseGlimmerBatchingRuntime>
create_muse_glimmer_batching_runtime(
    std::optional<int> offgraph_initial_capacity = std::nullopt,
    bool reject_truncated_completion = false,
    bool enable_atem_grammar = false);

} // namespace executorch::extension::llm

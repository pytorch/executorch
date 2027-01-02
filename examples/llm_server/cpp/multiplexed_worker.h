/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <executorch/extension/llm/batching/token_constraint.h>
#include <executorch/extension/llm/serving/serving_runtime.h>
#include <executorch/runtime/platform/compiler.h>

namespace executorch::examples::llm_server {

// Per-operation, add-only metadata derived from the model's committed output.
// Callbacks receive the exact UTF-8 text being sent or the final replay IDs.
// They add at least one field to an initially empty object, or return false
// to fail this operation without publishing it. They must not perform I/O,
// reenter the worker, or inspect another operation.
struct ET_EXPERIMENTAL GenerationOutputProof {
  virtual ~GenerationOutputProof() = default;
  virtual bool annotate(const std::string& text, nlohmann::json& extra) = 0;
  // An opt-in renderer may request the ordinary wire replacement of malformed
  // UTF-8, but must first authenticate the original bytes and label boundaries.
  // The worker checks the requested text against its ordinary renderer and
  // still serializes the entire annotated frame strictly. No override is
  // needed (or used) for providers requiring byte-exact UTF-8.
  virtual bool annotate_for_wire(
      const std::string& raw,
      nlohmann::json& extra,
      std::optional<std::string>& /*replacement*/) {
    return annotate(raw, extra);
  }
  virtual bool finish(
      const std::vector<std::uint64_t>& generated_ids,
      nlohmann::json& extra) = 0;
};

struct ET_EXPERIMENTAL PreparedGenerationConstraint {
  std::shared_ptr<extension::llm::batching::TokenConstraint> constraint;
  std::shared_ptr<GenerationOutputProof> proof;
};

struct ET_EXPERIMENTAL GenerationConstraintProvider {
  using Factory =
      std::function<PreparedGenerationConstraint(const std::string&)>;
  std::string request_field;
  nlohmann::json capabilities = nlohmann::json::object();
  // Each request needs its own mutable state even on a cache hit. lookup
  // must not wait on a cold compile; return {} to defer to compile.
  Factory compile;
  Factory lookup;
  bool requires_output_proof = false;
};

struct ET_EXPERIMENTAL MultiplexedWorkerConfig {
  std::size_t max_inflight_requests = 64;
  // Includes the terminating newline. Output bound and default input bound.
  std::size_t max_frame_bytes = 1024 * 1024;
  std::size_t token_frames_per_request = 64;
  std::size_t token_bytes_per_request = 256 * 1024;
  std::chrono::milliseconds write_timeout{10000};
  std::chrono::milliseconds startup_timeout{30000};
  // Zero inherits max_frame_bytes. Raising this does not raise output limits.
  std::size_t max_input_frame_bytes = 0;
  // Optional model-aware adapter. Receives an owned object containing exactly
  // one of prompt/prompt_segments, on runtime control after bounded admission.
  // The serial reader only validates the envelope and captures prompt JSON.
  std::function<extension::llm::serving::PromptPreparationResult(
      const nlohmann::json&,
      const extension::llm::serving::PromptPreparationContext&)>
      prompt_preparer;
  std::optional<bool> supports_image = std::nullopt;
  bool supports_video = false;
  std::optional<GenerationConstraintProvider> constraint_provider;
};

// POSIX JSONL transport. Borrows both descriptors exclusively for the call;
// does not close them. The caller must ignore SIGPIPE. Uses one output writer;
// runtime callbacks enqueue generation and lifecycle results. EOF shuts down
// the runtime (including callback and physical Runner cleanup). Returns 0 on
// clean EOF, 1 on invalid framing, startup failure, or a failed/stalled output
// stream. A usable request_id is required to isolate a malformed request;
// uncorrelatable frames terminate the transport. No callbacks perform
// descriptor I/O. Accepted close/reset ACKs follow earlier same-key generation
// callbacks and capture cleanup, and precede later accepted same-key output,
// including prequeued commands. Immediate rejections and cancel replies are not
// fenced.
ET_EXPERIMENTAL int run_multiplexed_worker(
    extension::llm::serving::ServingRuntime& runtime,
    int input_fd,
    int output_fd,
    MultiplexedWorkerConfig config = {});

} // namespace executorch::examples::llm_server

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/llm_server/cpp/multiplexed_worker.h>
#include <executorch/examples/models/muse-glimmer/runtime/runners/batching_bootstrap.h>
#include <unistd.h>
#include <chrono>
#include <csignal>
#include <iostream>
#include <optional>
#include <stdexcept>

DEFINE_bool(
    enable_atem_grammar,
    false,
    "Enable selective Glimmer ATEM constraints and output provenance (requires LLGuidance)");

DEFINE_int32(
    offgraph_initial_capacity,
    -1,
    "Native target KV rows reserved at startup: -1 (default) starts at up to "
    "512 rows and grows on demand; positive N reserves up to N rows and uses "
    "more device memory up front. Capacity is resident sessions times "
    "context length. Zero and values below -1 are invalid.");

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  if (FLAGS_native_list_devices) {
    try {
      if (FLAGS_backend != "native") {
        throw std::invalid_argument(
            "--native_list_devices requires --backend=native");
      }
      namespace llm = executorch::extension::llm;
      const llm::MuseGlimmerDeviceReport report =
          llm::muse_glimmer_native_device_report(FLAGS_backend_dir);
      std::cout << report.json << '\n';
      // Without a CPU device the engine cannot run, whatever else loaded.
      return report.has_cpu ? 0 : 1;
    } catch (const std::exception& error) {
      std::cerr << "batching worker failed: " << error.what() << '\n';
      return 1;
    }
  }
  // Keep model diagnostics out of the JSONL protocol stream.
  const int output = dup(STDOUT_FILENO);
  if (output < 0)
    return 1;
  if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
    close(output);
    return 1;
  }
  std::signal(SIGPIPE, SIG_IGN);
  int status = 1;
  try {
    namespace llm = executorch::extension::llm;
    const bool capacity_unset =
        gflags::GetCommandLineFlagInfoOrDie("offgraph_initial_capacity")
            .is_default;
    if (FLAGS_backend != "native" && !capacity_unset) {
      throw std::invalid_argument(
          "--offgraph_initial_capacity requires --backend=native");
    }
    if (FLAGS_offgraph_initial_capacity == 0 ||
        FLAGS_offgraph_initial_capacity < -1) {
      throw std::invalid_argument(
          "--offgraph_initial_capacity must be -1 or a positive row count");
    }
    std::optional<int> initial_capacity;
    if (FLAGS_offgraph_initial_capacity > 0) {
      initial_capacity = FLAGS_offgraph_initial_capacity;
    }
    auto batching_runtime = llm::create_muse_glimmer_batching_runtime(
        initial_capacity,
        /*reject_truncated_completion=*/true,
        FLAGS_enable_atem_grammar);
    executorch::examples::llm_server::MultiplexedWorkerConfig transport;
    transport.max_inflight_requests = FLAGS_max_inflight_requests;
    transport.constraint_provider =
        std::move(batching_runtime->constraint_provider);
    // The readiness field belongs to the ET_EXPERIMENTAL worker config.
    // @lint-ignore CLANGTIDY facebook-hte-Deprecated
    transport.supports_image =
        batching_runtime->backend.preparation->has_vision;
    transport.max_input_frame_bytes = FLAGS_max_input_frame_bytes;
    transport.max_frame_bytes = 1024 * 1024;
    // The runtime compiles the model and uploads its weights before it is
    // ready, which for large models, such as a 30B package on the native ggml
    // engine, takes longer than the default. A failed initialization still
    // exits at once.
    transport.startup_timeout = std::chrono::minutes(10);
    transport.supports_video = batching_runtime->backend.preparation->has_video;
    transport.prompt_preparer =
        [spec = batching_runtime->backend.preparation](
            const nlohmann::json& request,
            const llm::serving::PromptPreparationContext& context) {
          return llm::prepare_muse_glimmer_prompt(request, context, spec);
        };
    status = executorch::examples::llm_server::run_multiplexed_worker(
        *batching_runtime->runtime, STDIN_FILENO, output, std::move(transport));
  } catch (const std::exception& error) {
    std::cerr << "batching worker failed: " << error.what() << '\n';
  }
  close(output);
  return status;
}

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/examples/models/muse-glimmer/runtime/prompt_preparation.h>
#include <executorch/extension/llm/batching/executor.h>
#include <executorch/runtime/core/error.h>
#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace executorch::extension::llm {

struct MuseGlimmerBackendConfig {
  std::string backend = "mlx";
  std::string model_path;
  std::string data_path;
  std::string pos_embed_path;
  int max_sessions = 4;
  int max_session_tokens = 0; // zero uses published context
  int max_vision_patches = 4096;
  MuseGlimmerImageLimits image_limits;
  batching::Token bos_id = 200000;
  bool use_dflash = false;
  int dflash_n_draft = 0; // zero uses the exported maximum minus one
  // CUDA target and DFlash draft column compaction; nullopt disables it. Open
  // sessions persist. Also the quiet interval before a CUDA paged cache unmaps
  // idle pages.
  std::optional<std::chrono::milliseconds> kv_column_compaction_delay{
      std::chrono::milliseconds{500}};
  // CUDA paged programs (not DFlash, not MLX): ring positions a
  // sliding-window sequence keeps below its window when a step ends, so a
  // rewind or prefix clone up to that far behind the length the step ended
  // at succeeds unless an earlier step already released them (see
  // cache::PagedCache::retained_from); further back is a safe cache miss.
  // nullopt = the margin the program was exported with (default one page).
  std::optional<int> kv_rollback_margin;
};

// The runner's --kv_rollback_margin as the config takes it: -1 = the
// program's margin (nullopt), a nonnegative value as is. Anything else throws
// std::invalid_argument.
inline std::optional<int> kv_rollback_margin_from_flag(int64_t flag) {
  if (flag < -1 || flag > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        "--kv_rollback_margin must be -1 or a nonnegative int");
  }
  return flag < 0 ? std::nullopt : std::make_optional(static_cast<int>(flag));
}

// The startup error when create_muse_glimmer_backend(config) fails with
// `error`. Its hints are in the text itself: release builds compile the
// executor log out, so a log-only reason would not reach the operator.
inline std::string backend_creation_error(
    const MuseGlimmerBackendConfig& config,
    runtime::Error error) {
  std::string message = "could not create batching Muse Glimmer executor: " +
      std::string(runtime::to_string(error)) + " (error " +
      std::to_string(static_cast<int>(error)) +
      "); with ExecuTorch logging enabled, the executor log names the reason";
  if (error == runtime::Error::InvalidArgument && config.kv_rollback_margin) {
    message += config.backend != "cuda" || config.use_dflash
        ? ". --kv_rollback_margin applies only to CUDA paged programs "
          "without DFlash, not to MLX or DFlash"
        : ". If --kv_rollback_margin is the cause: it is refused for a "
          "non-paged program, and when the program's ring pool cannot hold "
          "it for every sequence (export with a wider --kv-rollback-margin)";
  } else if (
      config.use_dflash && config.backend == "cuda" &&
      (error == runtime::Error::InvalidProgram ||
       error == runtime::Error::NotSupported)) {
    message +=
        ". --dflash needs a program exported by export_dflash.py "
        "--use-offgraph-kv-cache (the target with its DFlash or DFlash2 "
        "draft); a program exported with --paged-kv has no draft and is "
        "refused with NotSupported";
  }
  return message;
}

struct MuseGlimmerBackend {
  std::unique_ptr<batching::Executor> executor;
  std::shared_ptr<const MuseGlimmerPreparationSpec> preparation;
};

runtime::Result<MuseGlimmerBackend> create_muse_glimmer_backend(
    const MuseGlimmerBackendConfig& config);

} // namespace executorch::extension::llm

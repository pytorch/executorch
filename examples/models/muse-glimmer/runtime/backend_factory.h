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

#include <optional>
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
  // PairTree DFlash2 node budget per session and round (CUDA); zero runs
  // Serial DFlash2, and nullopt picks the mode (resolve_dflash_mode).
  std::optional<int> dflash_tree_budget;
  // Serial DFlash2 even on a --dflash2-pairtree program.
  bool dflash_serial_only = false;
  // Decode sequences a batch can hold; selects the default tree budget.
  int max_decode_sequences = 4;
};

struct MuseGlimmerBackend {
  std::unique_ptr<batching::Executor> executor;
  std::shared_ptr<const MuseGlimmerPreparationSpec> preparation;
};

// `note`, if given, receives the DFlash mode the backend chose and why, or
// why it refused the request. Which mode a DFlash executor runs, and whether
// the flags conflict, is resolve_dflash_mode's to decide; the factory only
// refuses what no backend here offers.
runtime::Result<MuseGlimmerBackend> create_muse_glimmer_backend(
    const MuseGlimmerBackendConfig& config,
    std::string* note = nullptr);

} // namespace executorch::extension::llm

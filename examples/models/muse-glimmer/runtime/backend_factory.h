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
#include <executorch/extension/llm/cache/cache.h>

#include <chrono>
#include <optional>
#include <string>

namespace executorch::extension::llm {

struct MuseGlimmerBackendConfig {
  std::string backend = "mlx";
  std::string model_path;
  std::string data_path;
  std::string pos_embed_path;
  // CUDA and MLX only; other backends refuse false. False serves a program with
  // a vision_encoder as text only, refusing images and video, without loading
  // the encoder or its weights.
  bool enable_vision = true;
  int max_sessions = 4;
  int max_session_tokens = 0; // zero uses published context
  int max_vision_patches = 0; // zero uses the program's limit
  MuseGlimmerImageLimits image_limits;
  batching::Token bos_id = 200000;
  bool use_dflash = false;
  int dflash_n_draft = 0; // zero uses the exported maximum minus one
  // native: the DFlash or DFlash2 draft .ptn exported for model_path.
  std::string dflash_draft_path;
  // native: allow DFlash on the CPU device, where it can lose to decoding
  // alone.
  bool dflash_on_cpu = false;
  // native: rows every DFlash session of a step verifies together; zero: no
  // limit (SpeculativeConfig::max_verify_rows).
  int dflash_max_verify_rows = 0;
  // native, diagnostic only: SpeculativeConfig::log_stats.
  bool dflash_stats = false;
  // native: kv_storage below takes FP32 (unquantized, stored in
  // native_kv_dtype) or Q4_1, packed on the full-attention layers, with which
  // kv_quant_impl emulated is refused.
  std::string native_device = "cpu"; // native: ggml "cpu" or "gpu"
  std::string native_kv_dtype = "fp32"; // native: "fp32" or "fp16"
  // CUDA and MLX: the KV storage of the full-attention layers, unset for the
  // program's on CUDA (CudaExecutorConfig::kv_storage) and FP32 on MLX, and
  // how quantized layers are stored: on MLX, compressed (auto) or as their
  // values rounded and stored as BF16 (emulated).
  std::optional<cache::KVStorage> kv_storage;
  cache::KVQuantImpl kv_quant_impl = cache::KVQuantImpl::Auto;
  std::optional<std::chrono::milliseconds> kv_column_compaction_delay{
      cache::kDefaultColumnCompactionDelay};
  int native_cpu_threads = 0; // native: ggml CPU threads; 0 is ggml's default
  // ggml diagnostic: dequantize weight-only kernels' weights to F32.
  bool native_dequantize_weight_only_for_testing = false;
  // Require F32 keys and values at off-graph attention, with storage unchanged.
  bool native_f32_attention_kv_for_testing = false;
  // native: directory a ggml built with GGML_BACKEND_DL loads its backend
  // modules from; empty uses this executable's own directory.
  std::string native_backend_dir;
  std::optional<int> offgraph_initial_capacity;
  std::string native_vision_path;
};

struct MuseGlimmerBackend {
  std::unique_ptr<batching::Executor> executor;
  std::shared_ptr<const MuseGlimmerPreparationSpec> preparation;
};

runtime::Result<MuseGlimmerBackend> create_muse_glimmer_backend(
    const MuseGlimmerBackendConfig& config);

// native: the devices ggml's backends registered, and why any registered none,
// as one JSON line, and whether a CPU device is among them. Loads the backends
// from the directory the native executor uses, so call it with the same
// backend_dir.
struct MuseGlimmerDeviceReport {
  std::string json;
  bool has_cpu = false;
};
MuseGlimmerDeviceReport muse_glimmer_native_device_report(
    const std::string& backend_dir);

} // namespace executorch::extension::llm

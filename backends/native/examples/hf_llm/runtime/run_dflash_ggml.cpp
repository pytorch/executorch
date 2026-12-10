// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/examples/hf_llm/runtime/DFlashRunner.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngineFlags.h>
#include <gflags/gflags.h>

DEFINE_bool(
    dequantize_weight_only_for_testing,
    false,
    "Testing only. Default: matmuls of weight-only quantized weights, such as "
    "GGUF k-quants, run with ggml's quantized activations. "
    "Set: those weights load dequantized to F32, about 4-12x their packed "
    "size by type, and run without. Ops: linear and expert gathers over such "
    "weights.");

int main(int argc, char** argv) {
  gflags::SetUsageMessage(
      "Speculative decoding with a DFlash or DFlash2 draft .ptn on the native "
      "ggml engine.");
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  ptn::register_ggml_cache_builders();
  ptn::GgmlEngineOptions options = ptn::ggml_engine_options_from_flags();
  options.dequantize_weight_only_for_testing =
      FLAGS_dequantize_weight_only_for_testing;
  return ptn::run_dflash(
      [options] { return ptn::GgmlEngineHost::create(options); },
      ptn::kGgmlCacheBackendId,
      /*half_kv_cache=*/options.device == ptn::GgmlDevice::Gpu);
}

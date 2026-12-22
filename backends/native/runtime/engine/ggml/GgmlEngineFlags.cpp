// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngineFlags.h>

#include <stdexcept>

#include <gflags/gflags.h>

DEFINE_string(
    device,
    "cpu",
    "ggml device: cpu; gpu or gpu:<n> for the n-th GPU device of any backend "
    "ggml registers; or <backend>[:<n>] (cuda, rocm, ...) for that backend's "
    "n-th, as the backend report's id names them.");
DEFINE_int32(device_index, 0, "GPU device index, for a --device without :<n>.");
DEFINE_string(
    backend_dir,
    "",
    "Directory a ggml built with GGML_BACKEND_DL loads its backend modules "
    "from; empty loads from GGML_BACKEND_DIR if ggml was built with one, else "
    "from this binary's directory (Linux and macOS only), which must be "
    "trusted. A ggml that links its backends refuses a directory.");
DEFINE_int32(cpu_threads, 0, "ggml CPU threads; 0 keeps ggml's default of 4.");
DEFINE_int32(
    max_cached_graphs,
    1,
    "Graphs kept per executable by input shapes; 0 rebuilds every call.");
DEFINE_bool(
    print_graph_ops,
    false,
    "Print each built graph's node count per ggml op, each expert matmul's "
    "experts and tokens, its key extents, its widest input-dependent dim and "
    "its matmuls of quantized weights to stderr.");
DEFINE_bool(
    exact_topk_for_testing,
    false,
    "Testing only. Default: topk is one argsort, as in llama.cpp, which leaves "
    "a row holding NaN unordered. Set: NaN ranks above every value as eager "
    "does, at a NaN key map and a second argsort. Ops: topk, including the "
    "softmax router pattern; a largest top 1 of rows of 64 to 2^24 values is "
    "ggml_argmax by default (the last tied maximum on the CPU, an unspecified "
    "one on GPUs) and eager's first maximum or first NaN when set; a largest "
    "topk of up to 64 of rows of 8192 to 2^24 values is ggml_top_k by default "
    "(ties by column, but which columns of a tied k-th value are kept differs "
    "by device: the lowest in CUDA's and HIP's vendored radix kernel) and "
    "sorts as above when set.");
DEFINE_bool(
    exact_gelu_for_testing,
    false,
    "Testing only. Default: tanh GELU is one ggml_gelu, as in llama.cpp, which "
    "ggml-cpu reads from an F16 table. Set: the CPU builds it from exact ops "
    "as eager does, at five more kernels. Ops: gelu with approximate=tanh; "
    "CPU only.");
DEFINE_bool(
    f32_attention_kv_for_testing,
    false,
    "Testing only. Default: F32 keys and values are cast to F16 right before "
    "flash attention, as the reference GGUF runtime does, a few 1e-4 RMS from "
    "eager; CUDA and HIP flash attention reads F16 keys and values either "
    "way. Set: the CPU's flash attention reads F32 keys and values as they "
    "are. Ops: scaled_dot_product_attention, the custom SDPA, "
    "update_and_attend; all backends.");
DEFINE_bool(
    cuda_f32_accumulation_for_testing,
    false,
    "Testing only. Default: matrix multiplies with an F16 operand accumulate "
    "in F16 on CUDA, as in llama.cpp. Set: they accumulate in F32, at 2-3x "
    "prefill and 4x decode GEMM time. Ops: F16 linear, matmul, mm, bmm and "
    "convolution; CUDA only.");
DEFINE_bool(
    fold_constants,
    true,
    "Default: nodes that read only unquantized constants are computed once, "
    "at compile, and every call reads their results. False (testing only): "
    "they are computed on every call.");
DEFINE_bool(
    prefault_mapped_constants,
    true,
    "Default: compile reads every page of the constants a CPU device reads in "
    "place from a mapped package, so calls do not fault them in from disk. "
    "False: their pages are read on first use, which compiles faster and "
    "slows the first calls on a cold page cache. Affects only those "
    "constants.");
DEFINE_string(
    flash_attention,
    "auto",
    "Attention lowering, as the reference GGUF runtime's -fa: on, or off for "
    "its attention without flash attention (mul_mat, soft_max_ext, mul_mat). "
    "auto is on: one device runs the context. Ops: "
    "scaled_dot_product_attention, the custom SDPA and "
    "kvcache.update_and_attend.");
DEFINE_bool(
    print_memory,
    false,
    "Print, after each compile and when the context is destroyed, the "
    "context's constant and compute buffer bytes and the device's free "
    "memory to stderr.");
namespace ptn {

// cppcheck-suppress unusedFunction ; called by the ggml runners
// (run_hf_llm_ggml, ggml_ptn_runner)
GgmlEngineOptions ggml_engine_options_from_flags() {
  GgmlEngineOptions options;
  if (!set_ggml_device(options, FLAGS_device)) {
    options.device_index = FLAGS_device_index;
  } else if (FLAGS_device_index != 0) {
    throw std::invalid_argument(
        "--device_index conflicts with --device=" + FLAGS_device);
  }
  options.backend_dir = FLAGS_backend_dir;
  options.cpu_threads = FLAGS_cpu_threads;
  if (FLAGS_max_cached_graphs < 0) {
    throw std::invalid_argument("--max_cached_graphs must be non-negative");
  }
  options.max_cached_graphs = static_cast<size_t>(FLAGS_max_cached_graphs);
  options.print_graph_ops = FLAGS_print_graph_ops;
  options.exact_topk_for_testing = FLAGS_exact_topk_for_testing;
  options.exact_gelu_for_testing = FLAGS_exact_gelu_for_testing;
  options.f32_attention_kv_for_testing = FLAGS_f32_attention_kv_for_testing;
  options.cuda_f32_accumulation_for_testing =
      FLAGS_cuda_f32_accumulation_for_testing;
  options.fold_constants = FLAGS_fold_constants;
  options.prefault_mapped_constants = FLAGS_prefault_mapped_constants;
  options.print_memory = FLAGS_print_memory;
  if (FLAGS_flash_attention == "auto") {
    options.flash_attention = GgmlFlashAttention::Auto;
  } else if (FLAGS_flash_attention == "on") {
    options.flash_attention = GgmlFlashAttention::On;
  } else if (FLAGS_flash_attention == "off") {
    options.flash_attention = GgmlFlashAttention::Off;
  } else {
    throw std::invalid_argument("--flash_attention must be auto, on or off");
  }
  return options;
}

} // namespace ptn

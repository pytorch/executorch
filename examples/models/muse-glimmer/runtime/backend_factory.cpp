/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/backend_factory.h>
#if defined(EXECUTORCH_BUILD_MLX)
#include <executorch/examples/models/muse-glimmer/runtime/mlx_executor.h>
#endif
#if defined(EXECUTORCH_BUILD_NATIVE)
#include <executorch/backends/native/llm/batching/native_executor.h>
#include <executorch/backends/native/llm/dflash/NativeDFlashExecutor.h>
#include <executorch/backends/native/runtime/Annotations.h>
#include <executorch/backends/native/runtime/OffGraphCache.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlBackendReportJson.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_bridge.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_inputs.h>
#include <executorch/extension/llm/runner/constants.h>
#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>
#endif
#if defined(EXECUTORCH_BUILD_CUDA)
#include <executorch/backends/cuda/batching/cuda_executor.h>
#include <executorch/examples/models/muse-glimmer/runtime/cuda_dflash_executor.h>
#endif

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace executorch::extension::llm {
#if defined(EXECUTORCH_BUILD_NATIVE)
namespace {

// For the installed worker, even a ggml built with a configured module path
// defaults to the real executable's directory, never the working directory.
std::string native_backend_dir(const std::string& requested) {
#if defined(GGML_BACKEND_DL)
  if (requested.empty()) {
    const std::filesystem::path exe = ptn::ggml_executable_path();
    if (exe.empty() || !exe.is_absolute()) {
      throw std::runtime_error(
          "cannot find the executable directory; pass --backend_dir");
    }
    std::error_code ec;
    const auto real = std::filesystem::canonical(exe, ec);
    return (ec ? exe : real).parent_path().string();
  }
#endif
  return requested;
}

// Prints a refusal in every build, where ET_LOG may be compiled out.
runtime::Error refuse_dflash(
    const std::string& reason,
    runtime::Error error = runtime::Error::InvalidArgument) {
  std::fprintf(stderr, "Muse Glimmer native: %s\n", reason.c_str());
  return error;
}

// The base and draft pair, checked from their packages; a draft that does
// not pair or cannot be read is refused by name.
runtime::Result<std::unique_ptr<ptn::NativeDFlashExecutor>>
create_native_dflash(
    const MuseGlimmerBackendConfig& config,
    ptn::NativeExecutorConfig target,
    ptn::GgmlDevice device) {
  if (config.dflash_draft_path.empty()) {
    return refuse_dflash(
        "dflash: draft: --dflash needs --dflash_draft, the draft .ptn "
        "exported for this model");
  }
  if (device == ptn::GgmlDevice::Cpu && !config.dflash_on_cpu) {
    return refuse_dflash(
        "dflash: device: drafting on the CPU can be slower than decoding "
        "alone; pass --dflash_on_cpu to opt in");
  }
  std::error_code unreadable;
  if (!std::filesystem::is_regular_file(config.dflash_draft_path, unreadable) ||
      !std::ifstream(config.dflash_draft_path).good()) {
    return refuse_dflash(
        "dflash: draft: cannot read " + config.dflash_draft_path);
  }
  try {
    auto executor = ptn::create_native_dflash_executor(
        {.target = std::move(target),
         .draft_path = config.dflash_draft_path,
         .speculative =
             {.n_draft = config.dflash_n_draft,
              .max_verify_rows = config.dflash_max_verify_rows,
              .log_stats = config.dflash_stats,
              // Through stderr, as the worker's refusals, in every build.
              .on_stats =
                  [](const std::string& line) {
                    std::fprintf(stderr, "%s\n", line.c_str());
                  }},
         .on_initialized =
             [](const ptn::DFlashConstantSharing& sharing) {
               std::fprintf(
                   stderr,
                   "Muse Glimmer native: dflash: the draft shares %zu/%zu "
                   "constants (%.1f MB as its own copies)\n",
                   sharing.shared,
                   sharing.paired,
                   static_cast<double>(sharing.own_bytes) / 1e6);
             },
         // The runner reports only that initialization failed.
         .on_initialize_failed =
             [](const std::string& reason) {
               std::fprintf(
                   stderr,
                   "Muse Glimmer native: dflash: initialization failed: %s\n",
                   reason.c_str());
             }});
    std::fprintf(
        stderr,
        "Muse Glimmer native: %s drafts %d tokens a step",
        executor->algorithm().c_str(),
        executor->n_draft());
    if (config.dflash_max_verify_rows > 0) {
      std::fprintf(
          stderr,
          ", within %d verify rows a step",
          config.dflash_max_verify_rows);
    }
    std::fprintf(stderr, "\n");
    return executor;
  } catch (const ptn::NativeDFlashPairingError& error) {
    return refuse_dflash(error.what());
  } catch (const std::exception& error) {
    return refuse_dflash(std::string("dflash: ") + error.what());
  }
}

// Image prompts run through the base's token_embedding and text_decoder, so
// a base must declare both in its llm annotations and hold both methods.
void check_multimodal_base(
    const ptn::Package& package,
    const ptn::Program& program) {
  std::optional<ptn::Annotations> annotations;
  try {
    annotations.emplace(package, "llm", ptn::kLlmAnnotationsVersion);
  } catch (const std::runtime_error& error) {
    throw std::invalid_argument(
        std::string("base PTN's llm annotations, which image prompts need, "
                    "cannot be read: ") +
        error.what());
  }
  const auto names = program.method_names();
  for (const char* method :
       {kForwardMethod, kTokenEmbeddingMethod, kTextModelMethod}) {
    if (!annotations->has_method(method) ||
        std::ranges::find(names, method) == names.end()) {
      throw std::invalid_argument(
          "base PTN does not declare forward, token_embedding and "
          "text_decoder, which image prompts run; export it with "
          "export_hf_llm.py --embeddings_methods on");
    }
  }
}

// Needs an off-graph package with selected logits. A separately paired image
// encoder or a speculative draft is optional.
runtime::Result<MuseGlimmerBackend> create_native_backend(
    const MuseGlimmerBackendConfig& config) {
  if (!config.use_dflash &&
      (config.dflash_n_draft != 0 || !config.dflash_draft_path.empty() ||
       config.dflash_on_cpu || config.dflash_max_verify_rows != 0 ||
       config.dflash_stats)) {
    return refuse_dflash(
        "--dflash_n_draft, --dflash_draft, --dflash_on_cpu, "
        "--dflash_max_verify_rows and --dflash_stats require --dflash");
  }
  if (config.dflash_max_verify_rows < 0) {
    return refuse_dflash("--dflash_max_verify_rows must be nonnegative");
  }
  if (!(config.native_kv_dtype == "auto" || config.native_kv_dtype == "fp32" ||
        config.native_kv_dtype == "fp16")) {
    return refuse_dflash("--native_kv_dtype must be auto, fp32 or fp16");
  }
  // The cache API is experimental.
  // NOLINTNEXTLINE(facebook-hte-Deprecated,clang-diagnostic-deprecated-declarations)
  if (config.kv_storage == cache::KVStorage::Q4_GS32_ZPF16) {
    return refuse_dflash(
        "--kv_storage must be fp32 (unquantized: F16 on a GPU and FP32 on the "
        "CPU by default, per --native_kv_dtype) or q4_1 on native");
  }
  ptn::GgmlEngineOptions options;
  try {
    ptn::set_ggml_device(options, config.native_device);
    options.backend_dir = native_backend_dir(config.native_backend_dir);
  } catch (const std::exception& error) {
    return refuse_dflash(
        std::string("--native_device/--backend_dir: ") + error.what());
  }
  if (config.native_cpu_threads < 0) {
    return refuse_dflash("--native_cpu_threads must be nonnegative");
  }
  if (!config.data_path.empty() || !config.pos_embed_path.empty()) {
    return refuse_dflash(
        "the .ptn holds the weights; omit --data_path "
        "and --pos_embed_path");
  }
  std::shared_ptr<NativeVisionBridge> vision;
  // A package without the method the executor serves, such as a draft, is
  // refused by name in every build.
  // Quantized storage covers the full-attention layers; windowed layers keep
  // kv_dtype. The cache API is experimental.
  // NOLINTBEGIN(facebook-hte-Deprecated,clang-diagnostic-deprecated-declarations)
  std::vector<cache::KVStorage> layer_storage;
  try {
    const ptn::Package package = ptn::Package::load(config.model_path);
    const ptn::ByteSpan bytes = package.program_bytes();
    const ptn::Program program = ptn::Program::load(bytes.data(), bytes.size());
    const ptn::Method& method = program.get_method("forward");
    if (config.kv_storage.value_or(cache::KVStorage::FP32) !=
        cache::KVStorage::FP32) {
      const auto geometry = ptn::offgraph_cache_geometry(method, package);
      if (!geometry) {
        return refuse_dflash(
            std::string("--kv_storage=") +
            cache::kv_storage_traits(*config.kv_storage)->name + ": " +
            config.model_path + " attends no off-graph KV cache to store it");
      }
      layer_storage =
          cache::full_attention_storage(*geometry, *config.kv_storage);
    }
    if (!config.native_vision_path.empty()) {
      check_multimodal_base(package, program);
      vision = NativeVisionBridge::create(
          config.native_vision_path,
          static_cast<size_t>(config.max_vision_patches));
      const std::string cap = config.max_vision_patches
          ? ", --max_vision_patches=" +
              std::to_string(config.max_vision_patches) + " and "
          : " and ";
      std::fprintf(
          stderr,
          "Muse Glimmer native: vision encodes up to %zu patches an image, "
          "the least of the vision PTN's bound%s%zu\n",
          vision->max_patches(),
          cap.c_str(),
          kNativeDenseMaskMaxPatches);
    }
  } catch (const std::exception& error) {
    if (config.native_vision_path.empty()) {
      return refuse_dflash(config.model_path + ": " + error.what());
    }
    return refuse_dflash(
        config.model_path + " + " + config.native_vision_path + ": " +
        error.what());
  }
  if (config.kv_quant_impl == cache::KVQuantImpl::Emulated &&
      std::ranges::find(layer_storage, cache::KVStorage::Q4_1) !=
          layer_storage.end()) {
    return refuse_dflash(
        "--kv_quant_impl=emulated: the native worker offers Q4_1 KV packed "
        "only");
  }
  if (!layer_storage.empty()) {
    const auto quantized = std::count(
        layer_storage.begin(), layer_storage.end(), *config.kv_storage);
    std::fprintf(
        stderr,
        "Muse Glimmer native: %s KV on %zd of %zu layers (full attention)\n",
        cache::kv_storage_traits(*config.kv_storage)->name,
        static_cast<ssize_t>(quantized),
        layer_storage.size());
  }
  // NOLINTEND(facebook-hte-Deprecated,clang-diagnostic-deprecated-declarations)
  ptn::register_ggml_cache_builders();
  std::optional<ptn::ScalarType> kv_dtype;
  if (config.native_kv_dtype != "auto") {
    kv_dtype = config.native_kv_dtype == "fp16" ? ptn::ScalarType::Half
                                                : ptn::ScalarType::Float;
  }
  options.dequantize_weight_only_for_testing =
      config.native_dequantize_weight_only_for_testing;
  ptn::NativeExecutorConfig target{
      .model_path = config.model_path,
      .make_host =
          [options] {
            try {
              return ptn::GgmlEngineHost::create(options);
            } catch (const std::exception& error) {
              std::fprintf(stderr, "Muse Glimmer native: %s\n", error.what());
              throw;
            }
          },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = config.max_sessions,
      .max_session_tokens = config.max_session_tokens,
      .kv_dtype = kv_dtype,
      .execution_policy =
          {.cpu_threads = config.native_cpu_threads,
           .f32_attention_kv_for_testing =
               config.native_f32_attention_kv_for_testing},
      .layer_storage = std::move(layer_storage),
      .kv_quant_impl = config.kv_quant_impl,
      .offgraph_initial_capacity = config.offgraph_initial_capacity};
  if (vision) {
    target.prepared_prefill = vision->provider(target.execution_policy);
    target.prepare_decoder_embeddings = true;
  }
  std::unique_ptr<batching::Executor> executor;
  int32_t vocab = 0;
  batching::Position session_tokens = 0;
  size_t step_tokens = 0;
  if (config.use_dflash) {
    ET_ASSIGN_OR_RETURN(
        dflash,
        create_native_dflash(config, std::move(target), options.device));
    if (vision) {
      vision->set_decoder([spec = dflash.get()] { return spec->target(); });
    }
    vocab = dflash->vocab_size();
    session_tokens = dflash->max_session_tokens();
    step_tokens = dflash->preferred_batch_tokens();
    executor = std::move(dflash);
  } else {
    ET_ASSIGN_OR_RETURN(plain, ptn::NativeExecutor::create(std::move(target)));
    if (vision) {
      vision->set_decoder([decoder = plain.get()] { return decoder; });
    }
    vocab = plain->vocab_size();
    session_tokens = plain->max_session_tokens();
    step_tokens = plain->preferred_batch_tokens();
    executor = std::move(plain);
  }
  if (vocab <= 200092 || config.bos_id >= static_cast<uint64_t>(vocab)) {
    return refuse_dflash(
        "vocabulary " + std::to_string(vocab) +
            " cannot hold its special tokens",
        runtime::Error::InvalidProgram);
  }
  if (session_tokens <= 1) {
    return refuse_dflash("sessions need room for a prompt and prediction");
  }
  MuseGlimmerPreparationSpec spec{
      aten::ScalarType::Float,
      vision ? static_cast<int32_t>(vision->hidden_width()) : 0,
      session_tokens,
      static_cast<int32_t>(step_tokens),
      vocab,
      static_cast<bool>(vision),
      vision ? static_cast<int64_t>(vision->max_patches()) /
              (vision->merge() * vision->merge())
             : 0,
      config.image_limits,
      config.bos_id};
  if (vision) {
    spec.prepare_native_image =
        [weak = std::weak_ptr<NativeVisionBridge>(vision)](
            // The callback uses the ET_EXPERIMENTAL batching types.
            // @lint-ignore CLANGTIDY facebook-hte-Deprecated
            // @lint-ignore CLANGTIDY clang-diagnostic-deprecated-declarations
            std::vector<batching::Token> tokens,
            MuseGlimmerPlacedImage image) {
          const auto bridge = weak.lock();
          return bridge
              ? bridge->prepare(std::move(tokens), std::move(image))
              // @lint-ignore CLANGTIDY facebook-hte-Deprecated
              // @lint-ignore CLANGTIDY clang-diagnostic-deprecated-declarations
              : batching::PreparedInputPtr{};
        };
  }
  return MuseGlimmerBackend{
      std::move(executor),
      std::make_shared<const MuseGlimmerPreparationSpec>(std::move(spec))};
}

} // namespace
#endif

MuseGlimmerDeviceReport muse_glimmer_native_device_report(
    const std::string& backend_dir) {
#if defined(EXECUTORCH_BUILD_NATIVE)
  const auto report = ptn::ggml_backend_report(native_backend_dir(backend_dir));
  MuseGlimmerDeviceReport result{ptn::ggml_backend_report_json(report)};
  for (const auto& device : report.devices) {
    result.has_cpu |= device.type == ptn::GgmlDeviceType::Cpu;
  }
  return result;
#else
  (void)backend_dir;
  throw std::runtime_error("this build has no native backend");
#endif
}

runtime::Result<MuseGlimmerBackend> create_muse_glimmer_backend(
    const MuseGlimmerBackendConfig& config) {
  ET_CHECK_OR_RETURN_ERROR(
      config.max_vision_patches == 0 || config.max_vision_patches >= 4,
      InvalidArgument,
      "Muse Glimmer: max_vision_patches must be 0 (the model's limit) or at "
      "least 4");
  ET_CHECK_OR_RETURN_ERROR(
      config.enable_vision || config.backend == "cuda" ||
          config.backend == "mlx",
      InvalidArgument,
      "Muse Glimmer: turning images off requires the cuda or mlx backend");
#if defined(EXECUTORCH_BUILD_MLX)
  if (config.backend == "mlx") {
    return MuseGlimmerMLXExecutor::create(config);
  }
#endif
#if defined(EXECUTORCH_BUILD_NATIVE)
  if (config.backend == "native") {
    return create_native_backend(config);
  }
#endif
#if defined(EXECUTORCH_BUILD_CUDA)
  if (config.backend == "cuda") {
    namespace cb = ::executorch::backends::cuda::batching;
    ET_CHECK_OR_RETURN_ERROR(
        config.max_session_tokens != 1,
        InvalidArgument,
        "Muse Glimmer CUDA: a session needs room for a prompt and prediction");
    ET_CHECK_OR_RETURN_ERROR(
        config.use_dflash || config.dflash_n_draft == 0,
        InvalidArgument,
        "Muse Glimmer CUDA: dflash_n_draft requires DFlash");
    if (config.use_dflash) {
      return MuseGlimmerCudaDFlashExecutor::create(config);
    }
    cb::CudaExecutorConfig executor_config;
    executor_config.model_path = config.model_path;
    if (!config.data_path.empty()) {
      executor_config.data_files.push_back(config.data_path);
    }
    executor_config.max_sessions = config.max_sessions;
    executor_config.max_session_tokens = config.max_session_tokens;
    executor_config.kv_storage = config.kv_storage;
    executor_config.kv_quant_impl = config.kv_quant_impl;
    executor_config.kv_column_compaction_delay =
        config.kv_column_compaction_delay;
    ET_ASSIGN_OR_RETURN(executor, cb::CudaExecutor::create(executor_config));
    const auto vocab = executor->vocab_size();
    const auto session_tokens = executor->max_session_tokens();
    ET_CHECK_OR_RETURN_ERROR(
        vocab > 200092 && config.bos_id < static_cast<uint64_t>(vocab),
        InvalidProgram,
        "Muse Glimmer CUDA: vocabulary %d cannot hold its special tokens",
        vocab);
    ET_CHECK_OR_RETURN_ERROR(
        session_tokens > 1,
        InvalidArgument,
        "Muse Glimmer CUDA: sessions need room for a prompt and prediction");
    ET_ASSIGN_OR_RETURN(
        spec, make_cuda_preparation(*executor, config, session_tokens));
    return MuseGlimmerBackend{std::move(executor), std::move(spec)};
  }
#endif
  return runtime::Error::NotSupported;
}
} // namespace executorch::extension::llm

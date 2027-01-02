/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/runners/batching_bootstrap.h>
#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#ifdef EXECUTORCH_BUILD_NATIVE
#include <executorch/runtime/platform/runtime.h>
#endif
#ifdef EXECUTORCH_BUILD_LLGUIDANCE
#include <executorch/examples/models/muse-glimmer/runtime/atem/atem_provider.h>
#endif
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <algorithm>
#include <chrono>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

DEFINE_string(pte, "", "Muse Glimmer off-graph program");
DEFINE_bool(
    dflash,
    false,
    "Enable DFlash with an off-graph DFlash program, or on the native backend "
    "with --dflash_draft");
DEFINE_int32(
    dflash_n_draft,
    0,
    "DFlash proposals a step; zero uses the most the draft makes (its block "
    "size minus one)");
DEFINE_string(
    dflash_draft,
    "",
    "Native backend: the DFlash or DFlash2 draft .ptn exported for --pte; "
    "required with --dflash. CUDA and MLX programs carry their own draft");
DEFINE_bool(
    dflash_on_cpu,
    false,
    "Native backend: allow --dflash on the CPU device, where drafting can be "
    "slower than decoding alone");
DEFINE_int32(
    dflash_max_verify_rows,
    0,
    "Native backend: rows every DFlash session of a step verifies together, "
    "each drafting at most its share less one; zero: no limit");
DEFINE_bool(
    dflash_stats,
    false,
    "Native backend, diagnostic only: for each DFlash generation that "
    "produces output, print its draft tokens proposed and accepted, its "
    "verify steps and the running totals to stderr, at the session's next "
    "generation or close");
DEFINE_string(tokenizer, "", "Matching Hugging Face tokenizer JSON");
DEFINE_string(data_path, "", "Optional external weights file");
DEFINE_string(pos_embed_path, "", "Optional vision positional table path");
#if defined(EXECUTORCH_BUILD_CUDA)
DEFINE_string(backend, "cuda", "Executor backend");
#elif defined(EXECUTORCH_BUILD_MLX)
DEFINE_string(backend, "mlx", "Executor backend");
#else
DEFINE_string(backend, "native", "Executor backend");
#endif
DEFINE_string(
    native_device,
    "cpu",
    "Native ggml device: cpu, gpu[:index], or a backend selector such as "
    "cuda:0 or rocm:0");
DEFINE_string(
    native_kv_dtype,
    "auto",
    "Native backend KV cache: auto (fp16 on a GPU, fp32 on the CPU), fp32 or "
    "fp16. An explicit fp32 on a GPU stores F32, which flash attention reads "
    "as F16: twice the memory, the same output");
DEFINE_string(
    kv_storage,
    "",
    "CUDA, MLX and native: the off-graph KV storage of the full-attention "
    "layers, fp32 (unquantized), q4_gs32_zpf16, q4_1 or nvfp4 (CUDA only; "
    "the windowed layers stay unquantized); empty takes the program's on CUDA "
    "and unquantized on MLX and native. A CUDA program fixes its storage when "
    "it is exported, so other storage is refused. Native takes fp32 "
    "(unquantized) or q4_1; its unquantized layers and the DFlash draft store "
    "--native_kv_dtype");
DEFINE_string(
    kv_quant_impl,
    "auto",
    "CUDA, MLX and native: how quantized KV layers are stored, auto "
    "(compressed) or emulated (rounded, stored as floats); the CUDA cache "
    "stores them packed and refuses emulated for them, and the native worker "
    "offers Q4_1 packed only, refusing emulated when a layer stores Q4_1");
DEFINE_int32(
    native_cpu_threads,
    0,
    "Native backend ggml CPU threads; 0 keeps ggml's default");
DEFINE_bool(
    native_dequantize_weight_only_for_testing,
    false,
    "Native backend, testing only: load weight-only quantized weights as F32 "
    "and run their matmuls without activation quantization");
DEFINE_bool(
    native_f32_attention_kv_for_testing,
    false,
    "Native backend, testing only: require F32 off-graph attention inputs "
    "(ggml CPU with an FP32 cache)");
DEFINE_string(
    backend_dir,
    "",
    "Native backend: directory a ggml built to load its backends at runtime "
    "loads them from; empty uses this executable's directory");
DEFINE_bool(
    native_list_devices,
    false,
    "Native backend: print ggml's devices, and why any backend has none, as "
    "one JSON line, then exit; the status is nonzero without a CPU device");
DEFINE_int32(max_sessions, 4, "Maximum logical sessions");
DEFINE_int64(
    kv_column_compaction_delay_ms,
    executorch::extension::llm::cache::kDefaultColumnCompactionDelay.count(),
    "CUDA column compaction quiet interval; -1 disables, 0 allows the next idle check");
DEFINE_int32(
    max_session_tokens,
    0,
    "Context cap; zero uses model metadata (CUDA: the cell pool shared evenly)");
DEFINE_int32(max_decode_sequences, 4, "Maximum decodes in a batch");
DEFINE_int32(max_inflight_requests, 4, "Maximum admitted requests");
DEFINE_int32(
    prefix_cache_entries,
    0,
    "Text/image prefix snapshots; zero disables");
DEFINE_int32(
    prefix_checkpoint_interval,
    0,
    "Periodic checkpoint interval in tokens; 0 disables periodic capture.");
DEFINE_int32(
    prefix_capture_slots,
    0,
    "Transient capture rows; 0: size automatically from session/request limits");
DEFINE_string(
    prefix_checkpoint_prompt_end,
    "initial",
    "Prompt ends to capture, best effort: initial (requests that create a session) or every (every request)");
DEFINE_uint64(max_image_bytes, 20 * 1024 * 1024, "Maximum encoded image bytes");
DEFINE_uint64(
    max_input_frame_bytes,
    32 * 1024 * 1024,
    "Maximum input JSONL frame bytes");
DEFINE_int32(
    max_vision_patches,
    0,
    "Vision patch cap, at most the artifact's limit; 0 uses that limit");
DEFINE_int64(
    max_image_pixels,
    16 * 1024 * 1024,
    "Maximum decoded image pixels");
DEFINE_int64(
    max_video_pixels,
    executorch::extension::llm::kMaxMuseGlimmerVideoPixels,
    "Maximum combined resized media pixels when a prompt contains video");
DEFINE_string(native_vision_ptn, "", "Native image encoder PTN (optional).");
DEFINE_uint64(bos_id, 200000, "BOS token ID");
DEFINE_uint64(eos_id, 200001, "Additional EOS token ID (never eom)");

namespace executorch::extension::llm {
namespace detail {
std::optional<std::chrono::milliseconds>
kv_column_compaction_delay_from_flags() {
  const auto delay = FLAGS_kv_column_compaction_delay_ms;
  if (delay < -1) {
    throw std::invalid_argument(
        "--kv_column_compaction_delay_ms must be -1 or nonnegative");
  }
  return delay == -1 ? std::nullopt
                     : std::make_optional(std::chrono::milliseconds{delay});
}
} // namespace detail

std::unique_ptr<MuseGlimmerBatchingRuntime>
create_muse_glimmer_batching_runtime(
    std::optional<int> offgraph_initial_capacity,
    bool reject_truncated_completion,
    bool enable_atem_grammar) {
#ifndef EXECUTORCH_BUILD_LLGUIDANCE
  if (enable_atem_grammar)
    throw std::invalid_argument(
        "--enable_atem_grammar requires EXECUTORCH_BUILD_LLGUIDANCE");
#endif
#ifdef EXECUTORCH_BUILD_NATIVE
  executorch::runtime::runtime_init();
#endif
  if (FLAGS_backend != "native") {
    for (const char* flag :
         {"native_device",
          "native_kv_dtype",
          "native_vision_ptn",
          "native_cpu_threads",
          "native_dequantize_weight_only_for_testing",
          "native_f32_attention_kv_for_testing",
          "backend_dir",
          "dflash_draft",
          "dflash_on_cpu",
          "dflash_max_verify_rows",
          "dflash_stats"}) {
      if (!gflags::GetCommandLineFlagInfoOrDie(flag).is_default) {
        throw std::invalid_argument(
            std::string("--") + flag + " requires --backend=native");
      }
    }
  }
  if (FLAGS_backend != "cuda" &&
      !gflags::GetCommandLineFlagInfoOrDie("kv_column_compaction_delay_ms")
           .is_default) {
    throw std::invalid_argument(
        "--kv_column_compaction_delay_ms requires --backend=cuda");
  }
  const auto column_compaction_delay =
      detail::kv_column_compaction_delay_from_flags();
  const bool every_prompt_end = FLAGS_prefix_checkpoint_prompt_end == "every";
  if (!every_prompt_end && FLAGS_prefix_checkpoint_prompt_end != "initial") {
    throw std::invalid_argument(
        "--prefix_checkpoint_prompt_end must be initial or every");
  }
  if (every_prompt_end && FLAGS_prefix_checkpoint_interval) {
    throw std::invalid_argument(
        "--prefix_checkpoint_prompt_end=every cannot be combined with "
        "--prefix_checkpoint_interval");
  }
  if (every_prompt_end && FLAGS_prefix_cache_entries <= 0) {
    throw std::invalid_argument(
        "--prefix_checkpoint_prompt_end=every requires "
        "--prefix_cache_entries > 0");
  }
  if (FLAGS_max_vision_patches != 0 && FLAGS_max_vision_patches < 4) {
    throw std::invalid_argument(
        "--max_vision_patches must be 0 (the model's limit) or at least 4");
  }
  std::optional<cache::KVStorage> kv_storage;
  for (const cache::KVStorage storage :
       {cache::KVStorage::FP32,
        cache::KVStorage::Q4_GS32_ZPF16,
        cache::KVStorage::Q4_1,
        cache::KVStorage::NVFP4}) {
    if (FLAGS_kv_storage == cache::kv_storage_traits(storage)->name) {
      kv_storage = storage;
    }
  }
  if (!kv_storage && !FLAGS_kv_storage.empty()) {
    throw std::invalid_argument(
        "--kv_storage must be fp32, q4_gs32_zpf16, q4_1 or nvfp4");
  }
  if (FLAGS_kv_quant_impl != "auto" && FLAGS_kv_quant_impl != "emulated") {
    throw std::invalid_argument("--kv_quant_impl must be auto or emulated");
  }
  if ((kv_storage || FLAGS_kv_quant_impl != "auto") &&
      FLAGS_backend != "cuda" && FLAGS_backend != "mlx" &&
      FLAGS_backend != "native") {
    throw std::invalid_argument(
        "--kv_storage and --kv_quant_impl require --backend=cuda, mlx or "
        "native");
  }
  if (FLAGS_pte.empty() || FLAGS_tokenizer.empty() || FLAGS_max_sessions <= 0 ||
      FLAGS_max_inflight_requests <= 0 || FLAGS_max_decode_sequences <= 0 ||
      FLAGS_prefix_cache_entries < 0 || FLAGS_max_image_bytes == 0 ||
      FLAGS_prefix_checkpoint_interval < 0 || FLAGS_prefix_capture_slots < 0 ||
      (FLAGS_prefix_checkpoint_interval > 0 &&
       FLAGS_prefix_cache_entries == 0) ||
      FLAGS_max_image_bytes > 20 * 1024 * 1024 ||
      FLAGS_max_input_frame_bytes == 0 ||
      FLAGS_max_input_frame_bytes > 32 * 1024 * 1024 ||
      FLAGS_max_image_pixels <= 0 ||
      FLAGS_max_image_pixels > 16 * 1024 * 1024 ||
      FLAGS_max_video_pixels <= 0 ||
      FLAGS_max_video_pixels > kMaxMuseGlimmerVideoPixels) {
    throw std::invalid_argument(
        "required model/tokenizer or bounded batching limits are invalid");
  }
  serving::ServingRuntimeConfig serving;
  serving.max_sessions = FLAGS_max_sessions;
  serving.max_requests = FLAGS_max_inflight_requests;
  serving.reject_truncated_completion = reject_truncated_completion;
  serving.max_pending_operations = FLAGS_max_inflight_requests;
  serving.prefix_cache_capacity = FLAGS_prefix_cache_entries;
  serving.max_prefix_captures = FLAGS_prefix_capture_slots;
  serving.prefix_checkpoint_interval = FLAGS_prefix_checkpoint_interval;
  serving.prefix_checkpoint_prompt_end = every_prompt_end
      ? serving::PromptEndCapture::Every
      : serving::PromptEndCapture::Initial;
  const int64_t physical = static_cast<int64_t>(FLAGS_max_sessions) +
      FLAGS_prefix_cache_entries +
      static_cast<int64_t>(serving.resolved_prefix_captures());
  if (physical > std::numeric_limits<int>::max())
    throw std::invalid_argument("too many physical sessions");
  auto result = std::make_unique<MuseGlimmerBatchingRuntime>();
  result->tokenizer = std::make_unique<tokenizers::HFTokenizer>();
  if (result->tokenizer->load(FLAGS_tokenizer) != tokenizers::Error::Ok) {
    throw std::runtime_error("could not load Hugging Face tokenizer");
  }
  auto check_special_token = [&](const char* name, batching::Token expected) {
    auto token_id = result->tokenizer->piece_to_id(name);
    if (!token_id.ok() || *token_id != expected) {
      throw std::runtime_error(
          std::string("tokenizer must map ") + name + " to " +
          std::to_string(expected));
    }
  };
  check_special_token("<|patch|>", kMuseGlimmerImagePatchTokenId);
  MuseGlimmerBackendConfig backend;
  backend.backend = FLAGS_backend;
  backend.model_path = FLAGS_pte;
  backend.data_path = FLAGS_data_path;
  backend.pos_embed_path = FLAGS_pos_embed_path;
  backend.max_sessions = static_cast<int>(physical);
  backend.max_session_tokens = FLAGS_max_session_tokens;
  backend.max_vision_patches = FLAGS_max_vision_patches;
  backend.image_limits.max_encoded_bytes = FLAGS_max_image_bytes;
  backend.image_limits.max_image_pixels = FLAGS_max_image_pixels;
  backend.image_limits.max_video_pixels = FLAGS_max_video_pixels;
  backend.bos_id = FLAGS_bos_id;
  backend.use_dflash = FLAGS_dflash;
  backend.dflash_n_draft = FLAGS_dflash_n_draft;
  backend.dflash_draft_path = FLAGS_dflash_draft;
  backend.dflash_on_cpu = FLAGS_dflash_on_cpu;
  backend.dflash_max_verify_rows = FLAGS_dflash_max_verify_rows;
  backend.dflash_stats = FLAGS_dflash_stats;
  backend.native_device = FLAGS_native_device;
  backend.native_kv_dtype = FLAGS_native_kv_dtype;
  backend.native_vision_path = FLAGS_native_vision_ptn;
  backend.kv_storage = kv_storage;
  backend.kv_quant_impl = FLAGS_kv_quant_impl == "emulated"
      ? cache::KVQuantImpl::Emulated
      : cache::KVQuantImpl::Auto;
  backend.native_cpu_threads = FLAGS_native_cpu_threads;
  backend.native_dequantize_weight_only_for_testing =
      FLAGS_native_dequantize_weight_only_for_testing;
  backend.native_f32_attention_kv_for_testing =
      FLAGS_native_f32_attention_kv_for_testing;
  backend.native_backend_dir = FLAGS_backend_dir;
  backend.offgraph_initial_capacity = offgraph_initial_capacity;
  backend.kv_column_compaction_delay = column_compaction_delay;
  auto created = create_muse_glimmer_backend(backend);
  if (!created.ok())
    throw std::runtime_error(
        "could not create batching Muse Glimmer executor: error " +
        std::to_string(static_cast<int>(created.error())));
  result->backend = std::move(*created);
  if (result->backend.preparation->has_vision) {
    for (const auto& [name, expected] :
         std::initializer_list<std::pair<const char*, batching::Token>>{
             {"<|patch|>", result->backend.preparation->patch_id},
             {"<|image_start|>", result->backend.preparation->image_start_id},
             {"<|image_end|>", result->backend.preparation->image_end_id},
         }) {
      check_special_token(name, expected);
    }
  }
  if (result->backend.preparation->has_video) {
    serving.prepare_in_background = [](const serving::PromptInput& input) {
      return std::any_of(
          input.segments.begin(),
          input.segments.end(),
          [](const auto& segment) {
            return segment.try_get_raw_video() != nullptr;
          });
    };
    check_special_token("<|vid_start|>", kMuseGlimmerVideoStartTokenId);
    check_special_token("<|vid_end|>", kMuseGlimmerVideoEndTokenId);
    check_special_token(
        "<|vid_frame_separator|>", kMuseGlimmerVideoFrameSepTokenId);
    check_special_token("<|video|>", kMuseGlimmerVideoPatchTokenId);
  }
  const size_t width = result->backend.executor->preferred_batch_tokens();
  // A width-one artifact still works: the core physically splits the batch.
  const size_t budget =
      std::max(width, static_cast<size_t>(FLAGS_max_decode_sequences) + 1);
  const size_t decodes = FLAGS_max_decode_sequences;
  auto scheduler =
      batching::DecodeFirstScheduler::create(budget, decodes, budget - decodes);
  if (!scheduler)
    throw std::runtime_error("invalid scheduler limits");
  serving.max_context_length = result->backend.preparation->max_context_length;
  serving.default_stop_tokens = {FLAGS_eos_id};
  for (const char* name : {"<|eot|>", "<|end_of_text|>"}) {
    auto encoded = result->tokenizer->encode(name, 0, 0);
    if (!encoded.ok() || encoded->size() != 1)
      throw std::runtime_error("missing Muse Glimmer EOS token");
    serving.default_stop_tokens.push_back((*encoded)[0]);
  }
  auto eom = result->tokenizer->encode("<|eom|>", 0, 0);
  if (eom.ok() && eom->size() == 1) {
    serving.default_stop_tokens.erase(
        std::remove(
            serving.default_stop_tokens.begin(),
            serving.default_stop_tokens.end(),
            (*eom)[0]),
        serving.default_stop_tokens.end());
  }
  if (enable_atem_grammar &&
      !result->backend.executor->supports_token_constraints()) {
    throw std::invalid_argument(
        "selected executor does not support token constraints");
  }
#ifdef EXECUTORCH_BUILD_LLGUIDANCE
  if (enable_atem_grammar) {
    result->constraint_provider = muse_glimmer::atem::make_provider(
        FLAGS_tokenizer,
        result->backend.preparation->vocab_size,
        serving.default_stop_tokens);
  }
#endif
  result->runtime = std::make_unique<serving::ServingRuntime>(
      *result->backend.executor,
      std::move(scheduler),
      *result->tokenizer,
      serving,
      [spec = result->backend.preparation,
       encode_mutex = serving.prepare_in_background
           ? std::make_shared<std::mutex>()
           : nullptr](
          const serving::PromptPreparationContext& context,
          serving::PromptInput input) {
        return prepare_muse_glimmer_input(
            context, std::move(input), spec, encode_mutex.get());
      });
  return result;
}
} // namespace executorch::extension::llm

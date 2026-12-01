/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/runners/batching_bootstrap.h>
#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

DEFINE_string(pte, "", "Muse Glimmer off-graph program");
DEFINE_bool(dflash, false, "Enable DFlash with an off-graph DFlash program");
DEFINE_int32(dflash_n_draft, 0, "DFlash proposals; zero uses exported maximum");
DEFINE_string(tokenizer, "", "Matching Hugging Face tokenizer JSON");
DEFINE_string(data_path, "", "Optional external weights file");
DEFINE_string(pos_embed_path, "", "Optional vision positional table path");
#if defined(EXECUTORCH_BUILD_CUDA)
DEFINE_string(backend, "cuda", "Executor backend");
#else
DEFINE_string(backend, "mlx", "Executor backend");
#endif
DEFINE_int32(max_sessions, 4, "Maximum logical sessions");
DEFINE_int64(
    kv_column_compaction_delay_ms,
    500,
    "CUDA quiet interval before idle KV maintenance: batched-sequence column "
    "compaction, or unmapping a paged cache's idle pages; -1 disables, 0 "
    "allows the next idle check");
DEFINE_int32(
    kv_rollback_margin,
    -1,
    "CUDA paged programs (not MLX): ring positions a "
    "sliding-window sequence keeps below its window when a step ends, so a "
    "rewind or prefix clone up to this far behind the length the step ended "
    "at succeeds unless an earlier step already released them (a rewind does "
    "not pull that boundary back, except one to 0; a clone inherits it); "
    "further back is a safe cache miss. -1 uses the margin the program was "
    "exported with (--kv-rollback-margin, default 64). The program's ring "
    "pool must hold it; with --dflash it must hold a draft block");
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
    4096,
    "Vision patch cap, further limited by artifact");
DEFINE_int64(
    max_image_pixels,
    16 * 1024 * 1024,
    "Maximum decoded image pixels");
DEFINE_uint64(bos_id, 200000, "BOS token ID");
DEFINE_uint64(eos_id, 200001, "Additional EOS token ID (never eom)");

namespace executorch::extension::llm {
std::unique_ptr<MuseGlimmerBatchingRuntime>
create_muse_glimmer_batching_runtime() {
  if (FLAGS_kv_column_compaction_delay_ms < -1) {
    throw std::invalid_argument(
        "--kv_column_compaction_delay_ms must be -1 or nonnegative");
  }
  const std::optional<int> kv_rollback_margin =
      kv_rollback_margin_from_flag(FLAGS_kv_rollback_margin);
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
      FLAGS_max_image_pixels > 16 * 1024 * 1024) {
    throw std::invalid_argument(
        "required model/tokenizer or bounded batching limits are invalid");
  }
  serving::ServingRuntimeConfig serving;
  serving.max_sessions = FLAGS_max_sessions;
  serving.max_requests = FLAGS_max_inflight_requests;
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
  auto patch = result->tokenizer->encode("<|patch|>", 0, 0);
  if (!patch.ok() || patch->size() != 1 || (*patch)[0] != 200092) {
    throw std::runtime_error("tokenizer must map <|patch|> to 200092");
  }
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
  backend.bos_id = FLAGS_bos_id;
  backend.use_dflash = FLAGS_dflash;
  backend.dflash_n_draft = FLAGS_dflash_n_draft;
  backend.kv_column_compaction_delay = FLAGS_kv_column_compaction_delay_ms == -1
      ? std::nullopt
      : std::make_optional(
            std::chrono::milliseconds{FLAGS_kv_column_compaction_delay_ms});
  backend.kv_rollback_margin = kv_rollback_margin;
  auto created = create_muse_glimmer_backend(backend);
  if (!created.ok()) {
    throw std::runtime_error(backend_creation_error(backend, created.error()));
  }
  result->backend = std::move(*created);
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
  result->runtime = std::make_unique<serving::ServingRuntime>(
      *result->backend.executor,
      std::move(scheduler),
      *result->tokenizer,
      serving,
      [spec = result->backend.preparation](
          const serving::PromptPreparationContext& context,
          serving::PromptInput input) {
        return prepare_muse_glimmer_input(context, std::move(input), spec);
      });
  return result;
}
} // namespace executorch::extension::llm

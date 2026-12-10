/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 * @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
 */

// A simple llama2 runner that includes preprocessing and post processing logic.
// The module takes in a string as input and emits a string as output.

#include <executorch/extension/llm/runner/io_manager/io_manager.h>
#include <executorch/extension/llm/runner/multimodal_input.h>
#include <executorch/extension/llm/runner/text_llm_runner.h>
#include <executorch/extension/llm/runner/util.h>
#include <executorch/runtime/platform/runtime.h>
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <pytorch/tokenizers/llama2c_tokenizer.h>
#include <pytorch/tokenizers/sentencepiece.h>
#include <pytorch/tokenizers/tiktoken.h>

namespace executorch::extension::llm {

using ::executorch::extension::Module;
using ::executorch::runtime::Error;
using ::executorch::runtime::Result;

namespace {
// Marks a prefill() or generate() call as running until it returns, so stop()
// knows whether there is anything to stop. Created after the call's
// reset_stop(): the release store orders that reset before any stop() that
// sees the flag set.
class RunningScope {
 public:
  explicit RunningScope(std::atomic<bool>& running) : running_(running) {
    running_.store(true, std::memory_order_release);
  }
  ~RunningScope() {
    running_.store(false, std::memory_order_relaxed);
  }
  RunningScope(const RunningScope&) = delete;
  RunningScope& operator=(const RunningScope&) = delete;

 private:
  std::atomic<bool>& running_;
};
} // namespace

TextLLMRunner::TextLLMRunner(
    std::unordered_map<std::string, int64_t> metadata,
    std::unique_ptr<::tokenizers::Tokenizer> tokenizer,
    std::unique_ptr<::executorch::extension::Module> module,
    std::unique_ptr<TextDecoderRunner> text_decoder_runner,
    std::unique_ptr<TextPrefiller> text_prefiller,
    std::unique_ptr<IOManager> io_manager,
    std::unique_ptr<TextTokenGenerator> text_token_generator,
    std::unique_ptr<Stats> stats,
    float temperature,
    std::unique_ptr<TextDecoderRunner> decode_text_decoder_runner)
    : tokenizer_(std::move(tokenizer)),
      metadata_(std::move(metadata)),
      is_ring_only_(
          metadata_.count(kIsRingOnly)
              ? metadata_.at(kIsRingOnly) != 0
              : metadata_.at(kMaxSeqLen) < metadata_.at(kMaxContextLen)),
      module_(std::move(module)),
      text_decoder_runner_(std::move(text_decoder_runner)),
      decode_text_decoder_runner_(std::move(decode_text_decoder_runner)),
      text_prefiller_(std::move(text_prefiller)),
      io_manager_(std::move(io_manager)),
      text_token_generator_(std::move(text_token_generator)),
      stats_(std::move(stats)),
      temperature_(temperature),
      pos_(0) {
  if (!metadata_.count(kIsRingOnly)) {
    ET_LOG(
        Info,
        "Metadata %s absent; inferring ring-only = %d from "
        "max_seq_len < max_context_len for this runner load",
        kIsRingOnly,
        is_ring_only_);
  }
}

bool TextLLMRunner::is_loaded() const {
  return text_prefiller_->is_loaded() && text_token_generator_->is_loaded();
}

Error TextLLMRunner::load() {
  if (is_loaded()) {
    return Error::Ok;
  }
  ET_CHECK_OK_OR_RETURN_ERROR(text_prefiller_->load());
  ET_CHECK_OK_OR_RETURN_ERROR(io_manager_->load());
  ET_CHECK_OK_OR_RETURN_ERROR(text_token_generator_->load());
  return Error::Ok;
}

// Don't print with the same priority during warmup
#define RUNNER_ET_LOG(warmup, format, ...) \
  if (warmup) {                            \
    ET_LOG(Debug, format, __VA_ARGS__);    \
  } else {                                 \
    ET_LOG(Info, format, __VA_ARGS__);     \
  }

Error TextLLMRunner::generate(
    const std::string& prompt,
    const GenerationConfig& config,
    std::function<void(const std::string&)> token_callback,
    std::function<void(const Stats&)> stats_callback) {
  // A stop() from here on, including during prefill, ends this generation.
  // When this generate() continues an earlier prefill() call, a stop() made
  // since that prefill started still applies, so it is kept.
  if (!prefill_next_token_.has_value()) {
    text_token_generator_->reset_stop();
  }
  RunningScope running(running_);

  if (!is_loaded()) {
    stats_->model_load_start_ms = time_in_ms();
    ET_CHECK_OK_OR_RETURN_ERROR(load());
    stats_->model_load_end_ms = time_in_ms();
  }

  if (config.warming) {
    ET_LOG(Info, "Doing a warmup run...");
  }

  RUNNER_ET_LOG(
      config.warming,
      "RSS after loading model: %f MiB (0 if unsupported)",
      get_rss_bytes() / 1024.0 / 1024.0);

  // Wrap the token_callback with print function
  std::function<void(const std::string&)> wrapped_callback =
      [token_callback, config](const std::string& piece) {
        if (!config.warming) {
          llm::safe_printf(piece.c_str());
          fflush(stdout);
        }
        if (token_callback) {
          token_callback(piece);
        }
      };

  // First token time only measures the time it takes to encode the prompt and
  // return a response token.

  stats_->inference_start_ms = time_in_ms();
  stats_->model_execution_start_ms = 0;
  stats_->model_execution_end_ms = 0;

  const int64_t max_context_len = metadata_.at(kMaxContextLen);

  uint64_t cur_token = 0;
  int num_prompt_tokens = 0;
  std::vector<uint64_t> prompt_tokens;

  if (!prompt.empty()) {
    ::tokenizers::Result<std::vector<uint64_t>> encode_res = tokenizer_->encode(
        prompt, /*bos=*/config.num_bos, /*eos=*/config.num_eos);

    if (!encode_res.ok()) {
      ET_LOG(
          Error,
          "Failed to encode prompt %s. Tokenizers error code %d",
          prompt.c_str(),
          static_cast<uint32_t>(encode_res.error()));
      return Error::InvalidArgument;
    }

    // encode the (string) prompt into tokens sequence
    prompt_tokens = encode_res.get();
    num_prompt_tokens = prompt_tokens.size();

    ET_CHECK_OR_RETURN_ERROR(
        num_prompt_tokens >= 1,
        InvalidArgument,
        "Expected at least 1 prompt token");
    // Note: We intentionally do NOT enforce num_prompt_tokens <= max_seq_len
    // here. TextPrefiller::prefill() supports chunked prefill: when
    // num_prompt_tokens > max_seq_len it splits the prompt into max_seq_len
    // chunks and prefills them sequentially. Models that were exported with
    // max_seq_len < max_context_len (e.g. a 1024 prefill chunk over a 4096 KV
    // cache) rely on this behavior.
    // Only ring-only caches recycle all occupied positions. Hybrid models
    // retain full-attention caches whose capacity includes prior turns.
    if (!is_ring_only_) {
      ET_CHECK_OR_RETURN_ERROR(
          pos_ + num_prompt_tokens < max_context_len,
          InvalidArgument,
          "pos_ %" PRId64 " + num_prompt_tokens %d >= max_context_len %" PRId64
          ", Max seq length exceeded - please increase max seq len value in "
          "your export script",
          pos_,
          num_prompt_tokens,
          max_context_len);
    } else {
      ET_CHECK_OR_RETURN_ERROR(
          num_prompt_tokens < max_context_len,
          InvalidArgument,
          "num_prompt_tokens %d >= max_context_len %" PRId64
          ", Prompt exceeds KV cache capacity - please reduce prompt size or "
          "increase max_context_len in your export script",
          num_prompt_tokens,
          max_context_len);
    }

    // print prompts
    if (config.echo) {
      wrapped_callback(prompt);
    }

    // Prefill first
    // Here feed all tokens to the model and get the next predicted token
    // after the prompt. After that we will enter generate loop.
    auto prefill_res = text_prefiller_->prefill(prompt_tokens, pos_);
    ET_CHECK_OK_OR_RETURN_ERROR(prefill_res.error());
    cur_token = prefill_res.get();
    prefill_next_token_.reset();
  } else {
    // Empty prompt: consume token from a prior prefill() call
    ET_CHECK_OR_RETURN_ERROR(
        prefill_next_token_.has_value(),
        InvalidState,
        "Empty prompt requires a prior prefill() call");
    cur_token = prefill_next_token_.value();
    prefill_next_token_.reset();
  }

  // Only ring-only caches recycle space occupied by prior tokens.
  const int64_t effective_pos = is_ring_only_ ? 0 : pos_;
  int max_new_tokens =
      config.resolve_max_new_tokens(max_context_len, effective_pos);

  ET_LOG(
      Info,
      "Max new tokens resolved: %d, given pos_ %" PRId64
      ", num_prompt_tokens %d, max_context_len %" PRId64,
      max_new_tokens,
      pos_,
      num_prompt_tokens,
      max_context_len);
  ET_CHECK_OR_RETURN_ERROR(
      max_new_tokens > 0,
      InvalidArgument,
      "Max new tokens %d is less than or equal to 0",
      max_new_tokens);

  stats_->first_token_ms = time_in_ms();
  stats_->prompt_eval_end_ms = time_in_ms();

  // print the first token from prefill. No prev_token so use cur_token for it.
  auto decode_result = tokenizer_->decode(cur_token, cur_token);
  if (!decode_result.ok()) {
    ET_LOG(
        Error,
        "Tokenizers error code %d",
        static_cast<uint32_t>(decode_result.error()));
    return ::executorch::runtime::Error::InvalidArgument;
  }
  wrapped_callback(std::move(*decode_result));
  RUNNER_ET_LOG(
      config.warming,
      "RSS after prompt prefill: %f MiB (0 if unsupported)",
      get_rss_bytes() / 1024.0 / 1024.0);

  // start the main loop
  prompt_tokens.push_back(cur_token);

  // Set ignore_eos based on config
  text_token_generator_->set_ignore_eos(config.ignore_eos);

  // Use the configuration's temperature
  float resolved_temp =
      temperature_ == -1.0f ? config.temperature : temperature_;

  // Generate max_new_tokens - 1 because prefill already generated 1 token.
  auto generate_result = text_token_generator_->generate(
      prompt_tokens,
      pos_,
      max_new_tokens - 1,
      resolved_temp,
      wrapped_callback,
      /*clear_pending_stop=*/false);

  if (!generate_result.ok()) {
    return generate_result.error();
  }
  int64_t num_generated_tokens = generate_result.get();

  pos_ += num_generated_tokens;

  stats_->inference_end_ms = time_in_ms();
  if (!config.warming) {
    printf("\n");
  }
  RUNNER_ET_LOG(
      config.warming,
      "RSS after finishing text generation: %f MiB (0 if unsupported)",
      get_rss_bytes() / 1024.0 / 1024.0);

  if (num_generated_tokens == max_new_tokens - 1) {
    RUNNER_ET_LOG(config.warming, "Max new tokens %i reached!", max_new_tokens);
  }

  stats_->num_prompt_tokens =
      prompt.empty() ? static_cast<int64_t>(pos_) : num_prompt_tokens;
  stats_->num_generated_tokens = num_generated_tokens;

  if (config.warming) {
    ET_LOG(Info, "Warmup run finished!");
  } else {
    // Do not print report during warmup
    print_report(*stats_);
  }
  if (stats_callback) {
    stats_callback(*stats_);
  }

  return Error::Ok;
}

Result<uint64_t> TextLLMRunner::prefill(
    const std::vector<MultimodalInput>& inputs,
    int32_t num_bos,
    int32_t num_eos) {
  // A prefill() that starts a new turn clears an earlier stop(); one that
  // adds to a pending prefill keeps it, so the generate() that follows stops.
  if (!prefill_next_token_.has_value()) {
    text_token_generator_->reset_stop();
  }
  RunningScope running(running_);

  if (!is_loaded()) {
    ET_CHECK_OK_OR_RETURN_ERROR(load());
  }

  for (const auto& input : inputs) {
    if (input.is_text()) {
      auto encode_res = tokenizer_->encode(
          input.get_text(), /*bos=*/num_bos, /*eos=*/num_eos);
      ET_CHECK_TK_OK_OR_RETURN_ERROR(
          encode_res.error(),
          "Failed to encode prompt %s",
          input.get_text().c_str());
      std::vector<uint64_t> tokens = encode_res.get();
      auto prefill_res = text_prefiller_->prefill(tokens, pos_);
      ET_CHECK_OK_OR_RETURN_ERROR(prefill_res.error());
      prefill_next_token_ = prefill_res.get();
      num_bos = 0;
      num_eos = 0;
    }
    // Skip non-text inputs — text-only runner
  }

  if (!prefill_next_token_.has_value()) {
    return Error::InvalidArgument;
  }
  return prefill_next_token_.value();
}

Result<uint64_t> TextLLMRunner::prefill(
    const std::string& prompt,
    int32_t num_bos,
    int32_t num_eos) {
  std::vector<MultimodalInput> inputs;
  inputs.emplace_back(MultimodalInput(prompt));
  return prefill(inputs, num_bos, num_eos);
}

Result<uint64_t> TextLLMRunner::prefill(
    const std::string& prompt,
    const GenerationConfig& config) {
  return prefill(prompt, config.num_bos, config.num_eos);
}

Error TextLLMRunner::warmup(const std::string& prompt, int32_t max_new_tokens) {
  // Create a GenerationConfig for warmup
  GenerationConfig config;
  config.echo = false;
  config.max_new_tokens = max_new_tokens;
  config.warming = true;

  // Call generate with the warmup config
  Error err = generate(prompt, config);

  // Reset stats after warmup, not resetting the std::unique_ptr!
  reset();
  return err;
}

void TextLLMRunner::stop() {
  // Also covers a lazy load() inside prefill() or generate().
  if (running_.load(std::memory_order_acquire)) {
    text_token_generator_->stop();
  }
}

void TextLLMRunner::reset() {
  stats_->reset();
  pos_ = 0;
  prefill_next_token_.reset();
}

} // namespace executorch::extension::llm

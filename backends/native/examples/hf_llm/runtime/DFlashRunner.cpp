// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/examples/hf_llm/runtime/DFlashRunner.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <executorch/backends/native/examples/hf_llm/runtime/LlmRunnerUtils.h>
#include <executorch/backends/native/llm/dflash/DFlashDraft.h>
#include <executorch/backends/native/runtime/Annotations.h>
#include <executorch/backends/native/runtime/OffGraphCache.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/runtime/backend/options.h>
#include <gflags/gflags.h>

DEFINE_string(
    draft,
    "",
    "Path to a DFlash or DFlash2 draft .ptn; required unless --target_only.");
DEFINE_string(
    verify_draft_samples,
    "",
    "Replay this sample set of the draft package, each call from an empty "
    "cache, comparing its candidates and scores; exits 1 on mismatch. Sets "
    "--exact_topk_for_testing, so a tied row picks eager's first maximum.");
DEFINE_int32(
    draft_kv_capacity,
    4096,
    "Cells of the draft's off-graph cache, shared by its sequences.");
DEFINE_string(
    draft_kv_dtype,
    "auto",
    "Draft cache storage: auto, fp32 or fp16; auto takes the engine's.");
DEFINE_string(
    target,
    "",
    "Path to the target .ptn: an export with an off-graph KV cache; to pair "
    "with a draft, also with selected logits and llm annotations naming the "
    "values the draft taps and the tensors it imports, which a draft that "
    "imports them needs even to verify its samples.");
DEFINE_bool(
    share_target_constants,
    true,
    "Each constant the draft imports from the target (token_embd.weight, "
    "output.weight) uses the target's loaded storage, which the engine must "
    "lend; false loads it again from the target's package.");
DEFINE_bool(
    require_shared_constants,
    false,
    "Fail unless the draft imports constants for the target to lend and "
    "every one is shared.");
DEFINE_string(
    tap_handoff,
    "auto",
    "auto: the draft reads the target's taps from a rows buffer the target "
    "writes on the engine's device, where the engine has rows buffers and "
    "takes the taps' binding; host: copy them through host memory. A device "
    "without the row ops fails at the target's first call instead.");
DEFINE_string(target_method, "forward", "The target method to run.");
DEFINE_string(
    target_kv_dtype,
    "auto",
    "Target cache storage: auto, fp32 or fp16; auto takes the engine's.");
DEFINE_int32(
    max_seq_length,
    2048,
    "Prompt plus generated tokens, the target cache's capacity.");
DEFINE_string(
    prompt_tokens,
    "",
    "Comma-separated prompt token IDs, BOS included if the model wants one.");
DEFINE_int32(
    max_new_tokens,
    32,
    "Maximum generated token count, at least 0; 0 generates none.");
DEFINE_string(eos_ids, "", "Comma-separated EOS token IDs; empty for none.");
DEFINE_int32(
    draft_proposals,
    0,
    "Draft tokens proposed per step, 1 to the block size - 1; 0 takes the "
    "most. The draft always runs its whole trained block.");
DEFINE_bool(
    print_margins,
    false,
    "Print each generated token's margin, its logit minus the runner-up's; "
    "diagnostic only.");
DEFINE_bool(
    target_only,
    false,
    "Decode greedily with the target alone, one token per call, to compare "
    "tokens and speed with speculative decoding.");

namespace ptn {
namespace {

std::string shape_string(const std::vector<int64_t>& sizes) {
  std::string out = "[";
  for (size_t i = 0; i < sizes.size(); ++i) {
    out += (i == 0 ? "" : ", ") + std::to_string(sizes[i]);
  }
  return out + "]";
}

// The rows of a tap output of `sizes` whose rows are `width` values: the
// product of its leading dims, or -1 when its last dim is not `width`, a dim
// is negative or the product overflows.
int64_t tap_rows(const std::vector<int64_t>& sizes, int64_t width) {
  if (sizes.empty() || sizes.back() != width) {
    return -1;
  }
  int64_t rows = 1;
  for (size_t d = 0; d + 1 < sizes.size(); ++d) {
    if (sizes[d] < 0 ||
        (sizes[d] > 0 &&
         rows > std::numeric_limits<int64_t>::max() / sizes[d])) {
      return -1;
    }
    rows *= sizes[d];
  }
  return rows;
}

namespace cache = executorch::extension::llm::cache;

using Clock = std::chrono::steady_clock;

// get_logits_to_keep_mode's value for selected logits.
constexpr const char* kLogitsToKeepModeKey = "get_logits_to_keep_mode";
constexpr int64_t kSelectedLogits = 2;
// The target's outputs: its logits, then its taps.
constexpr size_t kFirstTap = 1;

// kv_cache_in_half, naming `flag` when `value` is none of its choices.
bool kv_half(const char* flag, const std::string& value, bool default_half) {
  if (value != "auto" && value != "fp32" && value != "fp16") {
    throw std::invalid_argument(
        std::string(flag) + " must be auto, fp32 or fp16");
  }
  return kv_cache_in_half(value, default_half);
}

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

size_t argmax(const float* row, int64_t n) {
  return static_cast<size_t>(std::max_element(row, row + n) - row);
}

// The top logit minus the runner-up.
double margin(const float* row, int64_t n) {
  float first = -std::numeric_limits<float>::infinity();
  float second = first;
  for (int64_t i = 0; i < n; ++i) {
    if (row[i] > first) {
      second = first;
      first = row[i];
    } else if (row[i] > second) {
      second = row[i];
    }
  }
  return static_cast<double>(first) - static_cast<double>(second);
}

// The target package on one engine, over its single-sequence off-graph cache.
class Target {
 public:
  Target(EngineHost& host, const char* cache_backend_id, bool half_default)
      : package_{std::make_shared<const Package>(Package::load(FLAGS_target))} {
    const ByteSpan bytes = package_->program_bytes();
    program_ = std::make_shared<const Program>(
        Program::load(bytes.data(), bytes.size()));
    const Method& method = program_->get_method(FLAGS_target_method);
    const std::optional<cache::CacheGeometry> geometry =
        offgraph_cache_geometry(method, *package_);
    if (!geometry) {
      throw std::runtime_error(
          "the target attends no off-graph cache; export it with one");
    }
    max_chunk_ = max_step_tokens(method);
    cache::CacheConfig cfg;
    cfg.capacity = FLAGS_max_seq_length;
    cfg.kv_dtype = static_cast<int>(
        kv_half("--target_kv_dtype", FLAGS_target_kv_dtype, half_default)
            ? ScalarType::Half
            : ScalarType::Float);
    cfg.max_write = max_chunk_;
    auto built = cache::CacheFactory::global().build(
        cache_backend_id, cache::kind::kSingle, *geometry, cfg);
    if (!built.ok()) {
      throw std::runtime_error("failed to build the target's KV cache");
    }
    kv_ = built.get();
    control_ = kv_->as<cache::SequenceControl>();
    guard_ = std::make_unique<cache::InstallGuard>(kv_);
    executorch::runtime::BackendOptions<1> options;
    const char* key = nullptr;
    if (control_ == nullptr ||
        guard_->set_option(options) != executorch::runtime::Error::Ok ||
        options.get_option(cache::kCacheKeyOption, key) !=
            executorch::runtime::Error::Ok) {
      throw std::runtime_error("failed to publish the target's KV cache");
    }
    context_ = host.create_context_with_options(
        program_,
        package_,
        EngineContextOptions{{cache::kCacheKeyOption, key}});
  }

  // The values the target's llm annotations name `names` in its method.
  // Throws when the target cannot pair with a draft: without selected logits,
  // or without llm annotations naming each of them as a value.
  std::vector<std::string> annotated_values(
      const std::vector<std::string>& names) const {
    if (package_->metadata_int(kLogitsToKeepModeKey) != kSelectedLogits) {
      throw std::runtime_error(
          "the target pairs with no draft: it returns no selected logits");
    }
    const Method& method = program_->get_method(FLAGS_target_method);
    std::vector<std::string> values;
    try {
      const Annotations annotations(*package_, "llm", kLlmAnnotationsVersion);
      for (const std::string& name : names) {
        const AnnotatedValue value = annotations.resolve(method, name);
        if (!value.data_key.empty()) {
          throw std::runtime_error(name + " names a weight");
        }
        values.push_back(method.graph.value(value.value_id).name);
      }
    } catch (const std::runtime_error& error) {
      throw std::runtime_error(
          std::string("the target pairs with no draft: ") + error.what());
    }
    return values;
  }

  // The target as the base a draft imports constants from.
  ImportBase import_base() const {
    return {package_, program_, FLAGS_target_method};
  }

  // Compiles the method alone, or with `taps` as extra outputs.
  void compile(const std::vector<std::string>& taps) {
    if (taps.empty()) {
      executable_ = context_->compile(FLAGS_target_method);
    } else {
      MethodRewrite rewrite;
      rewrite.taps = taps;
      PreparedExecutable prepared =
          context_->prepare(FLAGS_target_method, rewrite);
      executable_ = std::move(prepared.executable);
    }
    // A third input selects the rows whose logits to return; without one,
    // the method returns its last token's.
    selected_ = executable_->num_inputs() == 3;
    if ((!selected_ && executable_->num_inputs() != 2) ||
        executable_->num_outputs() != 1 + taps.size()) {
      throw std::runtime_error(
          "the target method must take tokens, positions and optionally the "
          "rows whose logits to return, and return the logits");
    }
    tap_count_ = taps.size();
    // Before any resize, output sizes are the serialized upper bounds.
    if (!taps.empty()) {
      const std::vector<int64_t> tap_sizes =
          executable_->output_sizes(kFirstTap);
      if (tap_sizes.empty()) {
        throw std::runtime_error("the target's taps must be tensors of rows");
      }
      if (tap_sizes.back() < 1) {
        throw std::runtime_error("the target's taps must have a nonzero width");
      }
      tap_width_ = tap_sizes.back();
    }
  }

  EngineContext& context() {
    return *context_;
  }
  EngineExecutable& executable() {
    return *executable_;
  }
  size_t tap_count() const {
    return tap_count_;
  }
  int64_t tap_width() const {
    return tap_width_;
  }
  // The tokens of the latest call, each with a row of every tap.
  int64_t call_rows() const {
    return call_rows_;
  }

  int64_t max_chunk() const {
    return max_chunk_;
  }
  int64_t vocab() const {
    return vocab_;
  }
  int capacity() const {
    return control_->capacity();
  }
  void rewind(int position) {
    if (!control_->rewind(position)) {
      throw std::runtime_error("failed to rewind the target's KV cache");
    }
  }

  // Runs `tokens` from `start`, leaving the logits of `rows` in `logits`
  // ([rows, vocab]); the taps stay with the executable.
  void run(
      const std::vector<int64_t>& tokens,
      int64_t start,
      const std::vector<int64_t>& rows,
      std::vector<float>& logits) {
    const auto n = static_cast<int64_t>(tokens.size());
    std::vector<int64_t> positions(static_cast<size_t>(n));
    std::iota(positions.begin(), positions.end(), start);
    executable_->resize_input(0, {1, n});
    executable_->set_input(0, tokens.data(), tokens.size(), kLong);
    executable_->resize_input(1, {n});
    executable_->set_input(1, positions.data(), positions.size(), kLong);
    if (selected_) {
      executable_->resize_input(2, {static_cast<int64_t>(rows.size())});
      executable_->set_input(2, rows.data(), rows.size(), kLong);
    } else if (rows != std::vector<int64_t>{n - 1}) {
      throw std::logic_error(
          "a target without selected logits returns only its last token's");
    }
    call_rows_ = 0;
    executable_->execute();
    for (size_t t = 0; t < tap_count_; ++t) {
      const std::vector<int64_t> sizes =
          executable_->output_sizes(kFirstTap + t);
      if (tap_rows(sizes, tap_width_) != n) {
        throw std::runtime_error(
            "the target's tap " + std::to_string(t) + " returned " +
            shape_string(sizes) + " for a call of " + std::to_string(n) +
            " tokens, not a row of " + std::to_string(tap_width_) +
            " for each");
      }
    }
    call_rows_ = n;
    const std::vector<int64_t> logit_sizes = executable_->output_sizes(0);
    if (logit_sizes.empty()) {
      throw std::runtime_error("the target's logits must be rows");
    }
    vocab_ = logit_sizes.back();
    if (selected_) {
      logits.resize(rows.size() * static_cast<size_t>(vocab_));
      executable_->get_output(0, logits.data(), logits.size(), kFloat);
      return;
    }
    const auto numel = static_cast<size_t>(std::accumulate(
        logit_sizes.begin(),
        logit_sizes.end(),
        int64_t{1},
        std::multiplies<>()));
    if (vocab_ < 1 || numel < static_cast<size_t>(vocab_)) {
      throw std::runtime_error("the target's logits must be rows");
    }
    logits.resize(numel);
    executable_->get_output(0, logits.data(), logits.size(), kFloat);
    logits.erase(logits.begin(), logits.end() - vocab_);
  }

 private:
  std::shared_ptr<const Package> package_;
  std::shared_ptr<const Program> program_;
  std::shared_ptr<cache::Cache> kv_;
  cache::SequenceControl* control_ = nullptr;
  std::unique_ptr<cache::InstallGuard> guard_;
  std::unique_ptr<EngineContext> context_;
  std::unique_ptr<EngineExecutable> executable_;
  int max_chunk_ = 0;
  int64_t vocab_ = 0;
  size_t tap_count_ = 0;
  int64_t tap_width_ = 0;
  int64_t call_rows_ = 0;
  bool selected_ = true;
};

// The target's taps of its latest call as the draft's context rows: in a
// rows buffer the target writes on the engine's device, each tap in its
// columns of a row, or copied through host memory, where the engine has no
// rows buffers or --tap_handoff=host asks for it.
class Taps {
 public:
  Taps(EngineHost& host, Target& target, int64_t rows) : target_{target} {
    const int64_t width =
        target.tap_width() * static_cast<int64_t>(target.tap_count());
    if (FLAGS_tap_handoff != "host") {
      if (FLAGS_tap_handoff != "auto") {
        throw std::invalid_argument("--tap_handoff must be auto or host");
      }
      size_t bound = 0;
      try {
        rows_ = host.create_rows_buffer(kFloat, rows, width);
        for (; bound < target.tap_count(); ++bound) {
          target.executable().write_output_rows(
              kFirstTap + bound,
              rows_,
              0,
              static_cast<int64_t>(bound) * target.tap_width());
        }
      } catch (const std::runtime_error&) {
        copy_through_host(bound);
      } catch (const std::invalid_argument&) {
        copy_through_host(bound);
      }
    }
    if (on_device()) {
      capacity_rows_ = rows;
    } else {
      host_.reserve(static_cast<size_t>(rows * width));
      capacity_rows_ =
          static_cast<int64_t>(host_.capacity()) / std::max<int64_t>(width, 1);
    }
  }

  bool on_device() const {
    return rows_ != nullptr;
  }
  // The rows the buffer of either handoff was allocated for.
  int64_t capacity_rows() const {
    return capacity_rows_;
  }
  std::shared_ptr<const RowsBuffer> rows() const {
    return rows_;
  }

  // Reads the latest call's taps into host memory, unless they are on the
  // device already.
  void collect() {
    if (on_device()) {
      return;
    }
    const int64_t tap_width = target_.tap_width();
    const auto taps = static_cast<int64_t>(target_.tap_count());
    const int64_t count = target_.call_rows();
    std::vector<float> tap(static_cast<size_t>(count * tap_width));
    host_.resize(static_cast<size_t>(count * tap_width * taps));
    for (int64_t t = 0; t < taps; ++t) {
      if (tap_rows(
              target_.executable().output_sizes(kFirstTap + t), tap_width) !=
          count) {
        throw std::runtime_error(
            "the target's tap " + std::to_string(t) + " holds other than the " +
            std::to_string(count) + " rows of its latest call");
      }
      target_.executable().get_output(
          kFirstTap + t, tap.data(), tap.size(), kFloat);
      for (int64_t row = 0; row < count; ++row) {
        std::copy_n(
            tap.data() + row * tap_width,
            tap_width,
            host_.data() + (row * taps + t) * tap_width);
      }
    }
  }

  // An owner whose context is rows [first, first + count) of the latest call.
  DFlashDraft::Owner
  owner(int32_t seq, int64_t first, int64_t count, uint64_t anchor) const {
    const int64_t width =
        target_.tap_width() * static_cast<int64_t>(target_.tap_count());
    const int64_t latest = target_.call_rows();
    if (first < 0 || count < 0 || first > latest || count > latest - first) {
      throw std::out_of_range(
          "context rows [" + std::to_string(first) + ", " +
          std::to_string(first + count) + ") are outside the target's latest " +
          std::to_string(latest) + " rows");
    }
    return {
        .seq = seq,
        .context = on_device() ? nullptr : host_.data() + first * width,
        .context_count = count,
        .anchor = anchor,
        .context_row = first};
  }

 private:
  // Unbinds the first `bound` taps from the rows buffer, which is dropped.
  void copy_through_host(size_t bound) {
    for (size_t t = 0; t < bound; ++t) {
      target_.executable().write_output_rows(kFirstTap + t, nullptr, 0, 0);
    }
    rows_ = nullptr;
  }

  Target& target_;
  std::shared_ptr<RowsBuffer> rows_;
  std::vector<float> host_;
  int64_t capacity_rows_ = 0;
};

struct Stats {
  // Each generated token's margin.
  std::vector<double> margins;
  double prompt_ms = 0.0;
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  size_t steps = 0;
  size_t accepted = 0;
  // Calls of the target alone in speculative decoding, without a draft step:
  // where the draft cannot hold the context, or the target cannot verify a
  // whole draft.
  size_t alone = 0;
  double alone_ms = 0.0;
};

// Runs `prompt` through the target in chunks and returns its first token.
// After each chunk, `on_chunk` gets the chunk's token count and whether it is
// the last.
uint64_t prefill(
    Target& target,
    const std::vector<int64_t>& prompt,
    const std::function<void(int64_t, bool)>& on_chunk,
    Stats& stats) {
  std::vector<float> logits;
  for (size_t offset = 0; offset < prompt.size();
       offset += static_cast<size_t>(target.max_chunk())) {
    const size_t end = std::min(
        prompt.size(), offset + static_cast<size_t>(target.max_chunk()));
    const std::vector<int64_t> chunk(
        prompt.begin() + static_cast<std::ptrdiff_t>(offset),
        prompt.begin() + static_cast<std::ptrdiff_t>(end));
    target.run(
        chunk,
        static_cast<int64_t>(offset),
        {static_cast<int64_t>(chunk.size()) - 1},
        logits);
    if (on_chunk) {
      on_chunk(static_cast<int64_t>(chunk.size()), end == prompt.size());
    }
  }
  stats.margins.push_back(margin(logits.data(), target.vocab()));
  return argmax(logits.data(), target.vocab());
}

std::vector<uint64_t> decode_target_only(
    Target& target,
    const std::vector<int64_t>& prompt,
    const std::unordered_set<uint64_t>& eos,
    Stats& stats) {
  const Clock::time_point start = Clock::now();
  std::vector<uint64_t> out = {prefill(target, prompt, nullptr, stats)};
  stats.prompt_ms = elapsed_ms(start);
  if (FLAGS_max_new_tokens == 0) {
    return {};
  }
  std::vector<float> logits;
  auto position = static_cast<int64_t>(prompt.size());
  const Clock::time_point decode = Clock::now();
  while (out.size() < static_cast<size_t>(FLAGS_max_new_tokens) &&
         !eos.contains(out.back()) && position < target.capacity()) {
    target.run({static_cast<int64_t>(out.back())}, position++, {0}, logits);
    out.push_back(argmax(logits.data(), target.vocab()));
    stats.margins.push_back(margin(logits.data(), target.vocab()));
    ++stats.steps;
  }
  stats.verify_ms = elapsed_ms(decode);
  return out;
}

// The proposals a verify checks: --draft_proposals, or a block less one for
// 0. A verify writes the anchor and every proposal in one target call, which
// the target's widest call, the write window of its cache, must hold.
int64_t checked_proposals(const DFlashDraft& draft, const Target& target) {
  const int64_t block = draft.block_size();
  const int64_t proposals =
      FLAGS_draft_proposals > 0 ? FLAGS_draft_proposals : block - 1;
  if (FLAGS_draft_proposals < 0 || proposals >= block) {
    throw std::invalid_argument(
        "--draft_proposals must be 0 to the draft's block size - 1, for a "
        "block of " +
        std::to_string(block));
  }
  if (1 + proposals > target.max_chunk()) {
    throw std::invalid_argument(
        std::to_string(proposals) + " proposals need target calls of " +
        std::to_string(1 + proposals) +
        " tokens; the target's widest call, its cache's write window, is " +
        std::to_string(target.max_chunk()) + ": lower --draft_proposals");
  }
  return proposals;
}

// The most tokens a call of the target makes in this request, each a row of
// every tap: a prefill chunk of the prompt, or a verify.
int64_t request_rows(
    const Target& target,
    const std::vector<int64_t>& prompt,
    int64_t proposals) {
  return std::max<int64_t>(
      std::min<int64_t>(
          static_cast<int64_t>(prompt.size()), target.max_chunk()),
      1 + proposals);
}

std::vector<uint64_t> decode_speculative(
    Target& target,
    Taps& taps,
    DFlashDraft& draft,
    int64_t proposals,
    const std::vector<int64_t>& prompt,
    const std::unordered_set<uint64_t>& eos,
    Stats& stats) {
  const int32_t seq = draft.seq_new();
  // The rows of the target's latest call the draft has yet to read.
  int64_t fresh_first = 0;
  int64_t fresh_rows = 0;
  // Once the draft misses a row of context, it drafts no more.
  bool drafting = true;
  // Feeds the draft rows of a prefill chunk through calls whose proposals
  // are dropped: all of a chunk but the last, and of the last chunk all but
  // the final max_context() rows, which the first draft step reads.
  const auto feed = [&](int64_t rows, bool last) {
    taps.collect();
    int64_t first = 0;
    const int64_t keep = last ? std::min(rows, draft.max_context()) : 0;
    while (drafting && rows - first > keep) {
      const int64_t count = std::min(rows - first - keep, draft.max_context());
      const DFlashDraft::Owner owner =
          taps.owner(seq, first, count, draft.mask_token());
      drafting = draft.can_draft({owner}, 1);
      if (drafting) {
        draft.step({owner}, 1, taps.rows());
      }
      first += count;
    }
    fresh_first = first;
    fresh_rows = rows - first;
  };
  const Clock::time_point start = Clock::now();
  std::vector<uint64_t> out = {prefill(target, prompt, feed, stats)};
  stats.prompt_ms = elapsed_ms(start);
  if (FLAGS_max_new_tokens == 0) {
    return {};
  }
  auto position = static_cast<int64_t>(prompt.size());
  const auto limit = static_cast<size_t>(FLAGS_max_new_tokens);
  std::vector<float> logits;
  const auto done = [&] {
    return out.size() >= limit || eos.contains(out.back());
  };
  while (!done()) {
    const uint64_t anchor = out.back();
    // Once drafting stops, the target's latest call holds no rows to read.
    drafting = drafting &&
        draft.can_draft(
            {taps.owner(seq, fresh_first, fresh_rows, anchor)},
            static_cast<int>(proposals));
    if (!drafting || position + 1 + proposals > target.capacity()) {
      // The draft cannot hold the context, or there is no room to verify a
      // whole draft: the target goes on alone.
      if (position >= target.capacity()) {
        break;
      }
      const Clock::time_point call = Clock::now();
      target.run({static_cast<int64_t>(anchor)}, position++, {0}, logits);
      out.push_back(argmax(logits.data(), target.vocab()));
      stats.margins.push_back(margin(logits.data(), target.vocab()));
      stats.alone_ms += elapsed_ms(call);
      ++stats.alone;
      drafting = false;
      continue;
    }
    Clock::time_point phase = Clock::now();
    const DFlashDraft::Proposal proposal =
        draft
            .step(
                {taps.owner(seq, fresh_first, fresh_rows, anchor)},
                static_cast<int>(proposals),
                taps.rows())
            .front();
    const std::vector<int64_t> path = proposal.greedy_path();
    stats.draft_ms += elapsed_ms(phase);

    phase = Clock::now();
    std::vector<int64_t> tokens = {static_cast<int64_t>(anchor)};
    tokens.insert(tokens.end(), path.begin(), path.end());
    std::vector<int64_t> verify_rows(tokens.size());
    std::iota(verify_rows.begin(), verify_rows.end(), 0);
    target.run(tokens, position, verify_rows, logits);
    // Row i holds the target's token after tokens[0, i].
    std::vector<int64_t> choices;
    choices.reserve(tokens.size());
    for (size_t row = 0; row < tokens.size(); ++row) {
      choices.push_back(static_cast<int64_t>(argmax(
          logits.data() + row * static_cast<size_t>(target.vocab()),
          target.vocab())));
    }
    const size_t accepted = greedy_accepts(path, choices);
    // Keep the anchor and the accepted tokens; drop the rejected ones.
    const auto kept = static_cast<int64_t>(accepted) + 1;
    target.rewind(static_cast<int>(position + kept));
    taps.collect();
    fresh_first = 0;
    fresh_rows = kept;
    position += kept;
    stats.verify_ms += elapsed_ms(phase);
    ++stats.steps;
    stats.accepted += accepted;
    const auto row_margin = [&](size_t row) {
      return margin(
          logits.data() + row * static_cast<size_t>(target.vocab()),
          target.vocab());
    };
    for (size_t i = 0; i < accepted && !done(); ++i) {
      out.push_back(static_cast<uint64_t>(path[i]));
      stats.margins.push_back(row_margin(i));
    }
    if (!done()) {
      out.push_back(static_cast<uint64_t>(choices.at(accepted)));
      stats.margins.push_back(row_margin(accepted));
    }
  }
  return out;
}

// Comma-separated token IDs, in order, each digits only as parse_token_ids
// takes them.
std::vector<int64_t> parse_ids(const std::string& text) {
  std::vector<int64_t> ids;
  size_t begin = 0;
  while (begin <= text.size()) {
    const size_t end = std::min(text.find(',', begin), text.size());
    const std::string item = text.substr(begin, end - begin);
    if (item.empty() || !std::isdigit(static_cast<unsigned char>(item[0]))) {
      throw std::invalid_argument("invalid token ID: " + item);
    }
    size_t parsed = 0;
    const long long id = std::stoll(item, &parsed);
    if (parsed != item.size()) {
      throw std::invalid_argument("invalid token ID: " + item);
    }
    ids.push_back(id);
    begin = end + 1;
  }
  return ids;
}

} // namespace

// cppcheck-suppress unusedFunction
int run_dflash(
    const std::function<std::unique_ptr<EngineHost>()>& make_host,
    const char* cache_backend_id,
    bool half_kv_cache) {
  if (FLAGS_draft.empty() && !FLAGS_target_only) {
    std::fprintf(stderr, "error: --draft is required\n");
    return 1;
  }
  try {
    const std::unique_ptr<EngineHost> host = make_host();
    std::printf(
        "engine:    %s on %s\n",
        host->name().c_str(),
        host->device_name().c_str());
    if (FLAGS_max_new_tokens < 0) {
      throw std::invalid_argument("--max_new_tokens must not be negative");
    }
    const bool draft_half =
        kv_half("--draft_kv_dtype", FLAGS_draft_kv_dtype, half_kv_cache);
    if (!FLAGS_verify_draft_samples.empty()) {
      if (FLAGS_draft.empty()) {
        throw std::invalid_argument("--verify_draft_samples needs --draft");
      }
      ImportBase base;
      if (!FLAGS_target.empty()) {
        base.package =
            std::make_shared<const Package>(Package::load(FLAGS_target));
        const ByteSpan bytes = base.package->program_bytes();
        base.program = std::make_shared<const Program>(
            Program::load(bytes.data(), bytes.size()));
        base.method = FLAGS_target_method;
      }
      const std::unique_ptr<DFlashDraft> draft = DFlashDraft::load(
          *host,
          FLAGS_draft,
          cache_backend_id,
          FLAGS_draft_kv_capacity,
          draft_half,
          base);
      const size_t failed =
          draft->verify_samples(FLAGS_verify_draft_samples, stdout);
      return failed == 0 ? 0 : 1;
    }
    if (FLAGS_target.empty() || FLAGS_prompt_tokens.empty()) {
      std::fprintf(
          stderr,
          "error: pass --target and --prompt_tokens, or --verify_draft_samples\n");
      return 1;
    }
    const std::vector<int64_t> prompt = parse_ids(FLAGS_prompt_tokens);
    if (prompt.empty() ||
        static_cast<int>(prompt.size()) >= FLAGS_max_seq_length) {
      throw std::invalid_argument("the prompt must fit --max_seq_length");
    }
    Target target(*host, cache_backend_id, half_kv_cache);
    std::unique_ptr<DFlashDraft> draft;
    std::unique_ptr<Taps> taps;
    int64_t proposals = 0;
    if (!FLAGS_target_only) {
      DFlashTargetRequirements requirements;
      try {
        requirements =
            DFlashDraft::target_requirements(FLAGS_draft, target.import_base());
      } catch (const std::runtime_error& error) {
        throw std::runtime_error(
            std::string("the target pairs with no draft: ") + error.what());
      }
      target.compile(target.annotated_values(requirements.taps));
      const std::vector<ShareCandidate> wanted = FLAGS_share_target_constants
          ? requirements.shared
          : std::vector<ShareCandidate>{};
      if (FLAGS_require_shared_constants && wanted.empty()) {
        throw std::runtime_error(
            "the draft imports no constant to share with the target");
      }
      // An imported constant is the target's own: the target must lend it.
      SharedConstantCandidates candidates{
          .source = nullptr, .keys = wanted, .policy = SharePolicy::kRequired};
      const size_t offered = candidates.keys.size();
      if (!candidates.keys.empty()) {
        std::vector<std::string> keys(candidates.keys.size());
        std::ranges::transform(
            candidates.keys, keys.begin(), &ShareCandidate::source_key);
        candidates.source = target.context().export_constants(keys);
      }
      draft = DFlashDraft::load(
          *host,
          FLAGS_draft,
          cache_backend_id,
          FLAGS_draft_kv_capacity,
          draft_half,
          target.import_base(),
          std::move(candidates));
      const std::vector<std::string> shared_keys =
          draft->shared_constant_keys();
      const auto shared = static_cast<size_t>(
          std::ranges::count_if(wanted, [&](const ShareCandidate& candidate) {
            return std::ranges::find(shared_keys, candidate.local_key) !=
                shared_keys.end();
          }));
      if (FLAGS_require_shared_constants && shared != offered) {
        throw std::runtime_error(
            "the draft shares " + std::to_string(shared) + " of the " +
            std::to_string(offered) + " constants it must share");
      }
      if (target.tap_width() * static_cast<int64_t>(target.tap_count()) !=
          draft->context_width()) {
        throw std::runtime_error(
            "the target taps " + std::to_string(target.tap_count()) + " x " +
            std::to_string(target.tap_width()) +
            " values a token; the draft reads " +
            std::to_string(draft->context_width()));
      }
      proposals = checked_proposals(*draft, target);
      taps = std::make_unique<Taps>(
          *host, target, request_rows(target, prompt, proposals));
      std::printf(
          "draft:     block %lld, top-k %lld, %zu target taps\n",
          static_cast<long long>(draft->block_size()),
          static_cast<long long>(draft->top_k()),
          draft->target_taps().size());
      std::printf(
          "handoff:   %s, %lld rows\n",
          taps->on_device()
              ? "taps in a rows buffer on the engine's device"
              : "taps copied through host memory, not the device path",
          static_cast<long long>(taps->capacity_rows()));
      std::printf(
          "shared:    %zu of %zu candidate draft constants use the target's\n",
          shared,
          offered);
    } else {
      target.compile({});
    }
    const std::unordered_set<uint64_t> eos = FLAGS_eos_ids.empty()
        ? std::unordered_set<uint64_t>{}
        : parse_token_ids(FLAGS_eos_ids);
    Stats stats;
    const std::vector<uint64_t> tokens = FLAGS_target_only
        ? decode_target_only(target, prompt, eos, stats)
        : decode_speculative(
              target, *taps, *draft, proposals, prompt, eos, stats);
    std::printf("tokens:   ");
    for (const uint64_t token : tokens) {
      std::printf(" %llu", static_cast<unsigned long long>(token));
    }
    std::printf("\n");
    if (FLAGS_print_margins) {
      std::printf("margins:  ");
      for (const double m : stats.margins) {
        std::printf(" %.4f", m);
      }
      std::printf("\n");
    }
    const double decode_ms = stats.draft_ms + stats.verify_ms + stats.alone_ms;
    // The first token comes from the prompt.
    const size_t decoded = tokens.empty() ? 0 : tokens.size() - 1;
    const size_t target_calls = stats.steps + stats.alone;
    std::printf(
        "prompt:    %zu tokens in %.3f ms\n", prompt.size(), stats.prompt_ms);
    std::printf(
        "decode:    %zu tokens in %.3f ms (%.2f tokens/s) over %zu target "
        "calls\n",
        decoded,
        decode_ms,
        decode_ms > 0 ? 1000.0 * static_cast<double>(decoded) / decode_ms : 0.0,
        target_calls);
    if (!FLAGS_target_only) {
      std::printf(
          "dflash:    %.2f draft tokens accepted per step (%.2f tokens a "
          "target call), draft %.3f ms, verify %.3f ms\n",
          stats.steps ? static_cast<double>(stats.accepted) /
                  static_cast<double>(stats.steps)
                      : 0.0,
          target_calls
              ? static_cast<double>(decoded) / static_cast<double>(target_calls)
              : 0.0,
          stats.draft_ms,
          stats.verify_ms);
      std::printf(
          "alone:     %zu target calls without a draft step in %.3f ms\n",
          stats.alone,
          stats.alone_ms);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 2;
  }
}

} // namespace ptn

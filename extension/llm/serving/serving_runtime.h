/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <executorch/extension/llm/batching/executor.h>
#include <executorch/extension/llm/batching/prefix_cache.h>
#include <executorch/extension/llm/batching/scheduler.h>
#include <executorch/extension/llm/serving/request_handle.h>
#include <executorch/extension/llm/serving/types.h>
#include <executorch/runtime/platform/compiler.h>

namespace tokenizers {
class Tokenizer;
}

namespace executorch {
namespace extension {
namespace llm {
namespace serving {

// Initial captures the prompt end of each generation that creates its session,
// including every anonymous request but not the first generation after an
// explicit open or reset. Every captures the prompt end of every generation.
enum class ET_EXPERIMENTAL PromptEndCapture { Initial, Every };

// All keeps global LRU eviction with no per-lifecycle limit. Newest keeps at
// most one prompt end per named-session lifecycle. InitialAndNewest keeps at
// most the initial and newest prompt ends per named-session lifecycle.
// Anonymous requests are unaffected, and close/reset starts a new lifecycle
// whose previous entries fall back to global LRU.
enum class ET_EXPERIMENTAL PromptEndRetention {
  All,
  Newest,
  InitialAndNewest,
};

struct ET_EXPERIMENTAL ServingRuntimeConfig {
  std::size_t max_sessions = 1;
  // Decoder-position context bound and reported metadata; 0 means unknown.
  std::size_t max_context_length = 0;
  // Queued, executing, and delivery-fenced lifecycle/generation-start
  // operations, excluding completion callbacks. Must be non-zero.
  std::size_t max_pending_operations = 64;
  // Admission is retained until terminal dispatch, then released before the
  // sink runs. The shared dispatcher may retain one additional retiring
  // request.
  std::size_t max_requests = 8;
  // Buffered nonterminal events and total buffered tokens per request. A
  // separate terminal slot is reserved, but its tokens share the token budget.
  std::size_t max_events_per_request = 16;
  std::size_t max_tokens_per_request = 256;
  std::vector<batching::Token> default_stop_tokens = {};
  // Used only for an unset request limit when max_context_length is unknown.
  std::int32_t default_max_new_tokens = 256;
  // Shared snapshots for matching full prompts, including retries and the
  // first generation after open/reset. Zero disables reuse. When enabled,
  // provision max_sessions + prefix_cache_capacity + resolved_prefix_captures()
  // rows.
  std::size_t prefix_cache_capacity = 0;
  // Capture at absolute interval multiples and the initial prompt end.
  // Requires cache capacity; zero disables periodic capture.
  std::size_t prefix_checkpoint_interval = 0;
  // Without an interval or custom policy, prompt ends are captured best effort:
  // one already retained is refreshed instead of cloned again, and a snapshot
  // is published and its transient row released at the request's first update
  // after the clone settles, or when the request finishes. Every requires cache
  // capacity and is rejected with an interval or policy, whose serialized
  // checkpoint lane would drop prompt ends while another checkpoint is pending.
  PromptEndCapture prefix_checkpoint_prompt_end = PromptEndCapture::Initial;
  // Prompt-end retention policy per named-session lifecycle. All uses global
  // LRU. Newest and InitialAndNewest eagerly replace older entries within the
  // same lifecycle (even before capacity is reached, bounding snapshot memory)
  // and require PromptEndCapture::Every and cache capacity; they cannot be
  // combined with periodic/custom checkpoints or custom retention. Anonymous
  // requests are unaffected.
  PromptEndRetention prefix_prompt_end_retention = PromptEndRetention::All;
  // Override the interval and prompt-end capture with increasing checkpoints
  // in (start, prompt.size()]; return prompt.size() to keep the prompt end.
  // Invalid or throwing policies skip capture. Requires cache capacity. Runs
  // on control; must not block or reenter the runtime.
  std::function<std::vector<batching::PrefixCheckpoint>(
      const batching::PrefixIdentity& prompt,
      batching::Position start,
      bool opening)>
      prefix_checkpoint_policy = {};
  // Empty uses global LRU without protected early checkpoints.
  // Runs on control; must not block or reenter the runtime.
  batching::PrefixCache::RetentionPolicy prefix_cache_retention = {};
  // Transient rows shared by prompt capture and named-session replacement.
  // Zero matches request concurrency, bounded by max_sessions; replacements
  // compete with prompt captures for these rows.
  // Periodic/custom checkpoints need at most two automatic rows because
  // collection is serialized; one replacement may overlap. Prompt-end capture
  // keeps the concurrent budget. Positive values override sizing.
  std::size_t max_prefix_captures = 0;
  // Reject an explicit completion budget that cannot fit the prepared prompt;
  // a default budget (GenerationOptions::max_new_tokens_is_default) is clamped.
  bool reject_truncated_completion = false;
  // Optional, nonblocking selector on control after source preparation.
  // Selected model preparation runs on one worker, serialized with other
  // selected prompts but concurrent with ordinary model preparation. The
  // model preparer must support this concurrency. Both paths share admission
  // limits and preserve per-key ordering.
  std::function<bool(const PromptInput&)> prepare_in_background = {};

  std::size_t resolved_prefix_captures() const {
    if (prefix_cache_capacity == 0) {
      return 0;
    }
    if (max_prefix_captures != 0) {
      return max_prefix_captures;
    }
    const auto concurrency = std::min(max_sessions, max_requests);
    return prefix_checkpoint_interval || prefix_checkpoint_policy
        ? std::min(concurrency, std::size_t{2})
        : concurrency;
  }
};

// nullopt acknowledges success. Dropping a future does not cancel its
// operation.
using LifecycleResult ET_EXPERIMENTAL = std::optional<ServingError>;
using LifecycleCallback ET_EXPERIMENTAL = std::function<void(LifecycleResult)>;
struct ET_EXPERIMENTAL CloseResult {
  LifecycleResult error;
  // Meaningful on success: false means the session was already absent.
  bool existed = false;
};
using CloseCallback ET_EXPERIMENTAL = std::function<void(CloseResult)>;
using GenerateResult ET_EXPERIMENTAL =
    std::variant<RequestHandle, ServingError>;

class ET_EXPERIMENTAL ServingRuntime {
 public:
  // Owns one Runner and its scheduler. The borrowed executor must outlive
  // shutdown/destruction and must not be driven by another Runner concurrently.
  // Initialization happens on the engine thread. A null scheduler, a zero
  // session, operation, request, or event/token limit, or prefix settings that
  // break their documented requirements leave an inert runtime: no threads
  // start, info().ready is false, and operations return InvalidArgument.
  ServingRuntime(
      batching::Executor& executor,
      std::unique_ptr<batching::Scheduler> scheduler,
      ServingRuntimeConfig config);
  // The tokenizer is borrowed, must outlive shutdown, and must permit
  // concurrent const encode/decode calls without being reloaded or mutated.
  ServingRuntime(
      batching::Executor& executor,
      std::unique_ptr<batching::Scheduler> scheduler,
      const tokenizers::Tokenizer& tokenizer,
      ServingRuntimeConfig config,
      ModelPreparer model_preparer = {});
  ~ServingRuntime();

  ServingRuntime(const ServingRuntime&) = delete;
  ServingRuntime& operator=(const ServingRuntime&) = delete;
  ServingRuntime(ServingRuntime&&) = delete;
  ServingRuntime& operator=(ServingRuntime&&) = delete;

  // Any thread. Keys must be non-empty. Accepted operations begin in per-key
  // admission order. A close/reset delivery fence defers later work for that
  // key while other keys may progress. Queue saturation reports
  // CapacityExceeded without changing state.
  // For all lifecycle operations, callbacks run once on control after
  // processing and admission release, or inline on the caller for immediate
  // rejection. They run without runtime locks and may race with submission's
  // return. Callbacks must do short, nonblocking work: no waits for runtime
  // work or runtime shutdown/destruction. Exceptions are logged, not retried.
  // An empty callback discards the result. Futures adapt this same completion
  // path. Immediate rejection is outside accepted-operation ordering.
  //
  // Accepted close/reset acknowledgements follow all earlier admitted
  // same-key generation callbacks (including terminal delivery unless the
  // sink failed) and their capture destruction, even on failure or shutdown.
  // Transports must preserve callback enqueue order for this wire guarantee.
  // A blocked sink still stalls the shared delivery thread.
  //
  // Opens may queue during initialization; success means an empty session is
  // owned, or the key was already open. An initial open failure releases its
  // slot. Opening an unavailable key fails with NotReady; use reset to retry.
  // Opening an existing key preserves its state. Subsequent generation may
  // reuse shared snapshots matching the supplied full prompt.
  void open_session_async(std::string key, LifecycleCallback on_complete);
  std::future<LifecycleResult> open_session_async(std::string key);

  // Idempotent, including absent keys. Cancels prior same-key requests and
  // releases the logical slot before acknowledging callback quiescence.
  // Session closure is through RAII, not synchronous physical cleanup.
  void close_session_async(std::string key, LifecycleCallback on_complete);
  std::future<LifecycleResult> close_session_async(std::string key);

  // Same idempotent close, additionally reporting whether a slot existed.
  void close_session_with_result_async(
      std::string key,
      CloseCallback on_complete);

  // Discards live state and history, retaining the key and logical slot.
  // Success means reopening and old-response callback cleanup completed.
  // Failure destroys the old state and leaves the key unavailable, still
  // reserving its slot until reset succeeds or close releases it. A missing key
  // returns SessionNotFound. Cancels the old request; stale completion cannot
  // claim the replacement. Shared snapshots remain available to subsequent
  // generation with a matching full prompt.
  void reset_session_async(std::string key, LifecycleCallback on_complete);
  std::future<LifecycleResult> reset_session_async(std::string key);

  // Full-prompt text generation; nullopt uses an independent ephemeral session.
  // Admission never waits for tokenization; callbacks may race with return.
  // Preadmission errors have no callback. Accepted work delivers ordered text
  // and one terminal event off-engine. Invalid preparation leaves state intact.
  // Same-key execution overlap is Busy. Work admitted after close/reset waits
  // for its acknowledgement before preparation or execution. That fence covers
  // earlier rendered text (including final flush), terminal delivery, and sink
  // capture cleanup. Exact strict prefixes continue. With prefix caching
  // enabled, replacements and retries may reuse matching shared snapshots;
  // clean replacements may also clone a common committed live prefix.
  // Unusable live state is discarded; absent a usable snapshot, prefill starts
  // from the full supplied prompt. Sinks share one delivery thread and must do
  // short, bounded work: no blocking I/O, waits for runtime work, or
  // synchronous shutdown/destruction of the runtime. A text/flush sink throw
  // disables output and selects a failure. A terminal sink throw is logged;
  // it cannot revise the finalized result or committed session history.
  // Before terminal invocation, this request's session claim and admission
  // are released. Nonblocking follow-up submission is allowed but may still
  // be rejected; wait()/done() remain callback-lifetime barriers.
  // Model preparation runs for every source prompt. Optional complete identity
  // permits mixed-prefix reuse; missing identity cold-replays. Resend all image
  // and text context as part of each full prompt, including for named sessions.
  // Metadata/options errors and unsupported prepared inputs return
  // InvalidArgument without replacing existing content. Executor::accepts()
  // is checked on the engine thread before replacement; later engine admission
  // or execution failure does not restore content already replaced. Generation
  // needs a tokenizer for output; the lifecycle-only constructor returns
  // NotReady.
  GenerateResult generate(
      std::optional<std::string> key,
      PromptInput prompt,
      GenerationOptions options,
      std::function<void(GenerationEvent)> on_event);

  // Deferred preparation uses the same bounded admission and lifecycle fences.
  // Invoked at most once on control, after options/session validation and
  // before destructive replacement; cancelled or rejected work may skip
  // invocation. Errors leave history intact. Exceptions become Internal errors
  // when enabled. Invoked callback captures are released on control when the
  // invocation exits. All captures are released outside locks before
  // done()/wait() and close/reset acknowledgement. Neither the callback nor its
  // capture destructors may wait for runtime work or shutdown.
  GenerateResult generate(
      std::optional<std::string> key,
      PromptPreparation prepare,
      GenerationOptions options,
      std::function<void(GenerationEvent)> on_event);

  // A synchronized snapshot. Ready means initialized and accepting operations,
  // not that capacity is available. Active slots include ephemeral sessions,
  // opening, reopening, and unavailable keys, but not commands still waiting
  // to reserve a slot.
  ServingInfo info() const;
  // Decoded default EOS markers for adapters that hide output after EOS while
  // generation continues. nullopt if no tokenizer or any marker cannot decode.
  std::optional<std::vector<std::string>> default_stop_strings() const;

  // Idempotent, including concurrent callers. Stops admission, completes all
  // accepted operations/requests, and joins control, Runner, and delivery
  // threads. Accepted callbacks have returned and their runtime-owned captures
  // are released. No new work is accepted afterward. Call only from external
  // threads, never engine/lifecycle callbacks, sinks, or commit hooks.
  // Callbacks must do bounded, nonblocking work and return for shutdown to
  // finish. Destruction calls shutdown; as usual, object lifetime must be
  // synchronized against callers still accessing the runtime.
  void shutdown();

 private:
  friend struct detail::GenerationBridge;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace serving
} // namespace llm
} // namespace extension
} // namespace executorch

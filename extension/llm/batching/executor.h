/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// The seam between the batched runner and whatever actually runs a forward.
// Execution carries raw tokens or opaque inputs and logical positions, so a
// fake needs neither a .pte nor a GPU.
//
// Sessions live here because the cache owns their identity. Until a batched
// cache exists an implementation may number them however it likes.
//
// Called only from the runner's engine thread, so implementations need no
// locking of their own. Nor may an implementation call back into the runner:
// shutdown() joins that same thread, and the session and generation calls are
// queued to it.
//
// -- Session state ----------------------------------------------------------
//
// A session's state is a sequence of committed positions, and its length is the
// session's position: the absolute position the next token will occupy. A
// freshly opened session has length 0. Nothing here says the state is
// positionally addressable -- a KV cache and a recurrent state both satisfy
// this -- only that its length is well defined.
//
// An Input's slice covers absolute positions [position + offset,
// position + offset + size). Call that range's upper bound the input's end.
//
// Committing (except for an owner reporting a constraint error; see execute):
//   - Every input commits its slice.
//   - An input with produce_output also commits all but the last token of its
//     Output, consecutively from the input's end, leaving the session at
//     end + tokens.size() - 1.
//   - The last token of Output::tokens is not committed. It is the model's own
//     next prediction, and it lands only when the runner feeds it back.
//   - An input without produce_output commits only its slice.
//
// Rewinding: an input whose absolute start is below the session's length
// discards everything from that position up, then commits. Equal appends.
// Above is a gap, and the batch must fail.
//
// The runner rewinds when a stop token, the token budget, or a cancellation
// ends a generation part way through a multi-token Output. An implementation
// must therefore retain whatever rewinding requires -- a length pointer, a
// state snapshot -- until the session's next input arrives or it closes.
//
// An implementation that cannot rewind must fail the batch; there is no way to
// declare that up front. One never handed a multi-token Output is never asked.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <executorch/extension/llm/batching/types.h>
#include <executorch/runtime/platform/compiler.h> // ET_EXPERIMENTAL

namespace executorch {
namespace extension {
namespace llm {
namespace batching {

enum class ET_EXPERIMENTAL IdleMaintenanceResult {
  Ok,
  Failed,
  FailedKeepPolling,
};

class ET_EXPERIMENTAL Executor {
 public:
  virtual ~Executor() = default;

  // Optional one-time setup, called on the engine thread before any other
  // method.
  //
  // false or an exception = the runner admits no work, so
  // open_session_async() reports nullopt.
  virtual bool initialize() {
    return true;
  }

  // Tokens a batch should carry. At this size one execute() is a single pass
  // over the weights; a smaller batch leaves part of that pass unused, a wider
  // one is accepted but splits into slices that each re-read them. Size a
  // scheduler's batch budget to it. 0 = no preference.
  virtual std::size_t preferred_batch_tokens() const {
    return 0;
  }

  // Engine-thread maintenance when no batch or queued command is ready,
  // outside the Runner's control mutex. While idle, Runner polls every 20 ms.
  // Ok includes no work, unsupported maintenance, and work not yet due.
  // Failed records a failure and pauses polling until a batch runs or a
  // command releases an owner. FailedKeepPolling also records a failure;
  // a composite executor may use it when it has already paused a failing
  // component but still needs to poll its other components. Preserve every
  // still-open session. Executor decorators must forward this hook.
  virtual IdleMaintenanceResult on_idle() {
    return IdleMaintenanceResult::Ok;
  }

  // A session to route tasks to. nullopt = at capacity. Every successful id
  // must be unique for the lifetime of the consuming Runner, even after close.
  virtual std::optional<SessionId> open_session() = 0;

  // Release a session and anything it holds. Unknown ids are ignored, so a
  // double close is not an error, though Runner closes each owned id once.
  virtual void close_session(SessionId session) = 0;

  // Independently writable state for source's committed [0, upto) prefix,
  // with a lifetime-unique id and no sampling policy. Called between forwards;
  // source may have an active generation or hold speculative state past upto.
  // The caller owns the returned session until close_session().
  // Includes all continuation state (attention KV, convolution, recurrent/SSM)
  // at the same boundary. A current recurrent state cannot stand in for an
  // earlier one: refuse unless the complete state at upto is recoverable.
  //
  // nullopt = unsupported, unavailable retained history, or insufficient
  // capacity. An empty prefix may also be refused. Failure, including an
  // exception, must leave source unchanged and retain no new session.
  virtual std::optional<SessionId> clone(
      SessionId /*source*/,
      Position /*upto*/) {
    return std::nullopt;
  }

  virtual bool supports_token_constraints() const {
    return false;
  }

  // Installs the session's sampling policy, immediately before the generation's
  // tasks are submitted, and holds until the next generation replaces it, so it
  // does not ride on each input.
  //
  // A token's randomness should derive from (seed, position), so results do
  // not depend on how batches form or speculative rounds roll back. A nullopt
  // seed requests nondeterministic seeding.
  virtual void set_sampling(
      SessionId session,
      const SamplingParams& params,
      std::optional<std::uint64_t> seed) = 0;

  // Metadata-only compatibility check on the engine thread after initialize().
  // Stable and repeatable for an initialized executor and input, independent of
  // transient capacity or session state; must not open or mutate sessions.
  // Preflight and generation admission may both call this. False rejects the
  // input before any tasks are queued. Raw tokens bypass this check.
  virtual bool accepts(const PreparedInput& /*input*/) const {
    return false;
  }

  // Run one batch. `out.outputs` is resized to batch.inputs.size() and filled
  // position-wise: outputs[i] answers inputs[i]. Opaque backing must be
  // compatible with this executor and have stable logical size and layout.
  // Lazy cache mutation is engine-thread-only and must preserve logical
  // contents. Backing can outlive this executor and be released on another
  // thread, so its destruction must be thread-safe and must not depend on this
  // executor's life.
  //
  // Cancellation does not interrupt an in-progress execute() call. Work already
  // submitted in that batch may run to completion before cancellation takes
  // effect.
  //
  // The batch arrives shaped as the scheduler packed it, and every input must
  // be answered. An implementation whose model needs static shapes pads or
  // splits inside execute; it cannot constrain what the runner sends.
  //
  // An entry is nullopt exactly when its input had produce_output unset, as on
  // the leading chunks of a prompt, whose predictions are discarded.
  // Normally Output::tokens is nonempty: usually one token, or for a
  // speculative executor the accepted tokens plus the model's own next token.
  // On a constraint failure isolated to that output-producing input's owner,
  // return Output::constraint_error(input.sid) in its slot (no tokens), answer
  // the other inputs normally, and return true. No slice or token for that
  // session in this batch is known to have committed. Runner poisons it even
  // when cancellation wins; other sessions keep their results. If a failure
  // cannot be isolated to one owner, fail the batch instead.
  //
  // No position is reported: the runner tracks length from what it fed and, by
  // the rule above, which returned tokens committed. A rejected speculative
  // round never becomes Output::tokens, so it stays invisible.
  //
  // Whether to continue is the runner's decision. Tokens produced past a stop
  // token or the budget are dropped and the session rewound below them on its
  // next input; an executor cannot end a generation itself.
  //
  // A session may appear in more than one input of a batch when consecutive
  // prefill chunks of its prompt land together. They arrive in order, with
  // contiguous ranges, and at most one has produce_output set. Their payload
  // alternatives may differ: raw pending-token prefill can immediately precede
  // prepared chunks for the same session, including within one batch.
  //
  // false = the batch failed as a whole; there is no partial success. The
  // runner completes every task in it as Failed and poisons their sessions,
  // because what was written before the failure is unknown. An executor that
  // refused the batch before running any of it, for lack of device memory,
  // sets out.refused: the runner then fails the tasks without poisoning their
  // sessions, which keep their committed state.
  virtual bool execute(const BatchInput& batch, BatchOutput& out) = 0;
};

} // namespace batching
} // namespace llm
} // namespace extension
} // namespace executorch

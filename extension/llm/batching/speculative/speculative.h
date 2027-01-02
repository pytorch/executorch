/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Speculative decoding as an Executor, built from a target that verifies
// several rows per session in one call and a drafter that proposes them.
// Neither interface names an engine: tap rows are opaque leases the backend's
// own drafter reads in place, and draft state is an opaque handle.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <executorch/extension/llm/batching/executor.h>
#include <executorch/extension/llm/batching/types.h>
#include <executorch/runtime/platform/compiler.h> // ET_EXPERIMENTAL

namespace executorch {
namespace extension {
namespace llm {
namespace batching {
namespace speculative {

// Rows a target call wrote for the drafter. Valid until the next run() or
// verify() of the same target: readers finish before it. commit() leaves them
// valid. Opaque here; the backend's own drafter reads them in place.
class ET_EXPERIMENTAL TapRows {
 public:
  virtual ~TapRows() = default;
  virtual size_t rows() const = 0;
};

// The original input a tap row came from, and its committed position.
struct ET_EXPERIMENTAL TapRow {
  size_t input = 0;
  SessionId sid = 0;
  Position position = 0;
};

// `map` is a list, not a lookup: entry r describes row r of `taps`. The row
// offsets into a lease, ContextRows::first and VerifyResult::first_row, index
// both.
struct ET_EXPERIMENTAL TapLease {
  std::shared_ptr<const TapRows> taps;
  std::vector<TapRow> map;
};

// Rows [first, first + rows) of a lease.
struct ET_EXPERIMENTAL ContextRows {
  std::shared_ptr<const TapRows> taps;
  size_t first = 0;
  size_t rows = 0;
};

// What a non-mutating check() found: the rewinds a batch needs, and each
// session's position when it checked (one stamp per session, append-only
// inputs included). apply() refuses a plan with any stale stamp before it
// rewinds anything.
struct ET_EXPERIMENTAL TargetPlan {
  std::vector<std::pair<SessionId, Position>> rewinds;
  std::vector<std::pair<SessionId, Position>> expected_positions;
};

// Row 0 is `anchor`; rows 1..n are `proposals`. `parents[i]` is the row that
// proposal i follows; empty means a chain. A non-empty `parents` is reserved
// for trees and refused today, before any write.
struct ET_EXPERIMENTAL VerifyOwner {
  SessionId sid = 0;
  Token anchor = 0;
  std::vector<Token> proposals;
  std::vector<int32_t> parents;
};

// Owners in request order. Owner i's 1 + n rows start at first_row[i], both
// in `logits` (rows x vocab_size, row-major) and in `lease`.
struct ET_EXPERIMENTAL VerifyResult {
  std::vector<float> logits;
  std::vector<size_t> first_row;
  TapLease lease;
  // Set by a verify() that returns false having run nothing, for lack of
  // device memory, as BatchOutput::refused. The wrapper retries such a group
  // plain, so only tests read it outside the wrapper.
  bool refused = false;
};

class ET_EXPERIMENTAL SpeculativeTarget {
 public:
  virtual ~SpeculativeTarget() = default;

  // Sessions, clones, sampling and acceptance, as the target-only executor.
  virtual Executor& executor() = 0;

  // Validates every input and computes the rewinds. Mutates nothing.
  virtual bool check(const BatchInput& batch, TargetPlan& plan) const = 0;
  virtual bool apply(const TargetPlan& plan) = 0;

  // Executor::execute on inputs that do not speculate, plus their tap rows:
  // one output slot per input, whatever physical split ran. Unlike
  // executor().execute(), every input must be one that does not speculate,
  // and the call's tap rows also come back in `lease`.
  virtual bool
  run(const BatchInput& plain, BatchOutput& out, TapLease& lease) = 0;

  // Writes every owner's rows at its frontier; commit() keeps the accepted
  // ones. Owners that exceed max_step_rows() are the caller's to split. On
  // false, every owner's committed frontier is unchanged. `out` may hold an
  // earlier verify's logits, whose storage the target may reuse; on success
  // it replaces every field, the logits with exactly this verify's rows,
  // never appending.
  virtual bool verify(
      const std::vector<VerifyOwner>& owners,
      VerifyResult& out) = 0;

  // Keeps rows `path` of the session's last verify, drops the rest, and moves
  // the frontier past them. Today `path` must be 0..k (a chain prefix,
  // k <= n) or empty; anything else is refused before any write. An empty
  // path abandons the verify and leaves the frontier where it was. Does not
  // invalidate the current lease: only the next run() or verify() does.
  virtual bool commit(SessionId sid, const std::vector<int32_t>& path) = 0;

  // Committed length of the session; -1 for a session it does not hold.
  virtual Position frontier(SessionId sid) const = 0;
  // The most positions a session can hold; 0: no limit.
  virtual Position max_session_tokens() const = 0;
  virtual size_t max_step_rows() const = 0;
  // The most rows one session's verify writes, its anchor included; 0: no
  // limit beyond max_step_rows().
  virtual size_t max_session_verify_rows() const {
    return 0;
  }
  virtual int32_t vocab_size() const = 0;

  // Whether sample() draws as the target's plain decode does, from the
  // session's seed and the drawn token's position alone. Only then do
  // sessions with a temperature speculate.
  virtual bool samples_by_position() const {
    return false;
  }
  // True if sample() draws from the logits passed to it, even when the
  // caller masked them after verify(). Targets that cache eager draws cannot
  // support constrained verification that way.
  virtual bool samples_masked_verify_rows() const {
    return false;
  }
  // Draws the session's token at `position` from one verify row of
  // `vocab_size()` logits, which it may overwrite.
  virtual std::optional<Token>
  sample(SessionId /*sid*/, float* /*logits*/, Position /*position*/) {
    return std::nullopt;
  }
};

// What a drafter needs from its target; read when the pair is built.
struct ET_EXPERIMENTAL DrafterRequirements {
  std::vector<std::string> taps; // target activation names, in concat order
  bool committed_tokens = false; // whether observe() reads token ids
};

// Ids are never reused, even across a reset; a reset bumps the epoch.
struct ET_EXPERIMENTAL DraftHandle {
  uint64_t id = 0;
  uint64_t epoch = 0;
};

// Committed positions [start, start + tokens.size()) of one session, right
// after the positions the drafter holds for it.
struct ET_EXPERIMENTAL CommittedSpan {
  DraftHandle draft;
  Position start = 0;
  std::vector<Token> tokens;
  ContextRows taps; // one row per token when requirements().taps is set
};

struct ET_EXPERIMENTAL ProposeRequest {
  CommittedSpan context; // may hold no tokens
  Token anchor = 0; // the token at the frontier, not yet committed
  int max_n = 0;
  // Reserved for temperature above zero; unused while greedy.
  SamplingParams sampling;
  uint64_t seed = 0;
  bool want_distribution = false;
};

struct ET_EXPERIMENTAL CandidateProb {
  Token token = 0;
  float prob = 0;
};

// Reserved fields are refused when non-empty: the session's drafter drops,
// as for a failed proposal.
struct ET_EXPERIMENTAL Proposal {
  std::vector<Token> tokens; // target token ids, at most max_n
  // Reserved for temperature: per proposal, its candidates' draft
  // probabilities; q.size() == tokens.size().
  std::vector<std::vector<CandidateProb>> q;
  // Reserved for trees: proposal i follows row parents[i], where row 0 is
  // the anchor and row i + 1 proposal i; parents.size() == tokens.size(),
  // 0 <= parents[i] <= i. Empty means a chain.
  std::vector<int32_t> parents;
};

class ET_EXPERIMENTAL Drafter {
 public:
  virtual ~Drafter() = default;

  virtual DrafterRequirements requirements() const = 0;

  virtual std::optional<DraftHandle> open() = 0; // nullopt: no capacity
  virtual void close(DraftHandle draft) = 0;
  virtual std::optional<DraftHandle> clone(
      DraftHandle draft,
      Position upto) = 0;
  virtual bool rewind(DraftHandle draft, Position position) = 0;
  // Committed positions it holds; nullopt for an old epoch.
  virtual std::optional<Position> pos(DraftHandle draft) const = 0;
  virtual uint64_t epoch() const = 0;

  // Spans of sessions it is not asked to propose for now. It is done with
  // their tap rows when it returns.
  virtual bool observe(const std::vector<CommittedSpan>& spans) = 0;
  // Takes each request's context, then proposes after its anchor.
  virtual bool propose(
      const std::vector<ProposeRequest>& requests,
      std::vector<Proposal>& out) = 0;
  virtual void on_accept(DraftHandle /*draft*/, size_t /*accepted*/) {}

  virtual int max_draft() const = 0;
  virtual int max_owners() const = 0;
};

struct ET_EXPERIMENTAL SpeculativeConfig {
  int n_draft = 0; // 0: drafter max_draft()
  bool plain_drafter = true; // keep non-speculating sessions' drafters in step
  // Rows every speculating session of one execute verifies together; 0: no
  // limit. Each of S sessions drafts at most max_verify_rows / S - 1, and
  // decodes plain that step when that is below 1.
  int max_verify_rows = 0;
  // Diagnostic only: when a session's generation that produced output ends
  // (its next set_sampling or close), logs its draft tokens proposed and
  // accepted, its verify steps, whether it was greedy, and the running
  // totals; a generation that never verifies logs zeros.
  bool log_stats = false;
  // Receives each log_stats line; unset, the line goes to ET_LOG(Info),
  // which a build may compile out.
  std::function<void(const std::string&)> on_stats;
};

ET_EXPERIMENTAL std::unique_ptr<Executor> make_speculative_executor(
    std::unique_ptr<SpeculativeTarget> target,
    std::unique_ptr<Drafter> drafter,
    // A config is copied once per executor, when it is built.
    // @lint-ignore CLANGTIDY performance-unnecessary-value-param
    SpeculativeConfig config);

} // namespace speculative
} // namespace batching
} // namespace llm
} // namespace extension
} // namespace executorch

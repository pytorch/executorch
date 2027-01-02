/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The batching API is ET_EXPERIMENTAL (deprecated-as-experimental); this
// file implements it.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/extension/llm/batching/speculative/speculative.h>
#include <executorch/extension/llm/batching/token_mask.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include <executorch/runtime/platform/log.h>

namespace executorch {
namespace extension {
namespace llm {
namespace batching {
namespace speculative {
namespace {

// A drafter failure costs acceptance, never correctness, so a throwing
// drafter call counts as a failed one, and is logged.
template <class F>
bool attempt(F&& f) {
#if ET_HAS_EXCEPTIONS
  try {
    return f();
  } catch (const std::exception& error) {
    ET_LOG(
        Error,
        "speculative: a drafter, sample or commit call threw: %s",
        error.what());
    return false;
  } catch (...) {
    ET_LOG(Error, "speculative: a drafter, sample or commit call threw");
    return false;
  }
#else
  return f();
#endif
}

// `position + n`, or nullopt when it leaves Position's range.
std::optional<Position> advance(Position position, size_t n) {
  constexpr auto kMax = std::numeric_limits<Position>::max();
  if (n > static_cast<std::uint64_t>(kMax) ||
      position > kMax - static_cast<Position>(n)) {
    return std::nullopt;
  }
  return position + static_cast<Position>(n);
}

// Speculative decoding over a target and a drafter. Drafts are greedy: a
// draft token is accepted when the target's own draw at its position equals
// it, which accepts it with the target's probability for it, and the first
// draw that differs is emitted instead. A session without a drafter handle
// (missing) decodes plain until it closes; a drafter failure only ever drops
// handles.
class SpeculativeExecutor final : public Executor {
 public:
  SpeculativeExecutor(
      std::unique_ptr<SpeculativeTarget> target,
      std::unique_ptr<Drafter> drafter,
      SpeculativeConfig config)
      : target_(std::move(target)),
        drafter_(std::move(drafter)),
        base_(target_->executor()),
        taps_(!drafter_->requirements().taps.empty()),
        committed_tokens_(drafter_->requirements().committed_tokens),
        plain_drafter_(config.plain_drafter),
        log_stats_(config.log_stats),
        on_stats_(std::move(config.on_stats)),
        samples_by_position_(target_->samples_by_position()),
        max_verify_rows_(
            static_cast<size_t>(std::max(0, config.max_verify_rows))),
        max_owners_(static_cast<size_t>(std::max(1, drafter_->max_owners()))),
        max_rows_(target_->max_step_rows()),
        vocab_(static_cast<size_t>(std::max(0, target_->vocab_size()))) {
    size_t rows = std::max<size_t>(max_rows_, 1);
    if (const size_t cap = target_->max_session_verify_rows(); cap > 0) {
      rows = std::min(rows, cap);
    }
    const int n = config.n_draft > 0
        ? std::min(config.n_draft, drafter_->max_draft())
        : drafter_->max_draft();
    n_draft_ = std::max(0, std::min(n, static_cast<int>(rows - 1)));
  }

  bool initialize() override {
    return base_.initialize();
  }

  bool supports_token_constraints() const override {
    return base_.supports_token_constraints() &&
        target_->samples_masked_verify_rows();
  }

  size_t preferred_batch_tokens() const override {
    return base_.preferred_batch_tokens();
  }

  bool accepts(const PreparedInput& input) const override {
    return base_.accepts(input);
  }

  IdleMaintenanceResult on_idle() override {
    return base_.on_idle();
  }

  std::optional<SessionId> open_session() override {
    const auto sid = base_.open_session();
    if (!sid) {
      return std::nullopt;
    }
    std::optional<DraftHandle> draft;
    attempt([&] {
      draft = drafter_->open();
      return true;
    });
    return publish(*sid, draft);
  }

  void close_session(SessionId session) override {
    base_.close_session(session);
    const auto it = sessions_.find(session);
    if (it != sessions_.end()) {
      log_stats(session, it->second);
      drop(it->second);
      sessions_.erase(it);
    }
  }

  std::optional<SessionId> clone(SessionId source, Position upto) override {
    const auto it = sessions_.find(source);
    if (it == sessions_.end() || it->second.constraint_failed) {
      return std::nullopt;
    }
    const auto sid = base_.clone(source, upto);
    if (!sid) {
      return std::nullopt;
    }
    if (target_->frontier(*sid) != upto) {
      base_.close_session(*sid);
      return std::nullopt;
    }
    std::optional<DraftHandle> draft;
    if (refresh_draft(it->second)) {
      attempt([&] {
        draft = drafter_->clone(*it->second.draft, upto);
        return true;
      });
    }
    return publish(*sid, draft);
  }

  void set_sampling(
      SessionId session,
      const SamplingParams& params,
      std::optional<std::uint64_t> seed) override {
    base_.set_sampling(session, params, seed);
    const auto it = sessions_.find(session);
    if (it != sessions_.end()) {
      log_stats(session, it->second);
      it->second.sampling = params;
      it->second.seed = seed;
    }
  }

  bool execute(const BatchInput& batch, BatchOutput& out) override {
    out.refused = false;
    target_refused_ = false;
    std::unordered_map<SessionId, Position> cursors;
    std::unordered_map<SessionId, int> inputs_per_session;
    std::vector<SessionId> diverged;
    for (const Input& input : batch.inputs) {
      const auto it = sessions_.find(input.sid);
      if (it == sessions_.end() || it->second.constraint_failed ||
          input.size == 0 ||
          (it->second.sampling.constraint && !supports_token_constraints())) {
        return false;
      }
      const std::optional<Position> begin =
          advance(input.position, input.offset);
      const std::optional<Position> end =
          begin ? advance(*begin, input.size) : std::nullopt;
      if (!end) {
        return false;
      }
      const Position start = *begin;
      const auto [cursor, first] =
          cursors.try_emplace(input.sid, target_->frontier(input.sid));
      if (first) {
        if (start > cursor->second || (start == 0 && cursor->second > 0)) {
          return false;
        }
        const auto* tokens = std::get_if<TokenInputPtr>(&input.payload);
        if (start == cursor->second && input.size == 1 && tokens && *tokens &&
            input.offset < (*tokens)->size() && it->second.pending &&
            (**tokens)[input.offset] != *it->second.pending) {
          diverged.push_back(input.sid);
        }
      } else if (start != cursor->second) {
        return false;
      }
      cursor->second = *end;
      ++inputs_per_session[input.sid];
    }

    TargetPlan plan;
    if (!target_->check(batch, plan) || !target_->apply(plan)) {
      return false;
    }
    // A refusal is retryable only while every session keeps its frontier.
    const bool truncated = !plan.rewinds.empty();
    for (const SessionId sid : diverged) {
      Session& session = sessions_.at(sid);
      session.pending.reset();
      session.proposals.reset();
    }
    for (const auto& [sid, position] : plan.rewinds) {
      const auto it = sessions_.find(sid);
      if (it == sessions_.end()) {
        continue;
      }
      Session& session = it->second;
      session.pending.reset();
      session.proposals.reset();
      if (!refresh_draft(session)) {
        continue;
      }
      if (!attempt([&, position = position] {
            const auto held = drafter_->pos(*session.draft);
            return held &&
                drafter_->rewind(*session.draft, std::min(position, *held));
          })) {
        drop(session);
      }
    }

    std::vector<size_t> plain;
    std::vector<size_t> spec;
    std::vector<std::pair<SessionId, ProposeRequest>> fresh;
    for (size_t i = 0; i < batch.inputs.size(); ++i) {
      const Input& input = batch.inputs[i];
      Session& session = sessions_.at(input.sid);
      session.generated = session.generated || input.produce_output;
      // A pending token survives only an append of that same token at the
      // frontier.
      const bool speculates = input.produce_output && input.size == 1 &&
          std::holds_alternative<TokenInputPtr>(input.payload) &&
          inputs_per_session[input.sid] == 1 && session.pending &&
          drafts_for(session) &&
          drafts_within_limit(target_->frontier(input.sid)) > 0 &&
          refresh_draft(session);
      if (!speculates) {
        plain.push_back(i);
        continue;
      }
      spec.push_back(i);
      if (!session.proposals) {
        fresh.emplace_back(
            input.sid,
            request(
                session,
                target_->frontier(input.sid),
                {},
                {},
                *session.pending,
                drafts_within_limit(target_->frontier(input.sid))));
      }
    }
    propose(fresh);
    const auto unproposed =
        std::stable_partition(spec.begin(), spec.end(), [&](size_t i) {
          return sessions_.at(batch.inputs[i].sid).proposals.has_value();
        });
    plain.insert(plain.end(), unproposed, spec.end());
    spec.erase(unproposed, spec.end());
    const int max_n = drafts_within_step(spec.size());
    if (max_n < 1) {
      plain.insert(plain.end(), spec.begin(), spec.end());
      spec.clear();
    }
    std::sort(plain.begin(), plain.end());

    out.outputs.assign(batch.inputs.size(), std::nullopt);
    if (!plain.empty() && !run_plain(batch, plain, out)) {
      out.refused = target_refused_ && !truncated;
      return false;
    }
    // Whether the target has run part of this batch, after which a refusal
    // no longer leaves its sessions unchanged.
    bool ran = !plain.empty();

    size_t next = 0;
    while (next < spec.size()) {
      std::vector<VerifyOwner> owners;
      std::vector<size_t> inputs;
      std::vector<Position> frontiers;
      size_t rows = 0;
      while (next < spec.size() && owners.size() < max_owners_) {
        const Input& input = batch.inputs.at(spec.at(next));
        Session& session = sessions_.at(input.sid);
        std::vector<Token> proposals = std::move(*session.proposals);
        proposals.resize(std::min(
            proposals.size(),
            static_cast<size_t>(std::min(
                max_n, drafts_within_limit(target_->frontier(input.sid))))));
        if (!owners.empty() && rows + 1 + proposals.size() > max_rows_) {
          *session.proposals = std::move(proposals);
          break;
        }
        rows += 1 + proposals.size();
        owners.push_back(
            {input.sid, *session.pending, std::move(proposals), {}});
        inputs.push_back(spec[next]);
        frontiers.push_back(target_->frontier(input.sid));
        ++next;
      }
      if (!verify_group(batch, owners, inputs, frontiers, out)) {
        out.refused = target_refused_ && !ran && !truncated;
        return false;
      }
      ran = true;
    }
    return true;
  }

 private:
  struct Stats {
    std::uint64_t proposed = 0;
    std::uint64_t accepted = 0;
    std::uint64_t verifies = 0;
  };

  struct Session {
    std::optional<DraftHandle> draft;
    // The last emitted token, not yet in the target cache.
    std::optional<Token> pending;
    // Drafted after `pending`.
    std::optional<std::vector<Token>> proposals;
    SamplingParams sampling;
    std::optional<std::uint64_t> seed;
    Stats stats;
    // An output since the last stats line.
    bool generated = false;
    bool constraint_failed = false;
  };

  std::optional<SessionId> publish(
      SessionId sid,
      std::optional<DraftHandle> draft) {
#if ET_HAS_EXCEPTIONS
    try {
#endif
      sessions_[sid].draft = draft;
      return sid;
#if ET_HAS_EXCEPTIONS
    } catch (...) {
      if (draft) {
        attempt([&] {
          drafter_->close(*draft);
          return true;
        });
      }
      base_.close_session(sid);
      return std::nullopt;
    }
#endif
  }

  void drop(Session& session) {
    if (session.draft && session.draft->epoch == drafter_->epoch()) {
      attempt([&] {
        drafter_->close(*session.draft);
        return true;
      });
    }
    session.draft.reset();
    session.proposals.reset();
  }

  void reject_constraint(Session& session) {
    session.constraint_failed = true;
    session.pending.reset();
    drop(session);
  }

  // Drops the session's draft handle, and its proposals, if a reset bumped
  // the drafter's epoch since; returns whether the session still has one.
  bool refresh_draft(Session& session) {
    if (session.draft && session.draft->epoch != drafter_->epoch()) {
      session.draft.reset();
      session.proposals.reset();
    }
    return session.draft.has_value();
  }

  void log_stats(SessionId sid, Session& session) {
    if (!log_stats_ || !session.generated) {
      return;
    }
    char line[256];
    std::snprintf(
        line,
        sizeof(line),
        "speculative stats: session %" PRId64 " %s proposed %" PRIu64
        " accepted %" PRIu64 " verifies %" PRIu64 "; totals proposed %" PRIu64
        " accepted %" PRIu64 " verifies %" PRIu64,
        static_cast<std::int64_t>(sid),
        greedy(session) ? "greedy" : "sampled",
        session.stats.proposed,
        session.stats.accepted,
        session.stats.verifies,
        totals_.proposed,
        totals_.accepted,
        totals_.verifies);
    if (on_stats_) {
      on_stats_(line);
    } else {
      ET_LOG(Info, "%s", line);
    }
    session.stats = {};
    session.generated = false;
  }

  bool greedy(const Session& session) const {
    return !(session.sampling.temperature > 0.0f);
  }

  bool drafts_for(const Session& session) const {
    return samples_by_position_ || greedy(session);
  }

  // How many of rows [first, first + rows) of `lease`, from the first on, are
  // the session's rows from `start` on.
  static size_t leased_rows(
      const TapLease& lease,
      SessionId sid,
      size_t first,
      size_t rows,
      Position start) {
    if (!lease.taps || lease.map.size() != lease.taps->rows()) {
      return 0;
    }
    size_t r = 0;
    for (; r < rows && first + r < lease.map.size(); ++r) {
      const TapRow& row = lease.map[first + r];
      if (row.sid != sid || row.position != start + static_cast<Position>(r)) {
        break;
      }
    }
    return r;
  }

  // A drafter reads one tap row for each row a step packs for its session, in
  // order; short of that, the session decodes plain from then on. `misplaced`
  // says the step leased tap rows for the session, but not at its rows' places.
  void refuse_taps(
      Session& session,
      SessionId sid,
      size_t packed,
      size_t tapped,
      bool misplaced) {
    ET_LOG(
        Error,
        "speculative: session %" PRId64
        " decodes plain: its %zu packed rows got %zu tap rows%s",
        sid,
        packed,
        tapped,
        misplaced ? ", out of order" : "");
    drop(session);
  }

  // The most drafts each of `sessions` speculating sessions verifies in one
  // step, within the step's max_verify_rows.
  int drafts_within_step(size_t sessions) const {
    if (max_verify_rows_ == 0 || sessions == 0) {
      return n_draft_;
    }
    return std::min(
        n_draft_, static_cast<int>(max_verify_rows_ / sessions) - 1);
  }

  // The most drafts a session at `frontier` can verify before its token
  // limit.
  int drafts_within_limit(Position frontier) const {
    const Position limit = target_->max_session_tokens();
    if (frontier < 0) {
      return 0;
    }
    if (limit <= 0) {
      return n_draft_;
    }
    return static_cast<int>(std::max<Position>(
        0, std::min<Position>(n_draft_, limit - frontier - 1)));
  }

  ProposeRequest request(
      const Session& session,
      Position start,
      std::vector<Token> tokens,
      ContextRows taps,
      Token anchor,
      int max_n) const {
    ProposeRequest r;
    r.context = {*session.draft, start, std::move(tokens), std::move(taps)};
    r.anchor = anchor;
    r.max_n = max_n;
    r.sampling = session.sampling;
    // Proposals are guesses. Only the target sees a cursor at the correct
    // causal prefix; an ahead-of-time draft must not use the runner's cursor.
    r.sampling.constraint.reset();
    r.seed = session.seed.value_or(0);
    return r;
  }

  // Caches each owner's proposals; a failed call drops every drafter in it.
  void propose(std::vector<std::pair<SessionId, ProposeRequest>>& work) {
    for (size_t first = 0; first < work.size(); first += max_owners_) {
      std::vector<ProposeRequest> requests;
      std::vector<Session*> owners;
      for (size_t k = first; k < std::min(work.size(), first + max_owners_);
           ++k) {
        Session& session = sessions_.at(work.at(k).first);
        if (refresh_draft(session)) {
          requests.push_back(std::move(work[k].second));
          owners.push_back(&session);
        }
      }
      if (requests.empty()) {
        continue;
      }
      std::vector<Proposal> proposals;
      const bool ok = attempt([&] {
        return drafter_->propose(requests, proposals) &&
            proposals.size() == requests.size();
      });
      for (size_t j = 0; j < owners.size(); ++j) {
        if (!ok || !proposals.at(j).parents.empty() ||
            !proposals.at(j).q.empty()) {
          drop(*owners.at(j));
          continue;
        }
        auto& tokens = proposals.at(j).tokens;
        tokens.resize(
            std::min(tokens.size(), static_cast<size_t>(requests.at(j).max_n)));
        // No proposals: the session decodes plain next and keeps its drafter.
        if (!tokens.empty()) {
          owners.at(j)->proposals = std::move(tokens);
        }
      }
    }
  }

  // Runs the plain inputs, then hands every exact session its committed
  // span while the lease is live: a session that will decode next gets its
  // proposals drafted, the rest are observed.
  bool run_plain(
      const BatchInput& batch,
      const std::vector<size_t>& slots,
      BatchOutput& out) {
    // Each session's inputs run together, in order, so its tap rows are
    // contiguous; outputs go back to their slots.
    std::vector<size_t> indices;
    indices.reserve(slots.size());
    std::unordered_map<SessionId, std::vector<size_t>> by_session;
    std::vector<SessionId> order;
    for (const size_t i : slots) {
      auto [it, first] = by_session.try_emplace(batch.inputs.at(i).sid);
      if (first) {
        order.push_back(batch.inputs[i].sid);
      }
      it->second.push_back(i);
    }
    for (const SessionId sid : order) {
      const auto& mine = by_session.at(sid);
      indices.insert(indices.end(), mine.begin(), mine.end());
    }
    BatchInput plain;
    for (const size_t i : indices) {
      plain.inputs.push_back(batch.inputs[i]);
    }
    BatchOutput plain_out;
    TapLease lease;
    if (!target_->run(plain, plain_out, lease)) {
      target_refused_ = plain_out.refused;
      return false;
    }
    if (plain_out.outputs.size() != plain.inputs.size()) {
      return false;
    }

    struct Pending {
      SessionId sid;
      CommittedSpan span;
      bool ok = true;
      bool output = false;
      bool observe = false;
      bool taps_in_order = true;
      size_t prepared = 0;
    };
    std::vector<Pending> spans;
    std::unordered_map<SessionId, size_t> where;
    for (size_t j = 0; j < plain.inputs.size(); ++j) {
      const Input& input = plain.inputs[j];
      const auto& output = plain_out.outputs[j];
      Session& session = sessions_.at(input.sid);
      if (output && output->constraint_failed) {
        if (output->sid != input.sid || !input.produce_output ||
            !output->tokens.empty()) {
          return false;
        }
        reject_constraint(session);
      }
      if (session.constraint_failed) {
        continue;
      }
      session.proposals.reset();
      session.pending.reset();
      if (output && !output->tokens.empty()) {
        session.pending = output->tokens.back();
      }
      if (!refresh_draft(session)) {
        continue;
      }
      const auto [it, first] = where.try_emplace(input.sid, spans.size());
      if (first) {
        spans.push_back(
            {input.sid,
             {*session.draft,
              input.position + static_cast<Position>(input.offset),
              {},
              {}}});
      }
      Pending& entry = spans.at(it->second);
      if (const auto* tokens = std::get_if<TokenInputPtr>(&input.payload)) {
        entry.span.tokens.insert(
            entry.span.tokens.end(),
            (*tokens)->begin() + input.offset,
            (*tokens)->begin() + input.offset + input.size);
      } else {
        entry.prepared += input.size;
        entry.span.tokens.resize(entry.span.tokens.size() + input.size, 0);
      }
      // Only the session's last input leaves a token to draft after.
      entry.output = output.has_value();
      if (output) {
        entry.ok = entry.ok && output->tokens.size() == 1;
      }
    }

    if (taps_) {
      const bool leased = lease.taps && lease.map.size() == lease.taps->rows();
      for (size_t r = 0; leased && r < lease.map.size(); ++r) {
        const auto it = where.find(lease.map[r].sid);
        if (it == where.end()) {
          continue;
        }
        Pending& entry = spans.at(it->second);
        CommittedSpan& span = entry.span;
        if (span.taps.rows == 0) {
          span.taps = {lease.taps, r, 0};
        }
        entry.taps_in_order = entry.taps_in_order &&
            r == span.taps.first + span.taps.rows &&
            lease.map[r].position ==
                span.start + static_cast<Position>(span.taps.rows);
        ++span.taps.rows;
      }
    }

    std::vector<std::pair<SessionId, ProposeRequest>> requests;
    for (Pending& entry : spans) {
      Session& session = sessions_.at(entry.sid);
      if (session.constraint_failed) {
        continue; // An earlier chunk of this failed owner contributed a span.
      }
      if (taps_ &&
          (!entry.taps_in_order ||
           entry.span.taps.rows != entry.span.tokens.size())) {
        refuse_taps(
            session,
            entry.sid,
            entry.span.tokens.size(),
            entry.span.taps.rows,
            !entry.taps_in_order);
      } else if (committed_tokens_ && entry.prepared > 0) {
        ET_LOG(
            Info,
            "speculative: session %" PRId64
            " decodes plain: its drafter reads token ids and %zu of its %zu"
            " packed rows are prepared",
            entry.sid,
            entry.prepared,
            entry.span.tokens.size());
        drop(session);
      } else if (!entry.ok) {
        drop(session);
      } else if (const int max_n =
                     drafts_within_limit(target_->frontier(entry.sid));
                 entry.output && drafts_for(session) && max_n > 0) {
        const Token anchor = *session.pending;
        requests.emplace_back(
            entry.sid,
            request(
                session,
                entry.span.start,
                std::move(entry.span.tokens),
                entry.span.taps,
                anchor,
                max_n));
      } else if (plain_drafter_) {
        entry.observe = true;
      } else {
        drop(session);
      }
    }
    propose(requests);

    std::vector<CommittedSpan> observe;
    std::vector<Session*> owners;
    for (Pending& entry : spans) {
      Session& session = sessions_.at(entry.sid);
      if (entry.observe && refresh_draft(session)) {
        observe.push_back(std::move(entry.span));
        owners.push_back(&session);
      }
    }
    if (!observe.empty() &&
        !attempt([&] { return drafter_->observe(observe); })) {
      for (Session* session : owners) {
        drop(*session);
      }
    }

    for (size_t j = 0; j < indices.size(); ++j) {
      out.outputs.at(indices.at(j)) = std::move(plain_out.outputs.at(j));
    }
    return true;
  }

  // Verifies one group, accepts per owner, commits the accepted
  // chain, and drafts the next block from the committed rows before the next
  // target call invalidates the lease.
  bool verify_group(
      const BatchInput& batch,
      const std::vector<VerifyOwner>& owners,
      const std::vector<size_t>& inputs,
      const std::vector<Position>& frontiers,
      BatchOutput& out) {
    VerifyResult& result = verified_;
    // Only the logits' storage outlives the group, however it ends.
    class Release {
     public:
      explicit Release(VerifyResult& result) : result_(result) {}
      Release(const Release&) = delete;
      Release& operator=(const Release&) = delete;
      Release(Release&&) = delete;
      Release& operator=(Release&&) = delete;
      ~Release() {
        result_.first_row.clear();
        result_.lease = {};
      }

     private:
      VerifyResult& result_;
    } release(result);
    if (!target_->verify(owners, result)) {
      // A refused verify moved no frontier, so the group decodes plain.
      return run_plain(batch, inputs, out);
    }
    // Whatever stops this group early abandons the verifies it left
    // uncommitted, best effort.
    class Abandon {
     public:
      Abandon(SpeculativeTarget& target, const std::vector<VerifyOwner>& owners)
          : committed(owners.size(), false), target_(target), owners_(owners) {}
      Abandon(const Abandon&) = delete;
      Abandon& operator=(const Abandon&) = delete;
      Abandon(Abandon&&) = delete;
      Abandon& operator=(Abandon&&) = delete;
      ~Abandon() {
        for (size_t j = 0; j < owners_.size(); ++j) {
          if (!committed[j]) {
            attempt([&] { return target_.commit(owners_[j].sid, {}); });
          }
        }
      }
      std::vector<bool> committed;

     private:
      SpeculativeTarget& target_;
      const std::vector<VerifyOwner>& owners_;
    } abandon(*target_, owners);
    if (result.first_row.size() != owners.size()) {
      return false;
    }
    std::vector<std::pair<SessionId, ProposeRequest>> ahead;
    std::vector<CommittedSpan> observed;
    std::vector<Session*> observers;
    std::vector<std::pair<Session*, size_t>> accepted;
    for (size_t j = 0; j < owners.size(); ++j) {
      const VerifyOwner& owner = owners[j];
      const size_t first = result.first_row[j];
      const size_t n = owner.proposals.size();
      const size_t logit_rows = vocab_ == 0 ? 0 : result.logits.size() / vocab_;
      if (first >= logit_rows || n >= logit_rows - first) {
        return false;
      }
      Session& session = sessions_.at(owner.sid);
      const bool argmax = greedy(session);
      size_t k = 0;
      Token correction = 0;
      bool terminal = false;
      bool constraint_failed = false;
      if (!attempt([&] {
            // The anchor is an input, not an output of this step. Runner has
            // already accepted it (or opened a fresh generation cursor).
            const auto& constraint = session.sampling.constraint;
            auto cursor = constraint ? constraint->fork() : nullptr;
            if (constraint && (!cursor || cursor->terminated())) {
              constraint_failed = true;
              return false;
            }
            for (;; ++k) {
              float* logits = result.logits.data() + (first + k) * vocab_;
              const bool restricted = cursor && !cursor->unrestricted_next();
              if (restricted) {
                if (!mask_.fill(*cursor, vocab_)) {
                  constraint_failed = true;
                  return false;
                }
                const auto masked = mask_.apply_checked(logits, vocab_);
                if (masked != TokenMask::ApplyResult::Applied) {
                  constraint_failed =
                      masked == TokenMask::ApplyResult::NoCandidate;
                  return false;
                }
              }
              const std::optional<Token> drawn = argmax
                  ? static_cast<Token>(
                        std::max_element(logits, logits + vocab_) - logits)
                  : target_->sample(
                        owner.sid,
                        logits,
                        frontiers[j] + 1 + static_cast<Position>(k));
              if (!drawn || *drawn >= vocab_ ||
                  (restricted && !mask_.allows(*drawn))) {
                return false; // The sampler did not return a valid target draw.
              }
              if (cursor && !cursor->accept(*drawn)) {
                constraint_failed = true;
                return false;
              }
              terminal = cursor && cursor->terminated();
              if (terminal || k == n || *drawn != owner.proposals[k]) {
                // The last prediction stays pending, even when a draft hit
                // the terminal token. No bonus draw follows a terminal.
                correction = *drawn;
                return true;
              }
            }
          })) {
        // No row from this owner, not even the anchor, is reported to Runner.
        // Continue with the others only after the target confirms a clean
        // empty commit at the original frontier. Its tap lease remains live.
        if (!constraint_failed ||
            !attempt([&] { return target_->commit(owner.sid, {}); })) {
          return false;
        }
        abandon.committed[j] = true;
        if (target_->frontier(owner.sid) != frontiers[j]) {
          return false;
        }
        reject_constraint(session);
        out.outputs.at(inputs.at(j)) = Output::constraint_error(owner.sid);
        continue;
      }
      std::vector<int32_t> path(k + 1);
      std::iota(path.begin(), path.end(), 0);
      // A commit that throws fails the batch as a refused one does.
      if (!attempt([&] { return target_->commit(owner.sid, path); })) {
        return false;
      }
      abandon.committed[j] = true;
      if (target_->frontier(owner.sid) !=
          frontiers[j] + 1 + static_cast<Position>(k)) {
        return false;
      }

      Output& output = out.outputs.at(inputs.at(j)).emplace();
      output.sid = owner.sid;
      output.tokens.assign(
          owner.proposals.begin(), owner.proposals.begin() + k);
      output.tokens.push_back(correction);

      if (log_stats_) {
        for (Stats* stats : {&session.stats, &totals_}) {
          stats->proposed += n;
          stats->accepted += k;
          ++stats->verifies;
        }
      }
      session.pending = correction;
      session.proposals.reset();
      if (!refresh_draft(session)) {
        continue;
      }
      std::vector<Token> committed{owner.anchor};
      committed.insert(
          committed.end(), output.tokens.begin(), output.tokens.end() - 1);
      accepted.emplace_back(&session, k);
      ContextRows rows;
      if (taps_) {
        if (const size_t tapped = leased_rows(
                result.lease, owner.sid, first, k + 1, frontiers[j]);
            tapped != k + 1) {
          const TapLease& lease = result.lease;
          const bool misplaced = lease.taps &&
              lease.map.size() == lease.taps->rows() &&
              first + tapped < lease.map.size();
          refuse_taps(session, owner.sid, k + 1, tapped, misplaced);
          continue;
        }
        rows = ContextRows{result.lease.taps, first, k + 1};
      }
      if (const int max_n = drafts_within_limit(target_->frontier(owner.sid));
          !terminal && max_n > 0) {
        ahead.emplace_back(
            owner.sid,
            request(
                session,
                frontiers[j],
                std::move(committed),
                std::move(rows),
                correction,
                max_n));
      } else if (plain_drafter_) {
        observed.push_back(
            {*session.draft, frontiers[j], std::move(committed), rows});
        observers.push_back(&session);
      } else {
        drop(session);
      }
    }
    // A drafter that keeps acceptance statistics proposes on updated ones.
    for (const auto& [session, k] : accepted) {
      if (refresh_draft(*session) && !attempt([&, s = session, n = k] {
            drafter_->on_accept(*s->draft, n);
            return true;
          })) {
        drop(*session);
      }
    }
    propose(ahead);
    std::vector<CommittedSpan> spans;
    std::vector<Session*> owners_observed;
    for (size_t j = 0; j < observed.size(); ++j) {
      if (refresh_draft(*observers[j])) {
        spans.push_back(std::move(observed[j]));
        owners_observed.push_back(observers[j]);
      }
    }
    if (!spans.empty() && !attempt([&] { return drafter_->observe(spans); })) {
      for (Session* session : owners_observed) {
        drop(*session);
      }
    }
    return true;
  }

  std::unique_ptr<SpeculativeTarget> target_;
  std::unique_ptr<Drafter> drafter_;
  Executor& base_;
  const bool taps_;
  const bool committed_tokens_;
  const bool plain_drafter_;
  const bool log_stats_;
  const std::function<void(const std::string&)> on_stats_;
  const bool samples_by_position_;
  const size_t max_verify_rows_;
  const size_t max_owners_;
  const size_t max_rows_;
  const size_t vocab_;
  int n_draft_ = 0;
  Stats totals_;
  TokenMask mask_;
  // Every verify writes here, so a target can reuse its logits' storage.
  VerifyResult verified_;
  // Whether the target refused the call that failed this execute.
  bool target_refused_ = false;
  std::unordered_map<SessionId, Session> sessions_;
};

} // namespace

std::unique_ptr<Executor> make_speculative_executor(
    std::unique_ptr<SpeculativeTarget> target,
    std::unique_ptr<Drafter> drafter,
    // A config is copied once per executor, when it is built.
    // @lint-ignore CLANGTIDY performance-unnecessary-value-param
    SpeculativeConfig config) {
  if (!target || !drafter) {
    return nullptr;
  }
  return std::make_unique<SpeculativeExecutor>(
      std::move(target), std::move(drafter), config);
}

} // namespace speculative
} // namespace batching
} // namespace llm
} // namespace extension
} // namespace executorch

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The batching API is ET_EXPERIMENTAL (deprecated-as-experimental); this
// file tests it.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/batching/runner.h>
#include <executorch/extension/llm/batching/speculative/speculative.h>
#include <executorch/extension/llm/batching/test/script_constraint.h>
#include <executorch/extension/llm/batching/token_mask.h>
#include <executorch/extension/llm/sampler/sampler.h>
#include <executorch/runtime/platform/assert.h>
#include <executorch/runtime/platform/log.h>
#include <executorch/runtime/platform/platform.h>
#include <executorch/runtime/platform/runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
// Reported here for the fixture config copied once per executor below.
// @lint-ignore CLANGTIDY performance-unnecessary-value-param
#include <vector>

#include <gtest/gtest.h>

// The tests use the experimental API they test, as cache_test.cpp does.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace batching = ::executorch::extension::llm::batching;
namespace speculative = ::executorch::extension::llm::batching::speculative;

namespace {

constexpr batching::Token kVocab = 64;
constexpr std::chrono::seconds kTimeout{5};

// A size as a position; the toy sessions stay far below its range.
batching::Position to_position(size_t n) {
  ET_CHECK_MSG(
      n <= static_cast<size_t>(std::numeric_limits<batching::Position>::max()),
      "a toy session outgrew a position");
  return static_cast<batching::Position>(n);
}

// The toy model: the next token is a hash of the whole prefix.
batching::Token next_token(const std::vector<batching::Token>& prefix) {
  std::uint64_t h = 1469598103934665603ull;
  for (const batching::Token t : prefix) {
    h = (h ^ (t + 1)) * 1099511628211ull;
  }
  return (h >> 17) % kVocab;
}

// Sampling at temperature > 0 never picks the greedy token, so a temperature
// session decoded greedily is caught.
batching::Token sampled_token(
    const std::vector<batching::Token>& prefix,
    std::uint64_t seed) {
  return (next_token(prefix) + 1 + (seed + prefix.size()) % (kVocab - 1)) %
      kVocab;
}

// SplitMix64 of (seed, n): one draw's generator state, never zero.
std::uint64_t draw_state(std::uint64_t seed, std::uint64_t n) {
  std::uint64_t z = seed + 0x9e3779b97f4a7c15ull * (n + 1);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return z == 0 ? 1 : z;
}

std::vector<batching::Token> greedy(
    std::vector<batching::Token> prefix,
    size_t n) {
  std::vector<batching::Token> out;
  for (size_t i = 0; i < n; ++i) {
    out.push_back(next_token(prefix));
    prefix.push_back(out.back());
  }
  return out;
}

std::vector<batching::Token> tokens(int n, batching::Token first = 10) {
  std::vector<batching::Token> result(n);
  std::iota(result.begin(), result.end(), first);
  return result;
}

std::vector<batching::Token> concat(
    std::vector<batching::Token> a,
    const std::vector<batching::Token>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// Tap rows of the toy target: the token and position of each row, valid while
// the target's clock still reads the stamp it was written at.
class ToyTaps : public speculative::TapRows {
 public:
  ToyTaps(
      std::shared_ptr<const std::uint64_t> clock,
      std::vector<batching::Token> tokens,
      std::vector<speculative::TapRow> map)
      : clock_(std::move(clock)),
        stamp_(*clock_),
        tokens(std::move(tokens)),
        map(std::move(map)) {}

  size_t rows() const override {
    return tokens.size();
  }

  bool live() const {
    return *clock_ == stamp_;
  }

 private:
  std::shared_ptr<const std::uint64_t> clock_;
  std::uint64_t stamp_;

 public:
  const std::vector<batching::Token> tokens;
  const std::vector<speculative::TapRow> map;
};

// A prepared prompt whose rows the toy target reads as these tokens, where a
// real one would carry embedding rows and no token ids.
class ToyPrepared : public batching::PreparedInput {
 public:
  explicit ToyPrepared(std::vector<batching::Token> rows)
      : rows(std::move(rows)) {}

  static const void* toy_kind() {
    static char kKind;
    return &kKind;
  }

  const void* kind() const override {
    return toy_kind();
  }

  size_t size() const override {
    return rows.size();
  }

  std::shared_ptr<const batching::PreparedInput> suffix(
      size_t start) const override {
    if (start >= rows.size()) {
      return nullptr;
    }
    return std::make_shared<const ToyPrepared>(
        std::vector<batching::Token>(rows.begin() + start, rows.end()));
  }

  const std::vector<batching::Token> rows;
};

// The tokens the toy target reads for an input's backing, token ids and
// prepared rows alike; null for any other backing.
const std::vector<batching::Token>* backing(const batching::Input& input) {
  if (const auto* ids = std::get_if<batching::TokenInputPtr>(&input.payload)) {
    return ids->get();
  }
  const auto& prepared = std::get<batching::PreparedInputPtr>(input.payload);
  if (!prepared || prepared->kind() != ToyPrepared::toy_kind()) {
    return nullptr;
  }
  return &static_cast<const ToyPrepared&>(*prepared).rows;
}

class ToyTarget : public speculative::SpeculativeTarget {
 public:
  struct Sequence {
    std::vector<batching::Token> history;
    float temperature = 0.0f;
    batching::SamplingParams params;
    std::uint64_t seed = 0;
    // Draws so far, for sequential_draws.
    std::uint64_t draws = 0;
    // Rows the last verify wrote past the frontier, until commit.
    std::vector<batching::Token> verified;
  };

  batching::Executor& executor() override {
    return sessions_;
  }

  bool check(const batching::BatchInput& batch, speculative::TargetPlan& plan)
      const override {
    std::map<batching::SessionId, batching::Position> cursors;
    for (const batching::Input& input : batch.inputs) {
      const auto it = sequences.find(input.sid);
      if (it == sequences.end() || stuck.count(input.sid)) {
        return false;
      }
      const std::vector<batching::Token>* tokens = backing(input);
      if (tokens == nullptr || input.offset + input.size > tokens->size()) {
        return false;
      }
      const batching::Position start =
          input.position + to_position(input.offset);
      const batching::Position held = to_position(it->second.history.size());
      const auto [cursor, first] = cursors.try_emplace(input.sid, held);
      if (first && (start > held || (start == 0 && held > 0))) {
        return false;
      }
      if (!first && start != cursor->second) {
        return false;
      }
      if (first) {
        plan.expected_positions.emplace_back(input.sid, held);
      }
      if (first && start < held) {
        plan.rewinds.emplace_back(input.sid, start);
      }
      cursor->second = start + to_position(input.size);
    }
    return true;
  }

  bool apply(const speculative::TargetPlan& plan) override {
    for (const auto& [sid, position] : plan.expected_positions) {
      if (frontier(sid) != position) {
        return false;
      }
    }
    for (const auto& [sid, position] : plan.rewinds) {
      sequences.at(sid).history.resize(position);
    }
    return true;
  }

  bool run(
      const batching::BatchInput& plain,
      batching::BatchOutput& out,
      speculative::TapLease& lease) override {
    ++*clock_;
    if (out_of_memory) {
      out.refused = true;
      return false;
    }
    const bool untapped = untapped_run == ++runs;
    std::vector<batching::Token> rows;
    std::vector<speculative::TapRow> map;
    out.outputs.clear();
    for (size_t j = 0; j < plain.inputs.size(); ++j) {
      const batching::Input& input = plain.inputs[j];
      if (stuck.count(input.sid)) {
        return false;
      }
      Sequence& sequence = sequences.at(input.sid);
      const batching::Position start =
          input.position + to_position(input.offset);
      if (start > static_cast<batching::Position>(sequence.history.size())) {
        return false;
      }
      sequence.history.resize(start);
      const auto& payload = *backing(input);
      const bool tapped = !untapped && (!tapped_inputs || j < *tapped_inputs);
      for (size_t k = 0; k < input.size; ++k) {
        sequence.history.push_back(payload[input.offset + k]);
        if (!tapped) {
          continue;
        }
        rows.push_back(sequence.history.back());
        map.push_back(
            {j, input.sid, start + static_cast<batching::Position>(k)});
      }
      out.outputs.emplace_back(std::nullopt);
      if (input.produce_output) {
        if (const auto& cursor = sequence.params.constraint) {
          auto logits = shaped_logits(sequence.history);
          batching::TokenMask mask;
          const auto status = mask.fill(*cursor, kVocab)
              ? mask.apply_checked(logits.data(), kVocab)
              : batching::TokenMask::ApplyResult::NoCandidate;
          if (status == batching::TokenMask::ApplyResult::InvalidLogits) {
            return false;
          }
          if (status == batching::TokenMask::ApplyResult::NoCandidate) {
            out.outputs.back() = batching::Output::constraint_error(input.sid);
            continue;
          }
          out.outputs.back() = batching::Output{
              input.sid,
              {draw(
                  sequence,
                  logits.data(),
                  to_position(sequence.history.size()))}};
        } else {
          out.outputs.back() = batching::Output{input.sid, {produce(sequence)}};
        }
      }
    }
    if (untapped || tapped_inputs == size_t{0}) {
      return true;
    }
    if (swap_tap_positions && map.size() >= 2) {
      std::swap(map[0].position, map[1].position);
    }
    lease.map = map;
    lease.taps =
        std::make_shared<ToyTaps>(clock_, std::move(rows), std::move(map));
    return true;
  }

  bool verify(
      const std::vector<speculative::VerifyOwner>& owners,
      speculative::VerifyResult& out) override {
    ++*clock_;
    if (out_of_memory) {
      out.refused = true;
      return false;
    }
    if (refuse_verify) {
      ++refused_verifies;
      return false;
    }
    if (stick_on_verify) {
      // A failed rollback: the owner's cache state is unverifiable, so the
      // target refuses it from now on.
      for (const speculative::VerifyOwner& owner : owners) {
        if (owner.sid == *stick_on_verify) {
          stuck.insert(owner.sid);
          ++refused_verifies;
          return false;
        }
      }
    }
    size_t rows = 0;
    for (const speculative::VerifyOwner& owner : owners) {
      rows += 1 + owner.proposals.size();
      if (!owner.parents.empty() || !sequences.count(owner.sid)) {
        return false;
      }
    }
    if (rows > max_rows) {
      return false;
    }
    for (const speculative::VerifyOwner& owner : owners) {
      if (max_tokens > 0 &&
          frontier(owner.sid) + 1 +
                  static_cast<batching::Position>(owner.proposals.size()) >
              max_tokens) {
        return false;
      }
    }
    std::vector<batching::Token> tap_tokens;
    std::vector<speculative::TapRow> map;
    handed_logits.push_back(out.logits.size());
    out.first_row.clear();
    std::vector<size_t>& widths = verified_widths.emplace_back();
    for (const speculative::VerifyOwner& owner : owners) {
      widths.push_back(owner.proposals.size());
    }
    out.logits.assign(rows * kVocab, 0.0f);
    for (size_t j = 0; j < owners.size(); ++j) {
      Sequence& sequence = sequences.at(owners[j].sid);
      sequence.verified = concat({owners[j].anchor}, owners[j].proposals);
      out.first_row.push_back(tap_tokens.size());
      std::vector<batching::Token> prefix = sequence.history;
      for (size_t i = 0; i < sequence.verified.size(); ++i) {
        prefix.push_back(sequence.verified[i]);
        float* row = out.logits.data() + tap_tokens.size() * kVocab;
        if (shape.empty()) {
          row[next_token(prefix)] = 1.0f;
        } else {
          auto logits = shaped_logits(prefix);
          std::copy(logits.begin(), logits.end(), row);
          if (eager_draws && sequence.temperature > 0.0f) {
            const auto position = to_position(sequence.history.size() + i + 1);
            eager_[{owners[j].sid, position}] =
                draw(sequence, logits.data(), position);
          }
        }
        map.push_back(
            {j,
             owners[j].sid,
             static_cast<batching::Position>(sequence.history.size() + i)});
        tap_tokens.push_back(sequence.verified[i]);
      }
      ++verifies[owners[j].sid];
    }
    out.lease.map = map;
    out.lease.taps = std::make_shared<ToyTaps>(
        clock_, std::move(tap_tokens), std::move(map));
    if (short_lease) {
      out.lease.map.pop_back();
    }
    if (wrapping_first_row) {
      out.first_row.front() = std::numeric_limits<size_t>::max() / kVocab;
    }
    verify_taps = out.lease.taps;
    if (fail_after_writing) {
      ++refused_verifies;
      for (const speculative::VerifyOwner& owner : owners) {
        sequences.at(owner.sid).verified.clear();
      }
      return false;
    }
    return true;
  }

  bool commit(batching::SessionId sid, const std::vector<int32_t>& path)
      override {
    Sequence& sequence = sequences.at(sid);
    std::vector<int32_t> chain(path.size());
    std::iota(chain.begin(), chain.end(), 0);
    if (path != chain || path.size() > sequence.verified.size() ||
        (fail_commit && *fail_commit == sid && !path.empty()) ||
        (fail_abandon && *fail_abandon == sid && path.empty())) {
      ++refused_commits;
      return false;
    }
#if ET_HAS_EXCEPTIONS
    if (throw_commit && *throw_commit == sid && !path.empty()) {
      throw std::runtime_error("toy commit failure");
    }
#endif
    sequence.history.insert(
        sequence.history.end(),
        sequence.verified.begin(),
        sequence.verified.begin() + path.size());
    sequence.verified.clear();
    commits.emplace_back(sid, path);
    return true;
  }

  batching::Position frontier(batching::SessionId sid) const override {
    const auto it = sequences.find(sid);
    return it == sequences.end() ? -1 : to_position(it->second.history.size());
  }

  batching::Position max_session_tokens() const override {
    return max_tokens;
  }

  size_t max_step_rows() const override {
    return max_rows;
  }

  size_t max_session_verify_rows() const override {
    return session_rows;
  }

  int32_t vocab_size() const override {
    return kVocab;
  }

  bool samples_masked_verify_rows() const override {
    return !eager_draws;
  }

  bool samples_by_position() const override {
    return !shape.empty();
  }

  std::optional<batching::Token> sample(
      batching::SessionId sid,
      float* logits,
      batching::Position position) override {
    const auto it = sequences.find(sid);
    if (it == sequences.end() || shape.empty()) {
      return std::nullopt;
    }
#if ET_HAS_EXCEPTIONS
    if (throw_sample && *throw_sample == sid) {
      throw std::runtime_error("toy sample failure");
    }
#endif
    if (eager_draws) {
      const auto drawn = eager_.find({sid, position});
      if (drawn == eager_.end()) {
        return std::nullopt;
      }
      return drawn->second;
    }
    return draw(it->second, logits, position);
  }

  // Logits a shape rotated to peak at next_token(prefix); the same for a
  // prefix whatever call computes them.
  std::vector<float> shaped_logits(
      const std::vector<batching::Token>& prefix) const {
    std::vector<float> logits(kVocab);
    const batching::Token peak = next_token(prefix);
    for (batching::Token j = 0; j < kVocab; ++j) {
      logits[(peak + j) % kVocab] = shape[j];
    }
    return logits;
  }

  int verify_calls() const {
    int total = 0;
    for (const auto& [sid, n] : verifies) {
      total += n;
    }
    return total;
  }

  size_t max_rows = 64;
  size_t session_rows = 0;
  batching::Position max_tokens = 0;
  // A clone one position short of what was asked.
  bool short_clone = false;
  // What the target-only executor's idle hook reports, and how often it ran.
  batching::IdleMaintenanceResult idle_result =
      batching::IdleMaintenanceResult::Ok;
  int idle_calls = 0;
  // Refuses this session's non-empty commits.
  std::optional<batching::SessionId> fail_commit;
  std::optional<batching::SessionId> fail_abandon;
  std::optional<batching::SessionId> throw_commit;
  // Throws from every draw of this session's rows.
  std::optional<batching::SessionId> throw_sample;
  std::optional<batching::SessionId> stick_on_verify;
  std::set<batching::SessionId> stuck;
  // Refuses every verify before writing anything.
  bool refuse_verify = false;
  // Refuses every run and verify before writing anything, reporting it
  // refused, as a target short of device memory does.
  bool out_of_memory = false;
  // Refuses every verify after filling its result, lease included.
  bool fail_after_writing = false;
  // Leases one map entry fewer than the verify's tap rows.
  bool short_lease = false;
  // Taps only the first this many inputs of each run; 0 leases nothing.
  std::optional<size_t> tapped_inputs;
  // Swaps the positions of each run's first two tap rows.
  bool swap_tap_positions = false;
  // Leases nothing on this run, counting runs from 1.
  std::optional<int> untapped_run;
  // Reports the first owner's rows at an offset whose logits would wrap.
  bool wrapping_first_row = false;
  // kVocab logits by distance from next_token(prefix), largest first; set,
  // the target samples by position from shaped_logits.
  std::vector<float> shape;
  // Control: draws follow a per-session counter instead of the position.
  bool sequential_draws = false;
  // Draws every sampled verify row when it verifies, as a sampler of all rows
  // at once would; sample() returns those draws.
  bool eager_draws = false;

  std::map<batching::SessionId, Sequence> sequences;
  std::map<batching::SessionId, int> verifies;
  // Each verify's proposals per owner, in owner order.
  std::vector<std::vector<size_t>> verified_widths;
  // The size of the logits each verify was handed, and its last tap rows.
  std::vector<size_t> handed_logits;
  std::weak_ptr<const speculative::TapRows> verify_taps;
  std::vector<std::pair<batching::SessionId, std::vector<int32_t>>> commits;
  int refused_commits = 0;
  int refused_verifies = 0;
  int runs = 0;

 private:
  std::map<std::pair<batching::SessionId, batching::Position>, batching::Token>
      eager_;

  batching::Token produce(Sequence& sequence) {
    if (!(sequence.temperature > 0.0f)) {
      return next_token(sequence.history);
    }
    if (shape.empty()) {
      return sampled_token(sequence.history, sequence.seed);
    }
    auto logits = shaped_logits(sequence.history);
    return draw(sequence, logits.data(), to_position(sequence.history.size()));
  }

  batching::Token
  draw(Sequence& sequence, float* logits, batching::Position position) {
    const std::uint64_t n = sequential_draws
        ? sequence.draws++
        : static_cast<std::uint64_t>(position);
    const batching::SamplingParams& params = sequence.params;
    ::executorch::extension::llm::Sampler sampler(
        kVocab, params.temperature, params.top_p, draw_state(sequence.seed, n));
    sampler.set_topk(params.top_k);
    return sampler.sample(logits);
  }

  // The target-only executor over the same sequences.
  class Sessions : public batching::Executor {
   public:
    explicit Sessions(ToyTarget& target) : target_(target) {}

    bool supports_token_constraints() const override {
      return !target_.shape.empty();
    }

    batching::IdleMaintenanceResult on_idle() override {
      ++target_.idle_calls;
      return target_.idle_result;
    }

    std::optional<batching::SessionId> open_session() override {
      target_.sequences[next_];
      return next_++;
    }

    void close_session(batching::SessionId session) override {
      target_.sequences.erase(session);
    }

    std::optional<batching::SessionId> clone(
        batching::SessionId source,
        batching::Position upto) override {
      const auto it = target_.sequences.find(source);
      if (it == target_.sequences.end() || upto <= 0 ||
          upto > static_cast<batching::Position>(it->second.history.size())) {
        return std::nullopt;
      }
      Sequence copy;
      copy.history.assign(
          it->second.history.begin(),
          it->second.history.begin() + upto - (target_.short_clone ? 1 : 0));
      target_.sequences[next_] = std::move(copy);
      return next_++;
    }

    void set_sampling(
        batching::SessionId session,
        const batching::SamplingParams& params,
        std::optional<std::uint64_t> seed) override {
      Sequence& sequence = target_.sequences.at(session);
      sequence.temperature = params.temperature;
      sequence.params = params;
      sequence.seed = seed.value_or(0);
      sequence.draws = 0;
    }

    bool execute(const batching::BatchInput& batch, batching::BatchOutput& out)
        override {
      speculative::TargetPlan plan;
      speculative::TapLease lease;
      return target_.check(batch, plan) && target_.apply(plan) &&
          target_.run(batch, out, lease);
    }

   private:
    ToyTarget& target_;
    batching::SessionId next_ = 1;
  };

  std::shared_ptr<std::uint64_t> clock_ = std::make_shared<std::uint64_t>(0);
  Sessions sessions_{*this};
};

// Drafts with the toy model itself, right except where `hit` says otherwise,
// and records every contract breach it sees instead of trusting the caller.
class ToyDrafter : public speculative::Drafter {
 public:
  speculative::DrafterRequirements requirements() const override {
    return {taps, reads_tokens};
  }

  std::optional<speculative::DraftHandle> open() override {
    if (static_cast<int>(sequences_.size()) >= capacity) {
      return std::nullopt;
    }
    sequences_[next_id_] = {};
    return speculative::DraftHandle{next_id_++, epoch_};
  }

  void close(speculative::DraftHandle draft) override {
    if (valid(draft, "close")) {
      sequences_.erase(draft.id);
      ++closes;
    }
  }

  std::optional<speculative::DraftHandle> clone(
      speculative::DraftHandle draft,
      batching::Position upto) override {
    if (!valid(draft, "clone") ||
        upto > static_cast<batching::Position>(sequences_[draft.id].size()) ||
        static_cast<int>(sequences_.size()) >= capacity) {
      return std::nullopt;
    }
    ++clones;
    auto& source = sequences_[draft.id];
    sequences_[next_id_].assign(source.begin(), source.begin() + upto);
    return speculative::DraftHandle{next_id_++, epoch_};
  }

  bool rewind(speculative::DraftHandle draft, batching::Position position)
      override {
    if (!valid(draft, "rewind") ||
        position >
            static_cast<batching::Position>(sequences_[draft.id].size())) {
      return false;
    }
    sequences_[draft.id].resize(position);
    return true;
  }

  std::optional<batching::Position> pos(
      speculative::DraftHandle draft) const override {
    const auto it = sequences_.find(draft.id);
    if (draft.epoch != epoch_ || it == sequences_.end()) {
      return std::nullopt;
    }
    return it->second.size();
  }

  std::uint64_t epoch() const override {
    return epoch_;
  }

  bool observe(const std::vector<speculative::CommittedSpan>& spans) override {
    bool ok = true;
    for (const speculative::CommittedSpan& span : spans) {
      ok = take(span) && ok;
    }
    ++observe_calls;
    return ok && !fail_observe;
  }

  bool propose(
      const std::vector<speculative::ProposeRequest>& requests,
      std::vector<speculative::Proposal>& out) override {
    for (const speculative::ProposeRequest& request : requests) {
      if (fail_id && request.context.draft.id == *fail_id) {
        fail_id.reset();
        ++epoch_;
        sequences_.clear();
        return false;
      }
    }
    events.emplace_back("propose");
#if ET_HAS_EXCEPTIONS
    if (throw_on_propose) {
      throw std::runtime_error("toy drafter failure");
    }
#endif
    for (const speculative::ProposeRequest& request : requests) {
      if (!take(request.context)) {
        return false;
      }
      requested.push_back(request.max_n);
      std::vector<batching::Token> prefix =
          concat(sequences_[request.context.draft.id], {request.anchor});
      speculative::Proposal proposal;
      for (int i = 0; i < (empty ? 0 : request.max_n); ++i) {
        batching::Token t = next_token(prefix);
        if (!hit(static_cast<batching::Position>(prefix.size()))) {
          t = (t + 1) % kVocab;
        }
        proposal.tokens.push_back(t);
        prefix.push_back(t);
        if (tree) {
          proposal.parents.push_back(i);
        }
        if (with_q) {
          proposal.q.push_back({{t, 1.0f}});
        }
      }
      out.push_back(std::move(proposal));
    }
    return true;
  }

  void on_accept(speculative::DraftHandle draft, size_t accepted) override {
    if (valid(draft, "on_accept")) {
      accepts.push_back(accepted);
      events.emplace_back("accept");
    }
  }

  int max_draft() const override {
    return max_drafts;
  }

  int max_owners() const override {
    return owners;
  }

  int open_count() const {
    return to_position(sequences_.size());
  }

  std::vector<std::string> taps{"hidden"};
  int max_drafts = 4;
  int owners = 8;
  int capacity = 64;
  std::function<bool(batching::Position)> hit = [](batching::Position) {
    return true;
  };
  // The next propose naming this handle fails and resets the drafter.
  std::optional<std::uint64_t> fail_id;
  bool fail_observe = false;
  // Proposes each chain with its parents spelled out.
  bool tree = false;
  // Proposes each token with a draft probability.
  bool with_q = false;
  // Proposes nothing.
  bool empty = false;
  // Throws from every propose.
  bool throw_on_propose = false;
  // Reads token ids; without, drafts from the tokens its tap rows hold.
  bool reads_tokens = true;

  std::vector<std::string> errors;
  std::vector<size_t> accepts;
  // Every span's tokens, in the order spans were handed over.
  std::vector<batching::Token> handed;
  int clones = 0;
  int closes = 0;
  int observe_calls = 0;
  // Each request's max_n, in order.
  std::vector<int> requested;
  // "propose" per call and "accept" per on_accept, in order.
  std::vector<std::string> events;

 private:
  bool valid(speculative::DraftHandle draft, const std::string& call) {
    if (draft.epoch != epoch_) {
      errors.push_back(call + ": old epoch");
      return false;
    }
    if (!sequences_.count(draft.id)) {
      errors.push_back(call + ": unknown handle");
      return false;
    }
    return true;
  }

  // Appends a span, checking it continues what is held and that each tap row
  // is live and belongs to its token.
  bool take(const speculative::CommittedSpan& span) {
    if (!valid(span.draft, "span")) {
      return false;
    }
    auto& held = sequences_[span.draft.id];
    if (span.start != static_cast<batching::Position>(held.size())) {
      errors.emplace_back("span: gap");
      return false;
    }
    if (taps.empty()) {
      if (span.taps.taps || span.taps.rows) {
        errors.emplace_back("span: unrequested taps");
        return false;
      }
    } else if (!span.tokens.empty()) {
      const auto* rows = static_cast<const ToyTaps*>(span.taps.taps.get());
      if (!rows || span.taps.rows != span.tokens.size()) {
        errors.emplace_back("span: missing taps");
        return false;
      }
      if (!rows->live()) {
        errors.emplace_back("span: stale lease");
        return false;
      }
      for (size_t i = 0; i < span.tokens.size(); ++i) {
        const size_t r = span.taps.first + i;
        if (r >= rows->rows() ||
            (reads_tokens && rows->tokens[r] != span.tokens[i]) ||
            rows->map[r].position !=
                span.start + static_cast<batching::Position>(i)) {
          errors.emplace_back("span: wrong tap row");
          return false;
        }
      }
    }
    handed.insert(handed.end(), span.tokens.begin(), span.tokens.end());
    const auto* rows = static_cast<const ToyTaps*>(span.taps.taps.get());
    for (size_t i = 0; i < span.tokens.size(); ++i) {
      held.push_back(
          reads_tokens || !rows ? span.tokens[i]
                                : rows->tokens[span.taps.first + i]);
    }
    return true;
  }

  std::map<std::uint64_t, std::vector<batching::Token>> sequences_;
  std::uint64_t next_id_ = 1;
  std::uint64_t epoch_ = 0;
};

struct Spec {
  explicit Spec(
      const std::function<void(ToyTarget&, ToyDrafter&)>& setup = {},
      speculative::SpeculativeConfig config = {}) {
    auto t = std::make_unique<ToyTarget>();
    auto d = std::make_unique<ToyDrafter>();
    if (setup) {
      setup(*t, *d);
    }
    target = t.get();
    drafter = d.get();
    executor = speculative::make_speculative_executor(
        std::move(t),
        std::move(d),
        // Each fixture builds one executor from one config.
        // @lint-ignore CLANGTIDY performance-unnecessary-value-param
        config);
  }

  ToyTarget* target;
  ToyDrafter* drafter;
  std::unique_ptr<batching::Executor> executor;
};

// One session as the runner drives it: `pending` is the last emitted token,
// fed back at `position` with the next input.
struct Stream {
  batching::SessionId sid = 0;
  batching::Position position = 0;
  std::optional<batching::Token> pending;
  std::vector<batching::Token> out;
};

batching::Input input_for(
    const Stream& stream,
    std::vector<batching::Token> tokens) {
  const size_t n = tokens.size();
  return batching::Input{
      stream.sid,
      true,
      0,
      n,
      std::make_shared<const std::vector<batching::Token>>(std::move(tokens)),
      stream.position};
}

// Runs one turn per stream in shared batches until each has emitted `n`
// tokens, dropping what a burst produced past that, as the runner does.
bool turn(
    batching::Executor& executor,
    const std::vector<Stream*>& streams,
    const std::vector<std::vector<batching::Token>>& deltas,
    size_t n) {
  batching::BatchInput batch;
  std::map<batching::SessionId, Stream*> by_sid;
  std::map<batching::SessionId, size_t> emitted;
  for (size_t k = 0; k < streams.size(); ++k) {
    Stream& stream = *streams[k];
    by_sid[stream.sid] = &stream;
    batch.inputs.push_back(input_for(
        stream,
        stream.pending ? concat({*stream.pending}, deltas[k]) : deltas[k]));
  }
  while (!batch.inputs.empty()) {
    batching::BatchOutput out;
    if (!executor.execute(batch, out)) {
      return false;
    }
    batching::BatchInput next;
    for (size_t i = 0; i < batch.inputs.size(); ++i) {
      const batching::Input& input = batch.inputs[i];
      Stream& stream = *by_sid[input.sid];
      const auto& produced = out.outputs[i]->tokens;
      const size_t keep = std::min(produced.size(), n - emitted[input.sid]);
      stream.out.insert(
          stream.out.end(), produced.begin(), produced.begin() + keep);
      stream.position =
          input.position + to_position(input.offset + input.size + keep) - 1;
      stream.pending = produced[keep - 1];
      emitted[input.sid] += keep;
      if (emitted[input.sid] < n) {
        next.inputs.push_back(input_for(stream, {*stream.pending}));
      }
    }
    batch = std::move(next);
  }
  return true;
}

Stream open(batching::Executor& executor, float temperature = 0.0f) {
  Stream stream;
  stream.sid = *executor.open_session();
  executor.set_sampling(stream.sid, {temperature}, 7);
  return stream;
}

using batching::testing::ScriptConstraint;

TEST(SpeculativeExecutorTest, ConstraintsMaskCorrectionsBonusAndTerminalDraft) {
  Spec spec([](ToyTarget& target, ToyDrafter&) {
    target.shape.resize(kVocab, -10.0f);
    target.shape[0] = 10.0f;
  });
  ASSERT_TRUE(spec.executor->supports_token_constraints());
  const auto prompt = tokens(4);
  // A greedy owner accepts one draft then needs a masked correction. A
  // sampled owner hits the entire block then needs a masked bonus.
  std::vector<Stream> streams;
  std::vector<std::vector<batching::Token>> scripts;
  std::vector<std::shared_ptr<ScriptConstraint>> cursors;
  batching::BatchInput prefill, decode;
  for (const size_t hits : {1u, 4u}) {
    const batching::Token anchor = hits == 1 ? 31 : 63;
    auto natural = greedy(concat(prompt, {anchor}), hits + 1);
    natural.back() = (natural.back() + 1) % kVocab;
    scripts.push_back(concat({anchor}, natural));
    cursors.push_back(std::make_shared<ScriptConstraint>(scripts.back()));
    // Alternate certified-free draft hits with masked rows on each fork.
    cursors.back()->free_positions = {1, 3};
    auto& stream = streams.emplace_back(open(*spec.executor));
    batching::SamplingParams params;
    params.temperature = hits == 1 ? 0.0f : 0.75f;
    params.top_k = 1;
    params.constraint = cursors.back();
    spec.executor->set_sampling(stream.sid, params, 17);
    prefill.inputs.push_back(input_for(stream, prompt));
    stream.position = to_position(prompt.size());
    decode.inputs.push_back(input_for(stream, {anchor}));
  }
  batching::BatchOutput out;
  ASSERT_TRUE(spec.executor->execute(prefill, out));
  for (size_t i = 0; i < streams.size(); ++i) {
    ASSERT_EQ(
        out.outputs.at(i)->tokens,
        std::vector<batching::Token>{scripts[i].front()});
    ASSERT_EQ(cursors[i]->position, 0u);
    ASSERT_TRUE(cursors[i]->accept(scripts[i].front())); // Runner retains it.
  }
  ASSERT_TRUE(spec.executor->execute(decode, out));
  for (size_t i = 0; i < streams.size(); ++i) {
    ASSERT_EQ(
        out.outputs.at(i)->tokens,
        (std::vector<batching::Token>{
            scripts[i].begin() + 1, scripts[i].end()}));
    ASSERT_EQ(cursors[i]->position, 1u);
    EXPECT_EQ(spec.target->verifies[streams[i].sid], 1);
  }

  // Reusing the pending anchor in a new generation does not advance its
  // fresh cursor. Its first legal token is a draft hit *and* terminal: return
  // just that token, without committing it or asking for another mask.
  auto& stream = streams.front();
  stream.position = spec.target->frontier(stream.sid);
  const auto pending = scripts.front().back();
  const auto terminal = next_token(
      concat(spec.target->sequences.at(stream.sid).history, {pending}));
  auto fresh = std::make_shared<ScriptConstraint>(
      std::vector<batching::Token>{terminal});
  fresh->free_positions = {0};
  batching::SamplingParams params;
  params.constraint = fresh;
  spec.executor->set_sampling(stream.sid, params, 17);
  ASSERT_TRUE(spec.executor->execute({{input_for(stream, {pending})}}, out));
  EXPECT_EQ(out.outputs.at(0)->tokens, std::vector<batching::Token>{terminal});
  EXPECT_EQ(fresh->position, 0u);
  EXPECT_EQ(spec.target->frontier(stream.sid), stream.position + 1);
  EXPECT_EQ(spec.target->verifies[stream.sid], 2);
}

TEST(
    SpeculativeExecutorTest,
    InvalidMaskAbandonsVerifyRatherThanDrawingUnmasked) {
  for (const bool failed_fill : {false, true}) {
    Spec spec([](ToyTarget& t, ToyDrafter&) { t.shape.assign(kVocab, 0.f); });
    Stream stream = open(*spec.executor);
    const auto prompt = tokens(4);
    ASSERT_TRUE(turn(*spec.executor, {&stream}, {prompt}, 1));
    // An out-of-vocabulary script token gives a valid, all-zero mask.
    auto cursor = std::make_shared<ScriptConstraint>(
        std::vector<batching::Token>{kVocab});
    cursor->fail_fill = failed_fill;
    batching::SamplingParams params;
    params.constraint = cursor;
    spec.executor->set_sampling(stream.sid, params, 17);
    batching::BatchOutput out;
    ASSERT_TRUE(
        spec.executor->execute({{input_for(stream, {*stream.pending})}}, out));
    EXPECT_EQ(cursor->position, 0u);
    EXPECT_EQ(spec.target->frontier(stream.sid), stream.position);
    ASSERT_TRUE(out.outputs.at(0));
    EXPECT_TRUE(out.outputs[0]->constraint_failed);
    EXPECT_TRUE(out.outputs[0]->tokens.empty());
    ASSERT_EQ(spec.target->verifies[stream.sid], 1);
    EXPECT_TRUE(spec.target->sequences.at(stream.sid).verified.empty());
  }
}

// A regular provider refusal after some successful accepts on a verify fork.
// The live cursor is never advanced by this executor.
class UnavailableCursor final : public batching::TokenConstraint {
 public:
  enum class At { PrefillMask, VerifyMask, Fork, Accept, Terminal };
  explicit UnavailableCursor(At at) : at_(at) {}
  std::unique_ptr<TokenConstraint> fork() const override {
    return at_ == At::Fork ? nullptr
                           : std::make_unique<UnavailableCursor>(*this);
  }
  bool terminated() const override {
    return at_ == At::Terminal;
  }
  bool unrestricted_next() const noexcept override {
    // Terminal must take precedence; otherwise fail after a successful free
    // hit.
    return at_ == At::Terminal || (at_ == At::VerifyMask && position == 0);
  }
  bool accept(batching::Token) override {
    if (at_ == At::Accept && position == 1)
      return false;
    ++position;
    return true;
  }
  bool fill_mask(int32_t* words, size_t n) const override {
    if (at_ == At::PrefillMask || (at_ == At::VerifyMask && position == 1)) {
      return false;
    }
    std::fill_n(words, n, -1);
    return true;
  }
  size_t position = 0;

 private:
  At at_;
};

TEST(SpeculativeExecutorTest, ConstraintUnavailableSettlesOnlyItsOwner) {
  const auto prompt = tokens(4);
  const auto natural = greedy(prompt, 12);
  using At = UnavailableCursor::At;
  for (auto at :
       {At::PrefillMask, At::VerifyMask, At::Fork, At::Accept, At::Terminal}) {
    const bool verify = at != At::PrefillMask;
    for (bool bad_first : {false, true}) {
      SCOPED_TRACE(
          ::testing::Message()
          << "refusal=" << static_cast<int>(at) << " bad_first=" << bad_first);
      Spec spec([](ToyTarget& t, ToyDrafter&) {
        t.shape.assign(kVocab, -10.0f);
        t.shape[0] = 10.0f;
      });
      Stream bad = open(*spec.executor), good = open(*spec.executor);
      batching::SamplingParams sample;
      sample.temperature = .75f;
      sample.top_k = 1;
      spec.executor->set_sampling(good.sid, sample, 17);
      if (verify) {
        ASSERT_TRUE(turn(*spec.executor, {&good, &bad}, {prompt, prompt}, 1));
        ASSERT_EQ(good.pending, natural[0]);
      }
      auto cursor = std::make_shared<UnavailableCursor>(at);
      sample.constraint = cursor;
      spec.executor->set_sampling(bad.sid, sample, 17);
      const auto rows =
          verify ? std::vector<batching::Token>{natural[0]} : prompt;
      const auto bad_input = input_for(bad, rows),
                 good_input = input_for(good, rows);
      batching::BatchOutput out;
      ASSERT_TRUE(spec.executor->execute(
          {bad_first ? std::vector<batching::Input>{bad_input, good_input}
                     : std::vector<batching::Input>{good_input, bad_input}},
          out));
      const auto& error = out.outputs.at(bad_first ? 0 : 1);
      const auto& peer = out.outputs.at(bad_first ? 1 : 0);
      ASSERT_TRUE(error && peer);
      EXPECT_EQ(error->sid, bad.sid);
      EXPECT_TRUE(error->constraint_failed);
      EXPECT_TRUE(error->tokens.empty());
      EXPECT_EQ(cursor->position, 0u);
      EXPECT_FALSE(spec.executor->clone(bad.sid, 1));
      EXPECT_EQ(spec.target->frontier(bad.sid), to_position(prompt.size()));
      EXPECT_TRUE(spec.target->sequences.at(bad.sid).verified.empty());
      if (verify) {
        EXPECT_EQ(
            std::count(
                spec.target->commits.begin(),
                spec.target->commits.end(),
                std::make_pair(bad.sid, std::vector<int32_t>{})),
            1);
      }
      ASSERT_EQ(peer->sid, good.sid);
      ASSERT_FALSE(peer->constraint_failed);
      const size_t first = verify ? 1 : 0;
      const size_t end = verify ? 6 : 1;
      ASSERT_EQ(
          peer->tokens,
          (std::vector<batching::Token>(
              natural.begin() + first, natural.begin() + end)));
      EXPECT_EQ(spec.drafter->open_count(), 1);
      spec.executor->close_session(bad.sid);
      good.position = spec.target->frontier(good.sid);
      ASSERT_EQ(good.position, to_position(prompt.size() + end - 1));
      ASSERT_TRUE(
          spec.executor->execute({{input_for(good, {natural[end - 1]})}}, out));
      ASSERT_TRUE(out.outputs.at(0));
      EXPECT_EQ(
          out.outputs[0]->tokens,
          (std::vector<batching::Token>(
              natural.begin() + end, natural.begin() + end + 5)));
      EXPECT_TRUE(spec.drafter->errors.empty());
    }
  }
}

// A local provider outcome is safe only after its target verify has really
// been abandoned. A cache that cannot settle it is still a failed batch.
TEST(SpeculativeExecutorTest, FailedConstraintRollbackRemainsABatchFailure) {
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.shape.assign(kVocab, 0.f); });
  auto bad = open(*spec.executor), healthy = open(*spec.executor);
  const auto prompt = tokens(4);
  ASSERT_TRUE(turn(*spec.executor, {&bad, &healthy}, {prompt, prompt}, 1));
  batching::SamplingParams params;
  params.constraint =
      std::make_shared<UnavailableCursor>(UnavailableCursor::At::Fork);
  spec.executor->set_sampling(bad.sid, params, 17);
  spec.target->fail_abandon = bad.sid;
  batching::BatchOutput out;
  EXPECT_FALSE(spec.executor->execute(
      {{input_for(bad, {*bad.pending}),
        input_for(healthy, {*healthy.pending})}},
      out));
  EXPECT_FALSE(out.refused);
  EXPECT_FALSE(out.outputs.at(0));
  EXPECT_FALSE(out.outputs.at(1));
  EXPECT_TRUE(spec.target->sequences.at(healthy.sid).verified.empty());
}

TEST(SpeculativeExecutorTest, MalformedRestrictedVerifyFailsTheSharedStep) {
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.shape.assign(kVocab, 0.f); });
  auto stream = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&stream}, {tokens(4)}, 1));
  spec.target->shape[1] = std::numeric_limits<float>::quiet_NaN();
  batching::SamplingParams params;
  params.constraint =
      std::make_shared<ScriptConstraint>(std::vector<batching::Token>{0});
  spec.executor->set_sampling(stream.sid, params, 17);
  batching::BatchOutput out;
  EXPECT_FALSE(
      spec.executor->execute({{input_for(stream, {*stream.pending})}}, out));
  EXPECT_FALSE(out.refused);
  EXPECT_FALSE(out.outputs.at(0));
  EXPECT_EQ(spec.target->frontier(stream.sid), stream.position);
  EXPECT_TRUE(spec.target->sequences.at(stream.sid).verified.empty());
}

TEST(SpeculativeExecutorTest, MaskClassificationRequiresValidRawLogits) {
  using Result = batching::TokenMask::ApplyResult;
  const float inf = std::numeric_limits<float>::infinity();
  batching::TokenMask mask;
  ScriptConstraint cursor({0});
  ASSERT_TRUE(mask.fill(cursor, 2));
  float legal_has_no_mass[] = {-inf, 1.f};
  EXPECT_EQ(mask.apply_checked(legal_has_no_mass, 2), Result::NoCandidate);
  for (float invalid : {-inf, inf, std::numeric_limits<float>::quiet_NaN()}) {
    float invalid_target[] = {-inf, invalid};
    EXPECT_EQ(mask.apply_checked(invalid_target, 2), Result::InvalidLogits);
  }
}

TEST(
    SpeculativeExecutorTest,
    ConstraintCapabilityRequiresPlainAndMaskedVerifyDraws) {
  Spec plain_unsupported;
  EXPECT_FALSE(plain_unsupported.executor->supports_token_constraints());
  Spec eager([](ToyTarget& t, ToyDrafter&) {
    t.shape.assign(kVocab, 0.0f);
    t.eager_draws = true;
  });
  EXPECT_FALSE(eager.executor->supports_token_constraints());
  for (Spec* spec : {&plain_unsupported, &eager}) {
    auto stream = open(*spec->executor);
    batching::SamplingParams params;
    params.constraint =
        std::make_shared<ScriptConstraint>(std::vector<batching::Token>{7});
    spec->executor->set_sampling(stream.sid, params, 17);
    batching::BatchOutput out;
    EXPECT_FALSE(
        spec->executor->execute({{input_for(stream, tokens(2))}}, out));
    EXPECT_EQ(spec->target->runs, 0);
    EXPECT_EQ(spec->target->verify_calls(), 0);
    EXPECT_EQ(spec->target->frontier(stream.sid), 0);
  }
}

TEST(SpeculativeExecutorTest, IdleMaintenanceReachesTheBase) {
  Spec spec;
  EXPECT_EQ(spec.executor->on_idle(), batching::IdleMaintenanceResult::Ok);
  spec.target->idle_result = batching::IdleMaintenanceResult::Failed;
  EXPECT_EQ(spec.executor->on_idle(), batching::IdleMaintenanceResult::Failed);
  EXPECT_EQ(spec.target->idle_calls, 2);
}

TEST(SpeculativeExecutorTest, MixedGreedyAndTemperatureInOneBatch) {
  Spec spec;
  ToyTarget baseline;
  Stream g = open(*spec.executor), t = open(*spec.executor, 0.8f);
  Stream bg = open(baseline.executor()), bt = open(baseline.executor(), 0.8f);

  ASSERT_TRUE(turn(*spec.executor, {&g, &t}, {tokens(5), tokens(3, 40)}, 12));
  ASSERT_TRUE(
      turn(baseline.executor(), {&bg, &bt}, {tokens(5), tokens(3, 40)}, 12));

  EXPECT_EQ(g.out, bg.out);
  EXPECT_EQ(t.out, bt.out);
  EXPECT_GT(spec.target->verifies[g.sid], 0);
  EXPECT_EQ(spec.target->verifies[t.sid], 0);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

TEST(SpeculativeExecutorTest, GreedyTurnAfterTemperatureTurnSpeculates) {
  Spec spec([](ToyTarget&, ToyDrafter& d) {
    d.hit = [](batching::Position p) { return p % 4 != 0; };
  });
  ToyTarget baseline;
  Stream s = open(*spec.executor), b = open(baseline.executor());

  for (const float temperature : {0.0f, 0.8f, 0.0f}) {
    spec.executor->set_sampling(s.sid, {temperature}, 7);
    baseline.executor().set_sampling(b.sid, {temperature}, 7);
    const int verified = spec.target->verify_calls();
    ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(3, 30)}, 9));
    ASSERT_TRUE(turn(baseline.executor(), {&b}, {tokens(3, 30)}, 9));
    EXPECT_EQ(spec.target->verify_calls() > verified, temperature == 0.0f);
  }

  EXPECT_EQ(s.out, b.out);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

// A decode right after a temperature turn has no proposals cached, so it
// drafts before verifying; when that fails it decodes plain.
TEST(SpeculativeExecutorTest, DecodeWithoutProposalsDraftsFirst) {
  for (const bool fail : {false, true}) {
    Spec spec;
    Stream s = open(*spec.executor, 0.8f);
    ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 3));
    const auto prefix = concat(tokens(4), s.out);
    spec.executor->set_sampling(s.sid, {}, 7);
    if (fail) {
      spec.drafter->fail_id = 1;
    }
    s.out.clear();
    ASSERT_TRUE(turn(*spec.executor, {&s}, {{}}, 8));

    EXPECT_EQ(spec.target->verify_calls() > 0, !fail);
    EXPECT_EQ(s.out, greedy(prefix, 8));
    EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  }
}

TEST(SpeculativeExecutorTest, CloneOfExactSessionKeepsItsDrafter) {
  Spec spec;
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(6)}, 8));
  const auto prefix = concat(tokens(6), s.out);

  Stream c;
  c.sid = *spec.executor->clone(s.sid, 10);
  c.position = 10;
  spec.executor->set_sampling(c.sid, {}, 7);
  ASSERT_TRUE(turn(*spec.executor, {&c}, {tokens(2, 50)}, 8));

  EXPECT_EQ(spec.drafter->clones, 1);
  EXPECT_GT(spec.target->verifies[c.sid], 0);
  EXPECT_EQ(
      c.out,
      greedy(concat({prefix.begin(), prefix.begin() + 10}, tokens(2, 50)), 8));
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

TEST(SpeculativeExecutorTest, CloneOfMissingSessionIsTargetOnly) {
  Spec spec([](ToyTarget&, ToyDrafter& d) { d.capacity = 0; });
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(6)}, 4));

  Stream c;
  c.sid = *spec.executor->clone(s.sid, 6);
  c.position = 6;
  spec.executor->set_sampling(c.sid, {}, 7);
  ASSERT_TRUE(turn(*spec.executor, {&c}, {tokens(2, 50)}, 6));

  EXPECT_EQ(spec.drafter->clones, 0);
  EXPECT_EQ(spec.target->verify_calls(), 0);
  EXPECT_EQ(c.out, greedy(concat(tokens(6), tokens(2, 50)), 6));
}

TEST(SpeculativeExecutorTest, RefusedCloneRetainsNoSession) {
  Spec spec;
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(6)}, 4));

  EXPECT_FALSE(spec.executor->clone(s.sid, 20));
  spec.target->short_clone = true;
  EXPECT_FALSE(spec.executor->clone(s.sid, 6));

  EXPECT_EQ(spec.target->sequences.size(), 1u);
  EXPECT_EQ(spec.drafter->open_count(), 1);
  EXPECT_EQ(spec.drafter->clones, 0);
}

// A draft-ahead failure on the first owner resets the drafter, so the second
// owner's handle, verified in the same execute, is stale before its own
// draft-ahead.
TEST(SpeculativeExecutorTest, DrafterResetDegradesEverySessionToPlain) {
  Spec spec([](ToyTarget&, ToyDrafter& d) { d.owners = 1; });
  ToyTarget baseline;
  Stream a = open(*spec.executor), b = open(*spec.executor);
  Stream ba = open(baseline.executor()), bb = open(baseline.executor());
  ASSERT_TRUE(turn(*spec.executor, {&a, &b}, {tokens(4), tokens(5, 30)}, 1));
  ASSERT_TRUE(
      turn(baseline.executor(), {&ba, &bb}, {tokens(4), tokens(5, 30)}, 1));

  spec.drafter->fail_id = 1;
  ASSERT_TRUE(turn(*spec.executor, {&a, &b}, {{}, {}}, 16));
  ASSERT_TRUE(turn(baseline.executor(), {&ba, &bb}, {{}, {}}, 16));

  EXPECT_EQ(spec.drafter->epoch(), 1u);
  EXPECT_EQ(spec.target->verifies[a.sid], 1);
  EXPECT_EQ(spec.target->verifies[b.sid], 1);
  EXPECT_EQ(a.out, ba.out);
  EXPECT_EQ(b.out, bb.out);
  ASSERT_TRUE(spec.executor->clone(a.sid, 4));
  EXPECT_EQ(spec.drafter->clones, 0);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

TEST(SpeculativeExecutorTest, FailedObserveMakesSessionMissing) {
  Spec spec([](ToyTarget&, ToyDrafter& d) { d.fail_observe = true; });
  Stream s = open(*spec.executor, 0.8f);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 3));
  spec.executor->set_sampling(s.sid, {}, 7);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(2, 30)}, 6));

  EXPECT_EQ(spec.drafter->observe_calls, 1);
  EXPECT_EQ(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->open_count(), 0);
}

// One owner fits a verify group, so each owner's draft-ahead must read its
// lease before the next owner's verify replaces it.
TEST(SpeculativeExecutorTest, DraftAheadPrecedesTheNextGroupsVerify) {
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.max_rows = 5; });
  ToyTarget baseline;
  Stream a = open(*spec.executor), b = open(*spec.executor);
  Stream ba = open(baseline.executor()), bb = open(baseline.executor());

  ASSERT_TRUE(turn(*spec.executor, {&a, &b}, {tokens(4), tokens(6, 30)}, 12));
  ASSERT_TRUE(
      turn(baseline.executor(), {&ba, &bb}, {tokens(4), tokens(6, 30)}, 12));

  EXPECT_EQ(a.out, ba.out);
  EXPECT_EQ(b.out, bb.out);
  EXPECT_GE(spec.target->verifies[a.sid], 2);
  EXPECT_GE(spec.target->verifies[b.sid], 2);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

TEST(SpeculativeExecutorTest, CommitKeepsTheAcceptedChain) {
  Spec spec([](ToyTarget&, ToyDrafter& d) {
    d.hit = [](batching::Position p) { return p % 3 != 0; };
  });
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(5)}, 20));

  ASSERT_FALSE(spec.target->commits.empty());
  for (const auto& [sid, path] : spec.target->commits) {
    std::vector<int32_t> chain(path.size());
    std::iota(chain.begin(), chain.end(), 0);
    EXPECT_FALSE(path.empty());
    EXPECT_EQ(path, chain);
  }
  EXPECT_EQ(spec.target->refused_commits, 0);
  EXPECT_EQ(s.out, greedy(tokens(5), 20));
}

// The second owner's commit fails, so the batch fails; the verifies it left
// uncommitted are abandoned and hold no rows past their frontiers.
TEST(SpeculativeExecutorTest, FailedCommitAbandonsTheGroupsOtherVerifies) {
  Spec spec;
  Stream a = open(*spec.executor), b = open(*spec.executor),
         c = open(*spec.executor);
  ASSERT_TRUE(turn(
      *spec.executor,
      {&a, &b, &c},
      {tokens(4), tokens(5, 20), tokens(6, 40)},
      1));
  const batching::Position a_before = spec.target->frontier(a.sid);
  const batching::Position b_before = spec.target->frontier(b.sid);
  const batching::Position c_before = spec.target->frontier(c.sid);

  spec.target->fail_commit = b.sid;
  batching::BatchInput batch;
  for (const Stream* s : {&a, &b, &c}) {
    batch.inputs.push_back(input_for(*s, {*s->pending}));
  }
  batching::BatchOutput out;
  EXPECT_FALSE(spec.executor->execute(batch, out));

  EXPECT_GT(spec.target->frontier(a.sid), a_before);
  EXPECT_EQ(spec.target->frontier(b.sid), b_before);
  EXPECT_EQ(spec.target->frontier(c.sid), c_before);
  EXPECT_TRUE(spec.target->sequences.at(b.sid).verified.empty());
  EXPECT_TRUE(spec.target->sequences.at(c.sid).verified.empty());
}

// A verify that fails and leaves its owner unrecoverable fails the batch,
// emitting nothing; that session decodes no more, and an unrelated session
// in a later batch still serves.
TEST(SpeculativeExecutorTest, AnUnrecoverableVerifyFailsItsBatchAlone) {
  Spec spec;
  Stream a = open(*spec.executor), b = open(*spec.executor),
         c = open(*spec.executor);
  ASSERT_TRUE(turn(
      *spec.executor,
      {&a, &b, &c},
      {tokens(4), tokens(5, 20), tokens(6, 40)},
      1));
  const batching::Position a_before = spec.target->frontier(a.sid);
  const batching::Position b_before = spec.target->frontier(b.sid);

  spec.target->stick_on_verify = a.sid;
  batching::BatchInput batch;
  for (const Stream* s : {&a, &b}) {
    batch.inputs.push_back(input_for(*s, {*s->pending}));
  }
  batching::BatchOutput out;
  EXPECT_FALSE(spec.executor->execute(batch, out));
  EXPECT_EQ(spec.target->frontier(a.sid), a_before);
  EXPECT_EQ(spec.target->frontier(b.sid), b_before);

  batching::BatchInput again;
  again.inputs.push_back(input_for(a, {*a.pending}));
  EXPECT_FALSE(spec.executor->execute(again, out));
  ASSERT_TRUE(turn(*spec.executor, {&c}, {{}}, 2));
  EXPECT_EQ(c.out.size(), 3);
}

#if ET_HAS_EXCEPTIONS
// A commit that throws fails its batch as a refused one does: execute
// returns false without replaying the owner that already committed, and an
// unrelated session in a later batch still serves.
TEST(SpeculativeExecutorTest, AThrowingCommitFailsTheBatchWithoutReplay) {
  executorch::runtime::runtime_init();
  Spec spec;
  Stream a = open(*spec.executor), b = open(*spec.executor),
         c = open(*spec.executor);
  ASSERT_TRUE(turn(
      *spec.executor,
      {&a, &b, &c},
      {tokens(4), tokens(5, 20), tokens(6, 40)},
      1));
  const batching::Position a_before = spec.target->frontier(a.sid);
  const batching::Position b_before = spec.target->frontier(b.sid);
  const size_t commits_before = spec.target->commits.size();

  spec.target->throw_commit = b.sid;
  batching::BatchInput batch;
  for (const Stream* s : {&a, &b}) {
    batch.inputs.push_back(input_for(*s, {*s->pending}));
  }
  batching::BatchOutput out;
  bool executed = true;
  EXPECT_NO_THROW(executed = spec.executor->execute(batch, out));
  EXPECT_FALSE(executed);
  EXPECT_GT(spec.target->frontier(a.sid), a_before);
  EXPECT_EQ(spec.target->frontier(b.sid), b_before);
  // A committed once, and nothing ran it again.
  size_t a_commits = 0;
  for (size_t i = commits_before; i < spec.target->commits.size(); ++i) {
    a_commits += spec.target->commits[i].first == a.sid &&
        !spec.target->commits[i].second.empty();
  }
  EXPECT_EQ(a_commits, 1);
  spec.target->throw_commit.reset();
  ASSERT_TRUE(turn(*spec.executor, {&c}, {{}}, 2));
  EXPECT_EQ(c.out.size(), 3);
}
#endif

// The runner may feed back a token other than the one emitted, such as a
// forced token: that session decodes it plain and its batch still succeeds.
TEST(SpeculativeExecutorTest, OtherTokenAtTheFrontierDecodesPlain) {
  Spec spec;
  ToyTarget baseline;
  Stream a = open(*spec.executor), b = open(*spec.executor);
  Stream ba = open(baseline.executor()), bb = open(baseline.executor());
  ASSERT_TRUE(turn(*spec.executor, {&a, &b}, {tokens(4), tokens(5, 20)}, 1));
  ASSERT_TRUE(
      turn(baseline.executor(), {&ba, &bb}, {tokens(4), tokens(5, 20)}, 1));

  const batching::Token forced = (*a.pending + 1) % kVocab;
  a.pending = forced;
  ba.pending = forced;
  ASSERT_TRUE(turn(*spec.executor, {&a, &b}, {{}, {}}, 8));
  ASSERT_TRUE(turn(baseline.executor(), {&ba, &bb}, {{}, {}}, 8));

  EXPECT_EQ(a.out, ba.out);
  EXPECT_EQ(b.out, bb.out);
  EXPECT_GT(spec.target->verifies[a.sid], 0);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

// A target may refuse a verify, for example when its cache is short of
// memory; the group then decodes plain instead of failing the batch.
TEST(SpeculativeExecutorTest, RefusedVerifyDecodesTheGroupPlain) {
  Spec spec;
  ToyTarget baseline;
  Stream a = open(*spec.executor), b = open(*spec.executor);
  Stream ba = open(baseline.executor()), bb = open(baseline.executor());
  ASSERT_TRUE(turn(*spec.executor, {&a, &b}, {tokens(4), tokens(5, 20)}, 1));
  ASSERT_TRUE(
      turn(baseline.executor(), {&ba, &bb}, {tokens(4), tokens(5, 20)}, 1));

  spec.target->refuse_verify = true;
  ASSERT_TRUE(turn(*spec.executor, {&a, &b}, {{}, {}}, 3));
  spec.target->refuse_verify = false;
  const int verified = spec.target->verify_calls();
  ASSERT_TRUE(turn(*spec.executor, {&a, &b}, {{}, {}}, 6));
  ASSERT_TRUE(turn(baseline.executor(), {&ba, &bb}, {{}, {}}, 3));
  ASSERT_TRUE(turn(baseline.executor(), {&ba, &bb}, {{}, {}}, 6));

  EXPECT_EQ(a.out, ba.out);
  EXPECT_EQ(b.out, bb.out);
  EXPECT_GT(spec.target->refused_verifies, 0);
  EXPECT_GT(spec.target->verify_calls(), verified);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

// A target short of device memory refuses before running anything. When
// that is the batch's first call on the target, a prefill or a verify and its
// plain retry, execute reports the batch refused; the sessions then continue
// as if it had not been sent.
TEST(SpeculativeExecutorTest, TargetOutOfMemoryRefusesTheBatch) {
  Spec spec;
  ToyTarget baseline;
  Stream a = open(*spec.executor);
  Stream b = open(*spec.executor);
  Stream ba = open(baseline.executor());
  Stream bb = open(baseline.executor());
  ASSERT_TRUE(turn(*spec.executor, {&a}, {tokens(4)}, 1));
  ASSERT_TRUE(turn(baseline.executor(), {&ba}, {tokens(4)}, 1));

  spec.target->out_of_memory = true;
  batching::BatchOutput decode;
  EXPECT_FALSE(spec.executor->execute({{input_for(a, {*a.pending})}}, decode));
  EXPECT_TRUE(decode.refused);
  batching::BatchOutput prefill;
  EXPECT_FALSE(
      spec.executor->execute({{input_for(b, tokens(5, 20))}}, prefill));
  EXPECT_TRUE(prefill.refused);
  spec.target->out_of_memory = false;

  ASSERT_TRUE(turn(*spec.executor, {&a, &b}, {{}, tokens(5, 20)}, 4));
  ASSERT_TRUE(turn(baseline.executor(), {&ba, &bb}, {{}, tokens(5, 20)}, 4));
  EXPECT_EQ(a.out, ba.out);
  EXPECT_EQ(b.out, bb.out);
}

// A batch that rewinds a session truncates it before the target runs, so a
// target refusal then fails the batch without reporting it refused.
TEST(SpeculativeExecutorTest, TargetOutOfMemoryAfterARewindIsNotRefused) {
  Spec spec;
  Stream a = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&a}, {tokens(4)}, 1));
  ASSERT_EQ(spec.target->frontier(a.sid), 4);

  spec.target->out_of_memory = true;
  Stream rewound = a;
  rewound.position = 2;
  batching::BatchOutput out;
  EXPECT_FALSE(
      spec.executor->execute({{input_for(rewound, tokens(3, 9))}}, out));
  EXPECT_FALSE(out.refused);
}

TEST(SpeculativeExecutorTest, DrafterWithoutTapsGetsNoTapRows) {
  Spec spec([](ToyTarget&, ToyDrafter& d) { d.taps.clear(); });
  Stream g = open(*spec.executor), t = open(*spec.executor, 0.8f);
  ASSERT_TRUE(turn(*spec.executor, {&g, &t}, {tokens(5), tokens(3, 40)}, 10));

  EXPECT_GT(spec.target->verify_calls(), 0);
  EXPECT_GT(spec.drafter->observe_calls, 0);
  EXPECT_EQ(g.out, greedy(tokens(5), 10));
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

TEST(SpeculativeExecutorTest, SessionNearTheLimitDecodesPlain) {
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.max_tokens = 12; });
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 8));

  EXPECT_GT(spec.target->verify_calls(), 0);
  EXPECT_EQ(s.out, greedy(tokens(4), 8));
}

// With a budget of 24 verify rows, each of S speculating sessions drafts
// 24 / S - 1, at most n_draft: 7 for 1 to 3 sessions, 5 for 4.
TEST(SpeculativeExecutorTest, VerifyBudgetSplitsAcrossSessions) {
  for (const size_t sessions : {1u, 2u, 3u, 4u}) {
    SCOPED_TRACE(sessions);
    speculative::SpeculativeConfig config;
    config.n_draft = 7;
    config.max_verify_rows = 24;
    Spec spec([](ToyTarget&, ToyDrafter& d) { d.max_drafts = 9; }, config);
    std::vector<Stream> streams;
    std::vector<Stream*> ptrs;
    std::vector<std::vector<batching::Token>> prompts;
    streams.reserve(sessions);
    ptrs.reserve(sessions);
    prompts.reserve(sessions);
    for (int k = 0; k < static_cast<int>(sessions); ++k) {
      streams.push_back(open(*spec.executor));
      prompts.push_back(tokens(4 + k, 10 * k));
    }
    for (Stream& stream : streams) {
      ptrs.push_back(&stream);
    }
    ASSERT_TRUE(turn(*spec.executor, ptrs, prompts, 9));

    ASSERT_FALSE(spec.target->verified_widths.empty());
    const size_t drafts = sessions == 4 ? 5 : 7;
    EXPECT_EQ(
        spec.target->verified_widths.front(),
        std::vector<size_t>(sessions, drafts));
    for (size_t k = 0; k < sessions; ++k) {
      EXPECT_EQ(streams[k].out, greedy(prompts[k], 9));
    }
  }
}

// Below 2 rows per session, a step decodes plain; at 2, each drafts one.
TEST(SpeculativeExecutorTest, VerifyBudgetBelowTwoRowsDecodesPlain) {
  for (const int budget : {7, 8}) {
    SCOPED_TRACE(budget);
    speculative::SpeculativeConfig config;
    config.max_verify_rows = budget;
    Spec spec({}, config);
    Stream a = open(*spec.executor), b = open(*spec.executor),
           c = open(*spec.executor), d = open(*spec.executor);
    ASSERT_TRUE(turn(
        *spec.executor,
        {&a, &b, &c, &d},
        {tokens(4), tokens(5, 10), tokens(6, 20), tokens(7, 30)},
        2));

    EXPECT_EQ(spec.target->verify_calls(), budget == 7 ? 0 : 4);
    for (const auto& widths : spec.target->verified_widths) {
      EXPECT_EQ(widths, std::vector<size_t>(4, 1));
    }
    EXPECT_EQ(a.out, greedy(tokens(4), 2));
    EXPECT_EQ(d.out, greedy(tokens(7, 30), 2));
  }
}

TEST(SpeculativeExecutorTest, TargetSessionVerifyRowsCapTheDrafts) {
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.session_rows = 3; });
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 9));

  ASSERT_FALSE(spec.target->verified_widths.empty());
  for (const auto& widths : spec.target->verified_widths) {
    EXPECT_EQ(widths, std::vector<size_t>{2});
  }
  EXPECT_EQ(s.out, greedy(tokens(4), 9));
}

// Parents and draft probabilities are reserved: a proposal with either drops
// its session's drafter, as a failed proposal does, and the session decodes
// plain.
TEST(SpeculativeExecutorTest, ProposalWithReservedFieldsDecodesPlain) {
  for (const bool tree : {true, false}) {
    SCOPED_TRACE(tree);
    Spec spec([&](ToyTarget&, ToyDrafter& d) {
      d.tree = tree;
      d.with_q = !tree;
    });
    Stream s = open(*spec.executor);
    ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 6));

    EXPECT_EQ(spec.target->verify_calls(), 0);
    EXPECT_EQ(spec.drafter->open_count(), 0);
    EXPECT_EQ(s.out, greedy(tokens(4), 6));
  }
}

// A session without proposals decodes plain and keeps its drafter, never
// verifying the anchor alone.
TEST(SpeculativeExecutorTest, EmptyProposalsDecodePlain) {
  Spec spec([](ToyTarget&, ToyDrafter& d) { d.empty = true; });
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 6));

  EXPECT_EQ(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->open_count(), 1);
  EXPECT_EQ(s.out, greedy(tokens(4), 6));
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

// The drafter hears what was accepted before it drafts the next block.
TEST(SpeculativeExecutorTest, AcceptanceReachesTheDrafterBeforeItDraftsAhead) {
  Spec spec;
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 11));

  ASSERT_GE(spec.drafter->events.size(), 4);
  EXPECT_EQ(
      std::vector<std::string>(
          spec.drafter->events.begin(), spec.drafter->events.begin() + 4),
      (std::vector<std::string>{"propose", "accept", "propose", "accept"}));
}

// Near its limit a session drafts only what fits: 4, then 1 when two
// positions are left; with one left it observes and decodes plain.
TEST(SpeculativeExecutorTest, DraftsShrinkToTheSessionLimit) {
  for (const batching::Position limit : {11, 10}) {
    SCOPED_TRACE(limit);
    Spec spec([&](ToyTarget& t, ToyDrafter&) { t.max_tokens = limit; });
    Stream s = open(*spec.executor);
    const size_t n = limit == 11 ? 8 : 7;
    ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, n));

    const std::vector<std::vector<size_t>> widths = limit == 11
        ? std::vector<std::vector<size_t>>{{4}, {1}}
        : std::vector<std::vector<size_t>>{{4}};
    EXPECT_EQ(spec.target->verified_widths, widths);
    const std::vector<int> requested =
        limit == 11 ? std::vector<int>{4, 1} : std::vector<int>{4};
    EXPECT_EQ(spec.drafter->requested, requested);
    EXPECT_EQ(s.out, greedy(tokens(4), n));
    EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  }
}

// Plain inputs of one session that another's separate in the batch keep its
// drafter, and every output lands in its input's slot.
TEST(SpeculativeExecutorTest, InterleavedPlainInputsKeepTheirSlotsAndDrafter) {
  Spec spec;
  ToyTarget baseline;
  batching::BatchInput batch;
  std::vector<batching::SessionId> sids;
  for (auto* executor : {spec.executor.get(), &baseline.executor()}) {
    const batching::SessionId a = *executor->open_session();
    const batching::SessionId b = *executor->open_session();
    executor->set_sampling(a, {}, 7);
    executor->set_sampling(b, {}, 7);
    sids = {a, b};
  }
  const auto payload = [](std::vector<batching::Token> tokens) {
    return std::make_shared<const std::vector<batching::Token>>(
        std::move(tokens));
  };
  batch.inputs = {
      batching::Input{sids[0], true, 0, 3, payload({10, 11, 12}), 0},
      batching::Input{sids[1], true, 0, 2, payload({20, 21}), 0},
      batching::Input{sids[0], true, 0, 2, payload({13, 14}), 3}};
  batching::BatchOutput out, expected;
  ASSERT_TRUE(spec.executor->execute(batch, out));
  ASSERT_TRUE(baseline.executor().execute(batch, expected));

  ASSERT_EQ(out.outputs.size(), 3);
  for (size_t i = 0; i < 3; ++i) {
    ASSERT_TRUE(out.outputs[i] && expected.outputs[i]);
    EXPECT_EQ(out.outputs[i]->sid, batch.inputs[i].sid);
    EXPECT_EQ(out.outputs[i]->tokens, expected.outputs[i]->tokens);
  }
  EXPECT_EQ(spec.drafter->open_count(), 2);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

// A session's output chunk followed by one producing no output leaves no
// token to draft after: the batch decodes plain and the session goes on.
TEST(SpeculativeExecutorTest, ANoOutputChunkAfterAnOutputDecodesPlain) {
  Spec spec;
  ToyTarget baseline;
  batching::SessionId sid = 0;
  for (auto* executor : {spec.executor.get(), &baseline.executor()}) {
    sid = *executor->open_session();
    executor->set_sampling(sid, {}, 7);
  }
  const auto payload = [](std::vector<batching::Token> tokens) {
    return std::make_shared<const std::vector<batching::Token>>(
        std::move(tokens));
  };
  batching::BatchInput batch;
  batch.inputs = {
      batching::Input{sid, true, 0, 3, payload({10, 11, 12}), 0},
      batching::Input{sid, false, 0, 2, payload({13, 14}), 3}};
  batching::BatchOutput out, expected;
  ASSERT_TRUE(spec.executor->execute(batch, out));
  ASSERT_TRUE(baseline.executor().execute(batch, expected));

  ASSERT_EQ(out.outputs.size(), 2);
  ASSERT_TRUE(out.outputs[0] && expected.outputs[0]);
  EXPECT_EQ(out.outputs[0]->tokens, expected.outputs[0]->tokens);
  EXPECT_FALSE(out.outputs[1]);
  Stream s{sid, 5, std::nullopt, {}};
  ASSERT_TRUE(turn(*spec.executor, {&s}, {{20}}, 6));
  EXPECT_EQ(s.out, greedy({10, 11, 12, 13, 14, 20}, 6));
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

// An input starting past the position range is refused before its start
// overflows.
TEST(SpeculativeExecutorTest, AnInputPastThePositionRangeIsRefused) {
  Spec spec;
  const batching::SessionId sid = *spec.executor->open_session();
  batching::BatchInput batch;
  batch.inputs.push_back(batching::Input{
      sid,
      true,
      1,
      1,
      std::make_shared<const std::vector<batching::Token>>(
          std::vector<batching::Token>{1, 2}),
      std::numeric_limits<batching::Position>::max()});
  batching::BatchOutput out;
  EXPECT_FALSE(spec.executor->execute(batch, out));
}

// A verify reporting rows whose logits offset would wrap is refused, not read.
TEST(SpeculativeExecutorTest, AWrappingVerifyRowIsRefused) {
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.wrapping_first_row = true; });
  Stream s = open(*spec.executor);
  EXPECT_FALSE(turn(*spec.executor, {&s}, {tokens(4)}, 6));
  EXPECT_EQ(spec.target->verify_calls(), 1);
}

// Verifies reuse one result's logits, which each replaces, and release its
// tap rows when their group ends, also after a refused verify.
TEST(SpeculativeExecutorTest, VerifiesReuseLogitsButReleaseTheirTapRows) {
  Spec spec;
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 12));
  ASSERT_GE(spec.target->handed_logits.size(), 2);
  EXPECT_EQ(spec.target->handed_logits.front(), 0);
  EXPECT_GT(spec.target->handed_logits.back(), 0);
  EXPECT_TRUE(spec.target->verify_taps.expired());

  spec.target->fail_after_writing = true;
  ASSERT_TRUE(turn(*spec.executor, {&s}, {{}}, 3));
  EXPECT_GT(spec.target->refused_verifies, 0);
  EXPECT_TRUE(spec.target->verify_taps.expired());
  EXPECT_EQ(s.out, greedy(tokens(4), 15));
}

// An input whose offset lies past its tokens is refused unread, also where it
// would feed back a session's pending token.
TEST(SpeculativeExecutorTest, AnOffsetPastTheTokensIsRefusedUnread) {
  Spec spec;
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 1));
  ASSERT_TRUE(s.pending.has_value());
  batching::BatchInput batch;
  batch.inputs.push_back(batching::Input{
      s.sid,
      true,
      1,
      1,
      std::make_shared<const std::vector<batching::Token>>(
          std::vector<batching::Token>{*s.pending}),
      spec.target->frontier(s.sid) - 1});
  batching::BatchOutput out;
  EXPECT_FALSE(spec.executor->execute(batch, out));
}

#if ET_HAS_EXCEPTIONS
// A drafter that throws costs only acceptance, and the failure is logged.
TEST(SpeculativeExecutorTest, AThrowingDrafterIsLoggedAndDecodesPlain) {
  executorch::runtime::runtime_init();
  Spec spec([](ToyTarget&, ToyDrafter& d) { d.throw_on_propose = true; });
  Stream s = open(*spec.executor);
  ::testing::internal::CaptureStderr();
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 6));
  const std::string log = ::testing::internal::GetCapturedStderr();

  EXPECT_EQ(s.out, greedy(tokens(4), 6));
  EXPECT_EQ(spec.target->verify_calls(), 0);
#if ET_LOG_ENABLED
  EXPECT_NE(log.find("toy drafter failure"), std::string::npos) << log;
#else
  (void)log;
#endif
}
#endif

// The messages ET_LOG emits while alive, through a registered PAL log hook.
class LogCapture {
 public:
  LogCapture() : saved_(*executorch::runtime::get_pal_impl()) {
    executorch::runtime::runtime_init();
    sink_ = &lines_;
    executorch::runtime::register_pal(
        executorch::runtime::PalImpl::create(&LogCapture::emit, __FILE__));
  }

  ~LogCapture() {
    executorch::runtime::register_pal(saved_);
    sink_ = nullptr;
  }

  LogCapture(const LogCapture&) = delete;
  LogCapture& operator=(const LogCapture&) = delete;

  // Where ET_LOG is compiled out, skips the rest of the test instead, so it
  // follows a test's behavior checks.
  void expect_logged(const std::string& line) const {
#if ET_LOG_ENABLED
    EXPECT_NE(std::find(lines_.begin(), lines_.end(), line), lines_.end())
        << "logged: " << ::testing::PrintToString(lines_);
#else
    (void)line;
    GTEST_SKIP() << "ET_LOG is compiled out, so no refusal reason is logged";
#endif
  }

 private:
  static void emit(
      et_timestamp_t /*timestamp*/,
      et_pal_log_level_t /*level*/,
      const char* /*filename*/,
      const char* /*function*/,
      size_t /*line*/,
      const char* message,
      size_t length) {
    if (sink_ != nullptr) {
      sink_->emplace_back(message, length);
    }
  }

  static inline std::vector<std::string>* sink_ = nullptr;
  const executorch::runtime::PalImpl saved_;
  std::vector<std::string> lines_;
};

// A verify whose lease lacks the committed rows drops the session's drafter
// instead of handing it rows it cannot read, and the tokens stay the target's.
TEST(SpeculativeExecutorTest, AShortVerifyLeaseDropsTheDrafter) {
  const LogCapture log;
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.short_lease = true; });
  Stream s = open(*spec.executor);
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 12));

  EXPECT_EQ(s.out, greedy(tokens(4), 12));
  EXPECT_EQ(spec.target->verify_calls(), 1);
  EXPECT_EQ(spec.drafter->open_count(), 0);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  // The verify accepted all four drafts, so the session committed five rows,
  // and the shortened lease names none of them.
  log.expect_logged(
      "speculative: session 1 decodes plain: its 5 packed rows got 0 tap rows");
}

// Prefills tokens 10..15 in two chunks of one batch, the second producing the
// first token, then decodes until the stream has emitted `n`.
Stream two_chunk_prefill(Spec& spec, size_t n) {
  Stream s = open(*spec.executor);
  batching::Input first = input_for(s, tokens(3));
  first.produce_output = false;
  s.position = 3;
  batching::BatchInput batch;
  batch.inputs = {std::move(first), input_for(s, tokens(3, 13))};
  batching::BatchOutput out;
  EXPECT_TRUE(spec.executor->execute(batch, out));
  if (out.outputs.size() == 2 && out.outputs[1]) {
    s.out = out.outputs[1]->tokens;
    s.pending = s.out.back();
    s.position = 6;
    EXPECT_TRUE(turn(
        *spec.executor,
        {&s},
        std::vector<std::vector<batching::Token>>(1),
        n - 1));
  }
  return s;
}

TEST(SpeculativeExecutorTest, FullyTappedChunksKeepTheDrafter) {
  Spec spec;
  const Stream s = two_chunk_prefill(spec, 12);

  EXPECT_EQ(s.out, greedy(concat(tokens(3), tokens(3, 13)), 12));
  EXPECT_GT(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->open_count(), 1);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

// A chunk whose rows got no taps leaves the drafter without their context, so
// the session decodes plain from then on.
TEST(SpeculativeExecutorTest, AnUntappedChunkRefusesTheDrafter) {
  const LogCapture log;
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.tapped_inputs = 1; });
  const Stream s = two_chunk_prefill(spec, 12);

  EXPECT_EQ(s.out, greedy(concat(tokens(3), tokens(3, 13)), 12));
  EXPECT_EQ(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->open_count(), 0);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  log.expect_logged(
      "speculative: session 1 decodes plain: its 6 packed rows got 3 tap rows");
}

TEST(SpeculativeExecutorTest, AStepWithoutTapsRefusesTheDrafter) {
  const LogCapture log;
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.tapped_inputs = 0; });
  const Stream s = two_chunk_prefill(spec, 12);

  EXPECT_EQ(s.out, greedy(concat(tokens(3), tokens(3, 13)), 12));
  EXPECT_EQ(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->open_count(), 0);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  log.expect_logged(
      "speculative: session 1 decodes plain: its 6 packed rows got 0 tap rows");
}

// As many tap rows as packed rows, but not at their positions.
TEST(SpeculativeExecutorTest, OutOfOrderTapRowsRefuseTheDrafter) {
  const LogCapture log;
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.swap_tap_positions = true; });
  const Stream s = two_chunk_prefill(spec, 12);

  EXPECT_EQ(s.out, greedy(concat(tokens(3), tokens(3, 13)), 12));
  EXPECT_EQ(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->open_count(), 0);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  log.expect_logged(
      "speculative: session 1 decodes plain: its 6 packed rows got 6 tap rows, "
      "out of order");
}

// Prefills tokens 10..15 in two steps of three, the second producing the first
// token, then decodes until the stream has emitted `n`.
Stream stepped_prefill(batching::Executor& executor, size_t n) {
  Stream s = open(executor);
  batching::BatchInput batch;
  batch.inputs = {input_for(s, tokens(3))};
  batch.inputs.front().produce_output = false;
  batching::BatchOutput out;
  EXPECT_TRUE(executor.execute(batch, out));
  s.position = 3;
  EXPECT_TRUE(turn(executor, {&s}, {tokens(3, 13)}, n));
  return s;
}

// A drafter that already observed a tapped step is closed once when the next
// step comes untapped, and is not called again though later steps are tapped.
TEST(SpeculativeExecutorTest, AnUntappedStepMidSessionDropsTheLiveDrafter) {
  const LogCapture log;
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.untapped_run = 2; });
  ToyTarget control;
  const Stream s = stepped_prefill(*spec.executor, 12);
  const Stream plain = stepped_prefill(control.executor(), 12);

  EXPECT_EQ(s.out, plain.out);
  EXPECT_GT(spec.target->runs, 2);
  EXPECT_EQ(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->observe_calls, 1);
  EXPECT_EQ(spec.drafter->closes, 1);
  EXPECT_EQ(spec.drafter->open_count(), 0);
  EXPECT_TRUE(spec.drafter->events.empty());
  EXPECT_EQ(spec.drafter->handed, tokens(3));
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  log.expect_logged(
      "speculative: session 1 decodes plain: its 3 packed rows got 0 tap rows");
}

// Prefills tokens 10..15 as one prepared input, then decodes until the stream
// has emitted `n`.
Stream prepared_prefill(batching::Executor& executor, size_t n) {
  Stream s = open(executor);
  batching::BatchInput batch;
  batch.inputs = {batching::Input{
      s.sid, true, 0, 6, std::make_shared<const ToyPrepared>(tokens(6)), 0}};
  batching::BatchOutput out;
  EXPECT_TRUE(executor.execute(batch, out));
  if (out.outputs.size() == 1 && out.outputs[0]) {
    s.out = out.outputs[0]->tokens;
    s.pending = s.out.back();
    s.position = 6;
    EXPECT_TRUE(turn(
        executor, {&s}, std::vector<std::vector<batching::Token>>(1), n - 1));
  }
  return s;
}

// Prepared rows carry no token ids, so their span holds placeholder zeros: a
// drafter that reads none drafts from the rows' taps instead, and accepts.
TEST(SpeculativeExecutorTest, ATappedPreparedPrefillKeepsADrafterReadingNoIds) {
  Spec spec([](ToyTarget&, ToyDrafter& d) { d.reads_tokens = false; });
  const Stream s = prepared_prefill(*spec.executor, 12);

  EXPECT_EQ(s.out, greedy(tokens(6), 12));
  EXPECT_GT(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->open_count(), 1);
  ASSERT_GE(spec.drafter->handed.size(), 6u);
  EXPECT_EQ(
      std::vector<batching::Token>(
          spec.drafter->handed.begin(), spec.drafter->handed.begin() + 6),
      std::vector<batching::Token>(6, 0));
  ASSERT_FALSE(spec.drafter->accepts.empty());
  EXPECT_EQ(spec.drafter->accepts.front(), 4u);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

// A drafter that reads token ids is dropped instead of handed placeholders.
TEST(SpeculativeExecutorTest, APreparedPrefillDropsADrafterReadingIds) {
  const LogCapture log;
  Spec spec;
  const Stream s = prepared_prefill(*spec.executor, 12);

  EXPECT_EQ(s.out, greedy(tokens(6), 12));
  EXPECT_EQ(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->open_count(), 0);
  EXPECT_EQ(spec.drafter->closes, 1);
  EXPECT_TRUE(spec.drafter->handed.empty());
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  log.expect_logged(
      "speculative: session 1 decodes plain: its drafter reads token ids and "
      "6 of its 6 packed rows are prepared");
}

TEST(SpeculativeExecutorTest, AnUntappedPreparedPrefillRefusesTheDrafter) {
  const LogCapture log;
  Spec spec([](ToyTarget& t, ToyDrafter& d) {
    t.tapped_inputs = 0;
    d.reads_tokens = false;
  });
  const Stream s = prepared_prefill(*spec.executor, 12);

  EXPECT_EQ(s.out, greedy(tokens(6), 12));
  EXPECT_EQ(spec.target->verify_calls(), 0);
  EXPECT_EQ(spec.drafter->open_count(), 0);
  EXPECT_EQ(spec.drafter->closes, 1);
  EXPECT_TRUE(spec.drafter->handed.empty());
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  log.expect_logged(
      "speculative: session 1 decodes plain: its 6 packed rows got 0 tap rows");
}

// -- Sampled sessions ------------------------------------------------------

// Distances 0..5 from the toy model's token carry most of the mass.
std::vector<float> toy_shape() {
  std::vector<float> shape(kVocab, -2.0f);
  const std::vector<float> head{3.0f, 2.0f, 1.5f, 1.0f, 0.5f, 0.0f};
  std::copy(head.begin(), head.end(), shape.begin());
  return shape;
}

// The distribution a policy draws from over `shape`, by distance: softmax at
// the temperature, then the k largest, or else the smallest head whose mass
// exceeds top_p, renormalized. `shape` must be sorted and untied where a
// truncation cuts.
std::vector<double> truncated(
    const std::vector<float>& shape,
    const batching::SamplingParams& params) {
  std::vector<double> p(shape.size());
  double total = 0;
  for (size_t j = 0; j < shape.size(); ++j) {
    p[j] = std::exp(shape[j] / params.temperature);
    total += p[j];
  }
  for (double& v : p) {
    v /= total;
  }
  size_t keep = p.size();
  if (params.top_k > 0 && params.top_k < static_cast<int>(p.size())) {
    keep = params.top_k;
  } else if (params.top_p > 0.0f && params.top_p < 1.0f) {
    double mass = 0;
    for (keep = 0; keep < p.size() && mass <= params.top_p; ++keep) {
      mass += p[keep];
    }
  }
  const double kept = std::accumulate(p.begin(), p.begin() + keep, 0.0);
  for (size_t j = 0; j < p.size(); ++j) {
    p[j] = j < keep ? p[j] / kept : 0.0;
  }
  return p;
}

batching::SamplingParams policy(float temperature, int top_k, float top_p) {
  batching::SamplingParams params;
  params.temperature = temperature;
  params.top_k = top_k;
  params.top_p = top_p;
  return params;
}

// Prefills each stream's prompt in two chunks, the first without output,
// then decodes `n` tokens in shared batches.
bool chunked_turn(
    batching::Executor& executor,
    const std::vector<Stream*>& streams,
    const std::vector<std::vector<batching::Token>>& prompts,
    size_t n) {
  batching::BatchInput first;
  std::vector<std::vector<batching::Token>> rest;
  for (size_t k = 0; k < streams.size(); ++k) {
    const size_t half = prompts[k].size() / 2;
    batching::Input input =
        input_for(*streams[k], {prompts[k].begin(), prompts[k].begin() + half});
    input.produce_output = false;
    first.inputs.push_back(std::move(input));
    rest.emplace_back(prompts[k].begin() + half, prompts[k].end());
    streams[k]->position = to_position(half);
  }
  batching::BatchOutput out;
  return executor.execute(first, out) && turn(executor, streams, rest, n);
}

TEST(SpeculativeSamplingTest, CertifiedFreeDrawsMatchTheSeededPlainTarget) {
  const auto prompt = tokens(4);
  for (const std::uint64_t seed : {1u, 2u, 3u, 99u}) {
    SCOPED_TRACE(seed);
    ToyTarget plain;
    plain.shape = toy_shape();
    Spec spec(
        [](ToyTarget& target, ToyDrafter&) { target.shape = toy_shape(); });
    auto reference = open(plain.executor()), stream = open(*spec.executor);
    auto params = policy(0.8f, 0, 0.8f);
    plain.executor().set_sampling(reference.sid, params, seed);
    spec.executor->set_sampling(stream.sid, params, seed);
    ASSERT_TRUE(turn(plain.executor(), {&reference}, {prompt}, 6));
    ASSERT_TRUE(turn(*spec.executor, {&stream}, {prompt}, 1));
    ASSERT_EQ(stream.pending, reference.out[0]);

    auto cursor =
        std::make_shared<ScriptConstraint>(std::vector<batching::Token>(5));
    cursor->free_positions = {0, 1, 2, 3, 4};
    params.constraint = cursor;
    spec.executor->set_sampling(stream.sid, params, seed);
    batching::BatchOutput out;
    ASSERT_TRUE(
        spec.executor->execute({{input_for(stream, {*stream.pending})}}, out));
    ASSERT_TRUE(out.outputs.at(0));
    const auto& burst = out.outputs[0]->tokens;
    ASSERT_FALSE(burst.empty());
    ASSERT_LE(burst.size(), 5u);
    EXPECT_TRUE(
        std::equal(burst.begin(), burst.end(), reference.out.begin() + 1));
    EXPECT_EQ(spec.target->verifies[stream.sid], 1);
    EXPECT_EQ(cursor->position, 0u);
  }
}

// Speculating, every session emits exactly the target-only tokens for its
// seed: greedy and sampled sessions in one batch, chunked prefill or not,
// the baseline drawing by the same scheme. Draws keyed by call order survive
// a target that draws one row per emitted token; a target that draws every
// verify row at once keeps them only when draws are keyed by position.
TEST(SpeculativeSamplingTest, SampledTokensMatchTargetOnlyForEachSeed) {
  const std::vector<batching::SamplingParams> policies{
      policy(0.0f, 0, 1.0f),
      policy(1.0f, 0, 1.0f),
      policy(1.0f, 4, 1.0f),
      policy(0.8f, 0, 0.8f),
      policy(0.0f, 0, 1.0f)};
  const std::vector<std::vector<batching::Token>> prompts{
      tokens(5), tokens(7, 20), tokens(4, 40), tokens(9, 3), tokens(6, 30)};
  for (const bool sequential : {false, true}) {
    for (const bool eager : {false, true}) {
      for (const std::uint64_t seed : {1u, 2u, 3u, 99u}) {
        SCOPED_TRACE(
            ::testing::Message() << "seed " << seed << " sequential "
                                 << sequential << " eager " << eager);
        Spec spec([&](ToyTarget& t, ToyDrafter& d) {
          t.shape = toy_shape();
          t.sequential_draws = sequential;
          t.eager_draws = eager;
          d.hit = [](batching::Position p) { return p % 7 != 0; };
        });
        ToyTarget baseline;
        baseline.shape = toy_shape();
        baseline.sequential_draws = sequential;
        std::vector<Stream> s(policies.size()), b(policies.size());
        std::vector<Stream*> sp, bp;
        for (size_t k = 0; k < policies.size(); ++k) {
          s[k].sid = *spec.executor->open_session();
          b[k].sid = *baseline.executor().open_session();
          spec.executor->set_sampling(s[k].sid, policies[k], seed + k);
          baseline.executor().set_sampling(b[k].sid, policies[k], seed + k);
          sp.push_back(&s[k]);
          bp.push_back(&b[k]);
        }
        ASSERT_TRUE(chunked_turn(*spec.executor, sp, prompts, 40));
        ASSERT_TRUE(turn(baseline.executor(), bp, prompts, 40));

        const bool keeps_tokens = !(sequential && eager);
        bool diverged = false;
        for (size_t k = 0; k < policies.size(); ++k) {
          EXPECT_GT(spec.target->verifies[s[k].sid], 0) << k;
          if (keeps_tokens) {
            EXPECT_EQ(s[k].out, b[k].out) << k;
          }
          diverged = diverged || s[k].out != b[k].out;
        }
        EXPECT_EQ(diverged, !keeps_tokens);
        EXPECT_TRUE(spec.drafter->errors.empty())
            << spec.drafter->errors.front();
      }
    }
  }
}

// Over many seeds, a draft token is accepted at the rate the policy draws
// it, and emitted tokens follow the policy's distribution. Bounds are five
// standard deviations of a binomial count, deterministic for these seeds.
TEST(SpeculativeSamplingTest, AcceptanceAndTokensFollowThePolicy) {
  struct Case {
    batching::SamplingParams params;
    // The draft's distance from the target's most likely token.
    batching::Token draft_distance;
  };
  const std::vector<Case> cases{
      {policy(1.0f, 0, 1.0f), 0},
      {policy(1.0f, 4, 1.0f), 0},
      {policy(0.8f, 0, 0.8f), 0},
      {policy(1.0f, 4, 1.0f), 1}};
  constexpr int kSeeds = 300;
  constexpr size_t kTokens = 32;
  for (const Case& c : cases) {
    SCOPED_TRACE(
        ::testing::Message()
        << "temperature " << c.params.temperature << " top_k " << c.params.top_k
        << " top_p " << c.params.top_p << " draft distance "
        << c.draft_distance);
    const std::vector<double> q = truncated(toy_shape(), c.params);
    Spec spec([&](ToyTarget& t, ToyDrafter& d) {
      t.shape = toy_shape();
      d.hit = [&](batching::Position) { return c.draft_distance == 0; };
    });
    std::vector<double> counts(kVocab, 0.0);
    double emitted = 0;
    for (int seed = 1; seed <= kSeeds; ++seed) {
      Stream stream;
      stream.sid = *spec.executor->open_session();
      spec.executor->set_sampling(stream.sid, c.params, seed);
      const auto prompt = tokens(4, seed % 50);
      ASSERT_TRUE(turn(*spec.executor, {&stream}, {prompt}, kTokens));
      std::vector<batching::Token> prefix = prompt;
      for (const batching::Token t : stream.out) {
        ++counts[(t - next_token(prefix) + kVocab) % kVocab];
        prefix.push_back(t);
      }
      emitted += static_cast<double>(stream.out.size());
      spec.executor->close_session(stream.sid);
    }

    // A verify of n proposals that accepts k drew k + (k < n) of them.
    double accepted = 0, drawn = 0;
    ASSERT_EQ(
        spec.target->verified_widths.size(), spec.drafter->accepts.size());
    for (size_t v = 0; v < spec.drafter->accepts.size(); ++v) {
      const double k = static_cast<double>(spec.drafter->accepts[v]);
      accepted += k;
      drawn += k +
          (spec.drafter->accepts[v] < spec.target->verified_widths[v].at(0));
    }
    const double p = q[c.draft_distance];
    ASSERT_GT(drawn, 1000);
    EXPECT_NEAR(accepted / drawn, p, 5 * std::sqrt(p * (1 - p) / drawn));
    for (batching::Token j = 0; j < kVocab; ++j) {
      const double mean = emitted * q[j];
      EXPECT_NEAR(counts[j], mean, 5 * std::sqrt(mean * (1 - q[j])))
          << "distance " << j;
    }
    EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  }
}

// A target that does not sample by position leaves sampled sessions plain.
TEST(SpeculativeSamplingTest, TargetWithoutPositionalDrawsDecodesSampledPlain) {
  Spec spec;
  Stream t = open(*spec.executor, 0.8f);
  ASSERT_TRUE(turn(*spec.executor, {&t}, {tokens(5)}, 10));
  EXPECT_EQ(spec.target->verifies[t.sid], 0);
}

#if ET_HAS_EXCEPTIONS
// A draw that throws for a verify row fails the batch as a refused draw does:
// the owner before it keeps its commit, and the verifies left uncommitted
// are abandoned.
TEST(SpeculativeSamplingTest, AThrowingDrawFailsTheBatchAndAbandonsTheRest) {
  executorch::runtime::runtime_init();
  Spec spec([](ToyTarget& t, ToyDrafter&) { t.shape = toy_shape(); });
  Stream a = open(*spec.executor, 1.0f), b = open(*spec.executor, 1.0f),
         c = open(*spec.executor, 1.0f);
  ASSERT_TRUE(turn(
      *spec.executor,
      {&a, &b, &c},
      {tokens(4), tokens(5, 20), tokens(6, 40)},
      1));
  const batching::Position a_before = spec.target->frontier(a.sid);
  const batching::Position b_before = spec.target->frontier(b.sid);
  const batching::Position c_before = spec.target->frontier(c.sid);

  spec.target->throw_sample = b.sid;
  batching::BatchInput batch;
  for (const Stream* s : {&a, &b, &c}) {
    batch.inputs.push_back(input_for(*s, {*s->pending}));
  }
  batching::BatchOutput out;
  bool executed = true;
  EXPECT_NO_THROW(executed = spec.executor->execute(batch, out));
  EXPECT_FALSE(executed);
  EXPECT_GT(spec.target->frontier(a.sid), a_before);
  EXPECT_EQ(spec.target->frontier(b.sid), b_before);
  EXPECT_EQ(spec.target->frontier(c.sid), c_before);
  EXPECT_TRUE(spec.target->sequences.at(b.sid).verified.empty());
  EXPECT_TRUE(spec.target->sequences.at(c.sid).verified.empty());
}
#endif

// A generation that never verifies logs zeros; a session that has not
// generated since its last line, or at all, logs nothing. The line goes to
// on_stats when it is set.
TEST(SpeculativeExecutorTest, StatsLogZerosForAGenerationThatNeverVerifies) {
  std::vector<std::string> lines;
  speculative::SpeculativeConfig config;
  config.log_stats = true;
  config.max_verify_rows = 1;
  config.on_stats = [&](const std::string& line) { lines.push_back(line); };
  Spec spec({}, config);
  Stream s = open(*spec.executor);
  spec.executor->set_sampling(s.sid, {}, std::nullopt);
  EXPECT_TRUE(lines.empty());
  ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 9));
  EXPECT_EQ(spec.target->verifies[s.sid], 0);
  spec.executor->set_sampling(s.sid, {}, std::nullopt);
  spec.executor->close_session(s.sid);
  ASSERT_EQ(lines.size(), 1u);
  EXPECT_NE(
      lines[0].find("greedy proposed 0 accepted 0 verifies 0; totals proposed "
                    "0 accepted 0 verifies 0"),
      std::string::npos)
      << lines[0];

  // A one-token generation finishes in its prefill, before any verify, and
  // logs zeros too.
  std::vector<std::string> one;
  speculative::SpeculativeConfig drafting;
  drafting.log_stats = true;
  drafting.on_stats = [&](const std::string& line) { one.push_back(line); };
  Spec prefill_only({}, drafting);
  Stream o = open(*prefill_only.executor);
  ASSERT_TRUE(turn(*prefill_only.executor, {&o}, {tokens(4)}, 1));
  EXPECT_EQ(o.out.size(), 1u);
  EXPECT_EQ(prefill_only.target->verifies[o.sid], 0);
  prefill_only.executor->close_session(o.sid);
  ASSERT_EQ(one.size(), 1u);
  EXPECT_NE(
      one[0].find("greedy proposed 0 accepted 0 verifies 0"), std::string::npos)
      << one[0];
}

#if ET_LOG_ENABLED
// With log_stats, a generation's draft counts are logged when it ends;
// without it, the default, nothing is.
TEST(SpeculativeExecutorTest, StatsAreLoggedWhenAGenerationEndsOnlyIfAsked) {
  executorch::runtime::runtime_init();
  for (const bool log_stats : {true, false}) {
    SCOPED_TRACE(log_stats);
    speculative::SpeculativeConfig config;
    config.log_stats = log_stats;
    Spec spec({}, config);
    Stream s = open(*spec.executor);
    ASSERT_TRUE(turn(*spec.executor, {&s}, {tokens(4)}, 9));
    ::testing::internal::CaptureStderr();
    spec.executor->close_session(s.sid);
    const std::string log = ::testing::internal::GetCapturedStderr();

    size_t proposed = 0, accepted = 0;
    for (size_t v = 0; v < spec.drafter->accepts.size(); ++v) {
      proposed += spec.target->verified_widths[v].at(0);
      accepted += spec.drafter->accepts[v];
    }
    ASSERT_GT(proposed, 0u);
    const std::string want = "greedy proposed " + std::to_string(proposed) +
        " accepted " + std::to_string(accepted) + " verifies " +
        std::to_string(spec.drafter->accepts.size());
    EXPECT_EQ(log.find(want) != std::string::npos, log_stats) << log;
    EXPECT_EQ(log.find("speculative stats") != std::string::npos, log_stats);
  }
}
#endif

// -- Through the runner ----------------------------------------------------

class Updates {
 public:
  void operator()(const batching::GenerationUpdate& update) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tokens_.insert(tokens_.end(), update.tokens.begin(), update.tokens.end());
      if (update.finish_reason) {
        finish_ = *update.finish_reason;
      }
    }
    cv_.notify_all();
  }

  bool wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, kTimeout, [this] { return finish_.has_value(); });
  }

  std::vector<batching::Token> tokens() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tokens_;
  }

  std::optional<batching::FinishReason> finish() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return finish_;
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<batching::Token> tokens_;
  std::optional<batching::FinishReason> finish_;
};

std::unique_ptr<batching::Runner> make_runner(batching::Executor& executor) {
  return std::make_unique<batching::Runner>(
      executor, batching::DecodeFirstScheduler::create(20, 4, 8));
}

batching::Session open(batching::Runner& runner) {
  auto future = runner.open_session_async();
  EXPECT_EQ(future.wait_for(kTimeout), std::future_status::ready);
  return std::move(*future.get());
}

batching::GenConfig config(std::int32_t max_new_tokens) {
  batching::GenConfig result;
  result.max_new_tokens = max_new_tokens;
  return result;
}

std::vector<batching::Token> generate(
    const batching::Session& session,
    std::vector<batching::Token> delta,
    batching::GenConfig config) {
  auto updates = std::make_shared<Updates>();
  session.generate_async(
      std::move(delta), std::move(config), [updates](const auto& update) {
        (*updates)(update);
      });
  EXPECT_TRUE(updates->wait());
  return updates->tokens();
}

TEST(SpeculativeRunnerTest, GreedyTokensMatchTargetOnly) {
  const std::vector<std::vector<batching::Token>> prompts{
      tokens(3), tokens(7, 20), tokens(12, 40), tokens(20, 5)};
  for (const size_t concurrency : {1u, 4u}) {
    Spec spec([](ToyTarget&, ToyDrafter& d) {
      d.hit = [](batching::Position p) { return p % 5 != 0; };
    });
    ToyTarget baseline;
    std::vector<std::vector<batching::Token>> produced(concurrency),
        expected(concurrency);
    for (auto* executor : {spec.executor.get(), &baseline.executor()}) {
      auto runner = make_runner(*executor);
      std::vector<batching::Session> sessions;
      std::vector<std::shared_ptr<Updates>> updates;
      for (size_t k = 0; k < concurrency; ++k) {
        sessions.push_back(open(*runner));
        updates.push_back(std::make_shared<Updates>());
        sessions.back().generate_async(
            prompts[k], config(24), [u = updates.back()](const auto& update) {
              (*u)(update);
            });
      }
      for (size_t k = 0; k < concurrency; ++k) {
        ASSERT_TRUE(updates[k]->wait());
        (executor == spec.executor.get() ? produced : expected)[k] =
            updates[k]->tokens();
      }
      runner->shutdown();
    }
    EXPECT_EQ(produced, expected) << "concurrency " << concurrency;
    EXPECT_GT(spec.target->verify_calls(), 0);
    EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
  }
}

TEST(SpeculativeRunnerTest, BudgetInsideABurstRewindsBeforeTheNextTurn) {
  Spec spec;
  auto runner = make_runner(*spec.executor);
  batching::Session session = open(*runner);

  const auto first = generate(session, tokens(5), config(7));
  const auto second = generate(session, tokens(2, 30), config(6));
  runner->shutdown();

  EXPECT_EQ(first, greedy(tokens(5), 7));
  EXPECT_EQ(second, greedy(concat(concat(tokens(5), first), tokens(2, 30)), 6));
  EXPECT_GT(spec.target->verify_calls(), 0);
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

TEST(SpeculativeRunnerTest, StopInsideABurstRewindsBeforeTheNextTurn) {
  Spec spec;
  auto runner = make_runner(*spec.executor);
  batching::Session session = open(*runner);
  const auto reference = greedy(tokens(5), 24);
  batching::GenConfig stop = config(24);
  stop.stop_tokens = {reference[6]};
  const auto end =
      std::find(reference.begin(), reference.end(), reference[6]) + 1;

  const auto first = generate(session, tokens(5), stop);
  const auto second = generate(session, tokens(2, 30), config(6));
  runner->shutdown();

  EXPECT_EQ(first, std::vector<batching::Token>(reference.begin(), end));
  EXPECT_EQ(second, greedy(concat(concat(tokens(5), first), tokens(2, 30)), 6));
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

TEST(SpeculativeRunnerTest, CancelMidBurstThenRetry) {
  Spec spec;
  auto runner = make_runner(*spec.executor);
  batching::Session session = open(*runner);
  auto updates = std::make_shared<Updates>();
  std::promise<batching::GenerationHandle> handle;
  auto shared = handle.get_future().share();
  handle.set_value(session.generate_async(
      tokens(5), config(1000), [updates, shared](const auto& update) {
        (*updates)(update);
        if (update.tokens.size() > 1) {
          shared.get().cancel();
        }
      }));
  ASSERT_TRUE(updates->wait());
  ASSERT_EQ(updates->finish(), batching::FinishReason::Cancelled);
  const auto delivered = updates->tokens();

  const auto retried = generate(session, tokens(2, 30), config(6));
  runner->shutdown();

  EXPECT_GT(delivered.size(), 1u);
  EXPECT_EQ(delivered, greedy(tokens(5), delivered.size()));
  EXPECT_EQ(
      retried, greedy(concat(concat(tokens(5), delivered), tokens(2, 30)), 6));
  EXPECT_TRUE(spec.drafter->errors.empty()) << spec.drafter->errors.front();
}

} // namespace

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

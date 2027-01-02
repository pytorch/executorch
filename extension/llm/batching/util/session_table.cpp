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

#include <executorch/extension/llm/batching/util/session_table.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <unordered_set>
#include <utility>

#include <executorch/extension/llm/batching/executor_utils.h>
#include <executorch/extension/llm/sampler/sampler.h>
#include <executorch/runtime/platform/assert.h>
#include <executorch/runtime/platform/log.h>

namespace executorch {
namespace extension {
namespace llm {
namespace batching {
namespace util {

using ::executorch::runtime::Error;
using ::executorch::runtime::Result;

namespace {

std::uint64_t nondeterministic_seed() {
  std::random_device device;
  return device();
}

// extension/llm/sampler/sampler.cpp's random_f32: one coin in [0, 1).
float next_coin(std::uint64_t& state) {
  state ^= state >> 12;
  state ^= state << 25;
  state ^= state >> 27;
  const auto bits =
      static_cast<std::uint32_t>((state * 0x2545F4914F6CDD1Dull) >> 32);
  return static_cast<float>(bits >> 8) / 16777216.0f;
}

// SplitMix64 over (seed, position): a generator state for one draw.
std::uint64_t position_state(std::uint64_t seed, Position position) {
  std::uint64_t value =
      seed + 0x9e3779b97f4a7c15ULL * (static_cast<std::uint64_t>(position) + 1);
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  value ^= value >> 31;
  // xorshift never leaves zero.
  return value == 0 ? 0x9e3779b97f4a7c15ULL : value;
}

// e^x to about two float ulps, branch free so that a loop of it
// vectorizes: x = n ln 2 + r, |r| <= ln 2 / 2, with a degree-7 polynomial
// for e^r. Exact at 0; NaN stays NaN; below e^-87 it is 0, never denormal.
float exp_approx(float x) {
  const bool nan = x != x;
  const float clamped = nan ? 0.0f : std::min(std::max(x, -87.0f), 88.0f);
  const float n = std::floor(clamped * 1.44269504f + 0.5f);
  const float r = clamped - n * 0.693359375f + n * 2.12194440e-4f;
  float y = 1.9875691500e-4f;
  y = y * r + 1.3981999507e-3f;
  y = y * r + 8.3334519073e-3f;
  y = y * r + 4.1665795894e-2f;
  y = y * r + 1.6666665459e-1f;
  y = y * r + 5.0000001201e-1f;
  y = y * r * r + r + 1.0f;
  const std::int32_t bits = (static_cast<std::int32_t>(n) + 127) << 23;
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  return nan ? x : x < -87.0f ? 0.0f : y * scale;
}

// weights[v] = e^((logits[v] - max) / temperature); returns their sum.
double fill_weights(
    const float* logits,
    std::int32_t vocab_size,
    float max,
    float temperature,
    std::vector<float>& weights) {
  weights.resize(vocab_size);
  for (std::int32_t v = 0; v < vocab_size; ++v) {
    weights[v] = exp_approx((logits[v] - max) / temperature);
  }
  // Independent lanes, so the sum vectorizes in a fixed order.
  constexpr std::int32_t kLanes = 8;
  double lanes[kLanes] = {};
  std::int32_t v = 0;
  for (; v + kLanes <= vocab_size; v += kLanes) {
    for (std::int32_t lane = 0; lane < kLanes; ++lane) {
      lanes[lane] += weights[v + lane];
    }
  }
  double total = 0.0;
  for (; v < vocab_size; ++v) {
    total += weights[v];
  }
  for (const double lane : lanes) {
    total += lane;
  }
  return total;
}

using Candidate = std::pair<float, Token>;

bool higher(const Candidate& a, const Candidate& b) {
  return a.first > b.first || (a.first == b.first && a.second < b.second);
}

void keep_top_k(
    const float* logits,
    std::int32_t vocab_size,
    std::size_t k,
    std::vector<Candidate>& candidates) {
  // A heap whose front is the lowest of the k kept so far.
  for (std::int32_t v = 0; v < vocab_size; ++v) {
    const Candidate candidate{logits[v], static_cast<Token>(v)};
    if (candidates.size() < k) {
      candidates.push_back(candidate);
      std::push_heap(candidates.begin(), candidates.end(), higher);
    } else if (higher(candidate, candidates.front())) {
      std::pop_heap(candidates.begin(), candidates.end(), higher);
      candidates.back() = candidate;
      std::push_heap(candidates.begin(), candidates.end(), higher);
    }
  }
}

// Keeps every token that can reach the top_p nucleus of the row's
// distribution, records each token's weight relative to `max`, and returns
// the row's.
double keep_nucleus_candidates(
    const float* logits,
    std::int32_t vocab_size,
    float top_p,
    float max,
    SamplingScratch& scratch) {
  const double total =
      fill_weights(logits, vocab_size, max, 1.0f, scratch.weights);
  // Tokens less likely than this hold less than 1 - top_p all together. At
  // or below max, so a near-flat row with top_p under 1 / vocab_size keeps
  // its most likely token.
  const double floor = std::min(
      static_cast<double>(max),
      max +
          std::log(
              total * (1.0 - top_p) /
              std::max<std::int32_t>(vocab_size - 1, 1)));
  for (std::int32_t v = 0; v < vocab_size; ++v) {
    if (logits[v] >= floor) {
      scratch.candidates.emplace_back(logits[v], static_cast<Token>(v));
    }
  }
  return total;
}

// Sorts a head of `candidates` that, by its weight, likely holds the
// nucleus; it is the sorted order's head, so a cut within it is the one a
// full sort gives. Returns its length.
std::size_t sort_nucleus_head(
    std::vector<Candidate>& candidates,
    const std::vector<float>& weights,
    double target) {
  std::size_t head = std::min<std::size_t>(64, candidates.size());
  while (head < candidates.size()) {
    std::nth_element(
        candidates.begin(),
        candidates.begin() + head,
        candidates.end(),
        higher);
    double mass = 0.0;
    for (std::size_t i = 0; i < head; ++i) {
      mass += weights[candidates[i].second];
    }
    if (mass >= target) {
      break;
    }
    head = std::min(candidates.size(), 4 * head);
  }
  std::sort(candidates.begin(), candidates.begin() + head, higher);
  return head;
}

// Float weights put the cut within rounding of the exact one: exp_approx is
// within about two float ulps of each weight, so masses and the total are
// within about 2.4e-7 of theirs. Where the float masses on either side of
// the cut come within 1e-6 of the total of top_p's share, redoes the cut in
// double as the exact path makes it, from the same sorted candidates, so the
// nucleus is that path's. Returns the tokens kept, or 0 when the float cut
// stands.
std::size_t exact_cut(
    const float* logits,
    std::int32_t vocab_size,
    float top_p,
    float max,
    double total,
    double before,
    double after,
    std::vector<Candidate>& candidates,
    std::size_t& sorted) {
  const double slack = 1e-6 * total;
  const double target = top_p * total;
  if (std::abs(after - target) > slack && std::abs(before - target) > slack) {
    return 0;
  }
  double exact = 0.0;
  for (std::int32_t v = 0; v < vocab_size; ++v) {
    exact += std::exp(static_cast<double>(logits[v] - max));
  }
  const auto floor_of = [&](double sum) {
    return std::min(
        static_cast<double>(max),
        max +
            std::log(
                sum * (1.0 - top_p) /
                std::max<std::int32_t>(vocab_size - 1, 1)));
  };
  // The exact floor can sit lower; then the candidates are taken again.
  if (const double floor = floor_of(exact); floor < floor_of(total)) {
    candidates.clear();
    for (std::int32_t v = 0; v < vocab_size; ++v) {
      if (logits[v] >= floor) {
        candidates.emplace_back(logits[v], static_cast<Token>(v));
      }
    }
    sorted = 0;
  }
  double mass = 0.0;
  std::size_t keep = 0;
  while (keep < candidates.size() && mass < top_p * exact) {
    if (keep == sorted) {
      std::sort(candidates.begin() + sorted, candidates.end(), higher);
      sorted = candidates.size();
    }
    mass += std::exp(static_cast<double>(candidates[keep++].first - max));
  }
  return keep;
}

Token draw_dense(
    const float* logits,
    std::int32_t vocab_size,
    float temperature,
    float coin,
    std::vector<float>& weights) {
  const float max = *std::max_element(logits, logits + vocab_size);
  const double total =
      fill_weights(logits, vocab_size, max, temperature, weights);
  ET_DCHECK_MSG(
      weights.size() == static_cast<std::size_t>(vocab_size),
      "fill_weights sizes the weights to the vocabulary");
  const double target = static_cast<double>(coin) * total;
  double cdf = 0.0;
  for (std::int32_t v = 0; v < vocab_size; ++v) {
    // fill_weights sized weights to vocab_size (checked above).
    // @lint-ignore CLANGTIDY facebook-hte-ParameterUncheckedArrayBounds
    cdf += weights[v];
    if (target < cdf) {
      return static_cast<Token>(v);
    }
  }
  return static_cast<Token>(vocab_size - 1);
}

Token draw_candidates(
    std::vector<Candidate>& candidates,
    float max,
    float temperature,
    float coin) {
  ET_DCHECK_MSG(!candidates.empty(), "a draw needs a candidate");
  double weights = 0.0;
  for (auto& [logit, token] : candidates) {
    logit = exp_approx((logit - max) / temperature);
    weights += logit;
  }
  const double target = static_cast<double>(coin) * weights;
  double cdf = 0.0;
  for (const auto& [weight, token] : candidates) {
    cdf += weight;
    if (target < cdf) {
      return token;
    }
  }
  return candidates.back().second;
}

} // namespace

Token draw_top_k_then_top_p(
    const float* logits,
    std::int32_t vocab_size,
    const SamplingParams& params,
    float coin,
    SamplingScratch& scratch) {
  if (!(params.temperature > 0.0f)) {
    // The greedy path's token: the first of the highest logits.
    return static_cast<Token>(
        std::max_element(logits, logits + vocab_size) - logits);
  }
  const bool top_k = params.top_k > 0 && params.top_k < vocab_size;
  const bool top_p = params.top_p > 0.0f && params.top_p < 1.0f;
  if (!top_k && !top_p) {
    return draw_dense(
        logits, vocab_size, params.temperature, coin, scratch.weights);
  }
  auto& candidates = scratch.candidates;
  candidates.clear();
  float max = 0.0f;
  double total = 0.0;
  if (top_k) {
    keep_top_k(logits, vocab_size, params.top_k, candidates);
    max = std::max_element(
              candidates.begin(),
              candidates.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; })
              ->first;
    for (const auto& candidate : candidates) {
      total += std::exp(static_cast<double>(candidate.first - max));
    }
  } else {
    max = *std::max_element(logits, logits + vocab_size);
    total =
        keep_nucleus_candidates(logits, vocab_size, params.top_p, max, scratch);
  }
  if (top_p) {
    const double target = params.top_p * total;
    std::size_t sorted = candidates.size();
    if (top_k) {
      std::sort(candidates.begin(), candidates.end(), higher);
    } else {
      sorted = sort_nucleus_head(candidates, scratch.weights, target);
    }
    double mass = 0.0;
    double before = 0.0;
    std::size_t keep = 0;
    ET_DCHECK_MSG(
        top_k || scratch.weights.size() == static_cast<std::size_t>(vocab_size),
        "keep_nucleus_candidates sizes the weights to the vocabulary");
    while (keep < candidates.size() && mass < target) {
      if (keep == sorted) {
        std::sort(candidates.begin() + sorted, candidates.end(), higher);
        sorted = candidates.size();
      }
      const auto& [logit, token] = candidates[keep++];
      before = mass;
      mass += top_k
          ? std::exp(static_cast<double>(logit - max))
          // keep_nucleus_candidates sized the weights (checked above).
          // @lint-ignore CLANGTIDY facebook-hte-ParameterUncheckedArrayBounds
          : scratch.weights[token];
    }
    if (!top_k && keep > 0) {
      if (const std::size_t exact = exact_cut(
              logits,
              vocab_size,
              params.top_p,
              max,
              total,
              before,
              mass,
              candidates,
              sorted);
          exact > 0) {
        keep = exact;
      }
    }
    if (keep == 0) {
      // The clamped floor keeps the most likely token, so only a row whose
      // highest logit is not finite keeps none; it draws the greedy token.
      return static_cast<Token>(
          std::max_element(logits, logits + vocab_size) - logits);
    }
    candidates.resize(keep);
  }
  return draw_candidates(candidates, max, params.temperature, coin);
}

SliceRows select_rows(const PackedStep& step, int offset, int length) {
  SliceRows rows;
  for (std::size_t i = 0; i < step.logit_indices.size(); ++i) {
    const int row = step.logit_indices[i];
    if (row >= offset && row < offset + length) {
      rows.selector.push_back(row - offset);
      rows.inputs.push_back(i);
    }
  }
  if (rows.selector.empty()) {
    rows.selector.push_back(length - 1);
  }
  return rows;
}

SessionTable::SessionTable(
    cache::BatchControl& control,
    int max_sessions,
    int max_session_tokens,
    std::int32_t vocab_size,
    SamplingDraws draws,
    SamplingCuts cuts)
    : ctl_(control),
      max_sessions_(max_sessions),
      max_session_tokens_(max_session_tokens),
      vocab_size_(vocab_size),
      draws_(draws),
      cuts_(cuts) {}

SessionTable::~SessionTable() = default;

std::optional<SessionId> SessionTable::open() {
  if (sessions_.size() >= static_cast<std::size_t>(max_sessions_) ||
      next_session_ == 0) {
    return std::nullopt;
  }
#if ET_HAS_EXCEPTIONS
  try {
#endif
    const std::optional<std::int32_t> seq_id = ctl_.seq_new();
    return seq_id ? publish(*seq_id, 0) : std::nullopt;
#if ET_HAS_EXCEPTIONS
  } catch (const std::bad_alloc&) {
    return std::nullopt;
  }
#endif
}

std::optional<SessionId> SessionTable::publish(
    std::int32_t seq_id,
    Position position) {
  return batching::publish_sequence(
      ctl_,
      seq_id,
      position,
      next_session_,
      [&](SessionId session, std::int32_t sequence) {
        return sessions_.emplace(session, Session{sequence, nullptr}).second;
      });
}

void SessionTable::close(SessionId session) {
  const auto it = sessions_.find(session);
  if (it == sessions_.end()) {
    return;
  }
  ctl_.seq_rm(it->second.seq_id);
  sessions_.erase(it);
}

std::optional<SessionId> SessionTable::clone(SessionId source, Position upto) {
  const auto it = sessions_.find(source);
  if (it == sessions_.end() || upto < 0 || upto > max_session_tokens_ ||
      sessions_.size() >= static_cast<std::size_t>(max_sessions_) ||
      next_session_ == 0) {
    return std::nullopt;
  }
#if ET_HAS_EXCEPTIONS
  try {
#endif
    if (it->second.pending_verify || upto > ctl_.pos(it->second.seq_id)) {
      return std::nullopt;
    }
    const auto seq_id = ctl_.seq_clone(it->second.seq_id, upto);
    return seq_id ? publish(*seq_id, upto) : std::nullopt;
#if ET_HAS_EXCEPTIONS
  } catch (const std::bad_alloc&) {
    return std::nullopt;
  }
#endif
}

void SessionTable::set_sampling(
    SessionId session,
    const SamplingParams& params,
    std::optional<std::uint64_t> seed) {
  const auto it = sessions_.find(session);
  if (it == sessions_.end()) {
    return;
  }
  // One sampler per generation, carrying its own generator state from here on.
  const std::uint64_t rng_seed = seed.value_or(nondeterministic_seed());
  it->second.sampler = std::make_unique<Sampler>(
      vocab_size_, params.temperature, params.top_p, rng_seed);
  it->second.sampler->set_topk(params.top_k);
  it->second.params = params;
  it->second.rng_state = rng_seed;
  it->second.seed = rng_seed;
}

const TokenConstraint* SessionTable::constraint(SessionId session) const {
  const auto it = sessions_.find(session);
  return it == sessions_.end() ? nullptr : it->second.params.constraint.get();
}

std::optional<DeviceSamplingRow> SessionTable::device_sampling(
    SessionId session,
    std::optional<Position> position) {
  const auto it = sessions_.find(session);
  if (it == sessions_.end() || it->second.sampler == nullptr) {
    ET_LOG(
        Error, "sample: session %" PRId64 " has no sampling policy", session);
    return std::nullopt;
  }
  if (draws_ == SamplingDraws::kPositional && !position) {
    ET_LOG(Error, "sample: positional draws need the token's position");
    return std::nullopt;
  }
  if (cuts_ == SamplingCuts::kTopKThenTopP) {
    ET_LOG(Error, "sample: a device sampler cannot make these cuts");
    return std::nullopt;
  }
  const SamplingParams& params = it->second.params;
  // Sampler resets a negative temperature to 0.
  const float temperature =
      params.temperature > 0.0f ? params.temperature : 0.0f;
  const float coin =
      temperature > 0.0f ? next_draw(it->second, position.value_or(0)) : 0.0f;
  return DeviceSamplingRow{
      temperature, params.top_p, static_cast<float>(params.top_k), coin};
}

float SessionTable::next_draw(Session& session, Position position) const {
  if (draws_ == SamplingDraws::kPositional) {
    std::uint64_t state = position_state(session.seed, position);
    return next_coin(state);
  }
  return next_coin(session.rng_state);
}

bool SessionTable::greedy(SessionId session) const {
  const auto it = sessions_.find(session);
  return it != sessions_.end() && !(it->second.params.temperature > 0.0f);
}

std::optional<std::uint64_t> SessionTable::seed(SessionId session) const {
  const auto it = sessions_.find(session);
  if (it == sessions_.end() || it->second.sampler == nullptr) {
    return std::nullopt;
  }
  return it->second.seed;
}

Result<PackedStep> SessionTable::pack(const BatchInput& batch) {
  SessionPlan plan;
  auto step = check(batch, plan);
  if (!step.ok()) {
    return step.error();
  }
  if (!apply(plan)) {
    return Error::Internal;
  }
  return std::move(step.get());
}

Result<PackedStep> SessionTable::check(
    const BatchInput& batch,
    SessionPlan& plan) const {
  PackedStep step;
  const std::size_t total = batch.size();
  if (total > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    return Error::OutOfResources;
  }
  step.tokens.reserve(total);
  step.positions.reserve(total);
  step.seq_ids.reserve(total);
  step.logit_indices.reserve(batch.inputs.size());
  // Truncations the batch asks for, held until every input has been checked.
  SessionPlan checked;
  // Where each sequence stands mid-batch: the cache still reports what it held
  // before the step, so the batch's own writes live here.
  std::unordered_map<std::int32_t, int> cursor;

  for (const Input& input : batch.inputs) {
    const auto seq_it = sessions_.find(input.sid);
    if (seq_it == sessions_.end()) {
      ET_LOG(Error, "pack: session %" PRId64 " is not open", input.sid);
      return Error::InvalidArgument;
    }
    if (seq_it->second.pending_verify) {
      return Error::InvalidArgument;
    }
    const std::int32_t seq_id = seq_it->second.seq_id;
    const auto* tokens = std::get_if<TokenInputPtr>(&input.payload);
    const auto* token_input = tokens && *tokens ? tokens->get() : nullptr;
    const auto* prepared = std::get_if<PreparedInputPtr>(&input.payload);
    const auto* prepared_input =
        prepared && *prepared ? prepared->get() : nullptr;
    const std::size_t available = token_input ? token_input->size()
        : prepared_input                      ? prepared_input->size()
                                              : 0;
    if (input.size == 0 || (!token_input && !prepared_input) ||
        input.offset > available || input.size > available - input.offset) {
      ET_LOG(
          Error,
          "pack: session %" PRId64 " gave a slice its tokens do not hold",
          input.sid);
      return Error::InvalidArgument;
    }

    if (input.position < 0 ||
        input.offset > static_cast<std::size_t>(max_session_tokens_)) {
      return Error::InvalidArgument;
    }
    const std::int64_t start = static_cast<std::int64_t>(input.position) +
        static_cast<std::int64_t>(input.offset);
    const auto [cursor_it, first_for_seq] =
        cursor.try_emplace(seq_id, ctl_.pos(seq_id));
    int& at = cursor_it->second;
    if (first_for_seq) {
      checked.expected_positions.emplace_back(input.sid, at);
    }
    if (start > at) {
      // Positions nothing attended, and nothing later reaches back to fill.
      ET_LOG(
          Error,
          "pack: session %" PRId64 " starts at %" PRId64
          " over a sequence holding %d",
          input.sid,
          start,
          at);
      return Error::InvalidArgument;
    }
    if (start < at) {
      if (!first_for_seq) {
        // Its predecessor in this batch has already been laid down, so a
        // rewind now would truncate committed cells for a step whose
        // positions repeat and cannot be placed.
        ET_LOG(
            Error,
            "pack: session %" PRId64 " overlaps its earlier input",
            input.sid);
        return Error::InvalidArgument;
      }
      if (start == 0) {
        // Emptying a sequence hands its id back, and the step names it.
        ET_LOG(
            Error,
            "pack: session %" PRId64 " reopens from the start",
            input.sid);
        return Error::InvalidArgument;
      }
      checked.rewinds.emplace_back(input.sid, static_cast<Position>(start));
      at = static_cast<int>(start);
    }

    const std::int64_t end = start + static_cast<std::int64_t>(input.size);
    if (end > max_session_tokens_) {
      ET_LOG(
          Error,
          "pack: session %" PRId64 " reaches %" PRId64 " of %d cells",
          input.sid,
          end,
          max_session_tokens_);
      return Error::OutOfResources;
    }

    const Token* slice =
        token_input ? token_input->data() + input.offset : nullptr;
    step.prepared = step.prepared || prepared_input != nullptr;
    for (std::size_t k = 0; k < input.size; ++k) {
      step.tokens.push_back(slice ? static_cast<std::int64_t>(slice[k]) : 0);
      step.positions.push_back(start + static_cast<std::int64_t>(k));
    }
    step.seq_ids.insert(step.seq_ids.end(), input.size, seq_id);
    at = static_cast<int>(end);
    step.logit_indices.push_back(
        input.produce_output ? static_cast<int>(step.tokens.size()) - 1 : -1);
  }

  plan = std::move(checked);
  return step;
}

bool SessionTable::apply(const SessionPlan& plan) {
  std::unordered_map<SessionId, Position> expected;
  for (const auto& [sid, position] : plan.expected_positions) {
    const auto it = sessions_.find(sid);
    if (it == sessions_.end() || it->second.pending_verify || position < 0 ||
        position != ctl_.pos(it->second.seq_id) ||
        !expected.emplace(sid, position).second) {
      return false;
    }
  }
  for (const auto& [sid, from] : plan.rewinds) {
    const auto it = expected.find(sid);
    if (it == expected.end() || from <= 0 || from > it->second) {
      return false;
    }
    expected.erase(it);
  }
  for (const auto& [sid, from] : plan.rewinds) {
    const int32_t seq_id = sessions_.at(sid).seq_id;
    if (!ctl_.rewind(seq_id, from)) {
      ET_LOG(Error, "pack: sequence %d would not truncate", seq_id);
      return false;
    }
  }
  return true;
}

std::optional<Position> SessionTable::frontier(SessionId sid) const {
  const auto it = sessions_.find(sid);
  if (it == sessions_.end()) {
    return std::nullopt;
  }
  return it->second.pending_verify ? it->second.pending_verify->start
                                   : ctl_.pos(it->second.seq_id);
}

Result<VerifyStep> SessionTable::pack_verify(
    const std::vector<VerifySequence>& owners) const {
  VerifyStep result;
  std::unordered_set<SessionId> seen;
  for (const auto& [sid, tokens] : owners) {
    const auto it = sessions_.find(sid);
    if (it == sessions_.end() || it->second.pending_verify || tokens.empty() ||
        !seen.insert(sid).second) {
      return Error::InvalidArgument;
    }
    const int32_t seq_id = it->second.seq_id;
    const Position start = ctl_.pos(seq_id);
    if (start < 0 || start > max_session_tokens_ ||
        tokens.size() > static_cast<size_t>(max_session_tokens_ - start) ||
        tokens.size() > static_cast<size_t>(std::numeric_limits<int>::max()) -
                result.packed.tokens.size()) {
      return Error::OutOfResources;
    }
    const int rows = static_cast<int>(tokens.size());
    result.ranges.push_back({sid, start, rows});
    for (int i = 0; i < rows; ++i) {
      if (tokens[i] >= static_cast<Token>(vocab_size_)) {
        return Error::InvalidArgument;
      }
      result.packed.logit_indices.push_back(
          static_cast<int>(result.packed.tokens.size()));
      result.packed.tokens.push_back(static_cast<int64_t>(tokens[i]));
      result.packed.positions.push_back(start + i);
      result.packed.seq_ids.push_back(seq_id);
    }
  }
  return result;
}

bool SessionTable::begin_verify(const VerifyStep& step) {
  for (const auto& range : step.ranges) {
    const auto it = sessions_.find(range.sid);
    if (it == sessions_.end() || it->second.pending_verify ||
        ctl_.pos(it->second.seq_id) != range.start) {
      return false;
    }
  }
  for (const auto& range : step.ranges) {
    sessions_.at(range.sid).pending_verify = range;
  }
  return true;
}

bool SessionTable::finish_verify(const VerifyStep& step) {
  for (const auto& range : step.ranges) {
    const auto it = sessions_.find(range.sid);
    if (it == sessions_.end() || !it->second.pending_verify ||
        it->second.verify_finished ||
        it->second.pending_verify->start != range.start ||
        it->second.pending_verify->rows != range.rows ||
        ctl_.pos(it->second.seq_id) != range.start + range.rows) {
      return false;
    }
  }
  for (const auto& range : step.ranges) {
    sessions_.at(range.sid).verify_finished = true;
  }
  return true;
}

bool SessionTable::commit_verify(
    SessionId sid,
    const std::vector<int32_t>& path) {
  const auto it = sessions_.find(sid);
  if (it == sessions_.end() || !it->second.verify_finished) {
    return false;
  }
  if (path.empty()) {
    return abandon_verify(sid);
  }
  auto& session = it->second;
  const auto& verified = *session.pending_verify;
  if (path.size() > static_cast<size_t>(verified.rows) ||
      ctl_.pos(session.seq_id) != verified.start + verified.rows) {
    return false;
  }
  for (size_t i = 0; i < path.size(); ++i) {
    if (path[i] != static_cast<int32_t>(i)) {
      return false;
    }
  }
  const Position keep = verified.start + static_cast<Position>(path.size());
  if (keep < verified.start + verified.rows &&
      !ctl_.rewind(session.seq_id, keep)) {
    return false;
  }
  session.pending_verify.reset();
  session.verify_finished = false;
  return true;
}

bool SessionTable::abandon_verify(SessionId sid) {
  const auto it = sessions_.find(sid);
  if (it == sessions_.end() || !it->second.pending_verify) {
    return false;
  }
  auto& session = it->second;
  const Position start = session.pending_verify->start;
  // Unlike a caller-requested restart, rollback must also restore an
  // empty sequence. CellCache rewind(0) retains the reserved sequence ID.
  if (ctl_.pos(session.seq_id) != start &&
      !ctl_.rewind(session.seq_id, start)) {
    return false;
  }
  session.pending_verify.reset();
  session.verify_finished = false;
  return true;
}

std::optional<Token> SessionTable::sample(
    SessionId session,
    ::executorch::aten::Tensor& logits,
    int row,
    std::optional<Position> position) {
  const auto it = sessions_.find(session);
  if (it == sessions_.end() || it->second.sampler == nullptr) {
    ET_LOG(
        Error, "sample: session %" PRId64 " has no sampling policy", session);
    return std::nullopt;
  }
  if (logits.dim() <= 0 || logits.size(logits.dim() - 1) != vocab_size_) {
    ET_LOG(
        Error, "sample: invalid logits shape for vocabulary %d", vocab_size_);
    return std::nullopt;
  }
  const SamplingParams& params = it->second.params;
  if (draws_ == SamplingDraws::kPositional && !position) {
    ET_LOG(Error, "sample: positional draws need the token's position");
    return std::nullopt;
  }
  if (cuts_ == SamplingCuts::kTopKThenTopP && params.temperature > 0.0f) {
    if (logits.scalar_type() != ::executorch::aten::ScalarType::Float ||
        row < 0 || row >= logits.numel() / vocab_size_) {
      ET_LOG(Error, "sample: these cuts need a float logits row");
      return std::nullopt;
    }
    return draw_top_k_then_top_p(
        logits.const_data_ptr<float>() +
            static_cast<std::size_t>(row) * vocab_size_,
        vocab_size_,
        params,
        next_draw(it->second, position.value_or(0)),
        scratch_);
  }
  std::optional<Token> token;
  if (draws_ == SamplingDraws::kPositional) {
    Sampler sampler(
        vocab_size_,
        params.temperature,
        params.top_p,
        position_state(it->second.seed, *position));
    sampler.set_topk(params.top_k);
    token = batching::sample_from_row(logits, row, sampler);
  } else {
    token = batching::sample_from_row(logits, row, *it->second.sampler);
  }
  if (!token) {
    ET_LOG(Error, "sample: could not sample logits row %d", row);
  }
  return token;
}

} // namespace util
} // namespace batching
} // namespace llm
} // namespace extension
} // namespace executorch

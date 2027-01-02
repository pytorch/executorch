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

#pragma once

// What every Executor over a multi-sequence cache does the same way, whatever
// runs its forwards: mapping sessions to cache sequences, packing a batch onto
// one token axis, and sampling each session's rows with its own policy.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <executorch/extension/llm/batching/types.h>
#include <executorch/extension/llm/cache/cache.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/platform/compiler.h> // ET_EXPERIMENTAL

namespace executorch {
namespace extension {
namespace llm {

class Sampler;

namespace batching {
namespace util {

namespace cache = ::executorch::extension::llm::cache;

// A batch flattened onto one token axis, in input order.
struct ET_EXPERIMENTAL PackedStep {
  std::vector<std::int64_t> tokens;
  std::vector<std::int64_t> positions;
  std::vector<std::int32_t> seq_ids;
  // Per input: the token whose logits it wants, or -1 for none.
  std::vector<int> logit_indices;
  // Some input is a PreparedInput: its rows hold placeholder tokens, so the
  // step must run from the executor's materialized embeddings.
  bool prepared = false;
};

// The logical prefix truncations planned for a batch. Physical sequence IDs
// are resolved inside SessionTable, so plans never expose or retain them.
struct ET_EXPERIMENTAL SessionPlan {
  std::vector<std::pair<SessionId, Position>> rewinds;
  // Each input session appears once, even when no rewind is needed.
  std::vector<std::pair<SessionId, Position>> expected_positions;
};

struct ET_EXPERIMENTAL VerifySequence {
  SessionId sid;
  std::vector<Token> tokens;
};

struct ET_EXPERIMENTAL VerifyRange {
  SessionId sid;
  Position start;
  int rows;
};

struct ET_EXPERIMENTAL VerifyStep {
  PackedStep packed;
  std::vector<VerifyRange> ranges;
};

// The logits rows a forward over tokens [offset, offset + length) must select:
// `selector` indexes that forward's tokens, `inputs` names the batch input
// each row belongs to. A forward with no wanted row still selects its last
// token, which nothing reads, since the program produces at least one row.
struct ET_EXPERIMENTAL SliceRows {
  std::vector<std::int64_t> selector;
  std::vector<std::size_t> inputs;
};

ET_EXPERIMENTAL SliceRows
select_rows(const PackedStep& step, int offset, int length);

// One row's policy for a sampler that runs on the device, laid out as the
// float32 [temperature, top_p, top_k, coin] row
// extension/llm/batching/sampler.py reads.
struct ET_EXPERIMENTAL DeviceSamplingRow {
  float temperature;
  float top_p;
  float top_k;
  float coin;
};

// How a session's draws follow from its seed.
enum class ET_EXPERIMENTAL SamplingDraws {
  // One generator per generation, advanced by every draw.
  kSequential,
  // The draw for the token at position p depends only on the seed and p, so
  // batching, chunking and speculation cannot change it. Each draw names p.
  kPositional,
};

// Which cuts a draw at a temperature applies when top_k and top_p are set.
enum class ET_EXPERIMENTAL SamplingCuts {
  // Sampler's: top-k alone when it is set, else top-p.
  kSampler,
  // Top-k on the logits, then top-p over the renormalized top-k
  // distribution at temperature 1, then the temperature over the tokens
  // left, then the coin. Host draws of float logits only.
  kTopKThenTopP,
};

// What kTopKThenTopP draws reuse from one draw to the next.
struct ET_EXPERIMENTAL SamplingScratch {
  std::vector<std::pair<float, Token>> candidates;
  std::vector<float> weights;
};

// The kTopKThenTopP draw at `coin`, in [0, 1), from one row of logits.
// `params.temperature` must be finite; at or below 0 the draw is the greedy
// token, the first of the highest logits.
ET_EXPERIMENTAL Token draw_top_k_then_top_p(
    const float* logits,
    std::int32_t vocab_size,
    const SamplingParams& params,
    float coin,
    SamplingScratch& scratch);

class ET_EXPERIMENTAL SessionTable {
 public:
  // `control` must outlive the table. `max_sessions` counts every resident
  // session, clones included; `max_session_tokens` bounds each one.
  SessionTable(
      cache::BatchControl& control,
      int max_sessions,
      int max_session_tokens,
      std::int32_t vocab_size,
      SamplingDraws draws = SamplingDraws::kSequential,
      SamplingCuts cuts = SamplingCuts::kSampler);
  ~SessionTable();

  SessionTable(const SessionTable&) = delete;
  SessionTable& operator=(const SessionTable&) = delete;

  std::optional<SessionId> open();
  // Frees the session's cells and hands its sequence id back. Session ids
  // are never reused.
  void close(SessionId session);
  // A new session holding the source's [0, upto).
  std::optional<SessionId> clone(SessionId source, Position upto);
  void set_sampling(
      SessionId session,
      const SamplingParams& params,
      std::optional<std::uint64_t> seed);

  // Flattens the batch and truncates whatever it reopens. A per-sequence
  // cursor carries the batch's own writes, so consecutive chunks of one prompt
  // abut and only the first can reopen committed ground. Every input is
  // checked before any sequence is truncated, so a refusal leaves the cache
  // untouched. Declaring each forward's tokens is the caller's, per forward.
  ::executorch::runtime::Result<PackedStep> pack(const BatchInput& batch);

  // Read-only packing. On success, replaces the plan. Apply refuses a
  // plan whose input sessions' positions have changed, before any rewind.
  ::executorch::runtime::Result<PackedStep> check(
      const BatchInput& batch,
      SessionPlan& plan) const;
  bool apply(const SessionPlan& plan);
  std::optional<Position> frontier(SessionId session) const;

  // Pack one contiguous append per owner, selecting every row in owner
  // order. Begin before dispatch; a successful forward is finish-ed and
  // then committed or abandoned. A failed forward must be abandoned. Until
  // then, frontier() is the original committed length, not the placed rows.
  ::executorch::runtime::Result<VerifyStep> pack_verify(
      const std::vector<VerifySequence>& owners) const;
  bool begin_verify(const VerifyStep& step);
  bool finish_verify(const VerifyStep& step);
  bool commit_verify(SessionId session, const std::vector<int32_t>& path);
  // Drop the tentative rows. If the backing cache cannot rewind, leave
  // the session pending and refuse further work on it until close.
  bool abandon_verify(SessionId session);

  // Draws the session's token from `row` of `logits`, [rows, vocab], which
  // the sampler reduces in place. `position` is the drawn token's, required
  // by kPositional draws.
  std::optional<Token> sample(
      SessionId session,
      ::executorch::aten::Tensor& logits,
      int row,
      std::optional<Position> position = std::nullopt);

  // The session's next row for a device sampler. Draws the coin from the same
  // seeded generator, in the same order, as the host sampler would; the device
  // sampler uses it only for top-k and top-p rows. A greedy row draws none.
  // Refused under kTopKThenTopP, whose cuts a device sampler does not make.
  std::optional<DeviceSamplingRow> device_sampling(
      SessionId session,
      std::optional<Position> position = std::nullopt);
  // The current generation's cursor; borrowed until the next set_sampling or
  // close. Read-only: Runner commits retained tokens.
  const TokenConstraint* constraint(SessionId session) const;
  // Whether the session samples greedily (temperature 0).
  bool greedy(SessionId session) const;
  // The seed of the session's sampling policy, which keys a device sampler's
  // noise.
  std::optional<std::uint64_t> seed(SessionId session) const;

  std::size_t size() const {
    return sessions_.size();
  }

 private:
  struct Session {
    std::int32_t seq_id;
    std::unique_ptr<Sampler> sampler;
    SamplingParams params;
    // The device path's generator: Sampler's xorshift state, seeded alike.
    std::uint64_t rng_state = 0;
    std::uint64_t seed = 0;
    std::optional<VerifyRange> pending_verify = std::nullopt;
    bool verify_finished = false;
  };

  std::optional<SessionId> publish(std::int32_t seq_id, Position position);
  float next_draw(Session& session, Position position) const;

  cache::BatchControl& ctl_;
  const int max_sessions_;
  const int max_session_tokens_;
  const std::int32_t vocab_size_;
  const SamplingDraws draws_;
  const SamplingCuts cuts_;
  SamplingScratch scratch_;
  SessionId next_session_ = 1;
  std::unordered_map<SessionId, Session> sessions_;
};

} // namespace util
} // namespace batching
} // namespace llm
} // namespace extension
} // namespace executorch

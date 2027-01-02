/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/mlx/runtime/backend_options.h>
#include <executorch/examples/models/muse-glimmer/runtime/mlx_executor.h>
#include <executorch/extension/llm/batching/executor_utils.h>
#include <executorch/extension/llm/batching/token_constraint.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <executorch/runtime/platform/runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace executorch::extension::llm {
struct MLXExecutorTestPeer {
  static size_t pending_hidden_bytes(
      const MuseGlimmerMLXExecutor& executor,
      batching::SessionId owner) {
    return executor.sessions_.at(owner).hidden.size();
  }
};
} // namespace executorch::extension::llm

namespace llm = executorch::extension::llm;
namespace b = llm::batching;
using Tokens = std::vector<b::Token>;

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

b::Input input(b::SessionId sid, int position, Tokens tokens) {
  const auto size = tokens.size();
  return {
      sid,
      true,
      0,
      size,
      std::make_shared<const Tokens>(std::move(tokens)),
      position};
}

std::unique_ptr<b::Executor>
create(const std::string& path, int proposals, bool speculative = true) {
  llm::MuseGlimmerBackendConfig config;
  config.model_path = path;
  config.max_sessions = 4;
  config.use_dflash = speculative;
  config.dflash_n_draft = speculative ? proposals : 0;
  auto backend = llm::MuseGlimmerMLXExecutor::create(config);
  require(backend.ok(), "production factory rejected fixture");
  auto executor = std::move(backend->executor);
  require(executor->initialize(), "executor initialization failed");
  return executor;
}

Tokens
forward(b::Executor& executor, b::SessionId sid, int position, Tokens tokens) {
  executor.set_sampling(sid, {}, 42);
  b::BatchInput batch;
  batch.inputs.push_back(input(sid, position, std::move(tokens)));
  b::BatchOutput output;
  require(executor.execute(batch, output), "native execution failed");
  require(
      output.outputs.size() == 1 && output.outputs[0].has_value(),
      "missing output");
  auto result = output.outputs[0]->tokens;
  require(!result.empty(), "empty completion");
  for (auto token : result) {
    require(token == 7, "verification changed the target's greedy prediction");
  }
  return result;
}

void check_cycles(const std::string& path, int proposals, int rejected) {
  auto executor = create(path, proposals);
  const auto sid = executor->open_session();
  require(sid.has_value(), "session allocation failed");
  const int accepted = rejected < 0 ? proposals : std::min(rejected, proposals);
  const size_t expected = static_cast<size_t>(accepted + 2);
  int position = 0;
  Tokens tokens{1, 2};
  int speculative_cycles = 0, fallback_cycles = 0;
  while (position + static_cast<int>(tokens.size()) <= 32) {
    const int end = position + static_cast<int>(tokens.size());
    auto output = forward(*executor, *sid, position, tokens);
    const bool input_anchor = position > 0 && tokens.size() == 1;
    if (end - static_cast<int>(input_anchor) <= 28) {
      require(
          output.size() == expected - static_cast<size_t>(input_anchor),
          "wrong accepted prefix/correction count");
      ++speculative_cycles;
    } else {
      require(output.size() == 1, "context-tail fallback did not run");
      ++fallback_cycles;
    }
    // Refeeding the last prediction at this position also checks that the
    // executor left correction/bonus uncommitted and discarded rejected K/V.
    position = end + static_cast<int>(output.size()) - 1;
    tokens = {output.back()};
  }
  require(
      speculative_cycles > 1 && fallback_cycles > 0,
      "missing lifecycle coverage");
  executor->close_session(*sid);
  const auto fresh = executor->open_session();
  require(fresh.has_value(), "session reuse failed");
  require(
      forward(*executor, *fresh, 0, {1, 2}).size() == expected,
      "reset changed output");
}

void check_packed_replay(const std::string& path) {
  auto executor = create(path, 3);
  const auto a = executor->open_session(), b = executor->open_session();
  require(a.has_value() && b.has_value(), "packed session allocation failed");
  executor->set_sampling(*a, {}, 42);
  executor->set_sampling(*b, {}, 42);
  b::BatchInput batch;
  batch.inputs = {input(*a, 0, {1, 2}), input(*b, 0, {3, 4, 5})};
  b::BatchOutput output;
  require(executor->execute(batch, output), "packed execution failed");
  require(output.outputs.size() == 2, "missing packed owner");
  for (const auto& result : output.outputs) {
    require(
        result.has_value() && result->tokens == Tokens(5, 7),
        "packed owner mismatch");
  }
  // Discard a speculative suffix as a token-budget stop would, then resume.
  require(forward(*executor, *a, 4, {7}).size() == 4, "rewind/replay failed");
  const auto fork = executor->clone(*a, 8);
  require(fork.has_value(), "prefix clone failed");
  const auto source_output = forward(*executor, *a, 8, {7});
  require(
      forward(*executor, *fork, 8, {7}) == source_output,
      "clone continuation differs");
  executor->close_session(*a);
  require(
      forward(*executor, *b, 7, {7}).size() == 4,
      "closing another owner changed state");
}

// An empty row is a routine provider refusal; kFree certifies the whole row.
// Forks keep their own prefix index but share fill counts, so a test can also
// detect work on an unreachable suffix or an unnecessarily materialized mask.
class FixtureCursor final : public b::TokenConstraint {
 public:
  static constexpr b::Token kFree = std::numeric_limits<b::Token>::max();
  enum class Refusal { None, Fork, Accept };
  explicit FixtureCursor(
      std::vector<Tokens> rows,
      Refusal refusal = Refusal::None)
      : rows_(std::move(rows)),
        refusal_(refusal),
        fills(std::make_shared<std::vector<size_t>>(rows_.size())) {}
  std::unique_ptr<b::TokenConstraint> fork() const override {
    return refusal_ == Refusal::Fork ? nullptr
                                     : std::make_unique<FixtureCursor>(*this);
  }
  bool terminated() const override {
    return position == rows_.size();
  }
  bool unrestricted_next() const noexcept override {
    return !terminated() && rows_[position].size() == 1 &&
        rows_[position][0] == kFree;
  }
  bool accept(b::Token id) override {
    if (refusal_ == Refusal::Accept || terminated())
      return false;
    const auto& row = rows_[position];
    if (!unrestricted_next() &&
        std::find(row.begin(), row.end(), id) == row.end())
      return false;
    ++position;
    return true;
  }
  bool fill_mask(int32_t* bits, size_t count) const override {
    if (terminated())
      return false;
    ++fills->at(position);
    if (unrestricted_next()) {
      std::fill_n(bits, count, -1);
      return true;
    }
    if (rows_[position].empty())
      return false;
    std::fill_n(bits, count, 0);
    for (auto id : rows_[position]) {
      if (id / 32 >= count)
        return false;
      bits[id / 32] |= uint32_t{1} << (id % 32);
    }
    return true;
  }

 private:
  std::vector<Tokens> rows_;
  Refusal refusal_;

 public:
  std::shared_ptr<std::vector<size_t>> fills;
  size_t position = 0;
};

void check_constrained_prefixes(b::Executor& executor) {
  const auto sid = executor.open_session();
  require(sid.has_value(), "prefix owner unavailable");
  auto cursor = std::make_shared<FixtureCursor>(
      std::vector<Tokens>{{8}, {7}, {9}, {7}, {7}, {7}, {8}, {7}, {7}});
  b::SamplingParams params;
  params.constraint = cursor;
  executor.set_sampling(*sid, params, 42);
  int pos = 0;
  Tokens pending{1, 2};
  for (const Tokens& expected :
       std::vector<Tokens>{{8, 7, 9}, {7, 7, 7, 8}, {7, 7}}) {
    const auto before = cursor->position;
    b::BatchOutput out;
    require(
        executor.execute({{input(*sid, pos, pending)}}, out),
        "constrained greedy round failed");
    require(
        out.outputs.size() == 1 && out.outputs[0] &&
            !out.outputs[0]->constraint_failed &&
            out.outputs[0]->tokens == expected,
        "wrong masked correction/bonus/terminal");
    require(
        cursor->position == before,
        "executor advanced the generation owner's cursor");
    for (auto id : expected)
      require(cursor->accept(id), "Runner could not retain the output");
    pos += static_cast<int>(pending.size() + expected.size() - 1);
    pending = {expected.back()};
  }
  require(cursor->terminated(), "terminal proposal was not retained");
  executor.close_session(*sid);
}

void check_constraint_isolation(b::Executor& executor, bool speculative) {
  for (const bool late : {false, true}) {
    const auto bad = executor.open_session(), good = executor.open_session();
    require(bad && good, "isolation owners unavailable");
    // Proposals are 7. Force 8 then correction 9: the failing third row is
    // unreachable until that correction comes back as the next input anchor.
    auto cursor = std::make_shared<FixtureCursor>(
        late ? std::vector<Tokens>{{8}, {9}, {}} : std::vector<Tokens>{{}});
    b::SamplingParams law;
    law.constraint = cursor;
    executor.set_sampling(*bad, law, 42);
    executor.set_sampling(*good, {}, 42);
    b::BatchOutput out;
    b::BatchInput batch{{input(*bad, 0, {1, 2}), input(*good, 0, {3, 4})}};
    int good_pos = 0, bad_pos = 0;
    Tokens bad_input{1, 2};
    for (int cycle = 0;; ++cycle) {
      const int bad_row = cycle % 2, peer = 1 - bad_row;
      require(
          executor.execute(batch, out),
          "one unavailable mask failed the shared MLX batch");
      require(
          out.outputs.size() == 2 && out.outputs[bad_row] && out.outputs[peer],
          "missing owner result");
      const auto& failed = *out.outputs[bad_row];
      const auto& healthy = *out.outputs[peer];
      require(
          failed.sid == *bad && healthy.sid == *good,
          "result associated with wrong owner");
      require(
          !healthy.constraint_failed &&
              healthy.tokens == Tokens(speculative ? (cycle ? 4 : 5) : 1, 7),
          "healthy owner changed beside failed mask");
      good_pos += static_cast<int>((cycle ? 1 : 2) + healthy.tokens.size() - 1);
      if (!late || cursor->position == 2) {
        require(
            failed.constraint_failed && failed.tokens.empty(),
            "failed owner leaked a provisional token");
        require(!executor.clone(*bad, 1), "failed owner still cloneable");
        break;
      }
      const Tokens expected =
          speculative ? Tokens{8, 9} : Tokens{cursor->position == 0 ? 8u : 9u};
      require(
          !failed.constraint_failed && failed.tokens == expected,
          "unreached provider refusal broke correction");
      require(
          cursor->fills->at(2) == 0,
          "executor filled a mask on a rejected suffix");
      for (auto id : expected)
        require(
            cursor->accept(id), "unexpected correction when retaining output");
      bad_pos += static_cast<int>(bad_input.size() + expected.size() - 1);
      bad_input = {expected.back()};
      batch.inputs = {
          input(*bad, bad_pos, bad_input), input(*good, good_pos, {7})};
      if (!bad_row)
        std::reverse(batch.inputs.begin(), batch.inputs.end());
    }
    executor.close_session(*bad);
    require(
        executor.execute({{input(*good, good_pos, {7})}}, out),
        "peer could not continue after close");
    require(
        out.outputs.at(0) &&
            out.outputs[0]->tokens == Tokens(speculative ? 4 : 1, 7),
        "peer cache frontier changed after failed owner closed");
    executor.close_session(*good);
  }
}

void check_free_passthrough(
    b::Executor& executor,
    const b::SamplingParams& params) {
  const auto free = executor.open_session(), plain = executor.open_session();
  require(free && plain, "free-row owners unavailable");
  auto cursor = std::make_shared<FixtureCursor>(
      std::vector<Tokens>(12, Tokens{FixtureCursor::kFree}));
  auto law = params;
  law.constraint = cursor;
  executor.set_sampling(*free, law, 42);
  executor.set_sampling(*plain, params, 42);
  int pos = 0;
  Tokens pending{1, 2};
  for (int round = 0; round < 2; ++round) {
    b::BatchOutput out;
    require(
        executor.execute(
            {{input(*free, pos, pending), input(*plain, pos, pending)}}, out),
        "free row queried an unavailable mask");
    require(
        out.outputs.size() == 2 && out.outputs[0] && out.outputs[1] &&
            !out.outputs[0]->constraint_failed &&
            !out.outputs[1]->constraint_failed &&
            !out.outputs[0]->tokens.empty() &&
            out.outputs[0]->tokens == out.outputs[1]->tokens,
        "all-free draw differs from plain draw with identical key");
    for (auto id : out.outputs[0]->tokens)
      require(cursor->accept(id), "invalid free output");
    pos += static_cast<int>(pending.size() + out.outputs[0]->tokens.size() - 1);
    pending = {out.outputs[0]->tokens.back()};
  }
  require(
      std::all_of(
          cursor->fills->begin(),
          cursor->fills->end(),
          [](auto n) { return n == 0; }),
      "unrestricted row was materialized");
  executor.close_session(*free);
  executor.close_session(*plain);
}

void check_masked_sampling(
    b::Executor& target,
    b::Executor& spec,
    const b::SamplingParams& params) {
  // 7 is the unmasked winner. Renormalizing the controlled target over 8,9
  // must happen before either filter, and applies to corrections and bonuses.
  constexpr int kSeeds = 64;
  std::array<int, 2> counts{};
  for (int first = 0; first < kSeeds; first += 4) {
    std::array<std::vector<Tokens>, 2> predictions;
    for (int mode = 0; mode < 2; ++mode) {
      auto& e = mode ? spec : target;
      std::array<b::SessionId, 4> owners;
      std::array<std::shared_ptr<FixtureCursor>, 4> cursors;
      b::BatchInput batch;
      for (size_t j = 0; j < 4; ++j) {
        const auto sid = e.open_session();
        require(sid.has_value(), "sample owner unavailable");
        owners[j] = *sid;
        cursors[j] = std::make_shared<FixtureCursor>(
            std::vector<Tokens>(8, Tokens{8, 9}));
        auto law = params;
        law.constraint = cursors[j];
        e.set_sampling(*sid, law, first + j);
        batch.inputs.push_back(input(*sid, 0, {1, 2}));
        predictions[mode].emplace_back();
      }
      const int rounds = mode ? 1 : 5;
      for (int round = 0; round < rounds; ++round) {
        b::BatchOutput out;
        require(e.execute(batch, out), "MLX masked sampling failed");
        require(out.outputs.size() == 4, "missing masked sample owners");
        batch.inputs.clear();
        for (size_t j = 0; j < 4; ++j) {
          const auto& r = out.outputs[j];
          require(
              r && !r->constraint_failed && r->sid == owners[j] &&
                  !r->tokens.empty(),
              "missing masked sample");
          for (auto id : r->tokens) {
            require(id == 8 || id == 9, "sample outside allowed support");
            require(
                cursors[j]->accept(id),
                "executor mutated canonical sample cursor");
            predictions[mode][j].push_back(id);
          }
          batch.inputs.push_back(
              input(owners[j], 2 + round, {r->tokens.back()}));
        }
      }
      for (auto sid : owners)
        e.close_session(sid);
    }
    for (size_t j = 0; j < 4; ++j) {
      const auto& reference = predictions[0][j];
      const auto& burst = predictions[1][j];
      require(
          reference.size() == 5 && burst.size() >= 2 && burst.size() <= 5 &&
              std::equal(burst.begin(), burst.end(), reference.begin()),
          "constrained DFlash does not equal same-key target-only draws");
      for (auto t : reference)
        ++counts[t - 8];
    }
  }
  const double diff = 64 * (std::tanh(31.5 / 64) - std::tanh(31.0 / 64));
  const double p8 = 1 / (1 + std::exp(-diff / params.temperature));
  const int draws = counts[0] + counts[1];
  if (params.top_p > 0 && params.top_p < p8) {
    require(counts[1] == 0, "nucleus filter returned excluded token");
  } else {
    require(counts[0] && counts[1], "masked policy collapsed to a singleton");
    require(
        std::abs(counts[0] / double(draws) - p8) <
            5 * std::sqrt(p8 * (1 - p8) / draws) + 0.01,
        "masked distribution does not renormalize over allowed tokens");
  }
  std::cout << "masked MLX sampling: T=" << params.temperature
            << " top_k=" << params.top_k << " top_p=" << params.top_p
            << " counts[8,9]=" << counts[0] << ',' << counts[1] << '\n';
}

// Use the target callback's production sampler and result adapter. Invalid raw
// logits leave one missing prediction, with or without a free cursor; a valid
// row with an unavailable constraint is a distinct, typed error instead.
void check_target_slots() {
  llm::MLXRowSampler sampler;
  FixtureCursor free(std::vector<Tokens>{{FixtureCursor::kFree}}),
      unavailable(std::vector<Tokens>{{}});
  FixtureCursor peer(std::vector<Tokens>{{1}});
  const float healthy[] = {4.f, 1.f};
  for (const b::TokenConstraint* cursor :
       std::array<const b::TokenConstraint*, 2>{nullptr, &free}) {
    const float bad[] = {std::numeric_limits<float>::quiet_NaN(), 1.f};
    const auto sampled = sampler.sample(bad, 2, {}, 42, 2, cursor);
    require(
        sampled == llm::MLXSample{llm::MLXSampleError::InvalidLogits},
        "bad model logits mislabeled as a constraint refusal");
    const auto missing = llm::mlx_target_output(10, sampled);
    const auto next = llm::mlx_target_output(
        11, sampler.sample(healthy, 2, {}, 42, 2, &peer));
    require(
        !missing && next && next->sid == 11 && !next->constraint_failed &&
            next->tokens == Tokens{1},
        "unavailable raw target row affected its peer or returned an error token");
  }
  const auto failed = llm::mlx_target_output(
      10, sampler.sample(healthy, 2, {}, 42, 2, &unavailable));
  require(
      failed && failed->sid == 10 && failed->constraint_failed &&
          failed->tokens.empty(),
      "valid target row lost its provider refusal");
}

void check_preamble_anchor_disposition(llm::MuseGlimmerMLXExecutor& executor) {
  using Peer = llm::MLXExecutorTestPeer;
  using Refusal = FixtureCursor::Refusal;
  const Tokens prompt{1, 2};
  // The reference consumes only the target prefill. A terminal prediction or
  // an unavailable fork must leave the same hidden context pending for that
  // owner.
  const auto ref = executor.open_session();
  require(ref.has_value(), "reference allocation failed");
  b::BatchOutput out;
  auto prefill = input(*ref, 0, prompt);
  prefill.produce_output = false;
  require(executor.execute({{prefill}}, out), "reference prefill failed");
  auto hidden = Peer::pending_hidden_bytes(executor, *ref);
  require(hidden != 0, "reference produced no hidden context");
  executor.close_session(*ref);
  for (auto refusal : {Refusal::None, Refusal::Fork, Refusal::Accept}) {
    const auto owner = executor.open_session(), good = executor.open_session();
    require(owner && good, "anchor owners unavailable");
    auto cursor =
        std::make_shared<FixtureCursor>(std::vector<Tokens>{{8}}, refusal);
    b::SamplingParams p;
    p.constraint = cursor;
    executor.set_sampling(*owner, p, 42);
    executor.set_sampling(*good, {}, 42);
    require(
        executor.execute(
            {{input(*owner, 0, prompt), input(*good, 0, prompt)}}, out),
        "terminal or refused anchor aborted its batch");
    const auto& result = out.outputs.at(0);
    const auto& other = out.outputs.at(1);
    require(
        result && result->sid == *owner && other && other->sid == *good &&
            !other->constraint_failed && other->tokens == Tokens(5, 7),
        "anchor disposition lost the healthy owner's verified burst");
    if (refusal == Refusal::None)
      require(
          !result->constraint_failed && result->tokens == Tokens{8},
          "terminal anchor emitted a draft/bonus");
    else
      require(
          result->constraint_failed && result->tokens.empty(),
          "refused fork/anchor published a prediction");
    require(
        cursor->position == 0 &&
            Peer::pending_hidden_bytes(executor, *owner) == hidden,
        "terminal or refused anchor consumed the owner's pending context");
    executor.close_session(*owner);
    executor.close_session(*good);
  }
}

void check_constraints(const std::string& root) {
  const auto path = root + "/reject_-1/model.pte";
  auto target = create(path, 0, false);
  auto spec = create(path, 3);
  require(
      target->supports_token_constraints() &&
          spec->supports_token_constraints(),
      "MLX executor does not support constraints");
  check_target_slots();
  check_preamble_anchor_disposition(
      static_cast<llm::MuseGlimmerMLXExecutor&>(*spec));
  check_constrained_prefixes(*spec);
  check_constraint_isolation(*target, false);
  check_constraint_isolation(*spec, true);
  for (auto policy :
       {b::SamplingParams{},
        b::SamplingParams{0.8f, 1.0f, 0},
        b::SamplingParams{0.8f, 0.95f, 2},
        b::SamplingParams{0.8f, 0.55f, 0}}) {
    check_free_passthrough(*target, policy);
    check_free_passthrough(*spec, policy);
    if (policy.temperature > 0)
      check_masked_sampling(*target, *spec, policy);
  }
  std::cout << "Native MLX constrained target and DFlash checks passed\n";
}

void check_input_anchors(const std::string& path) {
  auto executor = create(path, 3);
  const auto a = executor->open_session(), b = executor->open_session();
  require(a.has_value() && b.has_value(), "anchor session allocation failed");
  executor->set_sampling(*a, {}, 42);
  executor->set_sampling(*b, {}, 42);
  b::BatchInput batch;
  batch.inputs = {input(*a, 0, {1, 2, 3}), input(*b, 0, {4, 5})};
  for (auto& item : batch.inputs) {
    item.produce_output = false;
  }
  b::BatchOutput output;
  require(executor->execute(batch, output), "anchor prefill failed");
  require(!output.outputs[0] && !output.outputs[1], "prefill emitted tokens");

  batch.inputs = {input(*a, 2, {99, 5}), input(*b, 2, {6})};
  batch.inputs[0].offset = 1;
  batch.inputs[0].size = 1;
  require(executor->execute(batch, output), "packed input anchors failed");
  for (const auto& result : output.outputs) {
    require(
        result && result->tokens == Tokens(4, 7),
        "input anchor was emitted or verification lost a prediction");
  }

  const auto fork = executor->clone(*a, 7);
  require(fork.has_value(), "anchor prefix clone failed");
  executor->set_sampling(*fork, {}, 42);
  batch.inputs = {
      input(*a, 7, {8}), input(*fork, 7, {8}), input(*b, 6, {3, 4})};
  batch.inputs[2].produce_output = false;
  require(
      executor->execute(batch, output), "mixed anchor/prefill batch failed");
  require(
      output.outputs[0] && output.outputs[1] && !output.outputs[2] &&
          output.outputs[0]->tokens == Tokens(5, 7) &&
          output.outputs[1]->tokens == output.outputs[0]->tokens,
      "mixed batch fallback changed a cloned continuation");
  executor->close_session(*a);
  executor->close_session(*b);
  require(
      forward(*executor, *fork, 7, {5}) == Tokens(5, 7),
      "empty-context fallback changed after rewind");
  executor->close_session(*fork);
}

// DFlash2 couples unfiltered proposals to the target's draws; original DFlash
// proposes greedily.
void check_temperature(
    const std::string& path,
    bool speculative,
    bool coupled_drafts,
    bool input_anchor = false) {
  auto executor = create(path, 3, speculative);
  const size_t maximum = speculative ? (input_anchor ? 4 : 5) : 1;
  const size_t minimum = speculative && !input_anchor ? 2 : 1;
  for (int variant = 0; variant < 4; ++variant) {
    const int trials = variant == 3 ? 128 : 1024;
    b::SamplingParams sampling;
    // The lower-temperature control detects ignoring the requested value.
    sampling.temperature = variant == 3 ? 0.1f : 0.8f;
    sampling.top_k = variant == 1 ? 2 : 0;
    sampling.top_p = variant == 2 ? 0.7f : 1.0f;
    // Controlled head outputs are 32, 31.5, 31 before soft-capping at 64.
    std::array<double, 3> expected{};
    for (size_t token = 0; token < 3; ++token) {
      const double logit = 64 * std::tanh((32 - 0.5 * token) / 64);
      expected[token] =
          std::exp((logit - 64 * std::tanh(0.5)) / sampling.temperature);
    }
    if (variant == 1 || variant == 2) {
      expected[2] = 0;
    }
    const double total = std::accumulate(expected.begin(), expected.end(), 0.0);
    for (auto& probability : expected) {
      probability /= total;
    }
    std::array<std::array<int, 3>, 5> counts{};
    std::array<int, 5> draws{};
    const bool greedy_drafts = !coupled_drafts || variant == 1 || variant == 2;
    int first_rejections = 0;
    for (int trial = 0; trial < trials; trial += 4) {
      std::vector<b::SessionId> sessions;
      b::BatchInput batch;
      for (int owner = 0; owner < 4; ++owner) {
        const auto sid = executor->open_session();
        require(sid.has_value(), "temperature session allocation failed");
        executor->set_sampling(*sid, sampling, trial + owner);
        sessions.push_back(*sid);
        // Owners start at different positions; outputs ignore the prompt.
        Tokens prompt{1, 2};
        prompt.resize(2 + owner, 1);
        batch.inputs.push_back(input(*sid, 0, prompt));
      }
      b::BatchOutput output;
      if (input_anchor) {
        for (auto& item : batch.inputs) {
          item.produce_output = false;
        }
        require(executor->execute(batch, output), "temperature prefill failed");
        for (size_t owner = 0; owner < sessions.size(); ++owner) {
          batch.inputs[owner] = input(sessions[owner], 2 + owner, {5});
        }
      }
      require(executor->execute(batch, output), "temperature execution failed");
      require(output.outputs.size() == 4, "temperature batch lost an owner");
      for (size_t owner = 0; owner < 4; ++owner) {
        require(
            output.outputs[owner].has_value(), "missing temperature output");
        const auto& tokens = output.outputs[owner]->tokens;
        require(
            tokens.size() >= minimum && tokens.size() <= maximum,
            "unexpected temperature output length");
        for (size_t position = 0; position < tokens.size(); ++position) {
          const auto token = tokens[position];
          require(
              token >= 7 && token <= 9,
              "temperature sample outside fixture support");
          require(
              (variant != 1 && variant != 2) || token != 9,
              "target filtering retained an excluded token");
          ++counts[position][token - 7];
          ++draws[position];
        }
        if (speculative && greedy_drafts) {
          for (size_t position = input_anchor ? 0 : 1;
               position + 1 < tokens.size();
               ++position) {
            require(
                tokens[position] == 7,
                "accepted draft proposal was not greedy");
          }
          if (tokens.size() < maximum) {
            require(
                tokens.back() != 7, "correction sampled the rejected proposal");
          }
          first_rejections += tokens.size() == minimum;
        }
        executor->close_session(sessions[owner]);
      }
    }
    // Greedy drafts see both full acceptances and rejections, except at
    // T = 0.1, where proposals nearly always match.
    if (speculative && greedy_drafts && variant != 3) {
      require(
          draws[maximum - 1] > 50 && first_rejections > 50,
          "temperature test missed acceptance or rejection");
    }
    // The controlled draft nearly matches the target's distribution, so
    // coupled proposals are fully accepted far more often than greedy ones
    // (about 0.13), while rejections still exercise corrections.
    if (speculative && !greedy_drafts && variant == 0) {
      require(
          draws[maximum - 1] > trials * 3 / 4,
          "unfiltered sampling did not couple the draft to the target");
      require(
          trials - draws[maximum - 1] > 20,
          "coupled sampling rejected too few proposals");
    }
    // Constant target logits make every reached position independently have p,
    // including anchors, later rejection corrections, and all-accepted bonuses.
    for (size_t position = 0; position < maximum; ++position) {
      require(
          draws[position] > 0, "temperature test missed an output position");
      for (size_t token = 0; token < 3; ++token) {
        const double variance = expected[token] * (1 - expected[token]);
        require(
            std::abs(
                static_cast<double>(counts[position][token]) / draws[position] -
                expected[token]) <
                5 * std::sqrt(variance / draws[position]) + 0.005,
            "temperature output distribution differs from target");
      }
    }
    std::cout << "temperature=" << sampling.temperature
              << " speculative=" << speculative
              << " input_anchor=" << input_anchor << " variant=" << variant
              << " anchor_counts=" << counts[0][0] << ',' << counts[0][1] << ','
              << counts[0][2] << " bonuses=" << draws[maximum - 1]
              << " first_rejections="
              << (greedy_drafts ? std::to_string(first_rejections) : "n/a")
              << '\n';
  }
}

// Returns the seeded continuations indexed by filter. For target-only
// decoding, exercise just the unfiltered policy shared with verification.
std::array<std::vector<Tokens>, 3> check_sampling_schedules(
    const std::string& path,
    bool speculative = true) {
  std::array<std::vector<Tokens>, 3> continuations;
  for (int filter = 0; filter < (speculative ? 3 : 1); ++filter) {
    for (uint64_t seed : {0, 1, 42, 123}) {
      Tokens expected;
      // Schedules 4 and 5 repeat schedule 0 with one and two proposals.
      for (int schedule = 0; schedule < (speculative ? 6 : 4); ++schedule) {
        auto executor =
            create(path, schedule >= 4 ? schedule - 3 : 3, speculative);
        const auto sid = executor->open_session();
        require(sid.has_value(), "sampling schedule session failed");
        b::SamplingParams sampling;
        sampling.temperature = 0.8f;
        sampling.top_k = filter == 1 ? 2 : 0;
        sampling.top_p = filter == 2 ? 0.7f : 1.0f;
        executor->set_sampling(*sid, sampling, seed);
        int position = 0;
        Tokens pending{1, 2, 5}, generated;
        b::BatchOutput output;
        if (schedule == 1 || schedule == 2) {
          auto prefix = input(*sid, 0, {1, 2});
          prefix.produce_output = false;
          b::BatchInput prefill;
          prefill.inputs = {prefix};
          require(executor->execute(prefill, output), "chunked prefill failed");
          position = 2;
          pending = {5};
        }
        bool first = true;
        while (generated.size() < 12) {
          b::BatchInput batch;
          batch.inputs = {input(*sid, position, pending)};
          size_t row = 0;
          if (first && schedule == 2) {
            const auto other = executor->open_session();
            require(other.has_value(), "mixed sampling session failed");
            auto prefix = input(*other, 0, {6, 4});
            prefix.produce_output = false;
            batch.inputs.push_back(prefix);
          } else if (first && schedule == 3) {
            auto prefix = input(*sid, 0, {1, 2});
            prefix.produce_output = false;
            batch.inputs = {prefix, input(*sid, 2, {5})};
            row = 1;
          }
          require(executor->execute(batch, output), "sampling schedule failed");
          require(output.outputs[row].has_value(), "missing sampled output");
          const auto& tokens = output.outputs[row]->tokens;
          require(!tokens.empty(), "empty sampled output");
          position += static_cast<int>(pending.size() + tokens.size() - 1);
          pending = {tokens.back()};
          generated.insert(generated.end(), tokens.begin(), tokens.end());
          first = false;
        }
        generated.resize(12);
        if (schedule == 0) {
          expected = generated;
        } else {
          if (generated != expected) {
            std::cerr << "seed=" << seed << " filter=" << filter
                      << " schedule=" << schedule << '\n';
          }
          require(
              generated == expected,
              "seeded continuation depends on batching, chunking or draft count");
        }
      }
      continuations[filter].push_back(expected);
    }
  }
  return continuations;
}

std::vector<Tokens> generate(
    b::Executor& executor,
    const std::vector<Tokens>& prompts,
    int count,
    bool slice_prompts = false) {
  std::vector<b::SessionId> sessions;
  std::vector<int> positions(prompts.size(), 0);
  std::vector<Tokens> pending = prompts, completions(prompts.size());
  for (size_t i = 0; i < prompts.size(); ++i) {
    auto sid = executor.open_session();
    require(sid.has_value(), "random fixture session allocation failed");
    executor.set_sampling(*sid, {}, 42);
    sessions.push_back(*sid);
  }
  b::BatchInput sliced;
  if (slice_prompts) {
    for (size_t i = 0; i < prompts.size(); ++i) {
      auto prefix = input(sessions[i], 0, prompts[i]);
      prefix.produce_output = false;
      --prefix.size;
      sliced.inputs.push_back(prefix);
    }
    b::BatchOutput output;
    require(executor.execute(sliced, output), "sliced prefill failed");
    for (auto& suffix : sliced.inputs) {
      suffix.produce_output = true;
      suffix.offset = suffix.size;
      suffix.size = 1;
    }
  }
  while (true) {
    b::BatchInput batch;
    std::vector<size_t> active;
    for (size_t i = 0; i < prompts.size(); ++i) {
      if (completions[i].size() < static_cast<size_t>(count)) {
        batch.inputs.push_back(
            slice_prompts && completions[i].empty()
                ? sliced.inputs[i]
                : input(sessions[i], positions[i], pending[i]));
        active.push_back(i);
      }
    }
    if (active.empty()) {
      break;
    }
    b::BatchOutput output;
    require(executor.execute(batch, output), "random native execution failed");
    require(
        output.outputs.size() == active.size(), "random fixture lost an owner");
    for (size_t row = 0; row < active.size(); ++row) {
      require(output.outputs[row].has_value(), "missing random completion");
      const auto& tokens = output.outputs[row]->tokens;
      require(!tokens.empty(), "empty random completion");
      const size_t i = active[row];
      positions[i] += static_cast<int>(pending[i].size() + tokens.size() - 1);
      pending[i] = {tokens.back()};
      completions[i].insert(completions[i].end(), tokens.begin(), tokens.end());
    }
  }
  for (size_t i = 0; i < prompts.size(); ++i) {
    completions[i].resize(count);
    executor.close_session(sessions[i]);
  }
  return completions;
}

void check_random_continuations(
    const std::string& path,
    const std::vector<int>& proposal_counts) {
  const std::vector<Tokens> prompts{{1, 2, 3}, {9, 5, 11, 2}, {17, 42}};
  std::vector<Tokens> expected;
  {
    auto target = create(path, 0, false);
    for (const auto& prompt : prompts) {
      expected.push_back(generate(*target, {prompt}, 20)[0]);
    }
  }
  if (expected[0] == expected[1]) {
    std::cerr << path << " prompt completions share first token "
              << expected[0][0] << '\n';
  }
  require(
      expected[0] != expected[1],
      "random oracle is insensitive to prompt contents");
  {
    auto target = create(path, 0, false);
    require(
        generate(*target, prompts, 20) == expected,
        "packed target-only continuation differs");
  }
  for (int proposals : proposal_counts) {
    auto executor = create(path, proposals);
    const auto actual = generate(*executor, prompts, 20);
    if (actual != expected) {
      for (size_t owner = 0; owner < actual.size(); ++owner) {
        for (size_t step = 0; step < actual[owner].size(); ++step) {
          if (actual[owner][step] != expected[owner][step]) {
            std::cerr << "proposals=" << proposals << " owner=" << owner
                      << " step=" << step << " actual=" << actual[owner][step]
                      << " expected=" << expected[owner][step] << '\n';
            break;
          }
        }
      }
    }
    require(
        actual == expected,
        "speculative/packed continuation differs from target-only");
    require(
        generate(*executor, prompts, 20) == expected,
        "reset/replay changed random continuation");
    require(
        generate(*executor, prompts, 20, true) == expected,
        "sliced input-anchor continuation differs from target-only");

    const auto source = executor->open_session();
    require(source.has_value(), "replay session allocation failed");
    executor->set_sampling(*source, {}, 42);
    b::BatchInput initial;
    initial.inputs = {input(*source, 0, prompts[0])};
    b::BatchOutput initial_output;
    require(
        executor->execute(initial, initial_output), "replay prefill failed");
    const int prefix = static_cast<int>(prompts[0].size()) - 1;
    const auto fork = executor->clone(*source, prefix);
    require(fork.has_value(), "random prefix clone failed");
    executor->set_sampling(*fork, {}, 42);
    const std::vector<b::SessionId> replay_sessions{*source, *fork};
    std::vector<int> positions(2, prefix);
    std::vector<Tokens> pending(2, Tokens{prompts[0].back()}), completions(2);
    while (completions[0].size() < 12 || completions[1].size() < 12) {
      b::BatchInput batch;
      std::vector<size_t> active;
      for (size_t i = 0; i < 2; ++i) {
        if (completions[i].size() < 12) {
          batch.inputs.push_back(
              input(replay_sessions[i], positions[i], pending[i]));
          active.push_back(i);
        }
      }
      b::BatchOutput output;
      require(executor->execute(batch, output), "random prefix replay failed");
      require(
          output.outputs.size() == active.size(),
          "prefix replay lost an owner");
      for (size_t row = 0; row < active.size(); ++row) {
        require(
            output.outputs[row].has_value(), "missing prefix replay output");
        const auto& tokens = output.outputs[row]->tokens;
        require(!tokens.empty(), "empty prefix replay output");
        const auto i = active[row];
        positions[i] += static_cast<int>(pending[i].size() + tokens.size() - 1);
        pending[i] = {tokens.back()};
        completions[i].insert(
            completions[i].end(), tokens.begin(), tokens.end());
      }
    }
    for (size_t i = 0; i < 2; ++i) {
      require(
          std::equal(
              completions[i].begin(),
              completions[i].begin() + 12,
              expected[0].begin()),
          "rewound/cloned continuation differs from target-only replay");
      executor->close_session(replay_sessions[i]);
    }
  }
}

std::vector<std::vector<Tokens>> routing_trace(
    b::Executor& executor,
    const std::vector<Tokens>& prompts,
    bool reverse) {
  std::vector<b::SessionId> sessions;
  for (size_t i = 0; i < prompts.size(); ++i) {
    const auto sid = executor.open_session();
    require(sid.has_value(), "routing session allocation failed");
    executor.set_sampling(*sid, {}, 42);
    sessions.push_back(*sid);
  }
  std::vector<int> positions(prompts.size(), 0);
  auto pending = prompts;
  std::vector<std::vector<Tokens>> traces(prompts.size());
  for (int round = 0; round < 4; ++round) {
    std::vector<size_t> owners(prompts.size());
    std::iota(owners.begin(), owners.end(), 0);
    if (reverse != (round % 2 == 1)) {
      std::reverse(owners.begin(), owners.end());
    }
    b::BatchInput batch;
    for (auto owner : owners) {
      batch.inputs.push_back(
          input(sessions[owner], positions[owner], pending[owner]));
    }
    b::BatchOutput output;
    require(executor.execute(batch, output), "routing execution failed");
    require(output.outputs.size() == owners.size(), "routing lost an owner");
    for (size_t row = 0; row < owners.size(); ++row) {
      const auto owner = owners[row];
      const auto& result = output.outputs[row];
      require(result && !result->tokens.empty(), "missing routing output");
      const auto& tokens = result->tokens;
      require(
          tokens == Tokens(tokens.size(), prompts[owner].back()),
          "routing changed verified target tokens");
      traces[owner].push_back(tokens);
      positions[owner] +=
          static_cast<int>(pending[owner].size() + tokens.size() - 1);
      pending[owner] = {tokens.back()};
    }
  }
  for (auto sid : sessions) {
    executor.close_session(sid);
  }
  return traces;
}

void check_draft_routing(const std::string& path) {
  // Verification repairs bad proposals, so compare complete rounds, not text
  // alone.
  const std::vector<Tokens> prompts{{8, 7}, {7, 7, 7, 8}};
  for (int proposals : {1, 2, 3}) {
    auto executor = create(path, proposals);
    std::vector<std::vector<Tokens>> expected;
    for (const auto& prompt : prompts) {
      auto trace = routing_trace(*executor, {prompt}, false)[0];
      require(
          trace[0].size() >= 3, "routing fixture rejected its first proposal");
      expected.push_back(std::move(trace));
    }
    for (bool reverse : {false, true}) {
      const auto actual = routing_trace(*executor, prompts, reverse);
      for (size_t owner = 0; owner < prompts.size(); ++owner) {
        for (size_t round = 0; round < expected[owner].size(); ++round) {
          if (actual[owner][round] != expected[owner][round]) {
            std::cerr << path << " proposals=" << proposals
                      << " owner=" << owner << " round=" << round
                      << " packed=" << actual[owner][round].size()
                      << " solo=" << expected[owner][round].size() << '\n';
            throw std::runtime_error(
                "packed draft acceptance differs from solo");
          }
        }
      }
    }
  }
}

void check_selector_metadata(const std::string& path) {
  executorch::extension::Module module(path);
  const auto selector = module.execute("get_dflash_selector_top_k");
  require(
      selector.ok() && selector->size() == 1 && selector->at(0).isInt() &&
          selector->at(0).toInt() == 3,
      "nonconstant selector fixture must return a valid top-k");
  llm::MuseGlimmerBackendConfig config;
  config.model_path = path;
  config.use_dflash = true;
  const auto backend = llm::MuseGlimmerMLXExecutor::create(config);
  require(
      !backend.ok() &&
          backend.error() == executorch::runtime::Error::InvalidProgram,
      "nonconstant selector metadata was accepted");
}

void check_owner_proposals(const std::string& path) {
  for (int proposals : {1, 2, 3}) {
    for (bool reverse : {false, true}) {
      auto executor = create(path, proposals);
      std::vector<b::SessionId> sessions;
      for (int i = 0; i < 2; ++i) {
        const auto sid = executor->open_session();
        require(sid.has_value(), "owner proposal session allocation failed");
        executor->set_sampling(*sid, {}, 42);
        sessions.push_back(*sid);
      }
      b::BatchInput batch;
      batch.inputs = {
          input(sessions[0], 0, {1, 7}), input(sessions[1], 0, {2, 3, 8})};
      if (reverse) {
        std::reverse(batch.inputs.begin(), batch.inputs.end());
      }
      b::BatchOutput output;
      require(executor->execute(batch, output), "owner proposals failed");
      require(output.outputs.size() == 2, "owner proposals lost a session");
      for (int row = 0; row < 2; ++row) {
        const int owner = reverse ? 1 - row : row;
        const int accepted = std::min(1 + 2 * owner, proposals);
        require(
            output.outputs[row] &&
                output.outputs[row]->tokens == Tokens(accepted + 2, 7 + owner),
            "owner-specific accepted prefix/correction count differs");
      }
      for (auto sid : sessions) {
        executor->close_session(sid);
      }
    }
  }
}

void check_draft_numerics(const std::string& directory, int proposals) {
  namespace cache = llm::cache;
  namespace rt = executorch::runtime;
  namespace aten = executorch::aten;
  using executorch::extension::make_tensor_ptr;
  std::ifstream stream(directory + "/draft_reference.json");
  const auto reference = nlohmann::json::parse(stream);
  const int block = reference["block_size"], top_k = reference["top_k"],
            hidden_size = reference["hidden_size"];
  require(proposals > 0 && proposals < block, "invalid oracle proposal count");
  cache::CacheGeometry geometry;
  geometry.dflash_block_size = block;
  for (const auto& layer : reference["layers"]) {
    const int window = layer["window"];
    geometry.layers.push_back(
        {{window ? cache::LayerPolicy::Kind::Ring
                 : cache::LayerPolicy::Kind::Flat,
          window},
         layer["kv_heads"],
         layer["head_dim"]});
  }
  cache::CacheConfig config{};
  config.capacity = 4 * reference["max_seq_len"].get<int>();
  config.max_write = reference["max_seq_len"];
  config.kv_dtype = static_cast<int>(aten::ScalarType::Half);
  auto owner = cache::CacheFactory::global().build(
      "MLXBackend", cache::kind::kBatched, geometry, config);
  require(owner.ok(), "draft oracle cache creation failed");
  cache::InstallGuard guard(*owner);
  auto* control = (*owner)->as<cache::BatchControl>();
  std::vector<int32_t> sessions;
  for (int i = 0; i < 2; ++i) {
    const auto sid = control->seq_new();
    require(sid.has_value(), "draft oracle session allocation failed");
    sessions.push_back(*sid);
  }
  executorch::extension::Module module(directory + "/model.pte");
  rt::BackendOptions<1> options;
  require(
      b::load_method_with_cache(
          module, "draft_forward", "MLXBackend", guard, options) ==
          rt::Error::Ok,
      "draft oracle method load failed");
  for (const auto& step : reference["steps"]) {
    if (step["clone"].get<bool>()) {
      const auto cloned = control->seq_clone(sessions[0], std::nullopt);
      require(cloned.has_value(), "draft oracle clone failed");
      sessions.push_back(*cloned);
    }
    const auto& rows = step["rows"];
    const int owners = static_cast<int>(rows.size());
    int context = 0;
    std::vector<int64_t> token_ids, positions, order, expected_ids;
    std::vector<float> expected_scores;
    std::vector<aten::Half> hidden;
    std::vector<int32_t> sequence_ids;
    for (const auto& row : rows) {
      const int count = row["context"], position = row["position"];
      const auto tokens = row["tokens"].get<std::vector<int64_t>>();
      token_ids.insert(token_ids.end(), tokens.begin(), tokens.end());
      const auto values = row["hidden"].get<std::vector<float>>();
      hidden.insert(hidden.end(), values.begin(), values.end());
      for (int p = 0; p < count; ++p)
        positions.push_back(position + p);
      context += count;
      const auto ids = row["ids"].get<std::vector<int64_t>>();
      expected_ids.insert(
          expected_ids.end(), ids.begin(), ids.begin() + proposals * top_k);
      const auto scores = row["scores"].get<std::vector<float>>();
      expected_scores.insert(
          expected_scores.end(),
          scores.begin(),
          scores.begin() + proposals * top_k * top_k);
    }
    int offset = 0;
    for (int owner_index = 0; owner_index < owners; ++owner_index) {
      const auto& row = rows[owner_index];
      const int count = row["context"], position = row["position"],
                owner_index_in_fixture = row["owner"];
      sequence_ids.insert(
          sequence_ids.end(), count + block, sessions[owner_index_in_fixture]);
      for (int p = 0; p < count; ++p)
        order.push_back(offset++);
      for (int p = 0; p < block; ++p) {
        positions.push_back(position + count + p);
        order.push_back(context + owner_index * block + p);
      }
    }
    auto tokens = make_tensor_ptr({owners, block}, std::move(token_ids));
    auto hidden_tensor =
        make_tensor_ptr({1, context, hidden_size}, std::move(hidden));
    auto position_tensor =
        make_tensor_ptr({context + owners * block}, std::move(positions));
    auto order_tensor =
        make_tensor_ptr({context + owners * block}, std::move(order));
    std::vector<int64_t> proposal_indices(proposals, -7);
    auto proposal_tensor =
        make_tensor_ptr({proposals}, std::move(proposal_indices));
    require(
        control->declare_step(sequence_ids), "draft oracle admission failed");
    auto output = module.execute(
        "draft_forward",
        {*tokens,
         *hidden_tensor,
         *position_tensor,
         *order_tensor,
         *proposal_tensor});
    if (!output.ok()) {
      std::cerr << directory << " owners=" << owners << " context=" << context
                << " error=" << static_cast<int>(output.error()) << '\n';
    }
    require(
        output.ok() && output->size() == 2, "draft oracle execution failed");
    const auto ids = output->at(0).toTensor();
    const auto scores = output->at(1).toTensor();
    require(
        ids.numel() == expected_ids.size() &&
            scores.numel() == expected_scores.size(),
        "draft oracle output shape mismatch");
    // FP16 near-ties can reorder top-k; compare the same token pair on both
    // score axes while requiring exactly the same candidate set at each step.
    std::vector<int> permutation(expected_ids.size());
    for (size_t i = 0; i < expected_ids.size(); ++i) {
      const auto begin = expected_ids.begin() + i / top_k * top_k;
      const auto found =
          std::find(begin, begin + top_k, ids.const_data_ptr<int64_t>()[i]);
      require(
          found != begin + top_k,
          "native draft candidates differ from eager reference");
      permutation[i] = static_cast<int>(found - begin);
      for (size_t previous = i / top_k * top_k; previous < i; ++previous) {
        require(
            permutation[i] != permutation[previous],
            "native draft candidates contain duplicates");
      }
    }
    for (int row = 0; row < owners; ++row) {
      for (int proposal = 0; proposal < proposals; ++proposal) {
        for (int previous = 0; previous < top_k; ++previous) {
          for (int current = 0; current < top_k; ++current) {
            const int previous_ref = proposal == 0
                ? previous
                : permutation
                      [(row * proposals + proposal - 1) * top_k + previous];
            const int current_ref =
                permutation[(row * proposals + proposal) * top_k + current];
            const int base = (row * proposals + proposal) * top_k * top_k;
            const auto expected =
                expected_scores[base + previous_ref * top_k + current_ref];
            const auto actual =
                scores
                    .const_data_ptr<float>()[base + previous * top_k + current];
            require(
                std::isfinite(actual) &&
                    std::abs(actual - expected) <=
                        0.002f + 0.01f * std::abs(expected),
                "native draft scores differ from eager reference");
          }
        }
      }
    }
    for (const auto& row : rows) {
      const int index = row["owner"], position = row["position"],
                count = row["context"];
      require(
          control->pos(sessions[index]) == position + count,
          "temporary draft rows persisted");
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  executorch::runtime::runtime_init();
  try {
    const bool only_constraints =
        argc == 3 && std::string(argv[2]) == "--constraints-only";
    require(
        argc == 2 || only_constraints,
        "usage: muse_glimmer_mlx_dflash_test FIXTURE_DIRECTORY [--constraints-only]");
    const std::string root = argv[1];
    check_constraints(root);
    if (only_constraints)
      return 0;
    check_selector_metadata(root + "/nonconstant_selector.pte");
    {
      auto executor = create(root + "/single_proposal/model.pte", 1);
      const auto sid = executor->open_session();
      require(sid.has_value(), "single proposal session allocation failed");
      require(
          forward(*executor, *sid, 0, {1, 2}).size() == 3,
          "fixed single-proposal selector lost its input ABI");
      executor->close_session(*sid);
    }
    // Both fixtures share the target, and committed tokens are its draws.
    const auto coupled_path = root + "/reject_-1/model.pte";
    const auto coupled = check_sampling_schedules(coupled_path);
    require(
        coupled == check_sampling_schedules(root + "/legacy/model.pte"),
        "seeded continuations depend on the drafter");
    const auto plain = check_sampling_schedules(coupled_path, false);
    // With seed 0 and temperature 0.8, keyed Gumbel picks token 8 at
    // position 5 (the third generated token); inverse CDF picked token 7.
    require(
        plain[0].front().at(2) == 8,
        "target-only sampling did not use keyed Gumbel");
    require(
        plain[0] == coupled[0],
        "unfiltered seeded continuations depend on speculation");
    for (int rejected : {-1, 0, 1, 2}) {
      const auto path =
          root + "/reject_" + std::to_string(rejected) + "/model.pte";
      for (int proposals : {1, 2, 3}) {
        check_cycles(path, proposals, rejected);
      }
    }
    check_packed_replay(root + "/reject_-1/model.pte");
    check_input_anchors(root + "/reject_-1/model.pte");
    check_input_anchors(root + "/legacy/model.pte");
    check_owner_proposals(root + "/owner_sensitive/model.pte");
    check_draft_routing(root + "/routing/model.pte");
    check_draft_routing(root + "/routing_legacy/model.pte");
    for (int proposals = 1; proposals < 4; ++proposals) {
      check_draft_numerics(root + "/random", proposals);
    }
    check_random_continuations(root + "/random/model.pte", {1, 2, 3});
    check_random_continuations(root + "/random_legacy/model.pte", {1, 2, 3});
    for (int proposals = 1; proposals < 16; ++proposals) {
      check_draft_numerics(root + "/quantized", proposals);
    }
    check_random_continuations(root + "/quantized/model.pte", {1, 7, 15});
    check_cycles(root + "/legacy/model.pte", 3, -1);
    // Arguments: speculative, coupled_drafts, input_anchor.
    check_temperature(root + "/reject_-1/model.pte", false, false);
    check_temperature(root + "/reject_-1/model.pte", true, true);
    check_temperature(root + "/legacy/model.pte", true, false);
    check_temperature(root + "/reject_-1/model.pte", true, true, true);
    check_temperature(root + "/legacy/model.pte", true, false, true);
    auto target = create(root + "/reject_-1/model.pte", 0, false);
    const auto sid = target->open_session();
    require(sid.has_value(), "target session allocation failed");
    require(
        forward(*target, *sid, 0, {1, 2}).size() == 1,
        "target-only path speculated");

    llm::MuseGlimmerBackendConfig invalid;
    invalid.model_path = root + "/reject_-1/model.pte";
    invalid.use_dflash = true;
    invalid.dflash_n_draft = 4;
    require(
        llm::MuseGlimmerMLXExecutor::create(invalid).error() ==
            executorch::runtime::Error::InvalidArgument,
        "out-of-range proposal count was accepted");
    llm::MuseGlimmerBackendConfig small_patch_cap;
    small_patch_cap.model_path = root + "/reject_-1/model.pte";
    small_patch_cap.max_vision_patches = 3;
    require(
        llm::MuseGlimmerMLXExecutor::create(small_patch_cap).error() ==
            executorch::runtime::Error::InvalidArgument,
        "a vision patch cap below 4 was accepted");
    std::cout
        << "Native MLX DFlash verification, fallback, replay, and legacy checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

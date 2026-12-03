/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/mlx/runtime/backend_options.h>
#include <executorch/examples/models/muse-glimmer/runtime/dflash_mode.h>
#include <executorch/examples/models/muse-glimmer/runtime/mlx_executor.h>
#include <executorch/extension/llm/batching/executor_utils.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <executorch/runtime/platform/runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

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

std::unique_ptr<b::Executor> create(
    const std::string& path,
    int proposals,
    bool speculative = true,
    std::optional<int> tree_budget = 0,
    bool serial_only = false) {
  llm::MuseGlimmerBackendConfig config;
  config.model_path = path;
  config.max_sessions = 4;
  config.use_dflash = speculative;
  config.dflash_n_draft = speculative ? proposals : 0;
  config.dflash_tree_budget = speculative ? tree_budget : std::nullopt;
  config.dflash_serial_only = serial_only;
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

void check_temperature(
    const std::string& path,
    bool speculative,
    bool input_anchor = false,
    int tree_budget = 0) {
  auto executor = create(path, 3, speculative, tree_budget);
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
    int rejections = 0;
    for (int trial = 0; trial < trials; trial += 4) {
      std::vector<b::SessionId> sessions;
      b::BatchInput batch;
      for (int owner = 0; owner < 4; ++owner) {
        const auto sid = executor->open_session();
        require(sid.has_value(), "temperature session allocation failed");
        executor->set_sampling(*sid, sampling, trial + owner);
        sessions.push_back(*sid);
        batch.inputs.push_back(input(*sid, 0, {1, 2}));
      }
      b::BatchOutput output;
      if (input_anchor) {
        for (auto& item : batch.inputs) {
          item.produce_output = false;
        }
        require(executor->execute(batch, output), "temperature prefill failed");
        for (size_t owner = 0; owner < sessions.size(); ++owner) {
          batch.inputs[owner] = input(sessions[owner], 2, {5});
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
        if (speculative) {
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
          rejections += tokens.size() == minimum;
        }
        executor->close_session(sessions[owner]);
      }
    }
    if (speculative && variant != 3) {
      require(
          draws[maximum - 1] > 50 && rejections > 50,
          "temperature test missed acceptance or rejection");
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
              << " first_rejections=" << rejections << '\n';
  }
}

void check_sampling_schedules(const std::string& path) {
  for (int filter = 0; filter < 3; ++filter) {
    for (uint64_t seed : {0, 1, 42, 123}) {
      Tokens expected;
      for (int schedule = 0; schedule < 4; ++schedule) {
        auto executor = create(path, 3);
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
              "seeded continuation depends on batching or prompt chunking");
        }
      }
    }
  }
}

} // namespace

namespace executorch::extension::llm {
struct MuseGlimmerMLXTestPeer {
  // Each session's target sequence and position, draft sequence, and the
  // target hidden rows the draft has not consumed yet, in session order.
  static std::string state(const MuseGlimmerMLXExecutor& executor) {
    std::map<b::SessionId, const MuseGlimmerMLXExecutor::SessionState*> order;
    for (const auto& [sid, state] : executor.sessions_) {
      order[sid] = &state;
    }
    std::string out;
    for (const auto& [sid, state] : order) {
      out += std::to_string(sid) + ":" + std::to_string(state->seq_id) + ":" +
          std::to_string(executor.ctl_->pos(state->seq_id)) + ":" +
          std::to_string(state->draft_id) + ":";
      out.append(state->hidden.begin(), state->hidden.end());
      out += ";";
    }
    return out;
  }
  static bool loaded(const MuseGlimmerMLXExecutor& executor, const char* name) {
    return executor.module_->is_method_loaded(name);
  }
};
} // namespace executorch::extension::llm

namespace {
using Peer = llm::MuseGlimmerMLXTestPeer;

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

struct Script {
  std::vector<Tokens> tokens; // per session, every turn
  std::vector<bool> sampled; // per entry of `tokens`
  std::vector<std::vector<bool>> emitted; // per token: an executor output
  std::vector<std::string> states; // Peer::state after every execution
  bool draft_loaded = false, pairtree_loaded = false;
  llm::MuseGlimmerMLXDFlashStats stats;
};

// `sessions` sessions, every third one sampled, decode at least 8 tokens.
// Then the first is closed and a new session opened, every other session
// takes a second turn, and the open sessions decode at least 6 more tokens.
Script run_script(
    const std::string& path,
    int sessions,
    std::optional<int> tree_budget,
    bool serial_only,
    bool all_sampled = false,
    bool one_turn = false) {
  llm::MuseGlimmerBackendConfig config;
  config.model_path = path;
  config.max_sessions = sessions + 1;
  config.use_dflash = true;
  config.dflash_tree_budget = tree_budget;
  config.dflash_serial_only = serial_only;
  auto backend = llm::MuseGlimmerMLXExecutor::create(config);
  require(backend.ok(), "production factory rejected fixture");
  auto& executor =
      static_cast<llm::MuseGlimmerMLXExecutor&>(*backend->executor);
  require(executor.initialize(), "executor initialization failed");
  struct Slot {
    b::SessionId sid;
    Tokens history; // prompts and outputs
    std::vector<bool> emitted; // per history token
    size_t fed = 0; // history tokens in the session's context
    size_t goal = 0; // history size to stop at
    bool sampled = false;
  };
  constexpr size_t kRoom = 24; // below the fixture's 32-token context
  std::vector<Slot> slots;
  auto open = [&](int seed) {
    const auto sid = executor.open_session();
    require(sid.has_value(), "script session allocation failed");
    executor.set_sampling(
        *sid,
        all_sampled || seed % 3 == 2 ? b::SamplingParams{0.8f, 0.9f, 7}
                                     : b::SamplingParams{},
        42 + seed);
    Tokens prompt;
    for (int k = 0; k < 2 + seed % 5; ++k) {
      prompt.push_back(1 + (17 * seed + 5 * k) % 60);
    }
    slots.push_back(
        {*sid,
         prompt,
         std::vector<bool>(prompt.size(), false),
         0,
         0,
         all_sampled || seed % 3 == 2});
  };
  Script result;
  auto decode = [&](size_t tokens) {
    for (auto& slot : slots) {
      slot.goal = std::min(kRoom, slot.history.size() + tokens);
    }
    while (true) {
      b::BatchInput batch;
      std::vector<Slot*> fed;
      for (auto& slot : slots) {
        if (slot.history.size() < slot.goal) {
          batch.inputs.push_back(input(
              slot.sid,
              static_cast<int>(slot.fed),
              Tokens(slot.history.begin() + slot.fed, slot.history.end())));
          slot.fed = slot.history.size();
          fed.push_back(&slot);
        }
      }
      if (fed.empty()) {
        return;
      }
      b::BatchOutput out;
      require(executor.execute(batch, out), "script execution failed");
      require(out.outputs.size() == fed.size(), "script output count");
      for (size_t i = 0; i < fed.size(); ++i) {
        require(
            out.outputs[i] && !out.outputs[i]->tokens.empty(),
            "script output missing");
        const auto& tokens = out.outputs[i]->tokens;
        fed[i]->history.insert(
            fed[i]->history.end(), tokens.begin(), tokens.end());
        fed[i]->emitted.resize(fed[i]->history.size(), true);
        // The last output is fed with the next input.
        fed[i]->fed = fed[i]->history.size() - 1;
      }
      result.states.push_back(Peer::state(executor));
    }
  };
  for (int i = 0; i < sessions; ++i) {
    open(i);
  }
  auto record = [&](const Slot& slot) {
    result.tokens.push_back(slot.history);
    result.sampled.push_back(slot.sampled);
    result.emitted.push_back(slot.emitted);
  };
  if (one_turn) {
    decode(16);
    for (const auto& slot : slots) {
      record(slot);
    }
    result.stats = executor.stats();
    return result;
  }
  decode(8);
  record(slots.front());
  executor.close_session(slots.front().sid);
  slots.erase(slots.begin());
  open(sessions);
  for (size_t i = 1; i < slots.size(); i += 2) {
    auto& history = slots[i].history;
    if (history.size() + 4 < kRoom) {
      history.insert(history.end(), {3, 5, 8, 13});
      slots[i].emitted.resize(history.size(), false);
    }
  }
  decode(6);
  for (const auto& slot : slots) {
    record(slot);
  }
  result.stats = executor.stats();
  result.draft_loaded = Peer::loaded(executor, "draft_forward");
  result.pairtree_loaded = Peer::loaded(executor, llm::kDFlash2PairTreeMethod);
  return result;
}

// The fixture exporter writes the plain and PairTree programs in one process
// from the same weights. Serial-only on the PairTree program must then be
// bit-identical to Serial DFlash2 on the plain one: tokens, and after every
// execution each session's positions and pending target hidden rows; it
// never loads draft_forward_pairtree. PairTree DFlash2 verifies sampled
// sessions' Serial DFlash2 chains inside its tree rounds: with only sampled
// sessions it must match Serial DFlash2 the same way, and beside greedy
// sessions every session must emit Serial DFlash2's tokens. `accepts_trees`:
// the fixture's trees accept differently from its chains, so PairTree must
// differ in its positions, or the check proves nothing.
void check_serial_only_identity(
    const std::string& plain,
    const std::string& pairtree,
    int sessions,
    bool accepts_trees) {
  const auto expected =
      run_script(plain + "/model.pte", sessions, std::nullopt, false);
  for (const auto& [budget, serial_only] :
       {std::pair{std::optional<int>{}, true},
        std::pair{std::optional<int>{0}, false}}) {
    const auto actual =
        run_script(pairtree + "/model.pte", sessions, budget, serial_only);
    require(
        actual.tokens == expected.tokens && actual.states == expected.states &&
            actual.draft_loaded && !actual.pairtree_loaded,
        "serial-only differs from Serial DFlash2 on the plain program");
  }
  const auto sampled =
      run_script(plain + "/model.pte", sessions, std::nullopt, false, true);
  const auto tree_sampled =
      run_script(pairtree + "/model.pte", sessions, std::nullopt, false, true);
  require(
      tree_sampled.tokens == sampled.tokens &&
          tree_sampled.states == sampled.states && !tree_sampled.draft_loaded &&
          tree_sampled.pairtree_loaded,
      "PairTree mode changed sampled sessions' Serial DFlash2 rounds");
  const auto tree =
      run_script(pairtree + "/model.pte", sessions, std::nullopt, false);
  require(
      tree.pairtree_loaded && !tree.draft_loaded && tree.stats.tree_cycles > 0,
      "PairTree DFlash2 did not draft with draft_forward_pairtree alone");
  // Through the replaced session and the second turns, every token a greedy
  // session emits is the target's greedy token after the ones before it.
  size_t checked = 0;
  {
    auto target = create(pairtree + "/model.pte", 0, false);
    for (size_t s = 0; s < tree.tokens.size(); ++s) {
      const auto& history = tree.tokens[s];
      for (size_t p = 0; p < history.size() && !tree.sampled[s]; ++p) {
        if (!tree.emitted[s][p]) {
          continue;
        }
        const Tokens context(history.begin(), history.begin() + p);
        require(
            generate(*target, {context}, 1)[0][0] == history[p],
            "PairTree DFlash2 emitted a token target-only decoding would not");
        ++checked;
      }
    }
    require(checked > 0, "the script emitted no greedy token");
  }
  // One turn of the same sessions: rounds commit different lengths, so each
  // session stops at a different length, but every token both runs emitted
  // must agree.
  const auto serial_turn = run_script(
      plain + "/model.pte", sessions, std::nullopt, false, false, true);
  const auto tree_turn = run_script(
      pairtree + "/model.pte", sessions, std::nullopt, false, false, true);
  int compared_sampled = 0;
  for (size_t i = 0; i < tree_turn.tokens.size(); ++i) {
    const auto& a = tree_turn.tokens[i];
    const auto& b = serial_turn.tokens[i];
    const size_t n = std::min(a.size(), b.size());
    require(
        std::equal(a.begin(), a.begin() + n, b.begin()) && n >= 12,
        "PairTree DFlash2 changed a session's tokens in a mixed batch");
    compared_sampled += tree_turn.sampled[i];
  }
  require(
      sessions < 3 || compared_sampled > 0, "the script sampled no session");
  require(tree_turn.stats.tree_cycles > 0, "the mixed turn verified no tree");
  require(
      !accepts_trees || tree.states != expected.states,
      "the identity check cannot tell PairTree from Serial DFlash2");
  std::cout << "serial-only identity: " << pairtree << ", " << sessions
            << " sessions, " << expected.states.size() << " executions, "
            << checked << " PairTree greedy tokens checked\n";
}

void check_random_continuations(
    const std::string& path,
    const std::vector<int>& proposal_counts,
    std::optional<int> tree_budget = 0) {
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
    auto executor = create(path, proposals, true, tree_budget);
    const auto actual = generate(*executor, prompts, 20);
    if (actual != expected) {
      for (size_t owner = 0; owner < actual.size(); ++owner) {
        for (size_t step = 0; step < actual[owner].size(); ++step) {
          if (actual[owner][step] != expected[owner][step]) {
            std::cerr << "proposals=" << proposals
                      << " tree_budget=" << tree_budget.value_or(-1)
                      << " owner=" << owner << " step=" << step
                      << " actual=" << actual[owner][step]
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
    require(argc == 2, "usage: muse_glimmer_mlx_dflash_test FIXTURE_DIRECTORY");
    const std::string root = argv[1];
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
    check_sampling_schedules(root + "/reject_-1/model.pte");
    check_sampling_schedules(root + "/legacy/model.pte");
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
    // PairTree verification: packed, sliced, rewound and cloned sessions match
    // target-only greedy decoding at every budget, as does linear
    // verification of the same artifacts.
    for (const char* fixture : {"/random_pairtree", "/quantized_pairtree"}) {
      const auto path = root + fixture + "/model.pte";
      const bool quantized = fixture == std::string("/quantized_pairtree");
      check_random_continuations(path, {quantized ? 15 : 3});
      for (int budget : {1, 3, 7, 15, 31}) {
        check_random_continuations(path, {quantized ? 15 : 3}, budget);
      }
    }
    {
      // The production-geometry draft's candidate tables are never refused.
      auto executor =
          create(root + "/quantized_pairtree/model.pte", 15, true, 15);
      generate(*executor, {{1, 2, 3}, {9, 5, 11, 2}, {17, 42}}, 20);
      const auto stats =
          static_cast<llm::MuseGlimmerMLXExecutor&>(*executor).stats();
      require(
          stats.tree_cycles > 0 && stats.tree_fallback_cycles == 0,
          "the quantized PairTree fixture fell back to Serial DFlash2");
    }
    check_random_continuations(root + "/random_pairtree/model.pte", {1, 2}, 7);
    // Without a budget, a PairTree program runs PairTree DFlash2 at the
    // default budget.
    check_random_continuations(
        root + "/random_pairtree/model.pte", {3}, std::nullopt);
    for (int sessions : {4, 16}) {
      // When the builder refuses every candidate table, PairTree DFlash2 runs
      // every round as Serial DFlash2 does; with the valid tables of the same
      // weights it runs trees and differs.
      const auto plain =
          run_script(root + "/random/model.pte", sessions, std::nullopt, false);
      const auto refused = run_script(
          root + "/random_refused_pairtree/model.pte",
          sessions,
          std::nullopt,
          false);
      const auto valid = run_script(
          root + "/random_pairtree/model.pte", sessions, std::nullopt, false);
      require(
          refused.tokens == plain.tokens && refused.states == plain.states &&
              refused.pairtree_loaded && !refused.draft_loaded &&
              refused.stats.tree_cycles == 0 &&
              refused.stats.tree_fallback_cycles > 0 &&
              valid.stats.tree_cycles > 0 && valid.states != plain.states,
          "refused tree tables did not fall back to Serial DFlash2");
    }
    for (const auto& [plain, pairtree, accepts_trees] :
         {std::tuple{"/random", "/random_pairtree", true},
          std::tuple{"/reject_-1", "/reject_-1_pairtree", false},
          std::tuple{"/quantized", "/quantized_pairtree", false}}) {
      for (int sessions : {1, 4, 16}) {
        check_serial_only_identity(
            root + plain, root + pairtree, sessions, accepts_trees);
      }
    }
    {
      // A one-node tree accepts at most one proposal per round, whatever the
      // linear proposal count.
      auto executor =
          create(root + "/reject_-1_pairtree/model.pte", 3, true, 1);
      const auto sid = executor->open_session();
      require(sid.has_value(), "tree session allocation failed");
      require(
          forward(*executor, *sid, 0, {1, 2}).size() == 3 &&
              forward(*executor, *sid, 4, {7}).size() == 2,
          "tree verification did not bound the accepted path");
      executor->close_session(*sid);
    }
    {
      // A wider tree accepts several nodes per round on the always-accepting
      // fixture. A greedy owner keeps its tree beside a sampled owner, whose
      // Serial DFlash2 chain shares the round's one target forward.
      auto executor =
          create(root + "/reject_-1_pairtree/model.pte", 3, true, 7);
      const auto sid = executor->open_session();
      require(sid.has_value(), "tree session allocation failed");
      int position = 0;
      Tokens tokens{1, 2};
      size_t longest = 0;
      while (position + static_cast<int>(tokens.size()) <= 24) {
        const auto output = forward(*executor, *sid, position, tokens);
        longest = std::max(longest, output.size());
        position += static_cast<int>(tokens.size() + output.size()) - 1;
        tokens = {output.back()};
      }
      require(longest >= 4, "tree verification never accepted two nodes");
      executor->close_session(*sid);
      auto bounded = create(root + "/reject_-1_pairtree/model.pte", 3, true, 1);
      const auto greedy = bounded->open_session();
      const auto sampled = bounded->open_session();
      require(greedy && sampled, "mixed session allocation failed");
      bounded->set_sampling(*greedy, {}, 42);
      bounded->set_sampling(*sampled, {0.8f, 1.0f, 0}, 42);
      b::BatchInput batch;
      batch.inputs = {input(*greedy, 0, {1, 2}), input(*sampled, 0, {1, 2})};
      b::BatchOutput output;
      auto& mlx = static_cast<llm::MuseGlimmerMLXExecutor&>(*bounded);
      const auto before = mlx.stats();
      require(bounded->execute(batch, output), "mixed execution failed");
      require(
          output.outputs.size() == 2 && output.outputs[0] &&
              output.outputs[0]->tokens == Tokens(3, 7) && output.outputs[1] &&
              !output.outputs[1]->tokens.empty(),
          "a sampled owner changed a greedy owner's tree round");
      // The prefill, then one forward for the tree and the chain.
      const auto after = mlx.stats();
      require(
          after.target_forwards - before.target_forwards == 2 &&
              after.tree_cycles - before.tree_cycles == 1 &&
              after.tree_fallback_cycles == before.tree_fallback_cycles,
          "the mixed round did not verify in one target forward");
    }
    // Sampled sessions fall back to linear verification.
    check_temperature(root + "/reject_-1_pairtree/model.pte", true, false, 15);
    check_temperature(root + "/reject_-1_pairtree/model.pte", true, true, 15);
    check_cycles(root + "/legacy/model.pte", 3, -1);
    check_temperature(root + "/reject_-1/model.pte", false);
    check_temperature(root + "/reject_-1/model.pte", true);
    check_temperature(root + "/legacy/model.pte", true);
    check_temperature(root + "/reject_-1/model.pte", true, true);
    check_temperature(root + "/legacy/model.pte", true, true);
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
    invalid.dflash_n_draft = 0;
    invalid.dflash_tree_budget = 7;
    require(
        llm::MuseGlimmerMLXExecutor::create(invalid).error() ==
            executorch::runtime::Error::InvalidProgram,
        "tree verification was accepted without PairTree draft outputs");
    invalid.model_path = root + "/random_pairtree/model.pte";
    invalid.dflash_tree_budget = 32;
    std::string note;
    require(
        llm::MuseGlimmerMLXExecutor::create(invalid, &note).error() ==
                executorch::runtime::Error::InvalidArgument &&
            note.find("exceeds the widest tree verify") != std::string::npos &&
            note.find("(a tree verify takes at most 32 rows") !=
                std::string::npos,
        "a tree budget wider than one forward was accepted");
    {
      // A draft_forward_pairtree without the documented outputs is no PairTree
      // method: the default runs Serial DFlash2, an explicit budget fails.
      auto config = invalid;
      config.model_path = root + "/random_invalid_pairtree/model.pte";
      config.dflash_tree_budget = std::nullopt;
      require(
          llm::MuseGlimmerMLXExecutor::create(config, &note).ok() &&
              note ==
                  "MLX DFlash: Serial DFlash2 (the program has no valid "
                  "draft_forward_pairtree (--dflash2-pairtree))",
          "an invalid PairTree method did not fall back to Serial DFlash2");
      config.dflash_tree_budget = 7;
      require(
          llm::MuseGlimmerMLXExecutor::create(config, &note).error() ==
                  executorch::runtime::Error::InvalidProgram &&
              note.find("needs a valid draft_forward_pairtree") !=
                  std::string::npos &&
              note.find("rows") == std::string::npos,
          "an explicit budget accepted an invalid PairTree method");
      // Extras without the logsumexp column are invalid too.
      config.model_path = root + "/random_short_pairtree/model.pte";
      config.dflash_tree_budget = std::nullopt;
      require(
          llm::MuseGlimmerMLXExecutor::create(config, &note).ok() &&
              note.find("Serial DFlash2 (the program has no valid") !=
                  std::string::npos,
          "PairTree extras of the wrong shape were accepted");
    }
    {
      // The note names the chosen mode and why.
      auto config = invalid;
      config.dflash_tree_budget = std::nullopt;
      require(
          llm::MuseGlimmerMLXExecutor::create(config, &note).ok() &&
              note ==
                  "MLX DFlash: PairTree DFlash2, tree budget 15 (default budget)",
          "the PairTree note is wrong");
      config.dflash_serial_only = true;
      require(
          llm::MuseGlimmerMLXExecutor::create(config, &note).ok() &&
              note == "MLX DFlash: Serial DFlash2 (serial-only requested)",
          "the serial-only note is wrong");
    }
    invalid.dflash_tree_budget = 7;
    invalid.dflash_serial_only = true;
    require(
        llm::MuseGlimmerMLXExecutor::create(invalid).error() ==
            executorch::runtime::Error::InvalidArgument,
        "serial-only was accepted with a nonzero tree budget");
    invalid.dflash_serial_only = false;
    invalid.use_dflash = false;
    require(
        llm::MuseGlimmerMLXExecutor::create(invalid).error() ==
            executorch::runtime::Error::InvalidArgument,
        "a tree budget without DFlash was accepted");
    invalid.dflash_tree_budget = std::nullopt;
    invalid.dflash_serial_only = true;
    require(
        llm::MuseGlimmerMLXExecutor::create(invalid).error() ==
            executorch::runtime::Error::InvalidArgument,
        "serial-only without DFlash was accepted");
    invalid.use_dflash = true;
    invalid.dflash_serial_only = false;
    invalid.dflash_tree_budget = -1;
    require(
        llm::MuseGlimmerMLXExecutor::create(invalid, &note).error() ==
                executorch::runtime::Error::InvalidArgument &&
            note.find("the tree budget is negative") != std::string::npos,
        "a negative tree budget was accepted");
    std::cout
        << "Native MLX DFlash verification, fallback, replay, and legacy checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

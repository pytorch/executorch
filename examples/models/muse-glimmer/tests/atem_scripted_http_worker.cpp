/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/models/muse-glimmer/runtime/atem/atem_provider.h>
#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/batching/test/fake_executor.h>
#include <pytorch/tokenizers/hf_tokenizer.h>

#include <unistd.h>
#include <csignal>
#include <fstream>
#include <map>

namespace {
namespace llm = executorch::extension::llm;
namespace b = llm::batching;
namespace wire = executorch::examples::llm_server;

// The only test double is the decoder's token source. The same ID sequences
// are consumed by Runner, TextOutput, the worker and the HTTP serving stack.
class ScriptedExecutor final : public b::testing::FakeExecutor {
 public:
  explicit ScriptedExecutor(const std::string& path)
      : observed_(path + ".observed") {
    std::ifstream input(path);
    scripts_ =
        nlohmann::json::parse(input).get<std::vector<std::vector<b::Token>>>();
  }
  bool supports_token_constraints() const override {
    return true;
  }
  void set_sampling(
      b::SessionId sid,
      const b::SamplingParams& params,
      std::optional<uint64_t> seed) override {
    FakeExecutor::set_sampling(sid, params, seed);
    active_[sid] = {seed.value(), 0};
    observed_ << seed.value() << " " << bool(params.constraint) << std::endl;
  }
  bool execute(const b::BatchInput& input, b::BatchOutput& output) override {
    if (!FakeExecutor::execute(input, output))
      return false;
    for (auto& row : output.outputs) {
      if (!row)
        continue;
      auto& [script, offset] = active_.at(row->sid);
      const auto& ids = scripts_.at(script);
      // Keep short Unicode fixtures byte-at-a-time. The document fixture
      // uses normal bounded bursts to reach its closing delimiter.
      const size_t n = ids.size() > 512 ? 16 : 1;
      auto end = std::min(ids.size(), offset + n);
      if (end == offset)
        return false;
      row->tokens.assign(ids.begin() + offset, ids.begin() + end);
      offset = end;
    }
    return true;
  }

 private:
  std::ofstream observed_;
  std::vector<std::vector<b::Token>> scripts_;
  std::map<b::SessionId, std::pair<size_t, size_t>> active_;
};
} // namespace

int main(int argc, char** argv) {
  if (argc != 3)
    return 2;
  std::signal(SIGPIPE, SIG_IGN);
  tokenizers::HFTokenizer tokenizer;
  if (tokenizer.load(argv[1]) != tokenizers::Error::Ok)
    return 3;
  ScriptedExecutor decoder(argv[2]);
  llm::serving::ServingRuntimeConfig config;
  config.max_sessions = 8;
  config.max_requests = 4;
  config.max_context_length = 8192;
  config.max_tokens_per_request = 8192;
  config.max_events_per_request = 8192;
  config.default_stop_tokens = {200001, 200008};
  llm::serving::ServingRuntime runtime(
      decoder, b::DecodeFirstScheduler::create(16, 4, 8), tokenizer, config);
  wire::MultiplexedWorkerConfig worker;
  worker.max_inflight_requests = 4;
  // The CPU script can enqueue the entire document faster than pipe I/O.
  // Budget the serialized proof-bearing JSON lines, not just their raw text.
  worker.token_frames_per_request = 8192;
  worker.token_bytes_per_request = 2 * 1024 * 1024;
  worker.constraint_provider = llm::muse_glimmer::atem::make_provider(
      argv[1], 202048, config.default_stop_tokens);
  return wire::run_multiplexed_worker(
      runtime, STDIN_FILENO, STDOUT_FILENO, worker);
}

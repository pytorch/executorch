// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include <executorch/backends/native/llm/batching/native_executor.h>
#include <executorch/backends/native/llm/dflash/NativeDFlashDrafter.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/extension/llm/batching/executor.h>
#include <executorch/extension/llm/batching/speculative/speculative.h>

namespace ptn {

// How much of the draft uses the base's storage once initialized.
struct DFlashConstantSharing {
  // Draft constants imported from the base, and those of them that use the
  // base's storage.
  size_t paired = 0;
  size_t shared = 0;
  // Bytes of the paired constants the draft holds as its own copies.
  uint64_t own_bytes = 0;
};

struct NativeDFlashExecutorConfig {
  // The base model; the factory sets its taps from the draft's.
  NativeExecutorConfig target;
  std::string draft_path;
  // Fail unless the draft imports constants from the base. Each it imports
  // uses the base's storage, or initialize() fails.
  bool require_shared_constants = false;
  // Draft handles at once, clones included; zero: the base's sessions.
  int draft_sessions = 0;
  // F32 or F16 draft cache cells; nullopt: the base's KV dtype.
  std::optional<ScalarType> draft_kv_dtype;
  executorch::extension::llm::batching::speculative::SpeculativeConfig
      speculative;
  // See NativeDFlashDrafterConfig.
  std::function<void()> before_draft_call_for_testing;
  // Called once, by the first successful initialize(); what it throws, that
  // and every later initialize() throws.
  std::function<void(const DFlashConstantSharing&)> on_initialized;
  // Called once, by the first initialize() that fails, with why, in every
  // build: a runner's engine thread may report only that it failed.
  std::function<void(const std::string&)> on_initialize_failed;
};

// A base and a draft that do not pair, named by the check they fail.
class NativeDFlashPairingError : public std::invalid_argument {
 public:
  NativeDFlashPairingError(std::string check, const std::string& detail);
  const std::string& check() const {
    return check_;
  }

 private:
  std::string check_;
};

// A speculative executor over a Native base and a DFlash draft. Creating it
// only reads the packages; initialize(), on the runner's engine thread,
// builds and compiles the base, loads the draft on the same engine host,
// using the base's storage for the constants it imports, under its execution
// policy, and
// pairs them in a speculative executor, to which every other call forwards.
class NativeDFlashExecutor final
    : public executorch::extension::llm::batching::Executor {
 public:
  ~NativeDFlashExecutor() override;

  // Throws NativeDFlashPairingError (policy, imports, shared_constants,
  // limits) for a pair the engine cannot serve, or std::runtime_error when
  // the base fails to load or compile, and logs why. Later calls return the
  // first call's result, or throw what it threw.
  bool initialize() override;
  bool supports_token_constraints() const override {
    return true;
  }
  // The base's widest call, from its package before initialize(), as a
  // NativeExecutor on the same base reports it; initialize() refuses a base
  // that serves other limits.
  size_t preferred_batch_tokens() const override;
  int32_t vocab_size() const;
  executorch::extension::llm::batching::Position max_session_tokens() const;
  std::optional<executorch::extension::llm::batching::SessionId> open_session()
      override;
  void close_session(
      executorch::extension::llm::batching::SessionId session) override;
  std::optional<executorch::extension::llm::batching::SessionId> clone(
      executorch::extension::llm::batching::SessionId source,
      executorch::extension::llm::batching::Position upto) override;
  void set_sampling(
      executorch::extension::llm::batching::SessionId session,
      const executorch::extension::llm::batching::SamplingParams& params,
      std::optional<uint64_t> seed) override;
  bool accepts(const executorch::extension::llm::batching::PreparedInput& input)
      const override;
  // The inner speculative executor's, which reaches the base's.
  executorch::extension::llm::batching::IdleMaintenanceResult on_idle()
      override;
  bool execute(
      const executorch::extension::llm::batching::BatchInput& batch,
      executorch::extension::llm::batching::BatchOutput& out) override;

  // "dflash" or "dflash2", from the draft's metadata.
  const std::string& algorithm() const;
  // Proposals a step: the configured count, or a block less one for zero.
  int n_draft() const;
  // The executor's parts once initialized, for statistics and tests; null
  // before. target() is also serving API: a prepared prefill embeds its text
  // rows with it.
  NativeExecutor* target() const;
  NativeDFlashDrafter* drafter() const;
  // nullopt until initialize() succeeds.
  std::optional<DFlashConstantSharing> constant_sharing() const;

 private:
  friend std::unique_ptr<NativeDFlashExecutor> create_native_dflash_executor(
      NativeDFlashExecutorConfig config);
  struct State;
  explicit NativeDFlashExecutor(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

// Checks from the packages alone that the base and the draft pair, and
// returns their executor, uninitialized. Throws NativeDFlashPairingError
// (algorithm, selected_logits, taps, hidden_width, vocab_size, mask_token,
// block_size, imports) for packages that do not, or n_draft for more
// proposals a step than a block of the draft makes or one base call verifies.
std::unique_ptr<NativeDFlashExecutor> create_native_dflash_executor(
    NativeDFlashExecutorConfig config);

} // namespace ptn

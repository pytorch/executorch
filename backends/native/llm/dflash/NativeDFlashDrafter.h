// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <executorch/backends/native/llm/dflash/DFlashDraft.h>
#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/extension/llm/batching/speculative/speculative.h>
#include <executorch/extension/llm/cache/cache.h>

namespace ptn {

struct NativeDFlashDrafterConfig {
  std::string draft_path;
  // CacheFactory backend id of the engine's caches, e.g. kGgmlCacheBackendId.
  std::string cache_backend_id;
  // Handles live at once, clones included.
  int max_sessions = 1;
  // Positions one handle may hold.
  int max_session_tokens = 0;
  // F16 draft cache cells; F32 otherwise.
  bool half = false;
  // Optional draft KV cache storage format and initial reservation.
  std::optional<executorch::extension::llm::cache::KVStorage> kv_storage =
      std::nullopt;
  std::optional<int> initial_capacity = std::nullopt;
  EngineExecutionPolicy execution_policy = {};
  // The base the draft imports constants from: its target.
  ImportBase import_base = {};
  SharedConstantCandidates shared_constants = {};
  // Read context rows from host copies, as NativeExecutorConfig::taps_on_host
  // leases them; otherwise from rows buffers on the engine's device, which
  // create() then allocates or throws for.
  bool context_on_host = false;
  // Runs before each draft call; whatever it throws fails the call as a
  // failed draft forward would. For tests of failure handling.
  std::function<void()> before_draft_call_for_testing;
  // Runs where a new handle is recorded; whatever it throws fails the open or
  // clone as a failed record would. For tests of failure handling.
  std::function<void()> before_publish_for_testing;
};

// A speculative Drafter over a DFlash or DFlash2 draft package, whose context
// rows are a NativeExecutor's tap leases on the same engine host. A handle is
// one sequence of the draft's cell cache. Any exception from a draft call
// resets every sequence and bumps the epoch, so handles of older epochs, and
// ids, are never served again.
//
// A draft call needs at least one new context row per call, so each handle
// holds back the last row an observe() gives it, outside the cell cache: a
// propose() with an empty context, after a turn that only observed, still
// reads that row. Where on_device(), the held rows are in a rows buffer of the
// drafter's own, which also stages each call's rows, so that the draft reads
// every call from one buffer and keeps its compiled graphs; otherwise both
// are in host memory.
class NativeDFlashDrafter final
    : public executorch::extension::llm::batching::speculative::Drafter {
 public:
  // Loads the draft on `host`; throws for a package that is no DFlash draft,
  // an execution policy its cache cannot honor, or unusable limits.
  static std::unique_ptr<NativeDFlashDrafter> create(
      EngineHost& host,
      NativeDFlashDrafterConfig config);
  ~NativeDFlashDrafter() override;

  executorch::extension::llm::batching::speculative::DrafterRequirements
  requirements() const override;

  std::optional<executorch::extension::llm::batching::speculative::DraftHandle>
  open() override;
  void close(executorch::extension::llm::batching::speculative::DraftHandle
                 draft) override;
  std::optional<executorch::extension::llm::batching::speculative::DraftHandle>
  clone(
      executorch::extension::llm::batching::speculative::DraftHandle draft,
      executorch::extension::llm::batching::Position upto) override;
  bool rewind(
      executorch::extension::llm::batching::speculative::DraftHandle draft,
      executorch::extension::llm::batching::Position position) override;
  std::optional<executorch::extension::llm::batching::Position> pos(
      executorch::extension::llm::batching::speculative::DraftHandle draft)
      const override;
  uint64_t epoch() const override;

  bool observe(
      const std::vector<
          executorch::extension::llm::batching::speculative::CommittedSpan>&
          spans) override;
  // Each request reads the row its handle holds back from the last observe()
  // before its span's rows, so a request with an empty span still drafts.
  bool propose(
      const std::vector<
          executorch::extension::llm::batching::speculative::ProposeRequest>&
          requests,
      std::vector<executorch::extension::llm::batching::speculative::Proposal>&
          out) override;

  int max_draft() const override;
  int max_owners() const override;

  const DFlashDraft& draft() const;
  // Whether context and held rows stay on the engine's device: unless the
  // config asks for host rows.
  bool on_device() const;
  // Draft calls since creation, for tests and statistics.
  size_t draft_calls() const;

 private:
  struct State;
  explicit NativeDFlashDrafter(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

} // namespace ptn

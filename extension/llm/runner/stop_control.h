/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Decides which turn a runner's stop() belongs to. Shared by TextLLMRunner
// and MultimodalRunner.

#pragma once

#include <cstdint>
#include <mutex>
#include <optional>

#include <executorch/extension/llm/runner/text_token_generator.h>

namespace executorch::extension::llm {

/**
 * Tracks the turn a runner is in, so that stop() applies to that turn only.
 *
 * A turn is one generate() call, together with the prefill() calls before it
 * that leave a prefill pending for it. A turn starts with a prefill() or
 * generate() call when no prefill is pending, and ends when that generate()
 * returns or the runner is reset.
 *
 * A stop() during a turn, including between its prefill() and generate()
 * calls, ends the turn's generation. A stop() outside a turn does nothing.
 * One mutex makes stop()'s check and set a single step with the start and end
 * of every call, so a stop() can never land in a turn that started after it.
 * The mutex is held only for those steps, never while the model runs.
 */
class StopControl {
 public:
  /**
   * Marks one prefill() or generate() call, from construction to
   * destruction.
   */
  class Call {
   public:
    /**
     * @param pending the runner's pending prefill token, read when the call
     * returns: a value means a generate() is to continue this turn.
     */
    Call(
        StopControl& control,
        TextTokenGenerator& generator,
        const std::optional<uint64_t>& pending)
        : control_(control), pending_(pending) {
      std::lock_guard<std::mutex> lock(control_.mutex_);
      if (!control_.prefill_pending_) {
        generator.reset_stop(); // a new turn starts
      }
      control_.in_call_ = true;
    }

    ~Call() {
      std::lock_guard<std::mutex> lock(control_.mutex_);
      control_.in_call_ = false;
      control_.prefill_pending_ = pending_.has_value();
    }

    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;

   private:
    StopControl& control_;
    const std::optional<uint64_t>& pending_;
  };

  /**
   * Stops the turn in progress, if there is one.
   */
  void stop(TextTokenGenerator& generator) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (in_call_ || prefill_pending_) {
      generator.stop();
    }
  }

  /**
   * Ends the turn when the runner drops its pending prefill.
   */
  void reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    prefill_pending_ = false;
  }

 private:
  std::mutex mutex_;
  bool in_call_ = false;
  bool prefill_pending_ = false;
};

} // namespace executorch::extension::llm

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace executorch::extension::audio {

struct TtsStageMetrics {
  std::string name;
  uint64_t calls = 0;
  double total_ms = 0;
  double max_ms = 0;
};

struct TtsMetrics {
  std::optional<double> time_to_first_audio_ms;
  // Includes time spent in callbacks.
  double total_latency_ms = 0;
  double callback_latency_ms = 0;
  double audio_duration_ms = 0;
  std::optional<double> real_time_factor;
  uint64_t audio_samples = 0;
  uint64_t audio_chunks = 0;
  bool failed = false;
  // Nested stages overlap, so their times must not be summed.
  std::vector<TtsStageMetrics> stages;
};

class TtsSession;

// One request at a time, on the synthesis thread.
class TtsProfile {
 public:
  using TimePoint = std::chrono::steady_clock::time_point;
  using Clock = std::function<TimePoint()>;

  explicit TtsProfile(
      int64_t sample_rate,
      Clock clock = [] { return std::chrono::steady_clock::now(); });
  TtsProfile(const TtsProfile&) = delete;
  TtsProfile& operator=(const TtsProfile&) = delete;

  const TtsMetrics& metrics() const {
    return metrics_;
  }

  // Must end within the request, on the synthesis thread.
  class Scope {
   public:
    Scope(TtsProfile* profile, std::string_view name);
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

   private:
    TtsProfile* profile_;
    size_t stage_ = 0;
    TimePoint start_{};
    uint64_t request_ = 0;
  };

 private:
  friend class TtsSession;
  void begin();
  void finish(bool failed);
  void audio(size_t samples, TimePoint arrival);
  void callback(TimePoint start);

  int64_t sample_rate_;
  Clock clock_;
  TtsMetrics metrics_;
  TimePoint start_{};
  uint64_t request_ = 0;
  bool active_ = false;
};

} // namespace executorch::extension::audio

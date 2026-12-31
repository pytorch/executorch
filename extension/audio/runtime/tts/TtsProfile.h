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
  // From entering synthesis to the first nonempty PCM callback, before the
  // consumer runs. This is audio availability, not speaker playback latency.
  std::optional<double> time_to_first_audio_ms;
  // Synthesis wall time, including consumer callbacks but not model/session
  // creation, output close, or reporting. Lazy preparation is included.
  double total_latency_ms = 0;
  double callback_latency_ms = 0;
  double audio_duration_ms = 0;
  // total_latency_ms / audio_duration_ms; absent without audio.
  std::optional<double> real_time_factor;
  uint64_t audio_samples = 0;
  uint64_t audio_chunks = 0;
  // A failed request may still have delivered partial audio.
  bool failed = false;
  // Inclusive timings: nested stages overlap and must not be summed.
  std::vector<TtsStageMetrics> stages;
};

class TtsSession;

// One request at a time, on the synthesis thread. Reuse resets all metrics;
// neither the model nor its caches are reset. Uses only the C++ standard
// library.
class TtsProfile {
 public:
  using TimePoint = std::chrono::steady_clock::time_point;
  // Injectable for deterministic tests; must be monotonic and non-throwing.
  using Clock = std::function<TimePoint()>;

  explicit TtsProfile(
      int64_t sample_rate,
      Clock clock = [] { return std::chrono::steady_clock::now(); });
  TtsProfile(const TtsProfile&) = delete;
  TtsProfile& operator=(const TtsProfile&) = delete;

  // Read after synthesize_profiled returns or throws.
  const TtsMetrics& metrics() const {
    return metrics_;
  }

  // Optional model/component instrumentation. A null profile costs no clock
  // reads. The scope must end within the request and on its synthesis thread;
  // the profile must outlive it.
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

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/tts/TtsProfile.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace executorch::extension::audio {
namespace {

double milliseconds(TtsProfile::TimePoint start, TtsProfile::TimePoint end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

} // namespace

TtsProfile::TtsProfile(int64_t sample_rate, Clock clock)
    : sample_rate_(sample_rate), clock_(std::move(clock)) {
  if (sample_rate_ <= 0 || !clock_) {
    throw std::invalid_argument(
        "Profiling needs a positive sample rate and a clock");
  }
}

void TtsProfile::begin() {
  if (active_) {
    throw std::logic_error("A TtsProfile cannot profile concurrent requests");
  }
  metrics_ = {};
  start_ = clock_();
  ++request_;
  active_ = true;
}

void TtsProfile::finish(bool failed) {
  metrics_.total_latency_ms = milliseconds(start_, clock_());
  metrics_.audio_duration_ms = 1000.0 *
      static_cast<double>(metrics_.audio_samples) /
      static_cast<double>(sample_rate_);
  if (metrics_.audio_samples != 0) {
    metrics_.real_time_factor =
        metrics_.total_latency_ms / metrics_.audio_duration_ms;
  }
  metrics_.failed = failed;
  active_ = false;
}

void TtsProfile::audio(size_t samples, TimePoint arrival) {
  if (samples == 0) {
    return;
  }
  if (!metrics_.time_to_first_audio_ms) {
    metrics_.time_to_first_audio_ms = milliseconds(start_, arrival);
  }
  metrics_.audio_samples += samples;
  ++metrics_.audio_chunks;
}

void TtsProfile::callback(TimePoint start) {
  metrics_.callback_latency_ms += milliseconds(start, clock_());
}

TtsProfile::Scope::Scope(TtsProfile* profile, std::string_view name)
    : profile_(profile) {
  if (!profile_ || !profile_->active_) {
    profile_ = nullptr;
    return;
  }
  auto& stages = profile_->metrics_.stages;
  const auto stage =
      std::find_if(stages.begin(), stages.end(), [name](const auto& s) {
        return s.name == name;
      });
  stage_ = static_cast<size_t>(stage - stages.begin());
  if (stage == stages.end()) {
    stages.push_back({std::string(name)});
  }
  request_ = profile_->request_;
  start_ = profile_->clock_();
}

TtsProfile::Scope::~Scope() {
  if (!profile_ || !profile_->active_ || request_ != profile_->request_) {
    return;
  }
  const double elapsed = milliseconds(start_, profile_->clock_());
  auto& stage = profile_->metrics_.stages[stage_];
  ++stage.calls;
  stage.total_ms += elapsed;
  stage.max_ms = std::max(stage.max_ms, elapsed);
}

} // namespace executorch::extension::audio

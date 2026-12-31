/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/tts/TtsModel.h>

#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

namespace executorch::extension::audio {
namespace {

class ScriptedSession final : public TtsSession {
 public:
  std::function<TtsStatus(const TtsInput&, const AudioCallback&)> run;

  TtsStatus synthesize(const TtsInput& input, const AudioCallback& on_audio)
      override {
    return run(input, on_audio);
  }
};

class TtsProfileTest : public ::testing::Test {
 protected:
  double elapsed_ms = 0;
  TtsProfile profile{
      1000,
      [this] {
        return TtsProfile::TimePoint{} +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                   std::chrono::duration<double, std::milli>(elapsed_ms));
      }};
  ScriptedSession session;
  TtsInput input{.text = "Hello"};
  const std::vector<float> pcm = std::vector<float>(100, 0.25F);
  const AudioCallback accept = [](std::span<const float>) { return true; };
};

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST_F(
    TtsProfileTest,
    TimesAudioAvailabilityBeforeConsumerAndIncludesTailWork) {
  elapsed_ms = 1000; // Work before the request is excluded.
  session.run = [&](const TtsInput& received, const AudioCallback& callback) {
    EXPECT_EQ(std::get<std::string>(received.text), "Hello");
    EXPECT_EQ(received.profile, &profile);
    elapsed_ms += 5;
    EXPECT_TRUE(callback({}));
    elapsed_ms += 15;
    EXPECT_TRUE(callback(pcm));
    elapsed_ms += 30;
    EXPECT_TRUE(callback(pcm));
    elapsed_ms += 5;
    return TtsStatus::kComplete;
  };
  const AudioCallback consume = [&](std::span<const float> audio) {
    if (!audio.empty()) {
      EXPECT_EQ(audio.data(), pcm.data());
    }
    elapsed_ms += 10;
    return true;
  };

  EXPECT_EQ(
      session.synthesize_profiled(input, consume, profile),
      TtsStatus::kComplete);

  const auto& m = profile.metrics();
  EXPECT_EQ(m.time_to_first_audio_ms, 30);
  EXPECT_DOUBLE_EQ(m.total_latency_ms, 85);
  EXPECT_DOUBLE_EQ(m.callback_latency_ms, 30);
  EXPECT_EQ(m.audio_samples, 200);
  EXPECT_EQ(m.audio_chunks, 2);
  EXPECT_DOUBLE_EQ(m.audio_duration_ms, 200);
  EXPECT_EQ(m.real_time_factor, 0.425);
  EXPECT_FALSE(m.failed);
  EXPECT_EQ(input.profile, nullptr);
}

TEST_F(TtsProfileTest, EmptyOutputHasNoFirstAudioOrRtf) {
  session.run = [&](const TtsInput&, const AudioCallback& callback) {
    elapsed_ms += 12;
    callback({});
    return TtsStatus::kComplete;
  };

  session.synthesize_profiled(input, accept, profile);

  const auto& m = profile.metrics();
  EXPECT_FALSE(m.time_to_first_audio_ms);
  EXPECT_FALSE(m.real_time_factor);
  EXPECT_EQ(m.audio_samples, 0);
  EXPECT_EQ(m.audio_chunks, 0);
  EXPECT_DOUBLE_EQ(m.audio_duration_ms, 0);
  EXPECT_DOUBLE_EQ(m.total_latency_ms, 12);
}

TEST_F(TtsProfileTest, StopCountsTheDeliveredFinalChunkAndPreservesStatus) {
  session.run = [&](const TtsInput&, const AudioCallback& callback) {
    elapsed_ms += 7;
    return callback(pcm) ? TtsStatus::kComplete : TtsStatus::kStopped;
  };

  EXPECT_EQ(
      session.synthesize_profiled(
          input, [](auto) { return false; }, profile),
      TtsStatus::kStopped);
  EXPECT_EQ(profile.metrics().audio_samples, 100);
  EXPECT_EQ(profile.metrics().time_to_first_audio_ms, 7);
  EXPECT_FALSE(profile.metrics().failed);
}

TEST_F(TtsProfileTest, TruncationIsNotAProfilingFailure) {
  session.run = [&](const TtsInput&, const AudioCallback& callback) {
    callback(pcm);
    elapsed_ms += 1;
    return TtsStatus::kTruncated;
  };

  EXPECT_EQ(
      session.synthesize_profiled(input, accept, profile),
      TtsStatus::kTruncated);
  EXPECT_FALSE(profile.metrics().failed);
  EXPECT_EQ(profile.metrics().time_to_first_audio_ms, 0);
  EXPECT_EQ(profile.metrics().real_time_factor, 0.01);
}

TEST_F(TtsProfileTest, NestedAndRepeatedStagesAccumulateInclusiveDurations) {
  session.run = [&](const TtsInput& received, const AudioCallback& callback) {
    {
      TtsProfile::Scope outer(received.profile, "model.generate");
      for (const double duration : {3.0, 5.0}) {
        TtsProfile::Scope codec(received.profile, "mimi.decode");
        elapsed_ms += duration;
      }
      callback(pcm);
      elapsed_ms += 2;
    }
    return TtsStatus::kComplete;
  };

  session.synthesize_profiled(input, accept, profile);

  const auto& stages = profile.metrics().stages;
  ASSERT_EQ(stages.size(), 2);
  EXPECT_EQ(stages[0].name, "model.generate");
  EXPECT_EQ(stages[0].calls, 1);
  EXPECT_DOUBLE_EQ(stages[0].total_ms, 10);
  EXPECT_EQ(stages[1].name, "mimi.decode");
  EXPECT_EQ(stages[1].calls, 2);
  EXPECT_DOUBLE_EQ(stages[1].total_ms, 8);
  EXPECT_DOUBLE_EQ(stages[1].max_ms, 5);
}

TEST_F(TtsProfileTest, ModelExceptionRetainsPartialMetricsAndUnwindsStages) {
  session.run = [&](const TtsInput& received,
                    const AudioCallback& callback) -> TtsStatus {
    TtsProfile::Scope scope(received.profile, "model.generate");
    elapsed_ms += 4;
    callback(pcm);
    elapsed_ms += 6;
    throw std::runtime_error("model failure");
  };

  EXPECT_THROW(
      session.synthesize_profiled(input, accept, profile), std::runtime_error);

  EXPECT_TRUE(profile.metrics().failed);
  EXPECT_EQ(profile.metrics().audio_samples, 100);
  EXPECT_DOUBLE_EQ(profile.metrics().total_latency_ms, 10);
  ASSERT_EQ(profile.metrics().stages.size(), 1);
  EXPECT_DOUBLE_EQ(profile.metrics().stages[0].total_ms, 10);
}

TEST_F(TtsProfileTest, ConsumerExceptionIsTimedAndPropagated) {
  session.run = [&](const TtsInput&, const AudioCallback& callback) {
    elapsed_ms += 2;
    callback(pcm);
    return TtsStatus::kComplete;
  };
  const AudioCallback fail = [&](auto) -> bool {
    elapsed_ms += 9;
    throw std::range_error("sink failure");
  };

  EXPECT_THROW(
      session.synthesize_profiled(input, fail, profile), std::range_error);

  EXPECT_TRUE(profile.metrics().failed);
  EXPECT_EQ(profile.metrics().time_to_first_audio_ms, 2);
  EXPECT_DOUBLE_EQ(profile.metrics().callback_latency_ms, 9);
  EXPECT_DOUBLE_EQ(profile.metrics().total_latency_ms, 11);
  EXPECT_EQ(profile.metrics().audio_samples, 100);
}

TEST_F(TtsProfileTest, ReuseResetsCountsTimingsStagesAndFailure) {
  session.run = [&](const TtsInput& received,
                    const AudioCallback& callback) -> TtsStatus {
    TtsProfile::Scope scope(received.profile, "old.stage");
    elapsed_ms += 5;
    callback(pcm);
    throw std::runtime_error("first request");
  };
  EXPECT_THROW(
      session.synthesize_profiled(input, accept, profile), std::runtime_error);
  session.run = [&](const TtsInput&, const AudioCallback&) {
    elapsed_ms += 3;
    return TtsStatus::kComplete;
  };

  session.synthesize_profiled(input, accept, profile);

  const auto& m = profile.metrics();
  EXPECT_FALSE(m.failed);
  EXPECT_FALSE(m.time_to_first_audio_ms);
  EXPECT_FALSE(m.real_time_factor);
  EXPECT_EQ(m.audio_samples, 0);
  EXPECT_EQ(m.audio_chunks, 0);
  EXPECT_DOUBLE_EQ(m.callback_latency_ms, 0);
  EXPECT_DOUBLE_EQ(m.total_latency_ms, 3);
  EXPECT_TRUE(m.stages.empty());
}

TEST_F(TtsProfileTest, RejectsReentrantUseWithoutResettingOuterMetrics) {
  session.run = [&](const TtsInput&, const AudioCallback& callback) {
    elapsed_ms += 5;
    callback(pcm);
    return TtsStatus::kComplete;
  };
  const AudioCallback nested = [&](auto) {
    EXPECT_THROW(
        session.synthesize_profiled(input, accept, profile), std::logic_error);
    elapsed_ms += 2;
    return true;
  };

  session.synthesize_profiled(input, nested, profile);

  EXPECT_EQ(profile.metrics().audio_samples, 100);
  EXPECT_DOUBLE_EQ(profile.metrics().total_latency_ms, 7);
  EXPECT_FALSE(profile.metrics().failed);
}

TEST_F(TtsProfileTest, ExpiredScopeCannotWriteIntoANewerRequest) {
  std::unique_ptr<TtsProfile::Scope> stale;
  session.run = [&](const TtsInput& received, const AudioCallback&) {
    stale = std::make_unique<TtsProfile::Scope>(received.profile, "old.stage");
    elapsed_ms += 5;
    return TtsStatus::kComplete;
  };
  session.synthesize_profiled(input, accept, profile);
  session.run = [&](const TtsInput& received, const AudioCallback&) {
    TtsProfile::Scope current(received.profile, "new.stage");
    elapsed_ms += 3;
    stale.reset();
    return TtsStatus::kComplete;
  };

  session.synthesize_profiled(input, accept, profile);

  const auto& stages = profile.metrics().stages;
  ASSERT_EQ(stages.size(), 1);
  EXPECT_EQ(stages[0].name, "new.stage");
  EXPECT_EQ(stages[0].calls, 1);
  EXPECT_DOUBLE_EQ(stages[0].total_ms, 3);
}

TEST(TtsProfileStandaloneTest, DisabledScopesDoNotReadTheClock) {
  int reads = 0;
  TtsProfile profile(24000, [&] {
    ++reads;
    return TtsProfile::TimePoint{};
  });
  {
    TtsProfile::Scope disabled(nullptr, "mimi.decode");
    TtsProfile::Scope inactive(&profile, "mimi.decode");
  }
  EXPECT_EQ(reads, 0);
  EXPECT_TRUE(profile.metrics().stages.empty());
}

TEST_F(TtsProfileTest, AudioDurationUsesContractRateRatherThanChunkCount) {
  TtsProfile other(24000, [&] { return TtsProfile::TimePoint{}; });
  session.run = [&](const TtsInput&, const AudioCallback& callback) {
    callback(pcm);
    return TtsStatus::kComplete;
  };

  session.synthesize_profiled(input, accept, other);

  EXPECT_NEAR(other.metrics().audio_duration_ms, 1000.0 / 240.0, 1e-12);
  EXPECT_EQ(other.metrics().real_time_factor, 0);
}

TEST(TtsProfileStandaloneTest, RejectsInvalidConfiguration) {
  EXPECT_THROW(TtsProfile(0), std::invalid_argument);
  EXPECT_THROW(TtsProfile(-1), std::invalid_argument);
  EXPECT_THROW(TtsProfile(24000, {}), std::invalid_argument);
}

} // namespace
} // namespace executorch::extension::audio

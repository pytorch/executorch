/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <executorch/extension/audio/runtime/AudioModelDir.h>
#include <executorch/extension/audio/runtime/common/Program.h>
#include <executorch/extension/audio/runtime/tts/TextNormalizer.h>
#include <executorch/extension/audio/runtime/tts/TtsProfile.h>

namespace executorch::extension::audio {

struct TtsInput {
  using PhonemeChunks = std::vector<std::string>;

  std::variant<std::string, PhonemeChunks> text;
  std::optional<float> temperature;
  uint64_t seed = 0;
  std::optional<std::string> voice;
  std::optional<std::string> language;
  std::optional<float> speed;
  // False skips text cleanup, also for the pieces of a long sentence.
  bool normalize_text = true;
  // Set by synthesize_profiled. Don't retain it after the call.
  TtsProfile* profile = nullptr;
};

enum class TtsStatus {
  kComplete,
  kStopped,
  kTruncated,
};

struct TtsCapabilities {
  enum class Input { kText, kPhonemeChunks };
  Input input = Input::kText;
  bool temperature = false;
  bool speed = false;
  std::vector<std::string> voices;
  // Files to add to the package, by voice name.
  std::map<std::string, std::string> missing_voices;
  std::vector<std::string> languages;
};

void check_input(const TtsInput& input, const TtsCapabilities& capabilities);

// Mono PCM at the contract's sample rate; the span expires on return. An empty
// span only polls for cancellation. Return false to stop. Models call this on
// the synthesis thread and must not keep it.
using AudioCallback = std::function<bool(std::span<const float> pcm)>;

// One active synthesis per session.
class TtsSession {
 public:
  virtual ~TtsSession() = default;

  virtual TtsStatus synthesize(
      const TtsInput& input,
      const AudioCallback& on_audio) = 0;

  TtsStatus synthesize_profiled(
      const TtsInput& input,
      const AudioCallback& on_audio,
      TtsProfile& profile);
};

class TtsModel {
 public:
  virtual ~TtsModel() = default;

  virtual TtsCapabilities capabilities() const = 0;

  virtual const TextNormalizer* text_normalizer() const {
    return nullptr;
  }

  // The session exclusively borrows a runner for the program used at load time.
  // The runner, the model and the normalizer must outlive the session. A null
  // normalizer turns text cleanup off.
  virtual std::unique_ptr<TtsSession> create_session(
      RunnerRef runner,
      const TextNormalizer* normalizer) const = 0;

  std::unique_ptr<TtsSession> create_session(RunnerRef runner) const {
    return create_session(runner, text_normalizer());
  }
};

std::unique_ptr<TtsModel> create_tts_model(
    const AudioModelFiles& files,
    ProgramRef program);

std::vector<std::string_view> registered_tts_models();

} // namespace executorch::extension::audio

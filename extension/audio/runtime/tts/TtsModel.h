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
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <executorch/extension/audio/runtime/AudioModelDir.h>
#include <executorch/extension/audio/runtime/common/Program.h>

namespace executorch::extension::audio {

struct TtsInput {
  using PhonemeChunks = std::vector<std::string>;

  std::variant<std::string, PhonemeChunks> text;
  // Finite and nonnegative. Omit to use the model's default.
  std::optional<float> temperature;
  uint64_t seed = 0;
};

enum class TtsStatus {
  kComplete,
  kStopped,
  // A model limit cut synthesis short.
  kTruncated,
};

struct TtsCapabilities {
  enum class Input { kText, kPhonemeChunks };
  Input input = Input::kText;
  bool temperature = false;
};

// Throws std::invalid_argument on a capability mismatch or invalid temperature.
void check_input(const TtsInput& input, const TtsCapabilities& capabilities);

// Mono PCM at the contract's sample rate, in model-dependent chunks.
// The span expires on return. Returning false ends synthesis with kStopped.
using AudioCallback = std::function<bool(std::span<const float> pcm)>;

// One active synthesis per session.
class TtsSession {
 public:
  virtual ~TtsSession() = default;

  virtual TtsStatus synthesize(
      const TtsInput& input,
      const AudioCallback& on_audio) = 0;
};

class TtsModel {
 public:
  virtual ~TtsModel() = default;

  virtual TtsCapabilities capabilities() const = 0;

  // The session exclusively borrows a runner for the program used at load time.
  // Both the runner and the model must outlive the session.
  virtual std::unique_ptr<TtsSession> create_session(
      RunnerRef runner) const = 0;
};

// Throws std::runtime_error for an unregistered model.
std::unique_ptr<TtsModel> create_tts_model(
    const AudioModelFiles& files,
    ProgramRef program);

} // namespace executorch::extension::audio

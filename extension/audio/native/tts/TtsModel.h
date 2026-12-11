// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <executorch/extension/audio/native/AudioModelDir.h>

namespace ptn {
class EngineHost;
} // namespace ptn

namespace executorch::extension::audio {

class Program;

struct TtsInput {
  // Pronunciation chunks prepared by the application's text frontend.
  using PhonemeChunks = std::vector<std::string>;

  // Raw text or pronunciation chunks, as the model's capabilities say.
  std::variant<std::string, PhonemeChunks> text;
  // nullopt uses the model's default. Only for models whose capabilities
  // include it.
  std::optional<float> temperature;
  // Drives all of a model's randomness. A temperature of 0 does not make every
  // model deterministic: some add noise the temperature does not scale.
  uint64_t seed = 0;
};

// How synthesis ended.
enum class TtsStatus {
  kComplete,
  // The callback returned false.
  kStopped,
  // A model limit, such as its context, ended speech before it finished.
  kTruncated,
};

// What a model accepts, so a client can choose its text frontend and controls
// without knowing the model.
struct TtsCapabilities {
  enum class Input { kText, kPhonemeChunks };
  Input input = Input::kText;
  bool temperature = false;
};

// Throws std::invalid_argument if `input` has the other text form, or a
// control the capabilities lack.
void check_input(const TtsInput& input, const TtsCapabilities& capabilities);

// Receives mono float PCM at the contract's sample rate as soon as it is
// decoded; the span is valid only during the call. Return false to stop.
// How much audio each call carries, so how soon audio starts and a stop takes
// effect, depends on the model.
using AudioCallback = std::function<bool(std::span<const float> pcm)>;

// Mutable state for one stream of speech. Not thread-safe.
class TtsSession {
 public:
  virtual ~TtsSession() = default;

  virtual TtsStatus synthesize(
      const TtsInput& input,
      const AudioCallback& on_audio) = 0;
};

// What a model loads once and shares across its sessions.
class TtsModel {
 public:
  virtual ~TtsModel() = default;

  virtual TtsCapabilities capabilities() const = 0;

  // The model and `host` must outlive the session.
  virtual std::unique_ptr<TtsSession> create_session(
      ptn::EngineHost& host) const = 0;

  // A session that runs the model's methods on `program`, for a model loaded
  // with create_tts_model(files, program). The model and `program` must
  // outlive the session, and `program` holds the state of one session at a
  // time. Throws std::invalid_argument if the model has no such pathway.
  virtual std::unique_ptr<TtsSession> create_program_session(
      Program& program) const;
};

// The model `model_dir.contract.model` names, from the table in TtsModels.cpp.
// Throws std::runtime_error when no model has that name, or when the package
// does not match what it expects; the message starts with the model's name.
std::unique_ptr<TtsModel> create_tts_model(const AudioModelDir& model_dir);

// The model `files.contract.model` names, for the same package as a program on
// another runtime, such as a .pte. Throws std::runtime_error when no model has
// that name or the model has no such pathway, or when the program does not
// match what the model expects; the message starts with the model's name.
std::unique_ptr<TtsModel> create_tts_model(
    const AudioModelFiles& files,
    const Program& program);

} // namespace executorch::extension::audio

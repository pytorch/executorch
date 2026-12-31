/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsModel.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <executorch/backends/native/runtime/api/SafeTensors.h>
#include <executorch/extension/audio/runtime/common/ModelIo.h>
#include <executorch/extension/audio/runtime/common/Tensors.h>
#include <executorch/extension/audio/runtime/common/Text.h>
#include <executorch/extension/audio/runtime/models/components/flow_lm/FlowLm.h>
#include <executorch/extension/audio/runtime/models/components/mimi/Mimi.h>

namespace executorch::extension::audio::pocket_tts {
namespace {

// Chunking and stopping follow pocket-tts 1.0.3.
constexpr size_t kMaxChunkTokens = 50;

std::string decode(
    const tokenizers::SPTokenizer& tokenizer,
    std::span<const int64_t> tokens) {
  std::string text;
  uint64_t previous = tokenizer.bos_tok();
  for (const int64_t token : tokens) {
    const auto piece = tokenizer.decode(previous, token);
    if (!piece.ok()) {
      throw std::runtime_error(
          "Could not decode token " + std::to_string(token));
    }
    previous = token;
    if (piece->size() == 6 && piece->starts_with("<0x") &&
        piece->back() == '>') {
      unsigned char byte;
      const char* hex = piece->data() + 3;
      const auto [end, error] = std::from_chars(hex, hex + 2, byte, 16);
      if (error == std::errc{} && end == hex + 2) {
        text += static_cast<char>(byte);
        continue;
      }
    }
    text += *piece;
  }
  return text;
}

std::vector<int64_t> sentence_ends(const tokenizers::SPTokenizer& tokenizer) {
  std::vector<int64_t> tokens = encode(tokenizer, ".!...?");
  if (!tokens.empty()) {
    tokens.erase(tokens.begin());
  }
  return tokens;
}

std::string shape_string(const std::vector<int64_t>& sizes) {
  std::string out = "[";
  for (size_t i = 0; i < sizes.size(); ++i) {
    out += (i ? ", " : "") + std::to_string(sizes[i]);
  }
  return out + "]";
}

std::vector<float> load_voice(
    const AudioModelFiles& files,
    const flow_lm::Config& config) {
  const std::string name = files.format == AudioModelFiles::Format::kPtn
      ? "default-voice.safetensors"
      : "alba.safetensors";
  const auto path = files.asset(name);
  require(path.has_value(), "Needs " + name + " in the model directory");
  const ptn::OwnedTensor prompt =
      ptn::load_safetensor(path->string(), "audio_prompt");
  const std::vector<int64_t>& shape = prompt.sizes;
  require(
      shape.size() == 3 && shape[0] == 1 && shape[1] > 0 &&
          shape[1] < config.max_context && shape[2] == config.dim,
      path->string() + ": audio_prompt must be [1, frames, " +
          std::to_string(config.dim) + "] with 1 to " +
          std::to_string(config.max_context - 1) + " frames, got " +
          shape_string(shape));
  auto voice = to_floats(prompt);
  require(
      std::ranges::all_of(voice, [](float x) { return std::isfinite(x); }),
      path->string() + ": audio_prompt contains non-finite values");
  return voice;
}

struct Chunk {
  std::vector<int64_t> tokens;
  flow_lm::Limits limits;
};

class PocketTtsModel final : public TtsModel {
 public:
  PocketTtsModel(const AudioModelFiles& files, ProgramRef program)
      : flow_lm_(flow_lm::Config::load(program)),
        mimi_(mimi::Config::load(program)),
        tokenizer_(load_sentencepiece(files)),
        sentence_ends_(sentence_ends(*tokenizer_)),
        voice_(load_voice(files, flow_lm_)) {}

  TtsCapabilities capabilities() const override {
    return {.input = TtsCapabilities::Input::kText, .temperature = true};
  }

  std::unique_ptr<TtsSession> create_session(RunnerRef runner) const override;

  const flow_lm::Config& flow_lm() const {
    return flow_lm_;
  }
  const mimi::Config& mimi() const {
    return mimi_;
  }
  std::span<const float> voice() const {
    return voice_;
  }

  std::vector<Chunk> chunks(const std::string& text) const {
    const std::vector<int64_t> tokens = encode(*tokenizer_, prepare_text(text));
    const auto decode_tokens = [this](std::span<const int64_t> span) {
      return decode(*tokenizer_, span);
    };
    std::vector<Chunk> chunks;
    for (const std::string& chunk : split_sentences(
             tokens, sentence_ends_, decode_tokens, kMaxChunkTokens)) {
      const size_t words = split_words(chunk).size();
      const int frames_after_eos = words <= 4 ? 4 : 2;
      const auto max_frames = static_cast<int64_t>(
          (static_cast<double>(words) + 2.0) * mimi_.frame_rate);
      chunks.push_back(
          {encode(*tokenizer_, chunk), {frames_after_eos, max_frames}});
    }
    return chunks;
  }

 private:
  flow_lm::Config flow_lm_;
  mimi::Config mimi_;
  std::unique_ptr<tokenizers::SPTokenizer> tokenizer_;
  std::vector<int64_t> sentence_ends_;
  std::vector<float> voice_;
};

class PocketTtsSession final : public TtsSession {
 public:
  PocketTtsSession(const PocketTtsModel& model, RunnerRef runner)
      : model_(model),
        flow_lm_(runner, model.flow_lm()),
        mimi_(runner, model.mimi()) {}

  TtsStatus synthesize(const TtsInput& input, const AudioCallback& on_audio)
      override {
    check_input(input, model_.capabilities());
    const std::vector<Chunk> chunks =
        model_.chunks(std::get<std::string>(input.text));
    NoiseGenerator noise(input.seed);
    const double stddev =
        std::sqrt(input.temperature.value_or(model_.flow_lm().temperature));
    const int64_t voice_end = flow_lm_.prefill(model_.voice(), 0);
    TtsStatus status = TtsStatus::kComplete;
    for (const Chunk& chunk : chunks) {
      mimi_.reset();
      const int64_t pos = flow_lm_.prefill_text(chunk.tokens, voice_end);
      const flow_lm::Stop stop = flow_lm_.generate(
          pos, chunk.limits, noise, stddev, [&](std::span<const float> latent) {
            return on_audio(mimi_.decode(latent, input.profile));
          });
      if (stop == flow_lm::Stop::kCallback) {
        return TtsStatus::kStopped;
      }
      if (stop == flow_lm::Stop::kLimit) {
        status = TtsStatus::kTruncated;
      }
    }
    return status;
  }

 private:
  const PocketTtsModel& model_;
  flow_lm::FlowLm flow_lm_;
  mimi::Decoder mimi_;
};

std::unique_ptr<TtsSession> PocketTtsModel::create_session(
    RunnerRef runner) const {
  return std::make_unique<PocketTtsSession>(*this, runner);
}

} // namespace

// cppcheck-suppress unusedFunction
std::unique_ptr<TtsModel> create_model(
    const AudioModelFiles& files,
    ProgramRef program) {
  return std::make_unique<PocketTtsModel>(files, program);
}

std::string prepare_text(const std::string& text) {
  std::string spaced = strip(text);
  if (spaced.empty()) {
    throw std::invalid_argument("Text is empty");
  }
  std::replace_if(
      spaced.begin(),
      spaced.end(),
      [](char c) { return c == '\n' || c == '\r'; },
      ' ');
  // Match Python's single pass of str.replace("  ", " ").
  std::string out;
  for (size_t i = 0; i < spaced.size(); ++i) {
    out += spaced[i];
    if (spaced[i] == ' ' && i + 1 < spaced.size() && spaced[i + 1] == ' ') {
      ++i;
    }
  }
  if (out[0] >= 'a' && out[0] <= 'z') {
    out[0] = static_cast<char>(out[0] - 'a' + 'A');
  }
  if (is_ascii_alnum(out.back())) {
    out += '.';
  }
  return out;
}

std::vector<std::string> split_sentences(
    std::span<const int64_t> tokens,
    std::span<const int64_t> sentence_ends,
    const std::function<std::string(std::span<const int64_t>)>& decode,
    size_t max_tokens) {
  std::vector<std::string> chunks;
  std::string current;
  size_t current_tokens = 0;
  const auto add_sentence = [&](size_t start, size_t end) {
    std::string sentence = decode(tokens.subspan(start, end - start));
    const size_t count = end - start;
    if (!current.empty() && current_tokens + count <= max_tokens) {
      current += " " + sentence;
      current_tokens += count;
      return;
    }
    if (!current.empty()) {
      chunks.push_back(strip(current));
    }
    current = std::move(sentence);
    current_tokens = count;
  };
  size_t start = 0;
  bool after_end = false;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const bool is_end =
        std::ranges::find(sentence_ends, tokens[i]) != sentence_ends.end();
    if (after_end && !is_end) {
      add_sentence(start, i);
      start = i;
    }
    after_end = is_end;
  }
  add_sentence(start, tokens.size());
  if (!current.empty()) {
    chunks.push_back(strip(current));
  }
  return chunks;
}

} // namespace executorch::extension::audio::pocket_tts

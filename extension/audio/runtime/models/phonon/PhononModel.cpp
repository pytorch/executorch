/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/phonon/PhononModel.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <span>
#include <stdexcept>

#include <executorch/backends/native/runtime/api/SafeTensors.h>
#include <executorch/extension/audio/runtime/common/ModelIo.h>
#include <executorch/extension/audio/runtime/common/Tensors.h>
#include <executorch/extension/audio/runtime/common/Text.h>
#include <executorch/extension/audio/runtime/models/components/flow_lm/FlowLm.h>
#include <executorch/extension/audio/runtime/models/components/mimi/Mimi.h>
#include <executorch/extension/audio/runtime/models/phonon/PhononTextNormalizer.h>

namespace executorch::extension::audio::phonon {
namespace {

constexpr size_t kMaxChunkTokens = 50;

std::vector<std::string> split_at_sentence_ends(const std::string& text) {
  std::vector<std::string> sentences;
  size_t start = 0;
  for (size_t i = 1; i < text.size(); ++i) {
    if (text[i] == ' ' &&
        (text[i - 1] == '.' || text[i - 1] == '!' || text[i - 1] == '?')) {
      sentences.push_back(text.substr(start, i - start));
      start = i + 1;
    }
  }
  if (start < text.size()) {
    sentences.push_back(text.substr(start));
  }
  return sentences;
}

int64_t frame_budget(size_t num_tokens, double frame_rate) {
  return static_cast<int64_t>(
      std::ceil((static_cast<double>(num_tokens) / 3.0 + 2.0) * frame_rate));
}

struct Voice {
  std::vector<float> latents; // [frames, dim]
  int64_t frames = 0;
};

Voice load_voice(const std::string& path, int64_t dim, int64_t max_prefill) {
  const ptn::OwnedTensor wavs = ptn::load_safetensor(path, "speaker_wavs");
  const std::vector<int64_t>& shape = wavs.sizes;
  if (shape.size() != 3 || shape[0] != 1 || shape[1] != dim || shape[2] <= 0 ||
      shape[2] > max_prefill) {
    throw std::runtime_error(
        path + ": speaker_wavs must be [1, " + std::to_string(dim) +
        ", frames] with at most " + std::to_string(max_prefill) + " frames");
  }
  const int64_t frames = shape[2];
  const std::vector<float> values = to_floats(wavs);
  Voice voice{std::vector<float>(values.size()), frames};
  for (int64_t d = 0; d < dim; ++d) {
    for (int64_t t = 0; t < frames; ++t) {
      voice.latents[t * dim + d] = values[d * frames + t];
    }
  }
  return voice;
}

struct Chunk {
  std::vector<int64_t> tokens;
  flow_lm::Limits limits;
};

class PhononModel final : public TtsModel {
 public:
  PhononModel(const AudioModelFiles& files, ProgramRef program)
      : flow_lm_(flow_lm::Config::load(program)),
        mimi_(mimi::Config::load(program)),
        tokenizer_(load_sentencepiece(files)) {
    const int64_t d = flow_lm_.dim, p = flow_lm_.max_prefill;
    require_signature(
        program,
        "voice_embed",
        {{ptn::kFloat, {1, p, d}, {1, 1, d}}},
        {{ptn::kFloat, {1, p, d}, {1, 1, d}}});
    const auto voice = files.asset("default-voice.safetensors");
    require(
        voice.has_value(),
        "Needs default-voice.safetensors in the model directory");
    voice_ = load_voice(voice->string(), d, p);
  }

  TtsCapabilities capabilities() const override {
    return {.input = TtsCapabilities::Input::kText, .temperature = true};
  }

  const TextNormalizer* text_normalizer() const override {
    return &normalizer_;
  }

  std::unique_ptr<TtsSession> create_session(
      RunnerRef runner,
      const TextNormalizer* normalizer) const override;

  const flow_lm::Config& flow_lm() const {
    return flow_lm_;
  }
  const mimi::Config& mimi() const {
    return mimi_;
  }
  const Voice& voice() const {
    return voice_;
  }

  std::vector<Chunk> chunks(
      const std::string& text,
      const TextNormalizer* normalizer) const {
    const auto count_tokens = [this](const std::string& sentence) {
      return encode(*tokenizer_, sentence).size();
    };
    std::vector<Chunk> chunks;
    for (const std::string& piece : split_sentences(
             normalize(normalizer, text, ""), count_tokens, kMaxChunkTokens)) {
      const std::string chunk = normalize(normalizer, piece, "");
      const int frames_after_eos = split_words(chunk).size() <= 4 ? 3 : 1;
      std::vector<int64_t> tokens = encode(*tokenizer_, chunk);
      const int64_t max_frames = frame_budget(tokens.size(), mimi_.frame_rate);
      chunks.push_back({std::move(tokens), {frames_after_eos, max_frames}});
    }
    return chunks;
  }

 private:
  flow_lm::Config flow_lm_;
  mimi::Config mimi_;
  std::unique_ptr<tokenizers::SPTokenizer> tokenizer_;
  PhononTextNormalizer normalizer_;
  Voice voice_;
};

class PhononSession final : public TtsSession {
 public:
  PhononSession(
      const PhononModel& model,
      RunnerRef runner,
      const TextNormalizer* normalizer)
      : model_(model),
        runner_(runner),
        normalizer_(normalizer),
        flow_lm_(runner, model.flow_lm()),
        mimi_(runner, model.mimi()) {}

  TtsStatus synthesize(const TtsInput& input, const AudioCallback& on_audio)
      override {
    check_input(input, model_.capabilities());
    NoiseGenerator noise(input.seed);
    const double stddev =
        std::sqrt(input.temperature.value_or(model_.flow_lm().temperature));
    const int64_t voice_end = flow_lm_.prefill(embed_voice(), 0);
    mimi_.reset();
    TtsStatus status = TtsStatus::kComplete;
    for (const Chunk& chunk : model_.chunks(
             std::get<std::string>(input.text),
             input.normalize_text ? normalizer_ : nullptr)) {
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
  std::vector<float> embed_voice() {
    const Voice& voice = model_.voice();
    const int64_t dim = model_.flow_lm().dim;
    std::vector<float> embeds(voice.latents.size());
    run(runner_,
        "voice_embed",
        {{ptn::kFloat,
          {1, voice.frames, dim},
          const_cast<float*>(voice.latents.data())}},
        {{ptn::kFloat, {1, voice.frames, dim}, embeds.data()}});
    return embeds;
  }

  const PhononModel& model_;
  RunnerRef runner_;
  const TextNormalizer* normalizer_;
  flow_lm::FlowLm flow_lm_;
  mimi::Decoder mimi_;
};

std::unique_ptr<TtsSession> PhononModel::create_session(
    RunnerRef runner,
    const TextNormalizer* normalizer) const {
  return std::make_unique<PhononSession>(*this, runner, normalizer);
}

} // namespace

// cppcheck-suppress unusedFunction
std::unique_ptr<TtsModel> create_model(
    const AudioModelFiles& files,
    ProgramRef program) {
  return std::make_unique<PhononModel>(files, program);
}

std::vector<std::string> split_sentences(
    const std::string& text,
    const std::function<size_t(const std::string&)>& count_tokens,
    size_t max_tokens) {
  const auto group = [&](std::span<const std::string> segments) {
    return group_segments(segments, [&](size_t begin, size_t end) {
      return count_tokens(join(segments.subspan(begin, end - begin))) <=
          max_tokens;
    });
  };
  std::vector<std::string> pieces;
  for (auto& sentence : split_at_sentence_ends(join(split_words(text)))) {
    if (count_tokens(sentence) <= max_tokens) {
      pieces.push_back(std::move(sentence));
    } else {
      std::ranges::move(
          group(split_words(sentence)), std::back_inserter(pieces));
    }
  }
  return group(pieces);
}

} // namespace executorch::extension::audio::phonon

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
#include <filesystem>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

#include <executorch/backends/native/runtime/api/SafeTensors.h>
#include <executorch/extension/audio/runtime/common/ModelIo.h>
#include <executorch/extension/audio/runtime/common/Tensors.h>
#include <executorch/extension/audio/runtime/common/Text.h>
#include <executorch/extension/audio/runtime/models/components/flow_lm/FlowLm.h>
#include <executorch/extension/audio/runtime/models/components/mimi/Mimi.h>
#include <executorch/extension/audio/runtime/models/phonon/PhononTextNormalizer.h>
#include <executorch/extension/audio/runtime/tts/Voices.h>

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
  require(
      wavs.dtype == ptn::kFloat || wavs.dtype == ptn::kHalf ||
          wavs.dtype == ptn::kBFloat16,
      path + ": speaker_wavs must be F32, F16 or BF16, got " +
          ptn::scalar_type_name(wavs.dtype));
  const std::vector<float> values = to_floats(wavs);
  require_finite(values, path + ": speaker_wavs");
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

int64_t voice_input_width(ProgramRef program, const flow_lm::Config& flow_lm) {
  require_method(program, "voice_embed");
  const auto method = program.signature("voice_embed");
  require(
      method && method->inputs.size() == 1 &&
          method->inputs[0].sizes.size() == 3,
      "voice_embed must take one [1, frames, voice_width] tensor");
  const auto width = method->inputs[0].sizes[2];
  require(
      width > 0 && width <= (1 << 16),
      "voice_embed input width must be in [1, 65536], got " +
          std::to_string(width));
  const int64_t d = flow_lm.dim, p = flow_lm.max_prefill;
  require_signature(
      program,
      "voice_embed",
      {{ptn::kFloat, {1, p, width}, {1, 1, width}}},
      {{ptn::kFloat, {1, p, d}, {1, 1, d}}});
  return width;
}

class PhononModel final : public TtsModel {
 public:
  PhononModel(const AudioModelFiles& files, ProgramRef program)
      : flow_lm_(flow_lm::Config::load(program)),
        mimi_(mimi::Config::load(program)),
        tokenizer_(load_sentencepiece(files)),
        voice_dim_(voice_input_width(program, flow_lm_)),
        voices_(
            files,
            [dim = voice_dim_, max_prefill = flow_lm_.max_prefill](
                const std::filesystem::path& path) {
              return load_voice(path.string(), dim, max_prefill);
            }) {}

  TtsCapabilities capabilities() const override {
    return voices_.capabilities(
        {.input = TtsCapabilities::Input::kText, .temperature = true});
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
  const Voices<Voice>& voices() const {
    return voices_;
  }
  int64_t voice_dim() const {
    return voice_dim_;
  }

  std::vector<Chunk> chunks(
      const std::string& text,
      const std::optional<std::string>& requested_language,
      const TextNormalizer* normalizer) const {
    const auto& languages = voices_.catalog.languages;
    const auto language =
        requested_language.value_or(languages.empty() ? "" : languages.front());
    const auto count_tokens = [this](const std::string& sentence) {
      return encode(*tokenizer_, sentence).size();
    };
    std::vector<Chunk> chunks;
    for (const std::string& piece : split_sentences(
             normalize(normalizer, text, language),
             count_tokens,
             kMaxChunkTokens)) {
      const std::string chunk = normalize(normalizer, piece, language);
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
  int64_t voice_dim_;
  Voices<Voice> voices_;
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
    const auto chunks = model_.chunks(
        std::get<std::string>(input.text),
        input.language,
        input.normalize_text ? normalizer_ : nullptr);
    if (chunks.empty()) {
      throw std::invalid_argument("Text is empty");
    }
    NoiseGenerator noise(input.seed);
    const double stddev =
        std::sqrt(input.temperature.value_or(model_.flow_lm().temperature));
    const int64_t voice_end = voice_
                                  .apply(
                                      model_.voices(),
                                      input.voice,
                                      [&](const Voice& voice) {
                                        flow_lm_.prefill(embed_voice(voice), 0);
                                      })
                                  .frames;
    mimi_.reset();
    TtsStatus status = TtsStatus::kComplete;
    for (const Chunk& chunk : chunks) {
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
  std::vector<float> embed_voice(const Voice& voice) {
    const int64_t dim = model_.flow_lm().dim;
    std::vector<float> embeds(voice.frames * dim);
    run(runner_,
        "voice_embed",
        {{ptn::kFloat,
          {1, voice.frames, model_.voice_dim()},
          const_cast<float*>(voice.latents.data())}},
        {{ptn::kFloat, {1, voice.frames, dim}, embeds.data()}});
    return embeds;
  }

  const PhononModel& model_;
  RunnerRef runner_;
  const TextNormalizer* normalizer_;
  flow_lm::FlowLm flow_lm_;
  mimi::Decoder mimi_;
  Voices<Voice>::Cache voice_;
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

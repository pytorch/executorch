/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/supertonic/SupertonicModel.h>

#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <utility>

#include <executorch/extension/audio/runtime/common/ModelIo.h>
#include <executorch/extension/audio/runtime/common/NoiseGenerator.h>
#include <executorch/extension/audio/runtime/common/Tensors.h>
#include <executorch/extension/audio/runtime/common/Text.h>
#include <executorch/extension/audio/runtime/models/supertonic/SupertonicTextNormalizer.h>
#include <executorch/extension/audio/runtime/models/supertonic/text_processor.h>
#include <executorch/extension/audio/runtime/tts/Voices.h>

namespace executorch::extension::audio::supertonic {
namespace {

constexpr int64_t kTextChannels = 256;
constexpr int64_t kLatentChannels = 144;
constexpr int64_t kBaseChunkSize = 512;
constexpr int64_t kChunkCompressFactor = 6;
constexpr int64_t kHopSize = kBaseChunkSize * kChunkCompressFactor;
constexpr int64_t kMinText = 2;
constexpr float kDefaultSpeed = 1.05f;
constexpr float kInterChunkSilence = 0.3f;

constexpr char kDuration[] = "duration_predictor";
constexpr char kEncoder[] = "text_encoder";
constexpr char kVector[] = "vector_estimator";
constexpr char kVocoder[] = "vocoder";

struct Config {
  int64_t sample_rate;
  int64_t flow_steps;
  int64_t vocabulary_size;
  int64_t max_text;
  int64_t max_latent;
};

const std::vector<int64_t> kStyleDp{1, 8, 16};
const std::vector<int64_t> kStyleTtl{1, 50, kTextChannels};

TensorSpec
sequence(int64_t channels, int64_t max_length, int64_t min_length = 1) {
  return {ptn::kFloat, {1, channels, max_length}, {1, channels, min_length}};
}

Config load_config(const AudioModelFiles& files, ProgramRef program) {
  const Config cfg{
      require_int(program, "sample_rate", 1, 384000),
      require_int(program, "flow_steps", 1, 100),
      require_int(program, "text_vocabulary_size", 1, 0x110000),
      require_int(program, "max_text_length", 2, 1000),
      require_int(program, "max_latent_length", 2, 1000)};
  require(
      cfg.sample_rate == files.contract.sample_rate,
      "sample_rate differs from the audio model directory contract");
  require_int(program, "base_chunk_size", kBaseChunkSize, kBaseChunkSize);
  require_int(
      program,
      "chunk_compress_factor",
      kChunkCompressFactor,
      kChunkCompressFactor);
  require_int(program, "latent_dim", 24, 24);
  require_int(program, "latent_channels", kLatentChannels, kLatentChannels);
  const TensorSpec ids{ptn::kLong, {1, cfg.max_text}, {1, kMinText}};
  const auto text_mask = sequence(1, cfg.max_text, kMinText);
  require_signature(
      program,
      kDuration,
      {ids, {ptn::kFloat, kStyleDp}, text_mask},
      {{ptn::kFloat, {1}}});
  require_signature(
      program,
      kEncoder,
      {ids, {ptn::kFloat, kStyleTtl}, text_mask},
      {sequence(kTextChannels, cfg.max_text, kMinText)});
  const auto latent = sequence(kLatentChannels, cfg.max_latent);
  const TensorSpec step{ptn::kFloat, {1}};
  require_signature(
      program,
      kVector,
      {latent,
       sequence(kTextChannels, cfg.max_text),
       {ptn::kFloat, kStyleTtl},
       sequence(1, cfg.max_latent),
       sequence(1, cfg.max_text),
       step,
       step},
      {latent});
  require_signature(
      program,
      kVocoder,
      {latent},
      {{ptn::kFloat, {1, cfg.max_latent * kHopSize}, {1, kHopSize}}});
  return cfg;
}

::supertonic::UnicodeProcessor load_processor(
    const AudioModelFiles& files,
    int64_t vocabulary_size) {
  const auto path = require_asset(files, "unicode_tokens.bin").string();
  try {
    auto processor = ::supertonic::UnicodeProcessor::from_token_table(path);
    processor.configure_vocabulary(vocabulary_size);
    return processor;
  } catch (const std::exception& error) {
    throw std::runtime_error(path + ": " + error.what());
  }
}

VoiceCatalog load_catalog(const AudioModelFiles& files) {
  auto catalog = load_voice_catalog(files);
  require(
      !catalog.languages.empty(), "voices.json must list a default language");
  for (const auto& language : catalog.languages) {
    try {
      ::supertonic::validate_language(language);
    } catch (const std::invalid_argument& error) {
      throw std::runtime_error(std::string("voices.json: ") + error.what());
    }
  }
  return catalog;
}

struct VoiceStyle {
  std::vector<float> dp;
  std::vector<float> ttl;
};

class SupertonicSession;

class SupertonicModel final : public TtsModel {
 public:
  SupertonicModel(const AudioModelFiles& files, ProgramRef program)
      : config_(load_config(files, program)),
        processor_(load_processor(files, config_.vocabulary_size)),
        normalizer_(processor_),
        voices_(load_catalog(files), [](const std::filesystem::path& path) {
          return VoiceStyle{
              load_f32_tensor(path, "style_dp", kStyleDp),
              load_f32_tensor(path, "style_ttl", kStyleTtl)};
        }) {}

  TtsCapabilities capabilities() const override {
    return voices_.capabilities({.speed = true});
  }

  const TextNormalizer* text_normalizer() const override {
    return &normalizer_;
  }

  std::unique_ptr<TtsSession> create_session(
      RunnerRef runner,
      const TextNormalizer* normalizer) const override;

 private:
  friend class SupertonicSession;

  const Config config_;
  const ::supertonic::UnicodeProcessor processor_;
  const SupertonicTextNormalizer normalizer_;
  const Voices<VoiceStyle> voices_;
};

class SupertonicSession final : public TtsSession {
 public:
  SupertonicSession(
      const SupertonicModel& model,
      RunnerRef runner,
      const TextNormalizer* normalizer)
      : model_(model), runner_(runner), normalizer_(normalizer) {}

  TtsStatus synthesize(const TtsInput& input, const AudioCallback& on_audio)
      override {
    check_input(input, model_.capabilities());
    if (!on_audio({})) {
      return TtsStatus::kStopped;
    }
    const auto& language = input.language
        ? *input.language
        : model_.voices_.catalog.languages.front();
    const auto chunks =
        model_.processor_.chunks(std::get<std::string>(input.text), language);
    if (chunks.empty()) {
      throw std::invalid_argument(
          "Supertonic text produced no synthesis chunks");
    }
    std::vector<Piece> pieces;
    for (const auto& chunk : chunks) {
      prepare_piece(chunk, input, language, pieces);
    }
    Request request{
        input,
        language,
        voice_.select(model_.voices_, input.voice),
        on_audio,
        NoiseGenerator(input.seed)};
    for (auto& piece : pieces) {
      if (!speak(piece, request)) {
        return TtsStatus::kStopped;
      }
    }
    return TtsStatus::kComplete;
  }

 private:
  struct Piece {
    std::string text;
    ::supertonic::TextBatch batch;
  };

  struct Request {
    const TtsInput& input;
    const std::string& language;
    const VoiceStyle& voice;
    const AudioCallback& on_audio;
    NoiseGenerator noise;
    bool sent_audio = false;
  };

  std::vector<std::string> split_chunk(const std::string& chunk) const {
    auto parts = model_.processor_.sentences(chunk);
    return parts.size() >= 2 ? parts : split_words(chunk);
  }

  void prepare_piece(
      const std::string& chunk,
      const TtsInput& input,
      const std::string& language,
      std::vector<Piece>& out) const {
    auto batch = model_.processor_.tokenize(
        normalize(
            input.normalize_text ? normalizer_ : nullptr, chunk, language),
        language);
    const int64_t t = batch.shape[1];
    if (t <= model_.config_.max_text) {
      out.push_back({chunk, std::move(batch)});
      return;
    }
    const auto parts = split_chunk(chunk);
    if (parts.size() < 2) {
      throw std::invalid_argument(
          "Preprocessed text length " + std::to_string(t) +
          " exceeds max_text_length " +
          std::to_string(model_.config_.max_text));
    }
    const std::span<const std::string> all(parts);
    const size_t middle = parts.size() / 2;
    prepare_piece(join(all.first(middle)), input, language, out);
    prepare_piece(join(all.subspan(middle)), input, language, out);
  }

  void run_stage(
      TtsProfile* profile,
      const char* name,
      const std::vector<TensorArg>& inputs,
      const TensorArg& output) const {
    TtsProfile::Scope scope(profile, name);
    run(runner_, name, inputs, {output});
  }

  bool speak(Piece& piece, Request& request) const {
    const Config& cfg = model_.config_;
    auto& [input, language, voice, on_audio, noise, sent_audio] = request;
    const int64_t t = piece.batch.shape[1];
    const TensorArg ids{ptn::kLong, {1, t}, piece.batch.ids.data()};
    const TensorArg text_mask{ptn::kFloat, {1, 1, t}, piece.batch.mask.data()};
    const TensorArg style_dp{
        ptn::kFloat, kStyleDp, const_cast<float*>(voice.dp.data())};
    const TensorArg style_ttl{
        ptn::kFloat, kStyleTtl, const_cast<float*>(voice.ttl.data())};
    if (!on_audio({})) {
      return false;
    }
    float seconds = 0.0f;
    run_stage(
        input.profile,
        kDuration,
        {ids, style_dp, text_mask},
        {ptn::kFloat, {1}, &seconds});
    if (!on_audio({})) {
      return false;
    }
    seconds /= input.speed.value_or(kDefaultSpeed);
    const double samples =
        std::floor(static_cast<double>(seconds) * cfg.sample_rate);
    if (!(samples >= 1)) {
      throw std::invalid_argument("The predicted speech has no samples");
    }
    const double frames = std::ceil(samples / kHopSize);
    if (frames > cfg.max_latent) {
      return speak_halves(
          piece.text,
          "Predicted speech of " + std::to_string(seconds) +
              " s exceeds max_latent_length " + std::to_string(cfg.max_latent),
          request);
    }
    const auto l = static_cast<int64_t>(frames);

    std::vector<float> embeddings(kTextChannels * t);
    const TensorArg embedding{
        ptn::kFloat, {1, kTextChannels, t}, embeddings.data()};
    run_stage(input.profile, kEncoder, {ids, style_ttl, text_mask}, embedding);
    require_finite(embeddings, kEncoder);

    const std::vector<int64_t> latent_shape{1, kLatentChannels, l};
    std::vector<float> latent(kLatentChannels * l), next(latent.size());
    std::vector<float> latent_mask(l, 1.0f);
    noise.fill(latent.data(), latent.size(), 1.0);
    auto total = static_cast<float>(cfg.flow_steps);
    for (float step = 0; step < total; ++step) {
      if (!on_audio({})) {
        return false;
      }
      run_stage(
          input.profile,
          kVector,
          {{ptn::kFloat, latent_shape, latent.data()},
           embedding,
           style_ttl,
           {ptn::kFloat, {1, 1, l}, latent_mask.data()},
           text_mask,
           {ptn::kFloat, {1}, &step},
           {ptn::kFloat, {1}, &total}},
          {ptn::kFloat, latent_shape, next.data()});
      require_finite(next, kVector);
      latent.swap(next);
    }
    if (!on_audio({})) {
      return false;
    }

    const size_t silence = sent_audio
        ? static_cast<size_t>(kInterChunkSilence * cfg.sample_rate)
        : 0;
    std::vector<float> waveform(silence + l * kHopSize);
    run_stage(
        input.profile,
        kVocoder,
        {{ptn::kFloat, latent_shape, latent.data()}},
        {ptn::kFloat, {1, l * kHopSize}, waveform.data() + silence});
    require_finite(std::span(waveform).subspan(silence), kVocoder);
    sent_audio = true;
    return on_audio(
        std::span(waveform.data(), silence + static_cast<size_t>(samples)));
  }

  bool speak_halves(
      const std::string& chunk,
      const std::string& limit_error,
      Request& request) const {
    const auto parts = split_chunk(chunk);
    if (parts.size() < 2) {
      throw std::invalid_argument(limit_error);
    }
    const std::span<const std::string> all(parts);
    const size_t middle = parts.size() / 2;
    std::vector<Piece> halves;
    prepare_piece(join(all.first(middle)), request.input, request.language, halves);
    prepare_piece(join(all.subspan(middle)), request.input, request.language, halves);
    for (auto& half : halves) {
      if (!speak(half, request)) {
        return false;
      }
    }
    return true;
  }

  const SupertonicModel& model_;
  RunnerRef runner_;
  const TextNormalizer* normalizer_;
  Voices<VoiceStyle>::Cache voice_;
};

std::unique_ptr<TtsSession> SupertonicModel::create_session(
    RunnerRef runner,
    const TextNormalizer* normalizer) const {
  return std::make_unique<SupertonicSession>(*this, runner, normalizer);
}

} // namespace

std::unique_ptr<TtsModel> create_model(
    const AudioModelFiles& files,
    ProgramRef program) {
  return std::make_unique<SupertonicModel>(files, program);
}

} // namespace executorch::extension::audio::supertonic

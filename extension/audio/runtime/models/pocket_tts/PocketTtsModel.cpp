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
#include <complex>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/api/SafeTensors.h>
#include <executorch/extension/audio/runtime/common/ModelIo.h>
#include <executorch/extension/audio/runtime/common/Tensors.h>
#include <executorch/extension/audio/runtime/common/Text.h>
#include <executorch/extension/audio/runtime/models/components/flow_lm/FlowLm.h>
#include <executorch/extension/audio/runtime/models/components/mimi/Mimi.h>
#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsTextNormalizer.h>
#include <executorch/extension/audio/runtime/tts/Voices.h>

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

int64_t read_scalar(const std::string& path, const std::string& key) {
  const auto tensor = ptn::load_safetensor(path, key);
  require(
      tensor.dtype == ptn::kLong && tensor.sizes == std::vector<int64_t>{1} &&
          tensor.data.size() == sizeof(int64_t),
      path + ": " + key + " must be int64[1]");
  int64_t value;
  std::memcpy(&value, tensor.data.data(), sizeof(value));
  return value;
}

// Voice files store keys after interleaved RoPE.
void append_unrotated(
    std::span<const float> keys,
    int64_t position,
    int64_t head_dim,
    std::span<const float> inv_freq,
    std::vector<float>& kv) {
  const int64_t half = head_dim / 2;
  std::vector<std::complex<float>> rotation;
  rotation.reserve(half);
  for (const float freq : inv_freq) {
    rotation.push_back(std::polar(1.0f, -static_cast<float>(position) * freq));
  }
  const auto row = kv.size();
  kv.resize(row + keys.size());
  for (size_t head = 0; head < keys.size(); head += head_dim) {
    for (int64_t i = 0; i < half; ++i) {
      const auto key =
          std::complex(keys[head + 2 * i], keys[head + 2 * i + 1]) *
          rotation[i];
      kv[row + head + i] = key.real();
      kv[row + head + half + i] = key.imag();
    }
  }
}

struct Voice {
  std::vector<float> kv;
  int64_t frames = 0;
};

Voice load_voice_file(
    const std::filesystem::path& file,
    const flow_lm::Config& config,
    int64_t heads,
    std::span<const float> inv_freq) {
  const auto path = file.string();
  const int64_t head_dim = config.dim / heads;
  std::vector<float> kv;
  int64_t voice_frames = 0;
  for (int64_t layer = 0; layer < config.kv_rows / 2; ++layer) {
    const auto prefix =
        "transformer.layers." + std::to_string(layer) + ".self_attn/";
    const auto frames = read_scalar(path, prefix + "offset");
    require(
        frames > 0 && frames < config.max_context &&
            (layer == 0 || frames == voice_frames),
        path + ": " + prefix +
            "offset is out of range or differs between layers");
    require(
        read_scalar(path, prefix + "pad") == 0,
        path + ": " + prefix + "pad must be zero");
    voice_frames = frames;
    const auto cache = ptn::load_safetensor(path, prefix + "cache");
    const auto& shape = cache.sizes;
    require(
        cache.dtype == ptn::kFloat && shape.size() == 5 && shape[0] == 2 &&
            shape[1] == 1 && shape[2] >= frames && shape[3] == heads &&
            shape[4] == head_dim,
        path + ": " + prefix + "cache has invalid shape " +
            shape_string(shape));
    const auto data = to_floats(cache);
    const auto row = kv.size();
    for (int64_t frame = 0; frame < frames; ++frame) {
      append_unrotated(
          std::span(data).subspan(frame * config.dim, config.dim),
          frame,
          head_dim,
          inv_freq,
          kv);
    }
    const auto value_begin = data.begin() + shape[2] * config.dim;
    kv.insert(kv.end(), value_begin, value_begin + frames * config.dim);
    require_finite(
        std::span(kv).subspan(row), path + ": " + prefix + "cache");
  }
  return {std::move(kv), voice_frames};
}

Voices<Voice> load_voices(
    const AudioModelFiles& files,
    ProgramRef program,
    const flow_lm::Config& config) {
  require(
      config.kv_rows > 0,
      "Pocket TTS requires flow_lm_layers and a flow_lm with a kv input");
  const int64_t heads = require_int(program, "flow_lm_heads", 1, config.dim);
  const int64_t head_dim = config.dim / heads;
  require(
      config.dim % heads == 0 && head_dim % 2 == 0,
      "Invalid FlowLM head dimensions");
  const auto max_period = static_cast<float>(
      require_double(program, "flow_lm_max_period", 1.0, 1e9));
  const int64_t half = head_dim / 2;
  std::vector<float> inv_freq;
  inv_freq.reserve(half);
  for (int64_t i = 0; i < half; ++i) {
    inv_freq.push_back(
        1.0f / std::pow(max_period, static_cast<float>(i) / half));
  }
  auto catalog = load_voice_catalog(files);
  require(
      catalog.languages.size() == 1,
      "Pocket TTS requires voices.json with exactly one language");
  return Voices<Voice>(
      std::move(catalog),
      [config, heads, inv_freq = std::move(inv_freq)](
          const std::filesystem::path& path) {
        return load_voice_file(path, config, heads, inv_freq);
      });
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
        voices_(load_voices(files, program, flow_lm_)),
        tokenizer_(load_sentencepiece(files)),
        sentence_ends_(sentence_ends(*tokenizer_)) {}

  TtsCapabilities capabilities() const override {
    return voices_.capabilities(
        {.input = TtsCapabilities::Input::kText, .temperature = true});
  }

  const TextNormalizer* text_normalizer() const override {
    return &normalizer_;
  }

  const Voices<Voice>& voices() const {
    return voices_;
  }
  const flow_lm::Config& flow_lm() const {
    return flow_lm_;
  }
  const mimi::Config& mimi() const {
    return mimi_;
  }

  std::vector<Chunk> chunks(
      const std::string& text,
      const TextNormalizer* normalizer) const {
    const std::string cleaned = normalize(normalizer, text, "");
    if (strip(cleaned).empty()) {
      throw std::invalid_argument("Text is empty");
    }
    const std::vector<int64_t> tokens = encode(*tokenizer_, cleaned);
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

  std::unique_ptr<TtsSession> create_session(
      RunnerRef runner,
      const TextNormalizer* normalizer) const override;

 private:
  flow_lm::Config flow_lm_;
  mimi::Config mimi_;
  Voices<Voice> voices_;
  std::unique_ptr<tokenizers::SPTokenizer> tokenizer_;
  std::vector<int64_t> sentence_ends_;
  PocketTtsTextNormalizer normalizer_;
};

class PocketTtsSession final : public TtsSession {
 public:
  PocketTtsSession(
      const PocketTtsModel& model,
      RunnerRef runner,
      const TextNormalizer* normalizer)
      : model_(model),
        normalizer_(normalizer),
        flow_lm_(runner, model.flow_lm()),
        mimi_(runner, model.mimi()) {}

  TtsStatus synthesize(const TtsInput& input, const AudioCallback& on_audio)
      override {
    check_input(input, model_.capabilities());
    const std::vector<Chunk> chunks = model_.chunks(
        std::get<std::string>(input.text),
        input.normalize_text ? normalizer_ : nullptr);
    NoiseGenerator noise(input.seed);
    const double stddev =
        std::sqrt(input.temperature.value_or(model_.flow_lm().temperature));
    const int64_t voice_end =
        voice_
            .apply(
                model_.voices(),
                input.voice,
                [&](const Voice& voice) { flow_lm_.load_kv(voice.kv); })
            .frames;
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
  const TextNormalizer* normalizer_;
  flow_lm::FlowLm flow_lm_;
  mimi::Decoder mimi_;
  Voices<Voice>::Cache voice_;
};

std::unique_ptr<TtsSession> PocketTtsModel::create_session(
    RunnerRef runner,
    const TextNormalizer* normalizer) const {
  return std::make_unique<PocketTtsSession>(*this, runner, normalizer);
}

} // namespace

// cppcheck-suppress unusedFunction
std::unique_ptr<TtsModel> create_model(
    const AudioModelFiles& files,
    ProgramRef program) {
  return std::make_unique<PocketTtsModel>(files, program);
}

std::vector<std::string> split_sentences(
    std::span<const int64_t> tokens,
    std::span<const int64_t> sentence_ends,
    const std::function<std::string(std::span<const int64_t>)>& decode,
    size_t max_tokens) {
  std::vector<size_t> starts{0};
  bool after_end = false;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const bool is_end =
        std::ranges::find(sentence_ends, tokens[i]) != sentence_ends.end();
    if (after_end && !is_end) {
      starts.push_back(i);
    }
    after_end = is_end;
  }
  starts.push_back(tokens.size());

  std::vector<std::string> sentences;
  for (size_t i = 1; i < starts.size(); ++i) {
    sentences.push_back(
        decode(tokens.subspan(starts[i - 1], starts[i] - starts[i - 1])));
  }
  auto chunks = group_segments(sentences, [&](size_t begin, size_t end) {
    return starts[end] - starts[begin] <= max_tokens;
  });
  std::erase(chunks, "");
  std::ranges::transform(chunks, chunks.begin(), strip);
  return chunks;
}

} // namespace executorch::extension::audio::pocket_tts

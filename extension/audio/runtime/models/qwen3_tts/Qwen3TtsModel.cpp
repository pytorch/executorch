/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/qwen3_tts/Qwen3TtsModel.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <ranges>
#include <stdexcept>
#include <utility>

#include <executorch/extension/audio/runtime/common/ModelIo.h>
#include <executorch/extension/audio/runtime/common/Tensors.h>
#include <executorch/extension/audio/runtime/common/Text.h>
#include <executorch/extension/audio/runtime/tts/Voices.h>
#include <nlohmann/json.hpp>
#include <pytorch/tokenizers/hf_tokenizer.h>

namespace executorch::extension::audio::qwen3_tts {
namespace {

constexpr int64_t kSampleRate = 24000;
constexpr int64_t kFrameSamples = 1920;
constexpr int64_t kGroups = 16;
constexpr int64_t kCodecVocab = 2048;
constexpr int64_t kTalkerVocab = 3072;
constexpr int64_t kTextVocab = 151936;
constexpr int64_t kChunkFrames = 300;
constexpr int64_t kLeftContext = 25;
constexpr std::array<int64_t, 3> kFirstBlockEnds{30, 70, kChunkFrames};
constexpr std::array<int64_t, 1> kSteadyBlockEnds{kChunkFrames};
constexpr int64_t kRoleTokens = 3;
constexpr int64_t kSuffixTokens = 5;
constexpr char kTextEmbed[] = "text_embed";
constexpr char kTalker[] = "talker";
constexpr char kPredictor[] = "predictor";
constexpr char kDecode[] = "decode";
constexpr char kRole[] = "<|im_start|>assistant\n";
constexpr char kSuffix[] = "<|im_end|>\n<|im_start|>assistant\n";

struct Limits {
  int64_t width;
  int64_t context;
  int64_t text;
  int64_t decode;
  int64_t new_tokens;
};

struct Sampling {
  double temperature;
  int64_t top_k;
  double top_p;
};

struct Tokens {
  int64_t text_pad;
  int64_t text_bos;
  int64_t text_eos;
  int64_t codec_pad;
  int64_t codec_bos;
  int64_t codec_eos;
  int64_t think;
  int64_t nothink;
  int64_t think_bos;
  int64_t think_eos;
};

struct Config {
  Tokens tokens;
  Sampling talker;
  Sampling predictor;
  double repetition_penalty;
  std::map<std::string, std::optional<int64_t>> languages;
  std::map<std::string, int64_t> dialects;
};

Limits load_limits(const AudioModelFiles& files, ProgramRef program) {
  require(
      files.contract.sample_rate == kSampleRate, "sample_rate must be 24000");
  require_int(program, "sample_rate", kSampleRate, kSampleRate);
  require_int(program, "frame_samples", kFrameSamples, kFrameSamples);
  require_int(program, "codec_group_count", kGroups, kGroups);
  require_int(program, "codec_vocab_size", kCodecVocab, kCodecVocab);
  require_int(program, "talker_vocab_size", kTalkerVocab, kTalkerVocab);
  require_int(program, "text_vocab_size", kTextVocab, kTextVocab);
  const auto context = require_int(program, "max_context", 11, 65536);
  const Limits limits{
      require_int(program, "talker_width", 1, 2048),
      context,
      require_int(program, "max_text_length", 11, context),
      require_int(
          program,
          "max_codec_frames",
          kChunkFrames + kLeftContext,
          kChunkFrames + kLeftContext),
      require_int(program, "max_new_tokens", 1, 65536)};
  const auto w = limits.width;
  const auto s = limits.text;
  const auto t = limits.decode;
  const TensorSpec text_ids{ptn::kLong, {1, s}, {1, 1}};
  const TensorSpec text_embeds{ptn::kFloat, {1, s, w}, {1, 1, w}};
  const TensorSpec hidden{ptn::kFloat, {1, 1, w}};
  require_signature(program, kTextEmbed, {text_ids}, {text_embeds});
  require_signature(
      program,
      kTalker,
      {text_embeds, {ptn::kLong, {s}, {1}}},
      {hidden, {ptn::kFloat, {1, 1, kTalkerVocab}}});
  require_signature(
      program,
      kPredictor,
      {{ptn::kFloat, {1, 2, w}, {1, 1, w}},
       {ptn::kLong, {2}, {1}},
       {ptn::kLong, {1}}},
      {{ptn::kFloat, {1, 1, kCodecVocab}}});
  require_signature(
      program,
      kDecode,
      {{ptn::kLong, {1, kGroups, t}, {1, kGroups, 1}}},
      {{ptn::kFloat, {1, 1, t * kFrameSamples}, {1, 1, kFrameSamples}}});
  return limits;
}

using Json = nlohmann::json;

int64_t
integer(const Json& object, const std::string& key, int64_t min, int64_t max) {
  const auto& value = object.at(key);
  require(
      value.is_number_integer() && value >= min && value <= max,
      key + " must be an integer in [" + std::to_string(min) + ", " +
          std::to_string(max) + "], got " + value.dump());
  return value.get<int64_t>();
}

double number(const Json& object, const std::string& key, bool allow_zero) {
  const auto& value = object.at(key);
  require(value.is_number(), key + " must be numeric, got " + value.dump());
  const auto result = value.get<double>();
  require(
      std::isfinite(result) && (allow_zero ? result >= 0 : result > 0),
      key + " must be finite and " + (allow_zero ? "nonnegative" : "positive"));
  return result;
}

Sampling load_sampling(
    const Json& generation,
    const std::string& prefix,
    int64_t vocab) {
  const Sampling result{
      number(generation, prefix + "temperature", true),
      integer(generation, prefix + "top_k", 0, vocab),
      number(generation, prefix + "top_p", false)};
  require(result.top_p <= 1, prefix + "top_p must be at most 1");
  return result;
}

Config load_config(const AudioModelFiles& files) {
  const auto path = require_asset(files, "custom_voice.json").string();
  try {
    require(std::filesystem::file_size(path) <= (1 << 20), "exceeds 1 MiB");
    std::ifstream stream(path);
    const auto data = Json::parse(stream);
    const auto& tokens = data.at("tokens");
    const auto& generation = data.at("generation");
    const auto text_id = [&](const char* key) {
      return integer(tokens, key, 0, kTextVocab - 1);
    };
    const auto codec_id = [&](const Json& object, const std::string& key) {
      return integer(object, key, kCodecVocab, kTalkerVocab - 1);
    };
    Config cfg{
        .tokens =
            {text_id("tts_pad_token_id"),
             text_id("tts_bos_token_id"),
             text_id("tts_eos_token_id"),
             codec_id(tokens, "codec_pad_id"),
             codec_id(tokens, "codec_bos_id"),
             codec_id(tokens, "codec_eos_token_id"),
             codec_id(tokens, "codec_think_id"),
             codec_id(tokens, "codec_nothink_id"),
             codec_id(tokens, "codec_think_bos_id"),
             codec_id(tokens, "codec_think_eos_id")},
        .talker = load_sampling(generation, "", kTalkerVocab),
        .predictor = load_sampling(generation, "subtalker_", kCodecVocab),
        .repetition_penalty = number(generation, "repetition_penalty", false),
        .languages = {},
        .dialects = {}};
    const auto& languages = data.at("languages");
    const auto& dialects = data.at("dialects");
    require(
        languages.is_object() && dialects.is_object(),
        "languages and dialects must be objects");
    require(
        languages.contains("und") && languages.at("und").is_null(),
        "languages.und must be null (Auto)");
    for (const auto& [key, value] : languages.items()) {
      cfg.languages.emplace(
          key,
          key == "und" ? std::nullopt
                       : std::optional<int64_t>(codec_id(languages, key)));
    }
    for (const auto& [key, value] : dialects.items()) {
      cfg.dialects.emplace(key, codec_id(dialects, key));
    }
    return cfg;
  } catch (const std::exception& error) {
    throw std::runtime_error(path + ": " + error.what());
  }
}

VoiceCatalog load_catalog(const AudioModelFiles& files, const Config& config) {
  auto catalog = load_voice_catalog(files);
  require(
      !catalog.languages.empty(), "voices.json must list a default language");
  require(
      std::ranges::is_permutation(
          catalog.languages, std::views::keys(config.languages)),
      "voices.json languages must match custom_voice.json languages");
  for (const auto& [voice, _] : config.dialects) {
    require(
        catalog.files.contains(voice),
        "custom_voice.json dialects names an unknown voice: " + voice);
  }
  return catalog;
}

void add(std::span<float> dest, std::span<const float> src) {
  std::transform(
      dest.begin(), dest.end(), src.begin(), dest.begin(), std::plus<>{});
}

struct Candidate {
  int64_t id;
  double score;
};

int64_t select_token(
    std::span<const float> logits,
    const Sampling& settings,
    std::mt19937_64& random,
    std::optional<int64_t> eos = std::nullopt) {
  const auto better = [](const Candidate& a, const Candidate& b) {
    return a.score == b.score ? a.id < b.id : a.score > b.score;
  };
  const bool greedy = settings.temperature == 0;
  constexpr double negative_infinity = -std::numeric_limits<double>::infinity();
  Candidate best{-1, negative_infinity};
  std::vector<Candidate> choices;
  if (!greedy) {
    choices.reserve(logits.size());
  }
  for (int64_t id = 0; id < std::ssize(logits); ++id) {
    if (id >= kCodecVocab && id != eos) {
      continue;
    }
    const float score = logits[id];
    if (score == negative_infinity) {
      continue;
    }
    if (!std::isfinite(score)) {
      throw std::runtime_error("Qwen3-TTS logits contain NaN or +infinity");
    }
    const Candidate candidate{id, score};
    if (better(candidate, best)) {
      best = candidate;
    }
    if (!greedy) {
      choices.push_back(candidate);
    }
  }
  require(best.id >= 0, "Qwen3-TTS found no selectable token");
  if (greedy) {
    return best.id;
  }
  const double max_score = best.score;
  if (settings.top_k > 0 && std::ssize(choices) > settings.top_k) {
    std::nth_element(
        choices.begin(),
        choices.begin() + settings.top_k - 1,
        choices.end(),
        better);
    const double threshold = choices[settings.top_k - 1].score;
    std::erase_if(
        choices, [=](const Candidate& c) { return c.score < threshold; });
  }
  std::sort(choices.begin(), choices.end(), better);
  double total = 0;
  for (auto& choice : choices) {
    total += std::exp((choice.score - max_score) / settings.temperature);
    choice.score = total;
  }
  const double cutoff = total * settings.top_p;
  const auto last = std::lower_bound(
      choices.begin(),
      choices.end(),
      cutoff,
      [](const Candidate& candidate, double value) {
        return candidate.score < value;
      });
  const double unit = static_cast<double>(random() >> 11) * 0x1p-53;
  const double draw = unit * last->score;
  const auto selected = std::upper_bound(
      choices.begin(),
      last + 1,
      draw,
      [](double value, const Candidate& candidate) {
        return value < candidate.score;
      });
  return selected == last + 1 ? last->id : selected->id;
}

class Qwen3TtsSession;

class Qwen3TtsModel final : public TtsModel {
 public:
  Qwen3TtsModel(const AudioModelFiles& files, ProgramRef program)
      : limits_(load_limits(files, program)),
        config_(load_config(files)),
        voices_(
            load_catalog(files, config_),
            [width = limits_.width](const std::filesystem::path& path) {
              return load_f32_tensor(path, "speaker_embedding", {width});
            }) {
    const auto tokenizer_path = require_asset(files, "tokenizer.json").string();
    require(
        tokenizer_.load(tokenizer_path) == tokenizers::Error::Ok,
        "Could not load " + tokenizer_path);
    require(
        tokenize(kRole).size() == kRoleTokens &&
            tokenize(kSuffix).size() == kSuffixTokens,
        tokenizer_path + ": unexpected Qwen3-TTS chat wrapper tokens");
    const auto codec = require_asset(files, "codec_embeddings.safetensors");
    const auto w = limits_.width;
    primary_ = load_f32_tensor(codec, "primary", {kTalkerVocab, w});
    additional_ =
        load_f32_tensor(codec, "additional", {kGroups - 1, kCodecVocab, w});
  }

  TtsCapabilities capabilities() const override {
    return voices_.capabilities({.temperature = true});
  }

  std::unique_ptr<TtsSession> create_session(
      RunnerRef runner,
      const TextNormalizer* normalizer) const override;

 private:
  friend class Qwen3TtsSession;

  std::vector<int64_t> tokenize(const std::string& text) const {
    const auto ids = tokenizer_.encode(text, /*bos=*/0, /*eos=*/0);
    require(ids.ok(), "tokenizer.json could not encode Qwen3-TTS text");
    require(
        std::ranges::all_of(*ids, [](uint64_t id) { return id < kTextVocab; }),
        "tokenizer.json returned a token outside the Qwen3-TTS text vocabulary");
    return {ids->begin(), ids->end()};
  }

  std::span<const float> codec_embedding(int64_t group, int64_t id) const {
    const auto w = limits_.width;
    if (group == 0) {
      return std::span(primary_).subspan(id * w, w);
    }
    return std::span(additional_)
        .subspan(((group - 1) * kCodecVocab + id) * w, w);
  }

  const Limits limits_;
  const Config config_;
  const Voices<std::vector<float>> voices_;
  tokenizers::HFTokenizer tokenizer_;
  std::vector<float> primary_;
  std::vector<float> additional_;
};

using Frame = std::array<int64_t, kGroups>;

class Qwen3TtsSession final : public TtsSession {
 public:
  Qwen3TtsSession(
      const Qwen3TtsModel& model,
      RunnerRef runner,
      const TextNormalizer* normalizer)
      : model_(model), runner_(runner), normalizer_(normalizer) {}

  TtsStatus synthesize(const TtsInput& input, const AudioCallback& on_audio)
      override;

 private:
  struct Prompt {
    std::vector<int64_t> text_ids;
    std::vector<int64_t> tags;
    int64_t length;
  };

  Prompt prepare(const TtsInput& input, const std::string& voice) const;
  std::vector<float> embed_text(std::span<int64_t> ids, TtsProfile* profile)
      const;
  std::vector<float> pack_prompt(
      const Prompt& prompt,
      std::span<const float> projected,
      std::span<const float> speaker) const;
  void talker(
      std::span<float> embeds,
      std::span<int64_t> positions,
      std::span<float> hidden,
      std::span<float> logits,
      TtsProfile* profile) const;
  bool predict(
      Frame& frame,
      std::span<const float> hidden,
      std::span<float> next_embed,
      const Sampling& sampling,
      std::mt19937_64& random,
      TtsProfile* profile,
      const AudioCallback& on_audio) const;
  bool decode(
      std::span<const Frame> frames,
      int64_t context,
      TtsProfile* profile,
      const AudioCallback& on_audio) const;

  const Qwen3TtsModel& model_;
  RunnerRef runner_;
  const TextNormalizer* normalizer_;
  Voices<std::vector<float>>::Cache voice_;
};

Qwen3TtsSession::Prompt Qwen3TtsSession::prepare(
    const TtsInput& input,
    const std::string& voice) const {
  const auto& language = input.language
      ? *input.language
      : model_.voices_.catalog.languages.front();
  const auto& cfg = model_.config_;
  auto language_id = cfg.languages.at(language);
  if (language == "und" || language == "zh") {
    const auto dialect = cfg.dialects.find(voice);
    if (dialect != cfg.dialects.end()) {
      language_id = dialect->second;
    }
  }
  std::vector<int64_t> tags{
      language_id ? cfg.tokens.think : cfg.tokens.nothink,
      cfg.tokens.think_bos};
  if (language_id) {
    tags.push_back(*language_id);
  }
  tags.push_back(cfg.tokens.think_eos);
  const auto text = normalize(
      input.normalize_text ? normalizer_ : nullptr,
      std::get<std::string>(input.text),
      language);
  if (strip(text).empty()) {
    throw std::invalid_argument("Text is empty");
  }
  auto ids = model_.tokenize(kRole + text + kSuffix);
  if (ids.size() <= kRoleTokens + kSuffixTokens) {
    throw std::invalid_argument("Qwen3-TTS text produced no content tokens");
  }
  ids.resize(ids.size() - kSuffixTokens);
  const int64_t length = std::ssize(ids) + std::ssize(tags) + 4;
  if (length > model_.limits_.text) {
    throw std::invalid_argument(
        "Qwen3-TTS packed prompt length " + std::to_string(length) +
        " exceeds max_text_length " + std::to_string(model_.limits_.text));
  }
  return {std::move(ids), std::move(tags), length};
}

std::vector<float> Qwen3TtsSession::embed_text(
    std::span<int64_t> ids,
    TtsProfile* profile) const {
  const auto s = std::ssize(ids);
  const auto w = model_.limits_.width;
  std::vector<float> projected(s * w);
  TtsProfile::Scope timing(profile, kTextEmbed);
  run(runner_,
      kTextEmbed,
      {{ptn::kLong, {1, s}, ids.data()}},
      {{ptn::kFloat, {1, s, w}, projected.data()}});
  return projected;
}

std::vector<float> Qwen3TtsSession::pack_prompt(
    const Prompt& prompt,
    std::span<const float> projected,
    std::span<const float> speaker) const {
  const auto w = model_.limits_.width;
  const auto& ids = model_.config_.tokens;
  const auto pad = projected.subspan(0, w);
  const auto bos = projected.subspan(w, w);
  const auto eos = projected.subspan(2 * w, w);
  const auto text = projected.subspan(3 * w);
  std::vector<float> packed;
  packed.reserve(prompt.length * w);
  const auto append = [&](std::span<const float> a, std::span<const float> b) {
    packed.insert(packed.end(), a.begin(), a.end());
    add(std::span(packed).last(w), b);
  };
  packed.insert(packed.end(), text.begin(), text.begin() + kRoleTokens * w);
  for (const auto id : prompt.tags) {
    append(pad, model_.codec_embedding(0, id));
  }
  append(pad, speaker);
  const auto codec_pad = model_.codec_embedding(0, ids.codec_pad);
  append(bos, codec_pad);
  for (int64_t pos = kRoleTokens; pos < std::ssize(prompt.text_ids); ++pos) {
    append(text.subspan(pos * w, w), codec_pad);
  }
  append(eos, codec_pad);
  append(pad, model_.codec_embedding(0, ids.codec_bos));
  return packed;
}

void Qwen3TtsSession::talker(
    std::span<float> embeds,
    std::span<int64_t> positions,
    std::span<float> hidden,
    std::span<float> logits,
    TtsProfile* profile) const {
  const auto s = std::ssize(positions);
  const auto w = model_.limits_.width;
  TtsProfile::Scope timing(profile, kTalker);
  run(runner_,
      kTalker,
      {{ptn::kFloat, {1, s, w}, embeds.data()},
       {ptn::kLong, {s}, positions.data()}},
      {{ptn::kFloat, {1, 1, w}, hidden.data()},
       {ptn::kFloat, {1, 1, kTalkerVocab}, logits.data()}});
}

bool Qwen3TtsSession::predict(
    Frame& frame,
    std::span<const float> hidden,
    std::span<float> next_embed,
    const Sampling& sampling,
    std::mt19937_64& random,
    TtsProfile* profile,
    const AudioCallback& on_audio) const {
  const auto w = model_.limits_.width;
  const auto primary = model_.codec_embedding(0, frame[0]);
  std::vector<float> embeds(2 * w);
  std::copy(hidden.begin(), hidden.end(), embeds.begin());
  std::copy(primary.begin(), primary.end(), embeds.begin() + w);
  std::copy(primary.begin(), primary.end(), next_embed.begin());
  std::array<float, kCodecVocab> logits;
  for (int64_t head = 0; head < kGroups - 1; ++head) {
    if (!on_audio({})) {
      return false;
    }
    const int64_t s = head == 0 ? 2 : 1;
    std::array<int64_t, 2> positions{head == 0 ? 0 : head + 1, 1};
    {
      TtsProfile::Scope timing(profile, kPredictor);
      run(runner_,
          kPredictor,
          {{ptn::kFloat, {1, s, w}, embeds.data()},
           {ptn::kLong, {s}, positions.data()},
           {ptn::kLong, {1}, &head}},
          {{ptn::kFloat, {1, 1, kCodecVocab}, logits.data()}});
    }
    const auto code = select_token(logits, sampling, random);
    frame[head + 1] = code;
    const auto group = model_.codec_embedding(head + 1, code);
    add(next_embed, group);
    std::copy(group.begin(), group.end(), embeds.begin());
  }
  return true;
}

bool Qwen3TtsSession::decode(
    std::span<const Frame> frames,
    int64_t context,
    TtsProfile* profile,
    const AudioCallback& on_audio) const {
  if (!on_audio({})) {
    return false;
  }
  const int64_t t = std::ssize(frames);
  std::vector<int64_t> codes(kGroups * t);
  for (int64_t group = 0; group < kGroups; ++group) {
    for (int64_t pos = 0; pos < t; ++pos) {
      codes[group * t + pos] = frames[pos][group];
    }
  }
  std::vector<float> pcm(t * kFrameSamples);
  {
    TtsProfile::Scope timing(profile, kDecode);
    run(runner_,
        kDecode,
        {{ptn::kLong, {1, kGroups, t}, codes.data()}},
        {{ptn::kFloat, {1, 1, t * kFrameSamples}, pcm.data()}});
  }
  const auto output = std::span(pcm).subspan(context * kFrameSamples);
  require_finite(output, "decode PCM");
  return on_audio(output);
}

TtsStatus Qwen3TtsSession::synthesize(
    const TtsInput& input,
    const AudioCallback& on_audio) {
  check_input(input, model_.capabilities());
  if (!on_audio({})) {
    return TtsStatus::kStopped;
  }
  const auto& voice = model_.voices_.catalog.resolve(input.voice);
  const auto prompt = prepare(input, voice);
  const auto& speaker = voice_.select(model_.voices_, input.voice);
  const auto& cfg = model_.config_;
  const auto& limits = model_.limits_;
  const auto w = limits.width;
  std::vector<int64_t> embed_ids{
      cfg.tokens.text_pad, cfg.tokens.text_bos, cfg.tokens.text_eos};
  embed_ids.insert(
      embed_ids.end(), prompt.text_ids.begin(), prompt.text_ids.end());
  if (!on_audio({})) {
    return TtsStatus::kStopped;
  }
  const auto projected = embed_text(embed_ids, input.profile);
  const auto pad = std::span(projected).first(w);
  auto embeds = pack_prompt(prompt, projected, speaker);
  std::vector<int64_t> positions(prompt.length);
  std::iota(positions.begin(), positions.end(), 0);
  std::vector<float> hidden(w), next_embed(w);
  std::array<float, kTalkerVocab> logits;
  if (!on_audio({})) {
    return TtsStatus::kStopped;
  }
  talker(embeds, positions, hidden, logits, input.profile);

  std::mt19937_64 random(input.seed);
  Sampling outer = cfg.talker, inner = cfg.predictor;
  if (input.temperature) {
    outer.temperature = inner.temperature = *input.temperature;
  }
  std::array<bool, kCodecVocab> seen{};
  std::vector<Frame> frames;
  frames.reserve(limits.decode);
  int64_t context = 0;
  int64_t emitted = 0;
  size_t next_chunk = 0;
  std::span<const int64_t> chunk_ends = kFirstBlockEnds;
  int64_t position = prompt.length;
  TtsStatus status = TtsStatus::kTruncated;
  for (int64_t token = 0; token < limits.new_tokens; ++token) {
    if (!on_audio({})) {
      return TtsStatus::kStopped;
    }
    for (int64_t id = 0; id < kCodecVocab; ++id) {
      if (seen[id]) {
        logits[id] = logits[id] < 0 ? logits[id] * cfg.repetition_penalty
                                    : logits[id] / cfg.repetition_penalty;
      }
    }
    const auto eos = token >= 2 ? std::optional<int64_t>(cfg.tokens.codec_eos)
                                : std::nullopt;
    const auto code = select_token(logits, outer, random, eos);
    if (code == eos) {
      status = TtsStatus::kComplete;
      break;
    }
    // The final selection has no following talker step and produces no frame.
    if (token + 1 == limits.new_tokens || position == limits.context) {
      break;
    }
    Frame frame{};
    frame[0] = code;
    seen[code] = true;
    if (!predict(
            frame,
            hidden,
            next_embed,
            inner,
            random,
            input.profile,
            on_audio)) {
      return TtsStatus::kStopped;
    }
    add(next_embed, pad);
    if (!on_audio({})) {
      return TtsStatus::kStopped;
    }
    talker(next_embed, {&position, 1}, hidden, logits, input.profile);
    ++position;
    frames.push_back(frame);
    if (std::ssize(frames) == context + chunk_ends[next_chunk]) {
      if (!decode(frames, emitted, input.profile, on_audio)) {
        return TtsStatus::kStopped;
      }
      emitted = std::ssize(frames);
      if (++next_chunk == chunk_ends.size()) {
        frames.erase(frames.begin(), frames.end() - kLeftContext);
        context = emitted = kLeftContext;
        chunk_ends = kSteadyBlockEnds;
        next_chunk = 0;
      }
    }
  }
  if (std::ssize(frames) > emitted &&
      !decode(frames, emitted, input.profile, on_audio)) {
    return TtsStatus::kStopped;
  }
  return status;
}

std::unique_ptr<TtsSession> Qwen3TtsModel::create_session(
    RunnerRef runner,
    const TextNormalizer* normalizer) const {
  return std::make_unique<Qwen3TtsSession>(*this, runner, normalizer);
}

} // namespace

std::unique_ptr<TtsModel> create_model(
    const AudioModelFiles& files,
    ProgramRef program) {
  return std::make_unique<Qwen3TtsModel>(files, program);
}

} // namespace executorch::extension::audio::qwen3_tts

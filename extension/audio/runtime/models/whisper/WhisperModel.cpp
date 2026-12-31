/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/whisper/WhisperModel.h>

#include <executorch/extension/audio/runtime/asr/AsrGeneration.h>
#include <executorch/extension/audio/runtime/common/ModelIo.h>
#include <executorch/extension/audio/runtime/common/Text.h>
#include <nlohmann/json.hpp>
#include <pytorch/tokenizers/hf_tokenizer.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>

namespace executorch::extension::audio::whisper {
namespace {

struct Generation {
  std::vector<int64_t> prefix;
  std::map<std::string, int64_t> languages;
  bool detect_language = false;
  AsrGeneration tokens;
  int64_t no_timestamps = -1;
};

Generation load_generation(
    const std::filesystem::path& path,
    int64_t vocab_size,
    size_t context_length) {
  const auto config = nlohmann::json::parse(std::ifstream(path));
  require_greedy_generation_config(config);
  Generation gen;
  const auto& prefix = config.at("prefix");
  require(
      prefix.is_array() && !prefix.empty() && prefix.size() < context_length,
      "generation_config.json prefix must have 1 to " +
          std::to_string(context_length - 1) + " tokens");
  for (size_t i = 0; i < prefix.size(); ++i) {
    if (prefix[i].is_null()) {
      require(
          i == 1,
          "generation_config.json prefix can be null only at position 1");
      gen.detect_language = true;
      gen.prefix.push_back(-1);
    } else {
      gen.prefix.push_back(parse_token_id("prefix", prefix[i], vocab_size));
    }
  }
  if (const auto it = config.find("languages");
      it != config.end() && !it->is_null()) {
    require(
        it->is_object(), "generation_config.json languages must be an object");
    for (const auto& [tag, value] : it->items()) {
      gen.languages[tag] = parse_token_id("languages", value, vocab_size);
    }
  }
  require(
      gen.languages.empty() || gen.prefix.size() > 1,
      "generation_config.json prefix must have a language slot");
  require(
      !gen.detect_language || !gen.languages.empty(),
      "generation_config.json languages must map languages to token IDs to "
      "detect the language");
  gen.tokens = parse_asr_generation(config, vocab_size);
  if (const auto it = config.find("no_timestamps_token_id");
      it != config.end() && !it->is_null()) {
    gen.no_timestamps =
        parse_token_id("no_timestamps_token_id", *it, vocab_size);
  }
  return gen;
}

class WhisperModel;

class WhisperSession final : public AsrSession {
 public:
  WhisperSession(const WhisperModel& model, RunnerRef runner)
      : model_(model), runner_(runner) {}

  AsrResult transcribe(const AsrInput& input) override;

 private:
  void encode(std::span<const float> mel);
  std::vector<float> decode(std::span<const int64_t> tokens, size_t position);

  const WhisperModel& model_;
  RunnerRef runner_;
};

class WhisperModel final : public AsrModel {
 public:
  WhisperModel(const AudioModelFiles& dir, ProgramRef program) {
    require_int(program, "sample_rate", 16000, 16000);
    if (dir.format == AudioModelFiles::Format::kPte) {
      require_int(program, "methods_share_state", 1, 1);
    }
    require_method(program, "encoder");
    const auto encoder = *program.signature("encoder");
    require(
        encoder.inputs.size() == 1 && encoder.outputs.size() == 1,
        "encoder must map one mel window to one hidden sequence, got " +
            std::to_string(encoder.inputs.size()) + " inputs and " +
            std::to_string(encoder.outputs.size()) + " outputs");
    mel = encoder.inputs[0].sizes;
    hidden = encoder.outputs[0].sizes;
    const auto valid_window = [](const std::vector<int64_t>& shape) {
      return shape.size() == 3 && shape[0] == 1 && shape[1] > 0 && shape[2] > 0;
    };
    require(
        valid_window(mel) && valid_window(hidden),
        "encoder must map [1, bins, frames] to [1, frames, width], got " +
            shape_string(mel) + " to " + shape_string(hidden));
    require_signature(
        program, "encoder", {{ptn::kFloat, mel}}, {{ptn::kFloat, hidden}});
    require_signature(program, "cross_kv", {{ptn::kFloat, hidden}}, {});

    require_method(program, "decoder");
    const auto decoder = *program.signature("decoder");
    require(
        decoder.outputs.size() == 1,
        "decoder must return one logits tensor, got " +
            std::to_string(decoder.outputs.size()) + " outputs");
    const auto& logits = decoder.outputs[0].sizes;
    require(
        valid_window(logits),
        "decoder must return logits shaped [1, tokens, vocabulary], got " +
            shape_string(logits));
    capacity = logits[1];
    vocab = logits[2];
    require_signature(
        program,
        "decoder",
        {{ptn::kLong, {1, capacity}, {1, 1}}, {ptn::kLong, {capacity}, {1}}},
        {{ptn::kFloat, logits, {1, 1, vocab}}});

    const auto config_path = require_asset(dir, "generation_config.json");
    try {
      generation = load_generation(config_path, vocab, capacity);
    } catch (const nlohmann::json::exception& e) {
      throw std::runtime_error(
          std::string("generation_config.json: ") + e.what());
    }
    const auto path = require_asset(dir, "tokenizer.json");
    require(
        tokenizer.load(path.string()) == tokenizers::Error::Ok,
        "Could not load tokenizer.json");
  }

  AsrCapabilities capabilities() const override {
    AsrCapabilities result{
        .mel_bins = mel[1],
        .min_frames = mel[2],
        .max_frames = mel[2],
        .decoder_prefix = true,
        .detects_language = generation.detect_language};
    for (const auto& [tag, id] : generation.languages) {
      auto& tags = result.languages;
      tags.insert(id == generation.prefix[1] ? tags.begin() : tags.end(), tag);
    }
    return result;
  }

  std::unique_ptr<AsrSession> create_session(RunnerRef runner) const override {
    return std::make_unique<WhisperSession>(*this, runner);
  }

  std::vector<int64_t> mel;
  std::vector<int64_t> hidden;
  int64_t capacity;
  int64_t vocab;
  Generation generation;
  tokenizers::HFTokenizer tokenizer;
};

void WhisperSession::encode(std::span<const float> mel) {
  std::vector<float> hidden(model_.hidden[1] * model_.hidden[2]);
  TensorArg states{ptn::kFloat, model_.hidden, hidden.data()};
  runner_.run(
      "encoder",
      {{ptn::kFloat, model_.mel, const_cast<float*>(mel.data())}},
      {states});
  runner_.run("cross_kv", {states}, {});
}

std::vector<float> WhisperSession::decode(
    std::span<const int64_t> tokens,
    size_t position) {
  const int64_t count = static_cast<int64_t>(tokens.size());
  std::vector<int64_t> positions(tokens.size());
  std::iota(positions.begin(), positions.end(), static_cast<int64_t>(position));
  std::vector<float> logits(count * model_.vocab);
  runner_.run(
      "decoder",
      {{ptn::kLong, {1, count}, const_cast<int64_t*>(tokens.data())},
       {ptn::kLong, {count}, positions.data()}},
      {{ptn::kFloat, {1, count, model_.vocab}, logits.data()}});
  return logits;
}

AsrResult WhisperSession::transcribe(const AsrInput& input) {
  check_input(input, model_.capabilities());
  const Generation& gen = model_.generation;
  const auto prefix = input.decoder_prefix.empty()
      ? std::span<const int64_t>(gen.prefix)
      : input.decoder_prefix;
  std::vector<int64_t> ids(prefix.begin(), prefix.end());
  const size_t capacity = model_.capacity;
  if (ids.size() >= capacity) {
    throw std::invalid_argument(
        "The decoder prefix has " + std::to_string(ids.size()) +
        " tokens and leaves no room in the context of " +
        std::to_string(capacity));
  }
  for (int64_t id : input.decoder_prefix) {
    if (id < 0 || id >= model_.vocab) {
      throw std::invalid_argument(
          "Decoder prefix token outside the vocabulary: " + std::to_string(id));
    }
  }
  encode(input.mel);
  if (input.language) {
    ids[1] = gen.languages.at(*input.language);
  } else if (input.decoder_prefix.empty() && gen.detect_language) {
    const auto logits = decode(std::span(ids).first(1), 0);
    ids[1] =
        std::ranges::max_element(gen.languages, {}, [&](const auto& entry) {
          return logits[entry.second];
        })->second;
  }
  const size_t limit = decode_limit(ids.size(), capacity, input.max_new_tokens);
  size_t position = 0;
  while (ids.size() < limit) {
    auto logits = decode(std::span(ids).subspan(position), position);
    const int64_t next = pick_greedy_token(
        std::span(logits).last(model_.vocab),
        gen.tokens,
        /*first_step=*/ids.size() == prefix.size());
    position = ids.size();
    ids.push_back(next);
    if (is_eos_token(gen.tokens, next)) {
      break;
    }
  }

  std::vector<uint64_t> words;
  for (int64_t id : std::span(ids).subspan(prefix.size())) {
    if ((gen.no_timestamps < 0 || id <= gen.no_timestamps) &&
        !is_eos_token(gen.tokens, id)) {
      words.push_back(id);
    }
  }
  auto text = model_.tokenizer.decode(words, /*skip_special_tokens=*/true);
  require(text.ok(), "The tokenizer could not decode the generated IDs");
  const bool complete =
      ids.size() > prefix.size() && is_eos_token(gen.tokens, ids.back());
  return {
      strip(text.get()),
      std::move(ids),
      complete ? AsrStatus::kComplete : AsrStatus::kTruncated};
}

} // namespace

std::unique_ptr<AsrModel> create_model(
    const AudioModelFiles& model_dir,
    ProgramRef program) {
  return std::make_unique<WhisperModel>(model_dir, program);
}

} // namespace executorch::extension::audio::whisper

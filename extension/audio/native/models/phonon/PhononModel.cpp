// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/models/phonon/PhononModel.h>

#include <cmath>
#include <optional>
#include <span>
#include <stdexcept>

#include <executorch/backends/native/runtime/api/SafeTensors.h>
#include <executorch/extension/audio/native/common/ModelIo.h>
#include <executorch/extension/audio/native/common/Tensors.h>
#include <executorch/extension/audio/native/common/Text.h>
#include <executorch/extension/audio/native/models/components/flow_lm/FlowLm.h>
#include <executorch/extension/audio/native/models/components/mimi/Mimi.h>

namespace executorch::extension::audio::phonon {
namespace {

// The sentence chunk size of the official Phonon runtime, xn-ptts.
constexpr size_t kMaxChunkTokens = 50;

using audio::join;

std::string join(const std::string& a, const std::string& b) {
  return a.empty() ? b : b.empty() ? a : a + " " + b;
}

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
  sentences.push_back(text.substr(start));
  return sentences;
}

std::vector<std::string> split_long_sentence(
    const std::string& sentence,
    const std::function<size_t(const std::string&)>& count_tokens,
    size_t max_tokens) {
  std::vector<std::string> pieces;
  std::string piece;
  for (const auto& word : split_words(sentence)) {
    std::string candidate = join(piece, word);
    if (!piece.empty() && count_tokens(candidate) > max_tokens) {
      pieces.push_back(piece);
      candidate = word;
    }
    piece = std::move(candidate);
  }
  pieces.push_back(piece);
  return pieces;
}

int64_t frame_budget(size_t num_tokens, double frame_rate) {
  return static_cast<int64_t>(
      std::ceil((static_cast<double>(num_tokens) / 3.0 + 2.0) * frame_rate));
}

// Speaker latents, time-major [frames, dim].
struct Voice {
  std::vector<float> latents;
  int64_t frames = 0;
};

// speaker_wavs [1, dim, frames] of a voice file, at most max_prefill frames.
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
  // `ptn_model` is the package of a ptn model, which creates sessions on an
  // engine; a program on another runtime needs none.
  PhononModel(
      const AudioModelFiles& files,
      ProgramRef program,
      std::optional<ptn::Model> ptn_model)
      : ptn_model_(std::move(ptn_model)),
        flow_lm_(flow_lm::Config::load(program)),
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

  std::unique_ptr<TtsSession> create_session(
      ptn::EngineHost& host) const override;

  std::unique_ptr<TtsSession> create_program_session(
      Program& program) const override;

  const flow_lm::Config& flow_lm() const {
    return flow_lm_;
  }
  const mimi::Config& mimi() const {
    return mimi_;
  }
  const Voice& voice() const {
    return voice_;
  }

  std::vector<Chunk> chunks(const std::string& text) const {
    const auto count_tokens = [this](const std::string& sentence) {
      return encode(*tokenizer_, sentence).size();
    };
    std::vector<Chunk> chunks;
    for (const std::string& chunk : split_sentences(
             prepare_text(text).first, count_tokens, kMaxChunkTokens)) {
      const auto [prepared, frames_after_eos] = prepare_text(chunk);
      std::vector<int64_t> tokens = encode(*tokenizer_, prepared);
      const int64_t max_frames = frame_budget(tokens.size(), mimi_.frame_rate);
      chunks.push_back({std::move(tokens), {frames_after_eos, max_frames}});
    }
    return chunks;
  }

 private:
  std::optional<ptn::Model> ptn_model_;
  flow_lm::Config flow_lm_;
  mimi::Config mimi_;
  std::unique_ptr<tokenizers::SPTokenizer> tokenizer_;
  Voice voice_;
};

class PhononSession final : public TtsSession {
 public:
  // `owned` is the session `runner` runs on, if the session owns it.
  PhononSession(
      const PhononModel& model,
      RunnerRef runner,
      std::unique_ptr<ptn::Session> owned = nullptr)
      : model_(model),
        owned_(std::move(owned)),
        runner_(runner),
        flow_lm_(runner_, model.flow_lm()),
        mimi_(runner_, model.mimi()) {}

  TtsStatus synthesize(const TtsInput& input, const AudioCallback& on_audio)
      override {
    check_input(input, model_.capabilities());
    NoiseGenerator noise(input.seed);
    const double stddev =
        std::sqrt(input.temperature.value_or(model_.flow_lm().temperature));
    const int64_t voice_end = flow_lm_.prefill(embed_voice(), 0);
    mimi_.reset();
    TtsStatus status = TtsStatus::kComplete;
    for (const Chunk& chunk :
         model_.chunks(std::get<std::string>(input.text))) {
      const int64_t pos = flow_lm_.prefill_text(chunk.tokens, voice_end);
      const flow_lm::Stop stop = flow_lm_.generate(
          pos, chunk.limits, noise, stddev, [&](std::span<const float> latent) {
            return on_audio(mimi_.decode(latent));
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
  std::unique_ptr<ptn::Session> owned_;
  RunnerRef runner_;
  flow_lm::FlowLm flow_lm_;
  mimi::Decoder mimi_;
};

std::unique_ptr<TtsSession> PhononModel::create_session(
    ptn::EngineHost& host) const {
  if (!ptn_model_) {
    throw std::invalid_argument("This Phonon runs on a program, not an engine");
  }
  auto session =
      std::make_unique<ptn::Session>(ptn_model_->create_session(host));
  const RunnerRef runner(*session);
  return std::make_unique<PhononSession>(*this, runner, std::move(session));
}

std::unique_ptr<TtsSession> PhononModel::create_program_session(
    Program& program) const {
  return std::make_unique<PhononSession>(*this, program);
}

} // namespace

std::unique_ptr<TtsModel> create_model(const AudioModelDir& model_dir) {
  return std::make_unique<PhononModel>(
      model_dir, model_dir.model, model_dir.model);
}

std::unique_ptr<TtsModel> create_program_model(
    const AudioModelFiles& files,
    const Program& program) {
  return std::make_unique<PhononModel>(files, program, std::nullopt);
}

std::pair<std::string, int> prepare_text(const std::string& text) {
  const auto words = split_words(text);
  std::string out = join(words);
  if (out.empty()) {
    return {out, 3};
  }
  const int frames_after_eos = words.size() <= 4 ? 3 : 1;
  if (out[0] >= 'a' && out[0] <= 'z') {
    out[0] = static_cast<char>(out[0] - 'a' + 'A');
  }
  if (is_ascii_alnum(out.back())) {
    out += '.';
  }
  return {out, frames_after_eos};
}

std::vector<std::string> split_sentences(
    const std::string& text,
    const std::function<size_t(const std::string&)>& count_tokens,
    size_t max_tokens) {
  std::vector<std::string> chunks;
  std::string current;
  for (const auto& sentence : split_at_sentence_ends(join(split_words(text)))) {
    std::vector<std::string> pieces{sentence};
    if (count_tokens(sentence) > max_tokens) {
      pieces = split_long_sentence(sentence, count_tokens, max_tokens);
    }
    for (const auto& piece : pieces) {
      std::string candidate = join(current, piece);
      if (!current.empty() && count_tokens(candidate) > max_tokens) {
        chunks.push_back(current);
        candidate = piece;
      }
      current = std::move(candidate);
    }
  }
  if (!current.empty()) {
    chunks.push_back(current);
  }
  return chunks;
}

} // namespace executorch::extension::audio::phonon

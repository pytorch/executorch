/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifdef ET_AUDIO_USE_VULKAN
#include <executorch/backends/native/runtime/vulkan/VulkanEngine.h>
#else
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#endif
#include <executorch/extension/audio/runtime/AudioPackage.h>
#include <executorch/extension/audio/runtime/asr/AsrModel.h>
#include <executorch/extension/audio/runtime/tts/TtsModel.h>
#include <gflags/gflags.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>

DEFINE_string(
    model_dir,
    "",
    "Directory with one .ptn, or one .pte in builds that support it, and its "
    "assets");
DEFINE_string(text, "", "tts: text to synthesize");
DEFINE_bool(
    phonemes_stdin,
    false,
    "tts: read prepared phoneme chunks from standard input, one per line");
DEFINE_string(
    output,
    "",
    "tts: mono float32 audio file, WAV if it ends in .wav or .WAV and otherwise "
    "raw PCM. asr: transcript file; empty uses standard output");
DEFINE_double(
    temperature,
    -1,
    "tts: sampling temperature, for models that sample; negative uses the model's "
    "default");
DEFINE_uint64(seed, 0, "tts: seed for sampling");
DEFINE_string(voice, "", "tts: voice name; empty uses the model's default");
DEFINE_string(
    language,
    "",
    "Language tag, for models that use it; empty detects it if the model can, "
    "and otherwise uses the model's default");
DEFINE_double(
    speed,
    -1,
    "tts: speaking rate relative to normal, for models that support it; negative uses "
    "the model's default");
DEFINE_bool(
    normalize_text,
    true,
    "tts: let the model clean up the text; false also skips cleanup of the pieces "
    "it splits a long sentence into");
#ifndef ET_AUDIO_USE_VULKAN
DEFINE_int32(threads, 4, "Number of CPU threads");
DEFINE_string(
    backend_dir,
    "",
    "Directory a ggml built with GGML_BACKEND_DL loads its backend modules "
    "from; empty loads from GGML_BACKEND_DIR if ggml was built with one, else "
    "from this binary's directory (Linux and macOS only), which must be "
    "trusted.");
#endif
DEFINE_bool(
    profile,
    true,
    "Report load time and latency, and model stage timings for tts");

DEFINE_string(
    mel,
    "",
    "asr: file of raw float32 log-mel values in row-major [mel bins, frames] "
    "order");
DEFINE_string(
    prompt,
    "",
    "asr: file of decoder prefix token IDs, one per line; empty uses the "
    "model's own prefix");
DEFINE_string(
    expected,
    "",
    "asr: file of token IDs, prefix included, to compare with the result; "
    "exits with code 3 if they differ");
DEFINE_int64(
    max_new_tokens,
    -1,
    "asr: maximum number of tokens to generate; negative applies only the "
    "model's own limit");

namespace {
namespace audio = executorch::extension::audio;

void print_profile(
    const executorch::extension::audio::TtsMetrics& metrics,
    double model_load_ms,
    double session_create_ms) {
  std::cerr << std::fixed << std::setprecision(3)
            << "Profile: model_load_ms=" << model_load_ms
            << " session_create_ms=" << session_create_ms
            << " total_latency_ms=" << metrics.total_latency_ms
            << " callback_latency_ms=" << metrics.callback_latency_ms
            << " audio_duration_ms=" << metrics.audio_duration_ms
            << " audio_samples=" << metrics.audio_samples
            << " audio_chunks=" << metrics.audio_chunks << " ttfa_ms=";
  if (metrics.time_to_first_audio_ms) {
    std::cerr << *metrics.time_to_first_audio_ms;
  } else {
    std::cerr << "n/a";
  }
  std::cerr << " rtf=";
  if (metrics.real_time_factor) {
    std::cerr << std::setprecision(6) << *metrics.real_time_factor
              << std::setprecision(3);
  } else {
    std::cerr << "n/a";
  }
  std::cerr << '\n';
  for (const auto& stage : metrics.stages) {
    std::cerr << "Profile stage " << stage.name << ": calls=" << stage.calls
              << " total_ms=" << stage.total_ms << " mean_ms="
              << stage.total_ms / static_cast<double>(stage.calls)
              << " max_ms=" << stage.max_ms << '\n';
  }
}

void reject_flags(
    const std::string& task,
    std::initializer_list<const char*> flags) {
  for (const char* flag : flags) {
    if (!gflags::GetCommandLineFlagInfoOrDie(flag).is_default) {
      throw std::invalid_argument(
          "--" + std::string(flag) + " doesn't apply to " + task);
    }
  }
}

double elapsed_ms(
    std::chrono::steady_clock::time_point start,
    std::chrono::steady_clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

// An existing file keeps its contents until the first write or close().
class OutputFile {
 public:
  explicit OutputFile(const std::string& path)
      : path_(path), stream_(path, std::ios::binary | std::ios::app) {
    check("Cannot open ");
  }

  void write(std::string_view bytes) {
    if (!started_ && std::filesystem::is_regular_file(path_)) {
      std::filesystem::resize_file(path_, 0);
    }
    started_ = true;
    stream_.write(bytes.data(), bytes.size());
    check("Cannot write ");
  }

  void close() {
    write({});
    stream_.close();
    check("Cannot write ");
  }

 private:
  void check(const std::string& problem) const {
    if (!stream_) {
      throw std::system_error(errno, std::generic_category(), problem + path_);
    }
  }

  const std::string path_;
  std::ofstream stream_;
  bool started_ = false;
};

void print(const std::string& text) {
  std::cout << text << std::flush;
  if (!std::cout) {
    throw std::system_error(
        errno, std::generic_category(), "Cannot write to standard output");
  }
}

audio::AudioPackage load_package() {
#ifdef ET_AUDIO_USE_VULKAN
  return audio::AudioPackage(
      FLAGS_model_dir, /*allow_pte=*/false, /*allow_ptn=*/true);
#else
  return audio::AudioPackage(FLAGS_model_dir);
#endif
}

audio::RunnerRef start_package(audio::AudioPackage& package) {
#ifdef ET_AUDIO_USE_VULKAN
  return package.start({}, [] { return ptn::VulkanEngineHost::create(); });
#else
  return package.start(
      {.threads = FLAGS_threads, .reset_threadpool = true}, [] {
        return ptn::GgmlEngineHost::create(
            {.cpu_threads = FLAGS_threads, .backend_dir = FLAGS_backend_dir});
      });
#endif
}

void require_task(
    const audio::AudioPackage& package,
    audio::AudioTask expected) {
  if (package.task() != expected) {
    const bool actual_is_asr = expected == audio::AudioTask::kTts;
    throw std::invalid_argument(
        package.files().dir.string() + " contains the " +
        (actual_is_asr ? "ASR" : "TTS") + " model " +
        package.files().contract.model + "; use `et_audio " +
        (actual_is_asr ? "asr" : "tts") + "`");
  }
}

audio::TtsInput tts_input() {
  reject_flags("tts", {"mel", "prompt", "expected", "max_new_tokens"});
  if (FLAGS_output.empty() || FLAGS_text.empty() != FLAGS_phonemes_stdin) {
    throw std::invalid_argument(
        "tts requires --output and either --text or --phonemes_stdin");
  }
  audio::TtsInput input{
      .text = FLAGS_text,
      .seed = FLAGS_seed,
      .normalize_text = FLAGS_normalize_text};
  if (FLAGS_temperature >= 0) {
    input.temperature = static_cast<float>(FLAGS_temperature);
  }
  if (!FLAGS_voice.empty()) {
    input.voice = FLAGS_voice;
  }
  if (!FLAGS_language.empty()) {
    input.language = FLAGS_language;
  }
  if (std::isnan(FLAGS_speed) || FLAGS_speed >= 0) {
    input.speed = static_cast<float>(FLAGS_speed);
  }
  if (FLAGS_phonemes_stdin) {
    auto& chunks = input.text.emplace<audio::TtsInput::PhonemeChunks>();
    std::string line;
    while (std::getline(std::cin, line)) {
      if (!line.empty()) {
        chunks.push_back(line);
      }
    }
  }
  return input;
}

std::string_view raw_bytes(std::span<const float> pcm) {
  // cppcheck-suppress invalidPointerCast ; write raw PCM bytes
  return {reinterpret_cast<const char*>(pcm.data()), pcm.size_bytes()};
}

std::string wav_header(uint32_t sample_rate, uint64_t pcm_bytes) {
  const uint32_t data_bytes = std::min<uint64_t>(pcm_bytes, UINT32_MAX - 50);
  std::string header = "RIFF";
  const auto put = [&](uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) {
      header.push_back(static_cast<char>(value >> (8 * i)));
    }
  };
  put(50 + data_bytes, 4);
  header += "WAVEfmt ";
  put(18, 4);
  put(3, 2); // IEEE float
  put(1, 2); // channels
  put(sample_rate, 4);
  put(sample_rate * sizeof(float), 4);
  put(sizeof(float), 2);
  put(8 * sizeof(float), 2);
  put(0, 2); // extension size
  header += "fact";
  put(4, 4);
  put(data_bytes / sizeof(float), 4);
  header += "data";
  put(data_bytes, 4);
  return header;
}

void synthesize() {
  const audio::TtsInput input = tts_input();
  const auto start = std::chrono::steady_clock::now();
  audio::AudioPackage package = load_package();
  require_task(package, audio::AudioTask::kTts);
  const auto model =
      audio::create_tts_model(package.files(), package.program());
  audio::check_input(input, model->capabilities());
  const auto loaded = std::chrono::steady_clock::now();
  const auto session = model->create_session(start_package(package));
  const auto ready = std::chrono::steady_clock::now();

  const int64_t sample_rate = package.files().contract.sample_rate;
  const bool wav =
      FLAGS_output.ends_with(".wav") || FLAGS_output.ends_with(".WAV");
  OutputFile output(FLAGS_output);
  std::vector<float> wav_samples;
  const audio::AudioCallback on_audio = [&](std::span<const float> pcm) {
    if (wav) {
      wav_samples.insert(wav_samples.end(), pcm.begin(), pcm.end());
    } else if (!pcm.empty()) {
      output.write(raw_bytes(pcm));
    }
    return true;
  };
  audio::TtsProfile profile(sample_rate);
  const audio::TtsStatus status = FLAGS_profile
      ? session->synthesize_profiled(input, on_audio, profile)
      : session->synthesize(input, on_audio);
  if (wav) {
    const auto pcm = raw_bytes(wav_samples);
    output.write(wav_header(sample_rate, pcm.size()));
    output.write(pcm);
  }
  output.close();
  if (FLAGS_profile) {
    print_profile(
        profile.metrics(),
        elapsed_ms(start, loaded),
        elapsed_ms(loaded, ready));
  }
  std::cerr << "Wrote mono float32 " << (wav ? "WAV" : "PCM") << " at "
            << sample_rate << " Hz: "
            << (status == audio::TtsStatus::kTruncated
                    ? "truncated, a model limit ended speech early"
                    : "complete")
            << '\n';
}

std::vector<float> read_floats(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("cannot open " + path);
  }
  const std::streamsize size = file.tellg();
  if (size < 0 || size % static_cast<std::streamsize>(sizeof(float)) != 0) {
    throw std::runtime_error("not a whole number of floats: " + path);
  }
  file.seekg(0, std::ios::beg);
  std::vector<float> out(static_cast<size_t>(size) / sizeof(float));
  // cppcheck-suppress invalidPointerCast
  if (size > 0 && !file.read(reinterpret_cast<char*>(out.data()), size)) {
    throw std::runtime_error("cannot read " + path);
  }
  return out;
}

std::vector<std::string> read_lines(const std::string& path) {
  std::vector<std::string> lines;
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("cannot open " + path);
  }
  std::string line;
  while (std::getline(file, line)) {
    lines.push_back(line);
  }
  return lines;
}

std::vector<int64_t> read_ids(const std::string& path) {
  std::vector<int64_t> ids;
  for (const auto& line : read_lines(path)) {
    if (line.empty()) {
      continue;
    }
    std::istringstream input(line);
    int64_t id;
    if (!(input >> id) || id < 0 || !(input >> std::ws).eof()) {
      throw std::invalid_argument("Invalid token ID in " + path + ": " + line);
    }
    ids.push_back(id);
  }
  if (ids.empty()) {
    throw std::invalid_argument("No token IDs in " + path);
  }
  return ids;
}

std::string join_ids(const std::vector<int64_t>& ids) {
  std::string out;
  for (int64_t id : ids) {
    out += (out.empty() ? "" : " ") + std::to_string(id);
  }
  return out;
}

int transcribe() {
  reject_flags(
      "asr",
      {"text",
       "phonemes_stdin",
       "voice",
       "speed",
       "normalize_text",
       "temperature",
       "seed"});
  if (FLAGS_mel.empty()) {
    throw std::invalid_argument("asr requires --mel");
  }
  const auto mel = read_floats(FLAGS_mel);
  std::vector<int64_t> prefix, expected;
  if (!FLAGS_prompt.empty()) {
    prefix = read_ids(FLAGS_prompt);
  }
  if (!FLAGS_expected.empty()) {
    expected = read_ids(FLAGS_expected);
  }
  audio::AsrInput input{.mel = mel, .decoder_prefix = prefix};
  if (!FLAGS_language.empty()) {
    input.language = FLAGS_language;
  }
  if (FLAGS_max_new_tokens >= 0) {
    input.max_new_tokens = static_cast<size_t>(FLAGS_max_new_tokens);
  }

  const auto start = std::chrono::steady_clock::now();
  audio::AudioPackage package = load_package();
  require_task(package, audio::AudioTask::kAsr);
  const auto model =
      audio::create_asr_model(package.files(), package.program());
  audio::check_input(input, model->capabilities());
  const auto loaded = std::chrono::steady_clock::now();
  const auto session = model->create_session(start_package(package));
  std::optional<OutputFile> output;
  if (!FLAGS_output.empty()) {
    output.emplace(FLAGS_output);
  }
  const auto ready = std::chrono::steady_clock::now();
  const auto result = session->transcribe(input);
  const auto done = std::chrono::steady_clock::now();
  const std::string transcript = result.text + '\n';
  if (output) {
    output->write(transcript);
    output->close();
  } else {
    print(transcript);
  }
  if (FLAGS_profile) {
    std::cerr << std::fixed << std::setprecision(3)
              << "Profile: model_load_ms=" << elapsed_ms(start, loaded)
              << " session_create_ms=" << elapsed_ms(loaded, ready)
              << " total_latency_ms=" << elapsed_ms(ready, done) << '\n';
  }
  if (result.status == audio::AsrStatus::kTruncated) {
    std::cerr << "Transcript truncated at "
              << (FLAGS_max_new_tokens >= 0
                      ? "--max_new_tokens or the model's own limit"
                      : "the model's own limit")
              << '\n';
  }
  if (!expected.empty() && expected != result.token_ids) {
    std::cerr << "Token IDs differ from " << FLAGS_expected
              << "\nexpected: " << join_ids(expected)
              << "\n  actual: " << join_ids(result.token_ids) << '\n';
    return 3;
  }
  return 0;
}

std::string join(const std::vector<std::string>& items) {
  std::string out;
  for (const auto& item : items) {
    out += (out.empty() ? "" : ", ") + item;
  }
  return out;
}

std::string choices_text(
    const std::string& name,
    const std::vector<std::string>& choices,
    bool detected = false) {
  if (choices.empty()) {
    return "";
  }
  return "default " + name + ": " + (detected ? "detected" : choices[0]) +
      "\n" + name + "s: " + join(choices) + "\n";
}

void print_info() {
  reject_flags(
      "info",
      {"text",
       "phonemes_stdin",
       "output",
       "voice",
       "language",
       "speed",
       "normalize_text",
       "temperature",
       "seed",
       "mel",
       "prompt",
       "expected",
       "max_new_tokens"});
  const audio::AudioPackage package = load_package();
  const auto& contract = package.files().contract;
  std::ostringstream info;
  info << "model: " << contract.model
       << "\nsample rate: " << contract.sample_rate << " Hz\n";
  if (package.task() == audio::AudioTask::kAsr) {
    const auto caps =
        audio::create_asr_model(package.files(), package.program())
            ->capabilities();
    info << "task: asr\nmel bins: " << caps.mel_bins
         << "\nmel frames: " << caps.min_frames << " to " << caps.max_frames
         << "\ndecoder prefix: " << (caps.decoder_prefix ? "yes" : "no") << '\n'
         << choices_text("language", caps.languages, caps.detects_language);
  } else {
    const auto model =
        audio::create_tts_model(package.files(), package.program());
    const auto caps = model->capabilities();
    const bool text = caps.input == audio::TtsCapabilities::Input::kText;
    info << "task: tts\ninput: " << (text ? "text" : "phoneme chunks")
         << "\ntemperature: " << (caps.temperature ? "yes" : "no")
         << "\nspeed: " << (caps.speed ? "yes" : "no")
         << "\ntext cleanup: " << (model->text_normalizer() ? "yes" : "no")
         << '\n'
         << choices_text("voice", caps.voices)
         << choices_text("language", caps.languages);
  }
  print(info.str());
}
} // namespace

int main(int argc, char** argv) {
  gflags::SetUsageMessage(
      "\n  et_audio tts --model_dir=DIR --output=FILE "
      "(--text=TEXT | --phonemes_stdin)"
      "\n  et_audio asr --model_dir=DIR --mel=FILE [--output=FILE]"
      "\n  et_audio info --model_dir=DIR");
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  try {
    const std::string task =
        argc > 1 ? argv[1] : (FLAGS_mel.empty() ? "tts" : "asr");
    const bool known = task == "tts" || task == "asr" || task == "info";
    if (!known || argc > 2) {
      throw std::invalid_argument(
          "Expected one task, tts, asr or info, got \"" +
          (known ? std::string(argv[2]) : task) + "\"");
    }
    if (FLAGS_model_dir.empty()) {
      throw std::invalid_argument(
          std::string("Needs --model_dir. Usage:") + gflags::ProgramUsage());
    }
#ifndef ET_AUDIO_USE_VULKAN
    if (FLAGS_threads < 1) {
      throw std::invalid_argument("--threads must be positive");
    }
#endif
    if (task == "info") {
      print_info();
      return 0;
    }
    if (task == "asr") {
      return transcribe();
    }
    synthesize();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

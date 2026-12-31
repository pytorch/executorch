/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/native/examples/runner_utils/runner_utils.h>
#ifdef ET_AUDIO_USE_VULKAN
#include <executorch/backends/native/runtime/vulkan/VulkanEngine.h>
#else
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#endif
#include <executorch/extension/audio/runtime/asr/AsrModel.h>
#ifdef TTS_WITH_PTE
#include <executorch/extension/audio/runtime/PteModelDir.h>
#include <executorch/extension/threadpool/threadpool.h>
#endif
#include <executorch/extension/audio/runtime/tts/TtsModel.h>
#include <gflags/gflags.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <system_error>

DEFINE_string(
    model_dir,
    "",
    "Directory containing a .ptn or .pte program and its model assets");
DEFINE_string(text, "", "Text to synthesize");
DEFINE_bool(
    phonemes_stdin,
    false,
    "Read prepared phoneme chunks, one per line");
DEFINE_string(
    output,
    "",
    "Output file for TTS PCM or ASR transcript (ASR defaults to stdout)");
DEFINE_double(
    temperature,
    -1,
    "Sampling temperature, for models that sample; negative uses the model's "
    "default");
DEFINE_uint64(seed, 0, "Seed for synthesis");
DEFINE_string(voice, "", "Voice name; empty uses the model's default");
DEFINE_string(
    language,
    "",
    "Language tag, for models that use it; empty detects it if the model can, "
    "and otherwise uses the model's default");
DEFINE_double(
    speed,
    -1,
    "Speaking rate relative to normal, for models that support it; negative uses "
    "the model's default");
DEFINE_bool(
    normalize_text,
    true,
    "Let the model clean up the text; false also skips cleanup of the pieces it "
    "splits a long sentence into");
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
    "Report request latency and optional model stage timings");

DEFINE_string(mel, "", "ASR input: one raw contiguous float32 log-mel window");
DEFINE_string(
    prompt,
    "",
    "Optional ASR decoder prefix token IDs, one per line");
DEFINE_string(
    expected,
    "",
    "Compare the ASR token IDs, including the prefix, with this reference file");
DEFINE_int64(
    max_new_tokens,
    -1,
    "Maximum number of ASR tokens to generate; negative decodes until the "
    "context is full");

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

audio::TtsInput tts_input() {
  if (FLAGS_output.empty() || FLAGS_text.empty() != FLAGS_phonemes_stdin) {
    throw std::invalid_argument(
        "TTS requires --output and either --text or --phonemes_stdin");
  }
  if (!FLAGS_mel.empty() || !FLAGS_prompt.empty() || !FLAGS_expected.empty() ||
      !gflags::GetCommandLineFlagInfoOrDie("max_new_tokens").is_default) {
    throw std::invalid_argument("ASR flags are invalid for TTS");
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

struct Synthesizer {
#ifdef TTS_WITH_PTE
  std::optional<audio::PteModelDir> pte_dir;
#endif
  std::unique_ptr<ptn::EngineHost> host;
  std::unique_ptr<ptn::Session> runner;
  std::unique_ptr<audio::TtsModel> model;
  std::unique_ptr<audio::TtsSession> session;
  int64_t sample_rate;
  std::chrono::steady_clock::time_point loaded;
};

std::unique_ptr<ptn::EngineHost> make_host() {
#ifdef ET_AUDIO_USE_VULKAN
  return ptn::VulkanEngineHost::create();
#else
  return ptn::GgmlEngineHost::create(
      {.cpu_threads = FLAGS_threads, .backend_dir = FLAGS_backend_dir});
#endif
}

Synthesizer open_synthesizer(const std::string& dir) {
  Synthesizer synthesizer;
#ifdef TTS_WITH_PTE
  if (audio::PteModelDir::exists(dir)) {
    executorch::extension::threadpool::get_threadpool()
        ->_unsafe_reset_threadpool(FLAGS_threads);
    synthesizer.pte_dir.emplace(audio::PteModelDir::load(dir));
    audio::PteModelDir& pte_dir = *synthesizer.pte_dir;
    synthesizer.model =
        audio::create_tts_model(pte_dir, audio::ProgramRef(*pte_dir.program));
    synthesizer.loaded = std::chrono::steady_clock::now();
    synthesizer.session =
        synthesizer.model->create_session(audio::RunnerRef(*pte_dir.program));
    synthesizer.sample_rate = pte_dir.contract.sample_rate;
    return synthesizer;
  }
#endif
  const auto model_dir = audio::AudioModelDir::load(dir);
  synthesizer.model = audio::create_tts_model(model_dir, model_dir.model);
  synthesizer.loaded = std::chrono::steady_clock::now();
  synthesizer.host = make_host();
  synthesizer.runner = std::make_unique<ptn::Session>(
      model_dir.model.create_session(*synthesizer.host));
  synthesizer.session = synthesizer.model->create_session(*synthesizer.runner);
  synthesizer.sample_rate = model_dir.contract.sample_rate;
  return synthesizer;
}

void synthesize(const std::string& dir) {
  const audio::TtsInput input = tts_input();
  using Clock = std::chrono::steady_clock;
  const auto load_start = FLAGS_profile ? Clock::now() : Clock::time_point{};
  const Synthesizer synthesizer = open_synthesizer(dir);
  const auto session_end = FLAGS_profile ? Clock::now() : Clock::time_point{};
  std::optional<audio::TtsProfile> profile;
  if (FLAGS_profile) {
    profile.emplace(synthesizer.sample_rate);
  }
  audio::check_input(input, synthesizer.model->capabilities());
  std::ofstream output(FLAGS_output, std::ios::binary);
  if (!output) {
    throw std::system_error(
        errno, std::generic_category(), "Cannot open " + FLAGS_output);
  }
  output.exceptions(std::ios::failbit | std::ios::badbit);
  const audio::AudioCallback on_audio = [&](std::span<const float> pcm) {
    // cppcheck-suppress invalidPointerCast ; write raw PCM bytes
    output.write(reinterpret_cast<const char*>(pcm.data()), pcm.size_bytes());
    return true;
  };
  const audio::TtsStatus status = profile
      ? synthesizer.session->synthesize_profiled(input, on_audio, *profile)
      : synthesizer.session->synthesize(input, on_audio);
  output.close();
  if (profile) {
    print_profile(
        profile->metrics(),
        std::chrono::duration<double, std::milli>(
            synthesizer.loaded - load_start)
            .count(),
        std::chrono::duration<double, std::milli>(
            session_end - synthesizer.loaded)
            .count());
  }
  std::cerr << "Wrote mono float32 PCM at " << synthesizer.sample_rate
            << " Hz: "
            << (status == audio::TtsStatus::kTruncated
                    ? "truncated, a model limit ended speech early"
                    : "complete")
            << '\n';
}

std::vector<int64_t> read_ids(const std::string& path) {
  std::vector<int64_t> ids;
  for (const auto& line : ptn::runner_utils::read_lines(path)) {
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

int transcribe(
    const audio::AudioModelFiles& dir,
    audio::ProgramRef program,
    audio::RunnerRef runner) {
  if (FLAGS_mel.empty() || !FLAGS_text.empty() || FLAGS_phonemes_stdin ||
      !FLAGS_voice.empty() ||
      !gflags::GetCommandLineFlagInfoOrDie("speed").is_default ||
      !gflags::GetCommandLineFlagInfoOrDie("normalize_text").is_default ||
      !gflags::GetCommandLineFlagInfoOrDie("temperature").is_default ||
      !gflags::GetCommandLineFlagInfoOrDie("seed").is_default) {
    throw std::invalid_argument("ASR requires --mel; TTS flags are invalid");
  }
  const auto model = audio::create_asr_model(dir, program);
  const auto mel = ptn::runner_utils::read_floats(FLAGS_mel);
  const auto prompt =
      FLAGS_prompt.empty() ? std::vector<int64_t>{} : read_ids(FLAGS_prompt);
  audio::AsrInput input{.mel = mel, .decoder_prefix = prompt};
  if (!FLAGS_language.empty()) {
    input.language = FLAGS_language;
  }
  if (FLAGS_max_new_tokens >= 0) {
    input.max_new_tokens = static_cast<size_t>(FLAGS_max_new_tokens);
  }
  auto session = model->create_session(runner);
  const auto result = session->transcribe(input);
  if (!FLAGS_expected.empty() && read_ids(FLAGS_expected) != result.token_ids) {
    std::cerr << "ASR token IDs differ from " << FLAGS_expected << '\n';
    return 3;
  }
  if (result.status == audio::AsrStatus::kTruncated) {
    std::cerr << "ASR truncated at the token or decoder context limit\n";
  }
  if (FLAGS_output.empty()) {
    std::cout << result.text << '\n';
  } else {
    std::ofstream output(FLAGS_output);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << result.text << '\n';
    output.close();
  }
  return 0;
}
} // namespace

int main(int argc, char** argv) {
  gflags::SetUsageMessage(
      "et_audio [tts|asr] --model_dir=DIR (--text=TEXT --output=FILE | --mel=FILE)");
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  try {
#ifndef ET_AUDIO_USE_VULKAN
    if (FLAGS_threads < 1) {
      throw std::invalid_argument("--threads must be positive");
    }
#endif
    const std::string task =
        argc == 2 ? argv[1] : (FLAGS_mel.empty() ? "tts" : "asr");
    if (argc > 2 || (task != "tts" && task != "asr") ||
        FLAGS_model_dir.empty()) {
      throw std::invalid_argument(gflags::ProgramUsage());
    }
    if (task == "asr") {
#ifdef TTS_WITH_PTE
      if (audio::PteModelDir::exists(FLAGS_model_dir)) {
        executorch::extension::threadpool::get_threadpool()
            ->_unsafe_reset_threadpool(FLAGS_threads);
        const auto dir = audio::PteModelDir::load(FLAGS_model_dir);
        return transcribe(
            dir,
            audio::ProgramRef(*dir.program),
            audio::RunnerRef(*dir.program));
      }
#endif
      const auto dir = audio::AudioModelDir::load(FLAGS_model_dir);
      auto host = make_host();
      auto session = dir.model.create_session(*host);
      return transcribe(dir, dir.model, session);
    }
    synthesize(FLAGS_model_dir);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

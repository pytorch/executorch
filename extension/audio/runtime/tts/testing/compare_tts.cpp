/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/tts/TtsModel.h>
#include <executorch/extension/audio/runtime/tts/testing/PcmComparison.h>
#ifdef TTS_WITH_PTE
#include <executorch/extension/audio/runtime/PteModelDir.h>
#include <executorch/extension/threadpool/threadpool.h>
#else
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngineFlags.h>
#endif
#include <gflags/gflags.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

DEFINE_string(
    model_dir,
    "",
    "Model directory including the program and assets");
DEFINE_string(reference, "", "Raw mono float32 PCM at the model sample rate");
DEFINE_string(text, "", "Text to synthesize");
DEFINE_bool(phonemes_stdin, false, "Read one pronunciation chunk per line");
DEFINE_uint64(seed, 0, "Seed for synthesis");
DEFINE_string(voice, "", "Voice name; empty uses the model's default");
DEFINE_string(
    language,
    "",
    "Language tag, for models that use it; empty uses the model's default");
DEFINE_double(
    speed,
    -1,
    "Speaking rate relative to normal; negative uses the model's default");
DEFINE_double(
    temperature,
    0,
    "Sampling temperature for models that support it");
DEFINE_bool(bitwise, false, "Fail if any PCM byte differs from the reference");
DEFINE_double(
    min_snr_db,
    -std::numeric_limits<double>::infinity(),
    "Fail if SNR in decibels falls below this threshold");
#ifdef TTS_WITH_PTE
DEFINE_int32(cpu_threads, 4, "Number of CPU threads");
#endif

namespace audio = executorch::extension::audio;

namespace {

std::vector<float> read_pcm(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("Cannot open " + path);
  }
  const std::streamoff bytes = file.tellg();
  if (bytes <= 0 || bytes % sizeof(float) != 0) {
    throw std::runtime_error(path + " must contain whole float32 samples");
  }
  std::vector<float> pcm(bytes / sizeof(float));
  // cppcheck-suppress invalidPointerCast ; read raw PCM bytes
  if (!file.seekg(0).read(reinterpret_cast<char*>(pcm.data()), bytes)) {
    throw std::runtime_error("Cannot read " + path);
  }
  return pcm;
}

audio::TtsInput read_input(const audio::TtsCapabilities& capabilities) {
  audio::TtsInput input{.text = FLAGS_text, .seed = FLAGS_seed};
  if (capabilities.temperature || FLAGS_temperature != 0) {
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

} // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  try {
    const bool has_text = !FLAGS_text.empty();
    if (argc != 1 || FLAGS_model_dir.empty() || FLAGS_reference.empty() ||
        has_text == FLAGS_phonemes_stdin) {
      throw std::invalid_argument(
          "Supply --model_dir, --reference and either --text or --phonemes_stdin");
    }
    if (std::isnan(FLAGS_min_snr_db)) {
      throw std::invalid_argument("--min_snr_db must not be NaN");
    }
    const auto reference = read_pcm(FLAGS_reference);
#ifdef TTS_WITH_PTE
    if (FLAGS_cpu_threads < 1) {
      throw std::invalid_argument("--cpu_threads must be positive");
    }
    executorch::extension::threadpool::get_threadpool()
        ->_unsafe_reset_threadpool(FLAGS_cpu_threads);
    const auto dir = audio::PteModelDir::load(FLAGS_model_dir);
    const audio::ProgramRef program(*dir.program);
    const audio::RunnerRef runner(*dir.program);
    constexpr auto format = "pte";
#else
    const auto dir = audio::AudioModelDir::load(FLAGS_model_dir);
    const audio::ProgramRef program(dir.model);
    const auto host =
        ptn::GgmlEngineHost::create(ptn::ggml_engine_options_from_flags());
    auto runner = dir.model.create_session(*host);
    constexpr auto format = "ptn";
#endif
    const auto model = audio::create_tts_model(dir, program);
    const auto frame_samples = program.metadata_int("frame_samples");
    const auto session = model->create_session(runner);
    std::vector<float> actual;
    actual.reserve(reference.size());
    const auto status = session->synthesize(
        read_input(model->capabilities()), [&](std::span<const float> pcm) {
          actual.insert(actual.end(), pcm.begin(), pcm.end());
          return true;
        });
    std::cout << "format=" << format << " model=" << dir.contract.model
              << " sample_rate_hz=" << dir.contract.sample_rate
              << " samples=" << actual.size()
              << " reference_samples=" << reference.size() << '\n';
    if (frame_samples) {
      if (*frame_samples <= 0 || actual.size() % *frame_samples != 0 ||
          reference.size() % *frame_samples != 0) {
        throw std::runtime_error(
            "PCM must contain whole frames of " +
            std::to_string(*frame_samples) + " samples");
      }
      std::cout << "frames=" << actual.size() / *frame_samples
                << " reference_frames=" << reference.size() / *frame_samples
                << '\n';
    }
    if (status != audio::TtsStatus::kComplete) {
      throw std::runtime_error("Synthesis stopped or was truncated");
    }
    const auto result = audio::testing::compare_pcm(reference, actual);
    std::cout << "snr_db=" << result.snr_db
              << " max_abs_error=" << result.max_abs_error
              << " bitwise_equal=" << std::boolalpha << result.bitwise_equal
              << '\n';
    bool passed = true;
    if (result.snr_db < FLAGS_min_snr_db) {
      std::cerr << "SNR " << result.snr_db << " dB is below --min_snr_db="
                << FLAGS_min_snr_db << '\n';
      passed = false;
    }
    if (FLAGS_bitwise && !result.bitwise_equal) {
      std::cerr << "PCM differs from the reference\n";
      passed = false;
    }
    return passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

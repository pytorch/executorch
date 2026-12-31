/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#ifdef TTS_WITH_PTE
#include <executorch/extension/audio/runtime/PteModelDir.h>
#include <executorch/extension/threadpool/threadpool.h>
#endif
#include <executorch/extension/audio/runtime/tts/TtsModel.h>
#include <gflags/gflags.h>

#include <cerrno>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <system_error>

DEFINE_string(
    model_dir,
    "",
    "Model directory: one .ptn package, run on the ggml engine, and the files "
    "it uses; a build with the .pte pathway also takes one .pte program, run "
    "on ExecuTorch");
DEFINE_string(text, "", "Text to synthesize");
DEFINE_bool(
    phonemes_stdin,
    false,
    "Read prepared phoneme chunks, one per line");
DEFINE_string(output, "", "Output file for mono float32 PCM");
DEFINE_double(
    temperature,
    -1,
    "Sampling temperature, for models that sample; negative uses the model's "
    "default");
DEFINE_uint64(seed, 0, "Seed for synthesis");
DEFINE_int32(threads, 4, "Number of CPU threads");

namespace audio = executorch::extension::audio;

namespace {

struct Synthesizer {
#ifdef TTS_WITH_PTE
  std::optional<audio::PteModelDir> pte_dir;
#endif
  std::unique_ptr<ptn::EngineHost> host;
  std::unique_ptr<ptn::Session> runner;
  std::unique_ptr<audio::TtsModel> model;
  std::unique_ptr<audio::TtsSession> session;
  int64_t sample_rate;
};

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
    synthesizer.session =
        synthesizer.model->create_session(audio::RunnerRef(*pte_dir.program));
    synthesizer.sample_rate = pte_dir.contract.sample_rate;
    return synthesizer;
  }
#endif
  const auto model_dir = audio::AudioModelDir::load(dir);
  synthesizer.model = audio::create_tts_model(model_dir, model_dir.model);
  synthesizer.host =
      ptn::GgmlEngineHost::create({.cpu_threads = FLAGS_threads});
  synthesizer.runner = std::make_unique<ptn::Session>(
      model_dir.model.create_session(*synthesizer.host));
  synthesizer.session = synthesizer.model->create_session(*synthesizer.runner);
  synthesizer.sample_rate = model_dir.contract.sample_rate;
  return synthesizer;
}

} // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  try {
    const bool has_text = !FLAGS_text.empty();
    if (argc != 1 || FLAGS_model_dir.empty() || FLAGS_output.empty() ||
        FLAGS_threads < 1 || has_text == FLAGS_phonemes_stdin) {
      throw std::invalid_argument(
          "Supply --model_dir, --output and either --text or --phonemes_stdin");
    }
    audio::TtsInput input{.text = FLAGS_text, .seed = FLAGS_seed};
    if (FLAGS_temperature >= 0) {
      input.temperature = static_cast<float>(FLAGS_temperature);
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
    const Synthesizer synthesizer = open_synthesizer(FLAGS_model_dir);
    std::ofstream output(FLAGS_output, std::ios::binary);
    if (!output) {
      throw std::system_error(
          errno, std::generic_category(), "Cannot open " + FLAGS_output);
    }
    output.exceptions(std::ios::failbit | std::ios::badbit);
    const audio::TtsStatus status =
        synthesizer.session->synthesize(input, [&](std::span<const float> pcm) {
          output.write(
              // cppcheck-suppress invalidPointerCast ; write raw PCM bytes
              reinterpret_cast<const char*>(pcm.data()),
              pcm.size_bytes());
          return true;
        });
    output.close();
    std::cerr << "Wrote mono float32 PCM at " << synthesizer.sample_rate
              << " Hz: "
              << (status == audio::TtsStatus::kTruncated
                      ? "truncated, a model limit ended speech early"
                      : "complete")
              << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

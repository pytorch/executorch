/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/extension/audio/apps/server/cpp/audio_worker_loop.h>
#include <executorch/extension/audio/runtime/tts/TtsModel.h>
#ifdef TTS_WITH_PTE
#include <executorch/extension/audio/runtime/PteModelDir.h>
#include <executorch/extension/threadpool/threadpool.h>
#endif
#include <gflags/gflags.h>

#include <exception>
#include <iostream>
#include <stdexcept>

DEFINE_string(
    model_dir,
    "",
    "Model directory: one .ptn package or, in a build with the .pte pathway, "
    "one .pte program, and the files it uses");
DEFINE_int32(threads, 4, "Number of CPU threads");

namespace audio = executorch::extension::audio;

namespace {

void run_worker(
    const audio::AudioModelFiles& files,
    audio::ProgramRef program,
    audio::RunnerRef runner) {
  const auto model = audio::create_tts_model(files, program);
  auto session = model->create_session(runner);
  audio::run_audio_worker_stdio_loop(
      files.contract,
      model->capabilities(),
      *session,
      model->text_normalizer() != nullptr);
}

} // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  try {
    if (argc != 1 || FLAGS_model_dir.empty() || FLAGS_threads < 1) {
      throw std::invalid_argument("Supply --model_dir and --threads >= 1");
    }
#ifdef TTS_WITH_PTE
    if (audio::PteModelDir::exists(FLAGS_model_dir)) {
      executorch::extension::threadpool::get_threadpool()
          ->_unsafe_reset_threadpool(FLAGS_threads);
      const auto model_dir = audio::PteModelDir::load(FLAGS_model_dir);
      run_worker(
          model_dir,
          audio::ProgramRef(*model_dir.program),
          audio::RunnerRef(*model_dir.program));
      return 0;
    }
#endif
    const auto model_dir = audio::AudioModelDir::load(FLAGS_model_dir);
    auto host = ptn::GgmlEngineHost::create({.cpu_threads = FLAGS_threads});
    auto runner = model_dir.model.create_session(*host);
    run_worker(model_dir, model_dir.model, runner);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

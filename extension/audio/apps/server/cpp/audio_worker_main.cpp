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
#include <gflags/gflags.h>

#include <exception>
#include <iostream>
#include <stdexcept>

DEFINE_string(
    model_dir,
    "",
    "Model directory: one .ptn package and the files it uses");
DEFINE_int32(threads, 4, "Number of CPU threads");

int main(int argc, char** argv) {
  namespace audio = executorch::extension::audio;
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  try {
    if (argc != 1 || FLAGS_model_dir.empty() || FLAGS_threads < 1) {
      throw std::invalid_argument("Supply --model_dir and --threads >= 1");
    }
    const auto model_dir = audio::AudioModelDir::load(FLAGS_model_dir);
    const auto model = audio::create_tts_model(model_dir, model_dir.model);
    auto host = ptn::GgmlEngineHost::create({.cpu_threads = FLAGS_threads});
    auto runner = model_dir.model.create_session(*host);
    auto session = model->create_session(runner);
    audio::run_audio_worker_stdio_loop(
        model_dir.contract, model->capabilities(), *session);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

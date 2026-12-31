/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp/audio_worker.h>

#ifndef TTS_NO_GGML
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#endif
#include <executorch/extension/audio/apps/server/cpp/audio_worker_loop.h>
#include <executorch/extension/audio/apps/server/frontend/log_mel.h>
#ifdef TTS_WITH_PTE
#include <executorch/extension/audio/runtime/PteModelDir.h>
#include <executorch/extension/threadpool/threadpool.h>
#endif
#include <executorch/extension/audio/runtime/asr/AsrModel.h>
#include <executorch/extension/audio/runtime/tts/TtsModel.h>

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace executorch::extension::audio {
namespace {

void run_asr_worker(
    const AudioModelFiles& files,
    ProgramRef program,
    RunnerRef runner,
    std::istream& in,
    std::ostream& out,
    AudioCancellationController* controller) {
  const auto model = create_asr_model(files, program);
  const AsrCapabilities caps = model->capabilities();
  const auto mel_path = files.asset("mel_config.json");
  if (!mel_path) {
    throw std::runtime_error(
        "Missing mel_config.json in " + files.dir.string());
  }
  const server::LogMelConfig mel_cfg = server::load_mel_config(
      *mel_path,
      caps.min_frames,
      caps.max_frames,
      files.contract.sample_rate,
      caps.mel_bins);
  const server::LogMelExtractor extractor(mel_cfg);
  auto session = model->create_session(runner);
  run_asr_worker_stdio_loop(
      files.contract, caps, extractor, *session, in, out, controller);
}

void run_model_worker(
    const AudioModelFiles& files,
    ProgramRef program,
    RunnerRef runner,
    std::istream& in,
    std::ostream& out,
    AudioCancellationController* controller) {
  const auto asr_models = registered_asr_models();
  if (std::ranges::find(asr_models, files.contract.model) != asr_models.end()) {
    run_asr_worker(files, program, runner, in, out, controller);
    return;
  }
  const auto model = create_tts_model(files, program);
  auto session = model->create_session(runner);
  run_audio_worker_stdio_loop(
      files.contract,
      model->capabilities(),
      *session,
      model->text_normalizer() != nullptr,
      in,
      out,
      controller);
}

} // namespace

void run_audio_worker(
    const AudioWorkerOptions& options,
    std::istream& in,
    std::ostream& out,
    int control_read_fd) {
  std::optional<AudioCancellationController> owned_controller;
  if (control_read_fd >= 0) {
    owned_controller.emplace(control_read_fd);
  }
  AudioCancellationController* controller =
      owned_controller ? &*owned_controller : nullptr;
  if (options.model_dir.empty() || options.threads < 1) {
    throw std::invalid_argument("model_dir must be non-empty and threads >= 1");
  }
#ifdef TTS_WITH_PTE
  if (PteModelDir::exists(options.model_dir)) {
    if (options.reset_threadpool) {
      executorch::extension::threadpool::get_threadpool()
          ->_unsafe_reset_threadpool(options.threads);
    }
    const auto model_dir = PteModelDir::load(options.model_dir);
    run_model_worker(
        model_dir,
        ProgramRef(*model_dir.program),
        RunnerRef(*model_dir.program),
        in,
        out,
        controller);
    return;
  }
#endif
#ifndef TTS_NO_GGML
  const auto model_dir = AudioModelDir::load(options.model_dir);
  auto host = ptn::GgmlEngineHost::create({.cpu_threads = options.threads});
  auto runner = model_dir.model.create_session(*host);
  run_model_worker(model_dir, model_dir.model, runner, in, out, controller);
#else
  throw std::runtime_error(
      "No .pte program found in " + options.model_dir +
      " (this build does not include the ggml backend)");
#endif
}

} // namespace executorch::extension::audio

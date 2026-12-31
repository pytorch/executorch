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
#include <executorch/extension/audio/runtime/AudioPackage.h>
#include <executorch/extension/audio/runtime/asr/AsrModel.h>
#include <executorch/extension/audio/runtime/tts/TtsModel.h>

#include <optional>
#include <stdexcept>

namespace executorch::extension::audio {
namespace {

void run_asr_worker(
    const AudioPackage& package,
    RunnerRef runner,
    std::istream& in,
    std::ostream& out,
    AudioCancellationController* controller) {
  const auto& files = package.files();
  const auto model = create_asr_model(files, package.program());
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
#ifdef TTS_NO_GGML
  constexpr bool kAllowPtn = false;
  const AudioPackage::PtnHostFactory make_host;
#else
  constexpr bool kAllowPtn = true;
  const AudioPackage::PtnHostFactory make_host = [&options] {
    return ptn::GgmlEngineHost::create(
        {.cpu_threads = options.threads, .backend_dir = options.backend_dir});
  };
#endif
  AudioPackage package(options.model_dir, /*allow_pte=*/true, kAllowPtn);
  const AudioTask task = package.task();
  const RunnerRef runner = package.start(
      {.threads = options.threads,
       .reset_threadpool = options.reset_threadpool},
      make_host);
  if (task == AudioTask::kAsr) {
    run_asr_worker(package, runner, in, out, controller);
    return;
  }
  const auto model = create_tts_model(package.files(), package.program());
  auto session = model->create_session(runner);
  run_audio_worker_stdio_loop(
      package.files().contract,
      model->capabilities(),
      *session,
      model->text_normalizer() != nullptr,
      in,
      out,
      controller);
}

} // namespace executorch::extension::audio

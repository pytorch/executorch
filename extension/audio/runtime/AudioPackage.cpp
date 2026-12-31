/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/AudioPackage.h>

#ifdef TTS_WITH_PTE
#include <executorch/extension/audio/runtime/PteModelDir.h>
#include <executorch/extension/threadpool/threadpool.h>
#endif
#include <executorch/extension/audio/runtime/asr/AsrModel.h>
#include <executorch/extension/audio/runtime/tts/TtsModel.h>

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace executorch::extension::audio {

AudioPackage::AudioPackage(
    const std::string& dir,
    bool allow_pte,
    bool allow_ptn) {
  (void)std::filesystem::directory_iterator(dir);
#ifdef TTS_WITH_PTE
  if (allow_pte && PteModelDir::exists(dir)) {
    const auto pte = PteModelDir::load(dir);
    files_ = pte;
    pte_program_ = pte.program;
    return;
  }
#else
  (void)allow_pte;
#endif
  if (!allow_ptn) {
    throw std::runtime_error(
        "No .pte program found in " + dir +
        " (this build does not include the ggml backend)");
  }
  auto ptn = AudioModelDir::load(dir);
  files_ = ptn;
  ptn_model_ = std::move(ptn.model);
}

ProgramRef AudioPackage::program() const {
  return pte_program_ ? ProgramRef(*pte_program_)
                      : ProgramRef(ptn_model_.value());
}

AudioTask AudioPackage::task() const {
  const auto asr_models = registered_asr_models();
  if (std::ranges::find(asr_models, files_.contract.model) !=
      asr_models.end()) {
    return AudioTask::kAsr;
  }
  const auto tts_models = registered_tts_models();
  if (std::ranges::find(tts_models, files_.contract.model) !=
      tts_models.end()) {
    return AudioTask::kTts;
  }
  throw std::runtime_error(
      "No TTS or ASR model named " + files_.contract.model);
}

RunnerRef AudioPackage::start(
    const AudioRunnerOptions& options,
    const PtnHostFactory& make_ptn_host) {
  if (options.threads < 1) {
    throw std::invalid_argument("threads must be positive");
  }
  if (pte_program_) {
#ifdef TTS_WITH_PTE
    if (options.reset_threadpool) {
      executorch::extension::threadpool::get_threadpool()
          ->_unsafe_reset_threadpool(options.threads);
    }
#endif
    return RunnerRef(*pte_program_);
  }
  if (!make_ptn_host) {
    throw std::runtime_error("No .ptn backend configured");
  }
  session_.reset();
  host_ = make_ptn_host();
  if (!host_) {
    throw std::runtime_error("Failed to create .ptn engine host");
  }
  session_.emplace(ptn_model_.value().create_session(*host_));
  return RunnerRef(*session_);
}

} // namespace executorch::extension::audio

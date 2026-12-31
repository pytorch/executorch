/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>

#include <executorch/backends/native/runtime/api/Model.h>
#include <executorch/backends/native/runtime/api/Session.h>
#include <executorch/extension/audio/runtime/AudioModelDir.h>
#include <executorch/extension/audio/runtime/common/Program.h>

namespace executorch::extension::audio {

enum class AudioTask { kTts, kAsr };

struct AudioRunnerOptions {
  // Applies only to .pte models, and only if reset_threadpool is true.
  int threads = 4;
  bool reset_threadpool = false;
};

class AudioPackage {
 public:
  using PtnHostFactory = std::function<std::shared_ptr<ptn::EngineHost>()>;

  explicit AudioPackage(
      const std::string& dir,
      bool allow_pte = true,
      bool allow_ptn = true);
  AudioPackage(const AudioPackage&) = delete;
  AudioPackage& operator=(const AudioPackage&) = delete;
  AudioPackage(AudioPackage&&) = delete;
  AudioPackage& operator=(AudioPackage&&) = delete;

  const AudioModelFiles& files() const {
    return files_;
  }

  ProgramRef program() const;
  AudioTask task() const;
  RunnerRef start(
      const AudioRunnerOptions& options = {},
      const PtnHostFactory& make_ptn_host = {});

 private:
  AudioModelFiles files_;
  std::shared_ptr<Program> pte_program_;
  std::optional<ptn::Model> ptn_model_;
  std::shared_ptr<ptn::EngineHost> host_;
  std::optional<ptn::Session> session_;
};

} // namespace executorch::extension::audio

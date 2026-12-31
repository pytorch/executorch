/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/extension/audio/apps/server/cpp/audio_ggml_host.h>

namespace executorch::extension::audio {

std::shared_ptr<ptn::EngineHost> make_ggml_audio_host(
    int threads,
    const std::string& backend_dir) {
  return ptn::GgmlEngineHost::create(
      {.cpu_threads = threads, .backend_dir = backend_dir});
}

} // namespace executorch::extension::audio

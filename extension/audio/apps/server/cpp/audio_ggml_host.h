/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <memory>
#include <string>

namespace ptn {
class EngineHost;
}

namespace executorch::extension::audio {

std::shared_ptr<ptn::EngineHost> make_ggml_audio_host(
    int threads,
    const std::string& backend_dir);

} // namespace executorch::extension::audio

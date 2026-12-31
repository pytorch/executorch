/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/audio/runtime/asr/AsrModel.h>

namespace executorch::extension::audio::whisper {

std::unique_ptr<AsrModel> create_model(
    const AudioModelFiles& model_dir,
    ProgramRef program);

} // namespace executorch::extension::audio::whisper

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/audio/runtime/tts/TtsModel.h>

namespace executorch::extension::audio::pocket_tts {

std::unique_ptr<TtsModel> create_model(
    const AudioModelFiles& files,
    ProgramRef program);

} // namespace executorch::extension::audio::pocket_tts

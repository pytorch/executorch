/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <vector>

#include <executorch/backends/native/runtime/api/SafeTensors.h>

namespace executorch::extension::audio {

// Accepts F32, F16 and BF16.
std::vector<float> to_floats(const ptn::OwnedTensor& tensor);

} // namespace executorch::extension::audio

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

#include <executorch/backends/native/runtime/api/SafeTensors.h>

namespace executorch::extension::audio {

std::vector<float> to_floats(const ptn::OwnedTensor& tensor);

std::vector<float> load_f32_tensor(
    const std::filesystem::path& path,
    std::string_view key,
    const std::vector<int64_t>& shape);

} // namespace executorch::extension::audio

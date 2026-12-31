/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace executorch::extension::audio {

void check_choice(
    std::string_view name,
    const std::optional<std::string>& value,
    const std::vector<std::string>& choices);

} // namespace executorch::extension::audio

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "text_processor.h"

namespace supertonic {

UnicodeProcessor load_apple_unicode_processor(const std::string& indexer_path);
std::string preprocess_text(
    const std::string& text,
    const std::string& language);
std::vector<std::string> chunk_text(const std::string& text, size_t max_length);
std::vector<std::string> chunk_text_for_language(
    const std::string& text,
    const std::string& language);

} // namespace supertonic

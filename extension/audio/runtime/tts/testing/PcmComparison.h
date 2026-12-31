/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <span>

namespace executorch::extension::audio::testing {

struct PcmComparison {
  double snr_db;
  double max_abs_error;
  bool bitwise_equal;
};

PcmComparison compare_pcm(
    std::span<const float> reference,
    std::span<const float> actual);

} // namespace executorch::extension::audio::testing

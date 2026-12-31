/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <iostream>
#include <string>

namespace executorch::extension::audio {

struct AudioWorkerOptions {
  std::string model_dir;
  int threads = 4;
  std::string backend_dir;
  // Must be true for threads to apply to .pte models.
  bool reset_threadpool = false;
};

// Takes ownership of control_read_fd.
void run_audio_worker(
    const AudioWorkerOptions& options,
    std::istream& in = std::cin,
    std::ostream& out = std::cout,
    int control_read_fd = -1);

} // namespace executorch::extension::audio

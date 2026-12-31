/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp/audio_worker.h>
#include <gflags/gflags.h>

#include <exception>
#include <iostream>
#include <stdexcept>

DEFINE_string(
    model_dir,
    "",
    "Model directory: one .ptn package or, in a build with the .pte pathway, "
    "one .pte program, and the files it uses");
DEFINE_int32(threads, 4, "Number of CPU threads");
DEFINE_string(
    backend_dir,
    "",
    "Directory for dynamically loaded ggml backend modules");

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  try {
    if (argc != 1 || FLAGS_model_dir.empty() || FLAGS_threads < 1) {
      throw std::invalid_argument("Supply --model_dir and --threads >= 1");
    }
    executorch::extension::audio::run_audio_worker(
        {.model_dir = FLAGS_model_dir,
         .threads = FLAGS_threads,
         .backend_dir = FLAGS_backend_dir,
         .reset_threadpool = true});
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

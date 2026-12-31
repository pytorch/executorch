/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/frontend/log_mel.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc != 6) {
      throw std::invalid_argument(
          "Usage: log_mel_cli <wav> <mel_config.json> <min_frames> <max_frames> <out>");
    }
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
      throw std::runtime_error(std::string("Cannot open ") + argv[1]);
    }
    const std::vector<uint8_t> wav(
        (std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto cfg = executorch::extension::audio::server::load_mel_config(
        argv[2], std::stoll(argv[3]), std::stoll(argv[4]));
    const auto mel =
        executorch::extension::audio::server::LogMelExtractor(cfg).extract_wav(
            wav);
    std::ofstream out(argv[5], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    // cppcheck-suppress invalidPointerCast ; write raw float32 bytes
    out.write(
        reinterpret_cast<const char*>(mel.data.data()),
        static_cast<std::streamsize>(mel.data.size() * sizeof(float)));
    std::cout << mel.n_mels << ' ' << mel.num_frames << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

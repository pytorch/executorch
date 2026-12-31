/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/PteModelDir.h>

#include <algorithm>
#include <filesystem>
#include <limits>
#include <utility>
#include <vector>

#include <executorch/extension/audio/runtime/common/ModelIo.h>
#include <executorch/extension/audio/runtime/common/PteProgram.h>

namespace executorch::extension::audio {
namespace fs = std::filesystem;

PteModelDir PteModelDir::load(const std::string& dir) {
  const fs::path package = find_package(dir, ".pte");
  std::vector<std::string> data_files;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (entry.path().extension() == ".ptd" && entry.is_regular_file()) {
      data_files.push_back(entry.path().string());
    }
  }
  std::sort(data_files.begin(), data_files.end());
  auto program = std::make_shared<PteProgram>(package.string(), data_files);
  if (program->metadata_int("methods_share_state").value_or(0) != 0) {
    program = std::make_shared<PteProgram>(
        package.string(), std::move(data_files), /*share_memory_arenas=*/true);
  }
  AudioContract contract{
      program->model_name(),
      require_int(
          ProgramRef(*program),
          "sample_rate",
          1,
          std::numeric_limits<int64_t>::max())};
  return {{std::move(contract), dir, Format::kPte}, std::move(program)};
}

} // namespace executorch::extension::audio

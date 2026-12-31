/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <string>
#include <string_view>
#include <unordered_set>

#include <executorch/extension/audio/runtime/common/Program.h>
#include <executorch/extension/module/module.h>

namespace executorch::extension::audio {

// Not thread-safe: metadata reads load constant methods lazily.
class PteProgram final : public Program {
 public:
  explicit PteProgram(
      const std::string& path,
      std::vector<std::string> data_files = {},
      bool share_memory_arenas = false);

  std::string model_name() const;

  std::optional<int64_t> metadata_int(std::string_view key) const override;
  std::optional<double> metadata_double(std::string_view key) const override;
  std::optional<MethodSignature> signature(
      std::string_view method) const override;
  void run(
      std::string_view method,
      const std::vector<TensorArg>& inputs,
      const std::vector<TensorArg>& outputs) override;

 private:
  std::optional<std::vector<runtime::EValue>> constant(
      std::string_view key) const;

  mutable Module module_;
  std::unordered_set<std::string> methods_;
};

} // namespace executorch::extension::audio

// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <string>
#include <string_view>
#include <unordered_set>

#include <executorch/extension/audio/native/common/Program.h>
#include <executorch/extension/module/module.h>

namespace executorch::extension::audio {

// A .pte program on ExecuTorch's runtime. Metadata are the program's constant
// methods. Not thread-safe: running a method uses the program's memory.
class PteProgram final : public Program {
 public:
  // Throws std::runtime_error if the file does not load.
  explicit PteProgram(const std::string& path);

  std::optional<int64_t> metadata_int(std::string_view key) const override;
  std::optional<double> metadata_double(std::string_view key) const override;
  std::optional<MethodSignature> signature(
      std::string_view method) const override;
  void run(
      std::string_view method,
      const std::vector<TensorArg>& inputs,
      const std::vector<TensorArg>& outputs) override;

 private:
  // The values of a method with no inputs; nullopt if the program lacks it.
  std::optional<std::vector<runtime::EValue>> constant(
      std::string_view key) const;

  // Module's reads load methods lazily, so they are not const.
  mutable Module module_;
  std::unordered_set<std::string> methods_;
};

} // namespace executorch::extension::audio

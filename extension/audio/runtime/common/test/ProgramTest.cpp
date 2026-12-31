/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/Program.h>

#include <string>

#include <gtest/gtest.h>

#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>

namespace executorch::extension::audio {
namespace {

TEST(ProgramTest, ReadsNativeMetadata) {
  const std::string metadata = R"({"dim":32})";
  const auto model = ptn::Model::load_bytes(
      ptn::testing::make_zip({
          {ptn::kProgramEntry, ptn::testing::make_empty_program()},
          {ptn::kMetadataEntry, {metadata.begin(), metadata.end()}},
      }));
  const ProgramRef program(model);
  EXPECT_EQ(program.metadata_int("dim"), 32);
  EXPECT_EQ(program.metadata_double("dim"), 32.0);
  EXPECT_FALSE(program.signature("missing"));
}

class CountingProgram final : public Program {
 public:
  std::optional<int64_t> metadata_int(std::string_view key) const override {
    return key == "calls" ? std::optional(calls_) : std::nullopt;
  }

  std::optional<double> metadata_double(std::string_view key) const override {
    return metadata_int(key);
  }

  std::optional<MethodSignature> signature(
      std::string_view method) const override {
    return method == "step" ? std::optional(MethodSignature{}) : std::nullopt;
  }

  void run(
      std::string_view method,
      const std::vector<TensorArg>& inputs,
      const std::vector<TensorArg>& outputs) override {
    EXPECT_EQ(method, "step");
    EXPECT_TRUE(inputs.empty());
    EXPECT_TRUE(outputs.empty());
    ++calls_;
  }

 private:
  int64_t calls_ = 0;
};

TEST(ProgramTest, RunnerAndMetadataBorrowTheSameProgram) {
  CountingProgram target;
  const ProgramRef program(target);
  const RunnerRef runner(target);
  EXPECT_TRUE(program.signature("step"));
  EXPECT_EQ(program.metadata_int("calls"), 0);
  runner.run("step", {}, {});
  EXPECT_EQ(program.metadata_double("calls"), 1.0);
}

} // namespace
} // namespace executorch::extension::audio

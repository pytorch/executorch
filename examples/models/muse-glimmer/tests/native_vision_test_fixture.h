// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/test/runtime/TestProgram.h>

namespace executorch::extension::llm::testing {

inline constexpr size_t kVisionWidth = 128;

// The signature of a static vision encoder; tests change one part.
struct VisionSignature {
  int64_t patches = 8;
  int64_t rope_width = 96;
  int64_t rows = 2;
  const char* first_input = "patches";
  bool rank3_patches = false;
  bool extra_input = false;
  bool rank3_rows = true;
};

// The vision annotations and vision.* metadata of the package, as JSON
// values; an empty value leaves its key out.
struct VisionContract {
  bool annotations = true;
  bool declares_method = true;
  std::string merge = "2";
  std::string projection = "true";
  std::string order = "\"wh\"";
};

// Writes static vision packages whose vision_encoder holds constant rows,
// -0.75 in the first row and -1.5 in the others, and returns them plus one:
// 0.25 and -0.5.
class VisionFixture {
 public:
  VisionFixture() {
    auto pattern =
        (std::filesystem::temp_directory_path() / "vision-test-XXXXXX")
            .string();
    if (mkdtemp(pattern.data()) == nullptr) {
      throw std::runtime_error("could not create a temporary test directory");
    }
    directory_ = pattern;
  }

  ~VisionFixture() {
    std::error_code error;
    std::filesystem::remove_all(directory_, error);
  }

  std::string write(
      const std::string& digest,
      const VisionSignature& s = {},
      const VisionContract& c = {}) const {
    namespace fbs = ::native_backend;
    const int64_t p8 = s.patches;
    ptn::testing::TestProgram p;
    if (s.rank3_patches) {
      p.input(s.first_input, fbs::ScalarType::FLOAT, {1, p8, 1176});
    } else {
      p.input(s.first_input, fbs::ScalarType::FLOAT, {p8, 1176});
    }
    p.input("window_index", fbs::ScalarType::LONG, {p8});
    p.input("reverse_index", fbs::ScalarType::LONG, {p8});
    p.input("rope_cos", fbs::ScalarType::FLOAT, {p8, s.rope_width});
    p.input("rope_sin", fbs::ScalarType::FLOAT, {p8, s.rope_width});
    p.input("interp_indices", fbs::ScalarType::LONG, {p8, 4});
    p.input("interp_weights", fbs::ScalarType::FLOAT, {p8, 4});
    p.input("pixel_index", fbs::ScalarType::LONG, {p8});
    p.input("window_mask", fbs::ScalarType::FLOAT, {1, 1, p8, p8});
    if (s.extra_input) {
      p.input("extra", fbs::ScalarType::FLOAT, {1});
    }
    const int64_t width = kVisionWidth;
    const std::vector<int64_t> shape = s.rank3_rows
        ? std::vector<int64_t>{1, s.rows, width}
        : std::vector<int64_t>{s.rows, width};
    p.float_constant("features", shape);
    p.call(
        "encoded",
        "torch.ops.aten.add.Tensor",
        {{"self", std::string("features")}, {"other", 1.0}},
        fbs::ScalarType::FLOAT,
        shape);
    p.end_method("vision_encoder", "encoded");

    std::vector<float> rows(s.rows * kVisionWidth, -1.5f);
    std::fill_n(rows.begin(), kVisionWidth, -0.75f);
    std::string metadata = "{\"general.source.gguf.sha256\":\"" + digest + "\"";
    for (const auto& [key, value] :
         {std::pair<const char*, const std::string&>{
              "vision.spatial_merge_size", c.merge},
          {"vision.includes_projection", c.projection},
          {"vision.position_order", c.order}}) {
      if (!value.empty()) {
        metadata += ",\"" + std::string(key) + "\":" + value;
      }
    }
    metadata += "}";
    const std::string annotations = std::string(
                                        "{\"vision\":{\"version\":\"0.1\","
                                        "\"methods\":{") +
        (c.declares_method ? "\"vision_encoder\":{}" : "") + "}}}";
    const std::string dims =
        (s.rank3_rows ? "1," : "") + std::to_string(s.rows) + ",128";
    std::vector<ptn::testing::StoredMember> entries = {
        {ptn::kProgramEntry, p.finish_program()},
        {ptn::kSafeTensorsEntry,
         ptn::testing::float_constants_safetensors({{"features", dims, rows}})},
        {ptn::kMetadataEntry, {metadata.begin(), metadata.end()}},
    };
    if (c.annotations) {
      entries.push_back(
          {ptn::kAnnotationsEntry, {annotations.begin(), annotations.end()}});
    }
    const auto package = ptn::testing::make_zip(entries);
    const auto path = directory_ / "vision.ptn";
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(package.data()), package.size());
    stream.close();
    if (!stream) {
      throw std::runtime_error("could not write test vision package");
    }
    return path.string();
  }

 private:
  std::filesystem::path directory_;
};

} // namespace executorch::extension::llm::testing

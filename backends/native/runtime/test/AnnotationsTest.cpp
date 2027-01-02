// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/Annotations.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <executorch/backends/native/runtime/deserialize/DeserializeError.h>
#include <executorch/backends/native/runtime/deserialize/Limits.h>
#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>

namespace ptn {
namespace {

constexpr std::string_view kAnnotations = R"({
  "llm": {
    "version": "0.1",
    "methods": {"forward": {"token_embd.weight": "forward/embed",
                            "blk.0.inp": "hidden"}},
    "ties": {"output.weight": "token_embd.weight"}
  },
  "x.vendor.tool": {"version": "7.3", "anything": true}
})";

std::vector<uint8_t> make_zip(std::optional<std::string_view> annotations) {
  std::vector<testing::StoredMember> members = {
      {kProgramEntry, {'N', 'P', 'T', 'G'}}};
  if (annotations) {
    members.push_back(
        {kAnnotationsEntry, {annotations->begin(), annotations->end()}});
  }
  return testing::make_zip(members);
}

Package make_package(std::optional<std::string_view> annotations) {
  return Package::load(OwnedBytes::from_vector(make_zip(annotations)));
}

Annotations read_llm(const Package& package) {
  return Annotations(package, "llm", kLlmAnnotationsVersion);
}

// A weight, a cache and an activation, with ids 0, 1 and 2.
Method make_method(std::string name = "forward") {
  Method method;
  method.name = std::move(name);
  method.graph.values.emplace_back("embed", kFloat, std::vector<int64_t>{4, 2});
  method.graph.values.emplace_back("cache", kFloat, std::vector<int64_t>{2});
  method.graph.values.emplace_back(
      "hidden", kFloat, std::vector<int64_t>{1, 3, 2});
  method.data_bindings.push_back(
      DataBinding{0, ValueRole::Parameter, "forward/embed", true, false});
  method.data_bindings.push_back(
      DataBinding{1, ValueRole::Buffer, "state/cache", true, true});
  return method;
}

std::string error_of(const Package& package) {
  try {
    read_llm(package);
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  return "";
}

// cppcheck-suppress-begin syntaxError
TEST(AnnotationsTest, ResolvesWeightsAndValues) {
  const Package package = make_package(kAnnotations);
  const Annotations annotations = read_llm(package);
  const Method method = make_method();

  const AnnotatedValue weight =
      annotations.resolve(method, "token_embd.weight");
  const AnnotatedValue hidden = annotations.resolve(method, "blk.0.inp");

  EXPECT_EQ(weight.data_key, "forward/embed");
  EXPECT_EQ(weight.value_id, 0);
  EXPECT_EQ(hidden.data_key, "");
  EXPECT_EQ(hidden.value_id, 2);
}

TEST(AnnotationsTest, ReportsTies) {
  const Package package = make_package(kAnnotations);
  const Annotations annotations = read_llm(package);

  EXPECT_EQ(annotations.tied_to("output.weight"), "token_embd.weight");
  EXPECT_EQ(annotations.tied_to("token_embd.weight"), std::nullopt);
}

TEST(AnnotationsTest, PackageLoadsDespiteMalformedAnnotations) {
  const Package package = make_package("{not json");

  EXPECT_EQ(package.annotations_json(), "{not json");
  EXPECT_THROW(read_llm(package), std::runtime_error);
}

TEST(AnnotationsTest, VerifyRefusesAnnotationsWithABadChecksum) {
  std::vector<uint8_t> zip = make_zip(kAnnotations);
  const auto stored = std::search(
      zip.begin(), zip.end(), kAnnotations.begin(), kAnnotations.end());
  ASSERT_NE(stored, zip.end());
  stored[kAnnotations.size() / 2] ^= 1;
  const Package package =
      Package::load(OwnedBytes::from_vector(std::move(zip)));

  EXPECT_THROW(package.verify(), std::runtime_error);
}

TEST(AnnotationsTest, VerifyAcceptsMalformedOrAbsentAnnotations) {
  const Package malformed = make_package("{not json");
  const Package without = make_package(std::nullopt);

  EXPECT_NO_THROW(malformed.verify());
  EXPECT_NO_THROW(without.verify());
  EXPECT_THROW(read_llm(malformed), std::runtime_error);
}

TEST(AnnotationsTest, ThrowsTheRuntimesErrorTypes) {
  const std::string deep = std::string(detail::kMaxJsonDepth + 2, '[') +
      std::string(detail::kMaxJsonDepth + 2, ']');
  const Package newer =
      make_package(R"({"llm": {"version": "0.2", "methods": {}}})");
  const Package oversized =
      make_package(std::string(detail::kMaxJsonBytes + 1, ' '));
  const Package nested = make_package(deep);

  EXPECT_THROW(read_llm(newer), UnsupportedVersionError);
  EXPECT_THROW(read_llm(oversized), ResourceLimitError);
  EXPECT_THROW(read_llm(nested), ResourceLimitError);
  try {
    read_llm(make_package("{not json"));
    ADD_FAILURE() << "malformed annotations were read";
  } catch (const ResourceLimitError&) {
    ADD_FAILURE() << "malformed annotations reported as a limit";
  } catch (const UnsupportedVersionError&) {
    ADD_FAILURE() << "malformed annotations reported as a version";
  } catch (const std::runtime_error&) {
  }
}

TEST(AnnotationsTest, ReportsANewerVersionWithNewFieldsAsUnsupported) {
  const Package newer = make_package(
      R"({"llm": {"version": "0.2", "methods": {}, "new_field": {}}})");

  EXPECT_THROW(read_llm(newer), UnsupportedVersionError);
}

TEST(AnnotationsTest, TellsAnAbsentMemberFromAnOversizedOne) {
  const std::string oversized(detail::kMaxJsonBytes + 1, ' ');
  const Package without = make_package(std::nullopt);
  const Package with_oversized = make_package(oversized);

  EXPECT_EQ(without.annotations_size(), std::nullopt);
  EXPECT_EQ(with_oversized.annotations_size(), oversized.size());
  EXPECT_EQ(with_oversized.annotations_json(), "");
  EXPECT_NE(
      error_of(without).find("has no annotations.json"), std::string::npos);
  EXPECT_NE(error_of(with_oversized).find("JSON limit"), std::string::npos);
}

TEST(AnnotationsTest, RefusesNamespacesItCannotRead) {
  const std::vector<std::string_view> documents = {
      R"([])",
      R"({"x.vendor.tool": {"version": "0.1", "methods": {}}})",
      R"({"llm": {"version": "0.2", "methods": {}}})",
      R"({"llm": {"version": "0.1", "methods": {}, "rows": "all"}})",
      R"({"llm": {"version": "0.1"}})",
      R"({"llm": {"version": "0.1", "methods": {"forward": {"a": 1}}}})",
      R"({"llm": {"version": "0.1", "methods": {}, "methods": {}}})",
  };
  for (const std::string_view document : documents) {
    const Package package = make_package(document);
    EXPECT_THROW(read_llm(package), std::runtime_error) << document;
  }
}

TEST(AnnotationsTest, RefusesNamesThatDoNotResolve) {
  const Package package = make_package(
      R"({"llm": {"version": "0.1", "methods": {"forward": {
            "cache": "state/cache", "missing": "nowhere"}}}})");
  const Annotations annotations = read_llm(package);

  EXPECT_THROW(annotations.resolve(make_method(), "cache"), std::runtime_error);
  EXPECT_THROW(
      annotations.resolve(make_method(), "missing"), std::runtime_error);
  EXPECT_THROW(
      annotations.resolve(make_method(), "blk.0.inp"), std::runtime_error);
  EXPECT_THROW(
      annotations.resolve(make_method("prefill"), "cache"), std::runtime_error);
}

TEST(AnnotationsTest, RefusesAValueNameTwoValuesShare) {
  const Package package = make_package(kAnnotations);
  const Annotations annotations = read_llm(package);
  Method method = make_method();
  method.graph.values.emplace_back(
      "hidden", kFloat, std::vector<int64_t>{1, 3, 2});

  EXPECT_THROW(annotations.resolve(method, "blk.0.inp"), std::runtime_error);
}

// The weight decodes with a scale bound under `scale_role` and a zero point
// bound as a Parameter, mutated when `zero_point_mutated`.
Method make_quantized_method(ValueRole scale_role, bool zero_point_mutated) {
  Method method = make_method();
  AffineGroupQuant quant;
  quant.scale_data_key = "forward/embed_scale";
  quant.zero_point_data_key = "forward/embed_zero_point";
  method.graph.values[0].tensor_meta().quant = quant;
  method.graph.values.emplace_back("scale", kFloat, std::vector<int64_t>{4});
  method.graph.values.emplace_back("zero_point", kInt, std::vector<int64_t>{4});
  method.data_bindings.push_back(
      DataBinding{3, scale_role, quant.scale_data_key, true, false});
  method.data_bindings.push_back(DataBinding{
      4,
      ValueRole::Parameter,
      quant.zero_point_data_key,
      true,
      zero_point_mutated});
  return method;
}

TEST(AnnotationsTest, ResolvesAQuantizedWeightWithImmutableDependencies) {
  const Package package = make_package(kAnnotations);
  const Annotations annotations = read_llm(package);
  const Method method = make_quantized_method(ValueRole::Parameter, false);

  EXPECT_EQ(
      annotations.resolve(method, "token_embd.weight").data_key,
      "forward/embed");
}

TEST(AnnotationsTest, RefusesAQuantizedWeightWithMutableDependencies) {
  const Package package = make_package(kAnnotations);
  const Annotations annotations = read_llm(package);
  Method unbound_scale = make_quantized_method(ValueRole::Parameter, false);
  unbound_scale.data_bindings.erase(unbound_scale.data_bindings.end() - 2);
  const std::vector<Method> methods = {
      make_quantized_method(ValueRole::Buffer, false),
      make_quantized_method(ValueRole::Parameter, true),
      unbound_scale,
  };

  for (const Method& method : methods) {
    EXPECT_THROW(
        annotations.resolve(method, "token_embd.weight"), std::runtime_error);
  }
}

std::string with_version(std::string_view version) {
  return R"({"llm": {"version": ")" + std::string(version) +
      R"(", "methods": {"forward": {"blk.0.inp": "hidden"}}}})";
}

TEST(AnnotationsTest, ParsesVersions) {
  EXPECT_EQ(parse_annotations_version("0.1"), (AnnotationsVersion{0, 1}));
  EXPECT_EQ(parse_annotations_version("10.20"), (AnnotationsVersion{10, 20}));
  EXPECT_EQ(
      parse_annotations_version("4294967295.0"),
      (AnnotationsVersion{4294967295u, 0}));
}

// A reader reads its major at any minor up to its own, names included.
TEST(AnnotationsTest, ReadsAnOlderMinorOfItsMajor) {
  const Package package = make_package(with_version("0.1"));
  const Annotations annotations(package, "llm", "0.3");

  EXPECT_EQ(annotations.resolve(make_method(), "blk.0.inp").value_id, 2);
}

// A newer minor may name what this reader does not know, and another major
// may mean anything, older majors included. The refusal names the versions
// the reader reads.
TEST(AnnotationsTest, RefusesANewerMinorOrAnotherMajor) {
  const std::vector<std::pair<std::string_view, std::string_view>> cases = {
      {"0.2", "0.1"}, {"1.0", "0.1"}, {"0.1", "1.1"}, {"1.9", "2.9"}};
  for (const auto& [declared, supported] : cases) {
    const Package package = make_package(with_version(declared));
    const std::string range = "reads " +
        std::string(supported.substr(0, supported.find('.'))) + ".0 to " +
        std::string(supported);
    try {
      Annotations(package, "llm", supported);
      ADD_FAILURE() << declared << " was read by " << supported;
    } catch (const UnsupportedVersionError& error) {
      EXPECT_NE(std::string(error.what()).find(range), std::string::npos)
          << error.what();
    }
  }
}

// A version that is not MAJOR.MINOR is malformed, not unsupported.
TEST(AnnotationsTest, RefusesAMalformedVersion) {
  const std::vector<std::string_view> versions = {
      "0.1.0",
      "00.1",
      "0.01",
      "1",
      ".1",
      "0.",
      "",
      "+0.1",
      "-0.1",
      " 0.1",
      "0.1 ",
      "0x1.0",
      "0.1a",
      "0,1",
      "4294967296.0",
      "0.4294967296"};
  for (const std::string_view version : versions) {
    EXPECT_THROW(parse_annotations_version(version), std::runtime_error)
        << version;
    const Package package = make_package(with_version(version));
    try {
      Annotations(package, "llm", "9.9");
      ADD_FAILURE() << version << " was read";
    } catch (const UnsupportedVersionError&) {
      ADD_FAILURE() << version << " was reported as unsupported";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(
          std::string(error.what()).find("is not MAJOR.MINOR"),
          std::string::npos)
          << error.what();
    }
  }
  for (const std::string_view document :
       {R"({"llm": {"version": 0.1, "methods": {}}})",
        R"({"llm": {"version": null, "methods": {}}})"}) {
    EXPECT_THROW(read_llm(make_package(document)), std::runtime_error)
        << document;
  }
  EXPECT_THROW(
      Annotations(make_package(with_version("0.1")), "llm", "0.1.0"),
      std::invalid_argument);
}

// The fields there since x.0 are read at every minor.
TEST(AnnotationsTest, ReadsTheFieldsOfAnOlderMinor) {
  const Package package = make_package(
      R"({"llm": {"version": "0.0", "methods": {"forward": {}},
                  "ties": {"output.weight": "token_embd.weight"}}})");
  const Annotations annotations = read_llm(package);

  EXPECT_TRUE(annotations.has_method("forward"));
  EXPECT_EQ(annotations.tied_to("output.weight"), "token_embd.weight");
}

// A field this reader does not know is refused as unknown at every minor it
// reads, its own included, whatever minor its caller reads names at.
TEST(AnnotationsTest, RefusesAnUnknownFieldAtEveryMinor) {
  const Package package = make_package(
      R"({"llm": {"version": "0.1", "methods": {}, "rows": "all"}})");
  for (const std::string_view supported : {"0.1", "0.2"}) {
    try {
      Annotations(package, "llm", supported);
      ADD_FAILURE() << "read by " << supported;
    } catch (const UnsupportedVersionError& error) {
      ADD_FAILURE() << supported << " reported a version: " << error.what();
    } catch (const std::runtime_error& error) {
      EXPECT_NE(
          std::string(error.what()).find("unknown field 'rows'"),
          std::string::npos)
          << error.what();
    }
  }
}

// An entry declares its method, even one naming nothing.
TEST(AnnotationsTest, DeclaresTheMethodsItHasEntriesFor) {
  const Package package = make_package(
      R"({"llm": {"version": "0.1", "methods": {
            "forward": {"blk.0.inp": "hidden"}, "text_decoder": {}}}})");
  const Annotations annotations = read_llm(package);

  EXPECT_TRUE(annotations.has_method("forward"));
  EXPECT_TRUE(annotations.has_method("text_decoder"));
  EXPECT_FALSE(annotations.has_method("token_embedding"));
  EXPECT_FALSE(annotations.has_method(""));
}

// Each namespace has its own version and methods.
TEST(AnnotationsTest, ReadsTheVisionNamespace) {
  const Package package = make_package(
      R"({"llm": {"version": "0.1", "methods": {"forward": {}}},
          "vision": {"version": "0.1", "methods": {"vision_encoder": {}}}})");
  const Annotations vision(package, "vision", kVisionAnnotationsVersion);

  EXPECT_TRUE(vision.has_method("vision_encoder"));
  EXPECT_FALSE(vision.has_method("forward"));
  EXPECT_FALSE(read_llm(package).has_method("vision_encoder"));
  EXPECT_THROW(
      Annotations(make_package(with_version("0.1")), "vision", "0.1"),
      std::runtime_error);
}
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn

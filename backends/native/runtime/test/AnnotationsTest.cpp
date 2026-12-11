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
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn

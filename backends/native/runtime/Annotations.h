// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>

namespace ptn {

// The newest version of each namespace this reader implements. A reader reads
// a namespace at its major and any minor up to its own: a minor only adds, and
// any other change takes a new major.
inline constexpr std::string_view kLlmAnnotationsVersion = "0.1";
inline constexpr std::string_view kVisionAnnotationsVersion = "0.1";

// A namespace version, "MAJOR.MINOR".
struct AnnotationsVersion {
  uint32_t major = 0;
  uint32_t minor = 0;

  bool operator==(const AnnotationsVersion&) const = default;
};

// Parses "MAJOR.MINOR": two parts of ASCII digits, neither with a leading zero
// unless it is "0", each within uint32_t. Throws std::runtime_error on
// anything else, such as "0.1.0", "00.1", "1" or a sign or space.
AnnotationsVersion parse_annotations_version(std::string_view text);

// What an annotated name refers to in one method.
struct AnnotatedValue {
  // The data key the method binds, for a weight; empty for any other value.
  std::string data_key;
  // The weight's placeholder value, or the named top-level value.
  ValueId value_id = kInvalid;
};

// One namespace of a package's annotations.json, such as "llm". Execution
// never reads annotations.json: a feature that needs names builds this and
// treats std::runtime_error as "unavailable", leaving the package unaffected.
class Annotations {
 public:
  // Reads namespace `ns`, of which `version` is the newest version the caller
  // implements, and checks its shape. Throws UnsupportedVersionError when the
  // namespace has another major or a newer minor, ResourceLimitError when
  // annotations.json exceeds the JSON limits, and std::runtime_error, which
  // both derive from, when the package has no annotations.json, it is
  // malformed, the namespace is absent or its version is not "MAJOR.MINOR".
  // Throws std::invalid_argument when `version` is not "MAJOR.MINOR".
  Annotations(
      const Package& package,
      std::string_view ns,
      std::string_view version);

  // What `name` refers to in `method`: a weight the method binds immutably, or
  // a value of its top-level graph. Throws std::runtime_error when the method
  // has no such name or its reference is neither.
  AnnotatedValue resolve(const Method& method, std::string_view name) const;

  // The name whose weight `name`'s weight is tied to, if any.
  std::optional<std::string> tied_to(std::string_view name) const;

  // Whether the namespace's methods have an entry for `method`. An entry
  // declares that the package provides the method, even when it names
  // nothing.
  bool has_method(std::string_view method) const;

 private:
  using Names = std::map<std::string, std::string, std::less<>>;

  std::string ns_;
  std::map<std::string, Names, std::less<>> methods_;
  Names ties_;
};

} // namespace ptn

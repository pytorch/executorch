// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>

namespace ptn {

// The llm namespace version this reader implements. While a namespace's major
// version is 0, a reader accepts only the exact versions it implements.
inline constexpr std::string_view kLlmAnnotationsVersion = "0.1";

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
  // Reads namespace `ns` and checks its shape. Throws UnsupportedVersionError
  // when the namespace is not at exactly `version`, ResourceLimitError when
  // annotations.json exceeds the JSON limits, and std::runtime_error, which
  // both derive from, when the package has no annotations.json, it is
  // malformed or the namespace is absent.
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

 private:
  using Names = std::map<std::string, std::string, std::less<>>;

  std::string ns_;
  std::map<std::string, Names, std::less<>> methods_;
  Names ties_;
};

} // namespace ptn

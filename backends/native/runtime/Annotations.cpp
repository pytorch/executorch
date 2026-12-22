// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/Annotations.h>

#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <variant>

#include <executorch/backends/native/runtime/deserialize/DeserializeError.h>
#include <executorch/backends/native/runtime/deserialize/Json.h>
#include <executorch/backends/native/runtime/deserialize/Limits.h>

namespace ptn {
namespace {

std::string where(std::string_view ns) {
  return "annotations: " + std::string(ns) + ": ";
}

[[noreturn]] void fail(std::string_view ns, const std::string& message) {
  throw std::runtime_error(where(ns) + message);
}

std::map<std::string, std::string, std::less<>>
read_names(const Json& object, std::string_view ns, const std::string& where) {
  if (!object.is_object()) {
    fail(ns, where + " is not an object");
  }
  std::map<std::string, std::string, std::less<>> names;
  for (auto entry = object.begin(); entry != object.end(); ++entry) {
    const Json& reference = entry.value();
    if (entry.key().empty() || !reference.is_string() ||
        reference.get_ref<const std::string&>().empty()) {
      fail(ns, where + " entries must map a name to a non-empty string");
    }
    names.emplace(entry.key(), reference.get<std::string>());
  }
  return names;
}

[[noreturn]] void malformed_version(std::string_view text) {
  throw std::runtime_error(
      "annotations: version '" + std::string(text) + "' is not MAJOR.MINOR");
}

uint32_t parse_version_part(std::string_view part, std::string_view text) {
  if (part.empty() || (part.size() > 1 && part.front() == '0')) {
    malformed_version(text);
  }
  uint64_t value = 0;
  for (const char digit : part) {
    if (digit < '0' || digit > '9') {
      malformed_version(text);
    }
    value = value * 10 + static_cast<uint64_t>(digit - '0');
    if (value > std::numeric_limits<uint32_t>::max()) {
      malformed_version(text);
    }
  }
  return static_cast<uint32_t>(value);
}

AnnotationsVersion supported_version(
    std::string_view ns,
    std::string_view version) {
  try {
    return parse_annotations_version(version);
  } catch (const std::runtime_error&) {
    throw std::invalid_argument(
        where(ns) + "the supported version '" + std::string(version) +
        "' is not MAJOR.MINOR");
  }
}

const Json& read_namespace(const Json& doc, std::string_view ns) {
  if (!doc.is_object()) {
    fail(ns, "annotations.json is not a JSON object");
  }
  const auto found = doc.find(std::string(ns));
  if (found == doc.end()) {
    fail(ns, "annotations.json has no such namespace");
  }
  if (!found->is_object()) {
    fail(ns, "the namespace is not an object");
  }
  return *found;
}

// The fields of every version so far, all there since x.0. Fields are this
// reader's to check, whatever minor its caller reads names at, so it refuses
// any it does not know at every minor. A minor that adds a field adds it here,
// accepted only in a namespace at that minor or later.
void check_fields(const Json& body, std::string_view ns) {
  for (auto field = body.begin(); field != body.end(); ++field) {
    if (field.key() != "version" && field.key() != "methods" &&
        field.key() != "ties") {
      fail(ns, "unknown field '" + field.key() + "'");
    }
  }
}

std::string_view member_text(const Package& package, std::string_view ns) {
  const std::optional<size_t> size = package.annotations_size();
  if (!size) {
    fail(ns, "the package has no annotations.json");
  }
  if (*size > detail::kMaxJsonBytes) {
    throw ResourceLimitError(
        where(ns) + "annotations.json is " + std::to_string(*size) +
        " bytes, over the " + std::to_string(detail::kMaxJsonBytes) +
        "-byte JSON limit");
  }
  return package.annotations_json();
}

// A weight is immutable only if it and the scales and zero points it decodes
// with are package data no method can write. A Buffer is refused even where
// this method does not write it, since another method may.
void check_immutable(
    std::string_view ns,
    const Method& method,
    const std::string& key,
    const std::string& quoted) {
  const DataBinding* binding = find_data_binding(method, key);
  if (binding == nullptr) {
    fail(
        ns,
        quoted + " depends on '" + key + "', which the method does not bind");
  }
  if (binding->mutated || binding->role == ValueRole::Buffer) {
    fail(ns, quoted + " depends on mutable state '" + key + "'");
  }
}

void check_weight(
    std::string_view ns,
    const Method& method,
    const DataBinding& weight,
    const std::string& quoted) {
  check_immutable(ns, method, weight.key, quoted);
  const Value& value = method.graph.value(weight.value_id);
  if (!value.is_tensor() || !value.tensor_meta().quant) {
    return;
  }
  const auto* affine =
      std::get_if<AffineGroupQuant>(&*value.tensor_meta().quant);
  if (affine == nullptr) {
    return;
  }
  check_immutable(ns, method, affine->scale_data_key, quoted);
  if (!affine->zero_point_data_key.empty()) {
    check_immutable(ns, method, affine->zero_point_data_key, quoted);
  }
}

} // namespace

AnnotationsVersion parse_annotations_version(std::string_view text) {
  const size_t dot = text.find('.');
  if (dot == std::string_view::npos) {
    malformed_version(text);
  }
  return {
      parse_version_part(text.substr(0, dot), text),
      parse_version_part(text.substr(dot + 1), text)};
}

Annotations::Annotations(
    const Package& package,
    std::string_view ns,
    std::string_view version)
    : ns_(ns) {
  const AnnotationsVersion supported = supported_version(ns, version);
  const std::string_view text = member_text(package, ns);
  Json doc;
  try {
    doc = parse_json(text);
  } catch (const ResourceLimitError& error) {
    throw ResourceLimitError(where(ns) + error.what());
  } catch (const std::exception& error) {
    fail(ns, std::string("invalid annotations.json: ") + error.what());
  }
  const Json& body = read_namespace(doc, ns);

  const auto found_version = body.find("version");
  if (found_version == body.end() || !found_version->is_string()) {
    fail(ns, "version is missing or not a string");
  }
  const std::string& declared = found_version->get_ref<const std::string&>();
  AnnotationsVersion found;
  try {
    found = parse_annotations_version(declared);
  } catch (const std::runtime_error&) {
    fail(ns, "version '" + declared + "' is not MAJOR.MINOR");
  }
  if (found.major != supported.major || found.minor > supported.minor) {
    throw UnsupportedVersionError(
        where(ns) + "version " + declared + " is not supported: this reader " +
        "reads " + std::to_string(supported.major) + ".0 to " +
        std::string(version));
  }
  check_fields(body, ns);
  const auto methods = body.find("methods");
  if (methods == body.end() || !methods->is_object()) {
    fail(ns, "methods is missing or not an object");
  }
  for (auto method = methods->begin(); method != methods->end(); ++method) {
    methods_.emplace(
        method.key(),
        read_names(method.value(), ns, "methods." + method.key()));
  }
  const auto ties = body.find("ties");
  if (ties != body.end()) {
    ties_ = read_names(*ties, ns, "ties");
  }
}

AnnotatedValue Annotations::resolve(const Method& method, std::string_view name)
    const {
  const std::string quoted =
      "'" + std::string(name) + "' in method '" + method.name + "'";
  const auto names = methods_.find(method.name);
  if (names == methods_.end()) {
    fail(ns_, quoted + " is not annotated");
  }
  const auto entry = names->second.find(name);
  if (entry == names->second.end()) {
    fail(ns_, quoted + " is not annotated");
  }
  const std::string& reference = entry->second;
  if (const DataBinding* binding = find_data_binding(method, reference)) {
    check_weight(ns_, method, *binding, quoted);
    return {reference, binding->value_id};
  }
  ValueId found = kInvalid;
  for (size_t id = 0; id < method.graph.values.size(); ++id) {
    if (method.graph.values[id].name != reference) {
      continue;
    }
    if (valid(found)) {
      fail(
          ns_,
          quoted + " names '" + reference +
              "', which more than one value of the method has");
    }
    found = static_cast<ValueId>(id);
  }
  if (!valid(found)) {
    fail(
        ns_,
        quoted + " names '" + reference +
            "', which the method neither binds nor computes");
  }
  return {{}, found};
}

bool Annotations::has_method(std::string_view method) const {
  return methods_.find(method) != methods_.end();
}

std::optional<std::string> Annotations::tied_to(std::string_view name) const {
  const auto entry = ties_.find(name);
  if (entry == ties_.end()) {
    return std::nullopt;
  }
  return entry->second;
}

} // namespace ptn

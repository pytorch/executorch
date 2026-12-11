// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/Imports.h>

#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <executorch/backends/native/runtime/Annotations.h>
#include <executorch/backends/native/runtime/Validation.h>

namespace ptn {
namespace {

[[noreturn]] void refuse(const ConstantImport& import, const std::string& why) {
  throw std::runtime_error(
      "native package: constant '" + import.data_key +
      "' imported from base '" + import.base_name + "', " + why);
}

struct ImportBindings {
  // Of any binding; validate_program_state keeps them consistent.
  const TensorMeta* meta = nullptr;
  // The first method binding it without data or writing it.
  std::optional<std::string> refusing_method;
};

// The bindings of each import of `package` in `program`, in one pass.
std::unordered_map<std::string, ImportBindings> import_bindings(
    const Package& package,
    const Program& program) {
  std::unordered_map<std::string, ImportBindings> out;
  for (const std::string& name : program.method_names()) {
    const Method& method = program.get_method(name);
    for (const DataBinding& binding : method.data_bindings) {
      if (package.find_import(binding.key) == nullptr) {
        continue;
      }
      ImportBindings& bindings = out[binding.key];
      if ((!binding.has_data || binding.mutated) && !bindings.refusing_method) {
        bindings.refusing_method = name;
      }
      bindings.meta = &method.graph.value(binding.value_id).tensor_meta();
    }
  }
  return out;
}

const TensorMeta& imported_meta(
    const ConstantImport& import,
    const std::unordered_map<std::string, ImportBindings>& bindings) {
  const auto found = bindings.find(import.data_key);
  if (found == bindings.end()) {
    refuse(import, "no method binds it");
  }
  if (found->second.refusing_method) {
    refuse(
        import,
        "method '" + *found->second.refusing_method +
            "' binds it without data or writes it");
  }
  const TensorMeta& meta = *found->second.meta;
  if (meta.quant && std::holds_alternative<AffineGroupQuant>(*meta.quant)) {
    refuse(import, "only plain or packed constants can be imported");
  }
  return meta;
}

// The key of the base constant `import` names, owning its bytes in the base.
std::string resolve_base_constant(
    const ConstantImport& import,
    const TensorMeta& meta,
    const Annotations& annotations,
    const Method& method,
    const ImportBase& base) {
  AnnotatedValue value;
  try {
    value = annotations.resolve(method, import.base_name);
  } catch (const std::runtime_error& error) {
    refuse(import, error.what());
  }
  if (value.data_key.empty()) {
    refuse(import, "the base's annotations name no weight by that name");
  }
  if (method.graph.value(value.value_id).tensor_meta() != meta) {
    refuse(import, "the base constant's dtype, sizes or quantization differ");
  }
  const std::optional<ConstantInfo> info =
      base.package->constant_info(value.data_key);
  if (base.package->find_import(info ? info->owner : value.data_key)) {
    refuse(
        import, "the base imports it too; import from the package storing it");
  }
  try {
    validate_constant(meta, *base.package, value.data_key);
  } catch (const std::runtime_error& error) {
    refuse(import, error.what());
  }
  return info->owner;
}

} // namespace

// cppcheck-suppress unusedFunction
void bind_imports(
    Package& package,
    const Program& program,
    const ImportBase& base) {
  if (package.imports().empty()) {
    return;
  }
  if (base.package == nullptr || base.program == nullptr) {
    refuse(package.imports().front(), "no base supplied");
  }
  std::optional<Annotations> annotations;
  try {
    annotations.emplace(*base.package, "llm", kLlmAnnotationsVersion);
  } catch (const std::runtime_error& error) {
    refuse(package.imports().front(), error.what());
  }
  const Method& method = base.program->get_method(base.method);
  const auto bindings = import_bindings(package, program);
  std::vector<std::pair<std::string, std::string>> bound;
  for (const ConstantImport& import : package.imports()) {
    if (package.import_bound(import.data_key)) {
      refuse(import, "it is already bound");
    }
    const TensorMeta& meta = imported_meta(import, bindings);
    bound.emplace_back(
        import.data_key,
        resolve_base_constant(import, meta, *annotations, method, base));
  }
  // Two keys may import one base constant, as a tied head does. An engine
  // that materializes constants per (package, owner key) then loads it twice.
  for (const auto& [key, base_key] : bound) {
    package.bind_import(key, base.package, base_key);
  }
}

} // namespace ptn

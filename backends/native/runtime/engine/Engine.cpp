// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/Engine.h>

#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/Validation.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>

namespace ptn {
namespace {

// Appends each tap to `method`'s outputs as a user output.
void add_taps(Method& method, const std::vector<std::string>& taps) {
  Graph& graph = method.graph;
  std::unordered_map<std::string, ValueId> by_name;
  for (size_t i = 0; i < graph.values.size(); ++i) {
    by_name.emplace(graph.values[i].name, static_cast<ValueId>(i));
  }
  NodeId output = kInvalid;
  for (const NodeId id : graph.schedule) {
    if (graph.node(id).op_kind == OpKind::Output) {
      output = id;
    }
  }
  if (!valid(output)) {
    throw std::runtime_error(
        "method '" + method.name + "' has no output node to tap");
  }
  std::unordered_set<ValueId> tapped;
  for (const std::string& name : taps) {
    const auto found = by_name.find(name);
    const std::string what =
        "tap '" + name + "' of method '" + method.name + "' ";
    if (name.empty() || found == by_name.end()) {
      throw std::invalid_argument(what + "names no value of its graph");
    }
    const Value& value = graph.value(found->second);
    if (!value.is_tensor() || value.role != ValueRole::Intermediate ||
        !valid(value.producer_id)) {
      throw std::invalid_argument(what + "is not a tensor the graph computes");
    }
    if (!tapped.insert(found->second).second) {
      throw std::invalid_argument(what + "is requested twice");
    }
    graph.node(output).inputs.push_back(
        {.name = "", .arg = TensorArg{found->second}});
    graph.output_ids.push_back(found->second);
    method.output_specs.push_back(OutputSpec{});
  }
  graph.rebuild_def_use();
}

PreparedSignature signature_of(const Method& method) {
  PreparedSignature signature;
  for (const ValueId id : method.graph.input_ids) {
    signature.inputs.push_back(method.graph.value(id).name);
  }
  for (size_t i = 0; i < method.graph.output_ids.size(); ++i) {
    if (method.output_specs.at(i).kind == OutputKind::UserOutput) {
      signature.outputs.push_back(
          method.graph.value(method.graph.output_ids[i]).name);
    }
  }
  return signature;
}

} // namespace

// Out of line so each vtable is emitted here rather than in every translation
// unit that includes the header.
EngineExecutable::~EngineExecutable() = default;

// NOLINTNEXTLINE(clang-diagnostic-missing-noreturn): overrides may return.
void EngineExecutable::resize_input(size_t, const std::vector<int64_t>&) {
  throw std::runtime_error("engine does not support resizing inputs");
}

RowsBuffer::~RowsBuffer() = default;

// NOLINTNEXTLINE(clang-diagnostic-missing-noreturn): overrides may return.
void EngineExecutable::write_output_rows(
    size_t,
    std::shared_ptr<RowsBuffer>,
    int64_t,
    int64_t) {
  throw std::runtime_error("engine has no rows buffers");
}

// NOLINTNEXTLINE(clang-diagnostic-missing-noreturn): overrides may return.
void EngineExecutable::read_input_rows(
    size_t,
    std::shared_ptr<const RowsBuffer>,
    std::vector<RowRange>) {
  throw std::runtime_error("engine has no rows buffers");
}

EngineContext::EngineContext(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package)
    : program_(std::move(program)), package_(std::move(package)) {
  if (program_ == nullptr || package_ == nullptr) {
    throw std::invalid_argument("engine context requires program and package");
  }
  validate_program_state(*program_);
}

EngineContext::~EngineContext() = default;

const Program& EngineContext::program() const {
  return *program_;
}

const Package& EngineContext::package() const {
  return *package_;
}

std::unique_ptr<EngineExecutable> EngineContext::compile(
    const std::string& method_name) {
  return compile_checked(program_->get_method(method_name));
}

PreparedExecutable EngineContext::prepare(
    const std::string& method_name,
    const MethodRewrite& rewrite) {
  auto method = std::make_unique<Method>(program_->get_method(method_name));
  add_taps(*method, rewrite.taps);
  PreparedExecutable prepared{
      .executable = compile_checked(*method),
      .signature = signature_of(*method)};
  prepared_.push_back(std::move(method));
  return prepared;
}

std::unique_ptr<EngineExecutable> EngineContext::compile_checked(
    const Method& method) {
  validate_method_constants(method, *package_);
  std::unique_ptr<EngineExecutable> executable = compile_method(method);
  if (executable == nullptr) {
    throw std::runtime_error("engine returned a null executable");
  }
  return executable;
}

SharedConstants::~SharedConstants() = default;

// NOLINTNEXTLINE(clang-diagnostic-missing-noreturn): overrides may return.
std::shared_ptr<const SharedConstants> EngineContext::export_constants(
    const std::vector<std::string>&) const {
  throw std::runtime_error("engine cannot share constants between contexts");
}

std::vector<std::string> EngineContext::shared_constant_keys() const {
  return {};
}

EngineHost::~EngineHost() = default;

void EngineHost::validate_execution_policy(
    const EngineExecutionPolicy& policy,
    std::optional<ScalarType> /*offgraph_kv_dtype*/) const {
  if (policy.cpu_threads < 0) {
    throw std::invalid_argument("CPU thread count must be non-negative");
  }
  if (policy.cpu_threads != 0) {
    throw std::runtime_error(name() + ": CPU thread selection is unsupported");
  }
  if (policy.f32_attention_kv_for_testing) {
    throw std::runtime_error(name() + ": F32 attention inputs are unsupported");
  }
}

std::unique_ptr<EngineContext> EngineHost::create_context_with_policy(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& bindings,
    const EngineExecutionPolicy& policy) {
  EngineHost::validate_execution_policy(policy, std::nullopt);
  return create_context_with_options(
      std::move(program), std::move(package), bindings);
}

// NOLINTBEGIN(clang-diagnostic-missing-noreturn): overrides may return.
std::shared_ptr<RowsBuffer>
EngineHost::create_rows_buffer(ScalarType, int64_t, int64_t) {
  throw std::runtime_error(name() + ": engine has no rows buffers");
}
// NOLINTEND(clang-diagnostic-missing-noreturn)

// NOLINTNEXTLINE(clang-diagnostic-missing-noreturn): overrides may return.
void EngineHost::copy_rows(const RowsBuffer&, RowRange, RowsBuffer&, int64_t) {
  throw std::runtime_error(name() + ": engine has no rows buffers");
}

std::unique_ptr<EngineContext> EngineHost::create_context_sharing_constants(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& options,
    SharedConstantCandidates candidates) {
  if (candidates.policy == SharePolicy::kRequired && !candidates.keys.empty()) {
    throw std::invalid_argument(name() + ": cannot share constants");
  }
  return create_context_with_options(
      std::move(program), std::move(package), options);
}

std::unique_ptr<EngineContext>
EngineHost::create_context_sharing_constants_with_policy(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& options,
    SharedConstantCandidates candidates,
    const EngineExecutionPolicy& policy) {
  EngineHost::validate_execution_policy(policy, std::nullopt);
  return create_context_sharing_constants(
      std::move(program), std::move(package), options, std::move(candidates));
}

std::unique_ptr<EngineContext> EngineHost::create_context_with_options(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& options) {
  if (!options.empty()) {
    throw std::invalid_argument(
        name() + ": unsupported context option '" + options.begin()->first +
        "'");
  }
  return create_context(std::move(program), std::move(package));
}

} // namespace ptn

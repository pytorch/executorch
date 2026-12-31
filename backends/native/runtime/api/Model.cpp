// cppcheck-suppress-file useStlAlgorithm

// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/api/Model.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/MethodMeta.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/Validation.h>
#include <executorch/backends/native/runtime/api/Session.h>
#include <executorch/backends/native/runtime/deserialize/Limits.h>
#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/engine/Engine.h>

namespace ptn {
namespace detail {

class ModelImpl final {
 public:
  std::shared_ptr<const Package> package;
  std::shared_ptr<const Program> program;
  std::vector<std::string> method_names;
  std::unordered_map<std::string, MethodInfo> method_info;
};

struct DynamicInput {
  size_t index;
  std::vector<int64_t> sizes;
};

struct PreparedMethod {
  std::unique_ptr<EngineExecutable> executable;
  std::vector<DynamicInput> dynamic_inputs;
};

// Defined here to keep the private Session implementation out of its API.
// @lint-ignore CLANGTIDY
class SessionImpl final {
 public:
  SessionImpl(
      std::shared_ptr<const ModelImpl> model,
      std::unique_ptr<EngineContext> context)
      : model(std::move(model)), context(std::move(context)) {}

  std::shared_ptr<const ModelImpl> model;
  std::unique_ptr<EngineContext> context;
  std::unordered_map<std::string, PreparedMethod> executables;
  std::vector<size_t> input_numel;
  std::vector<size_t> output_numel;
};

} // namespace detail
namespace {

std::shared_ptr<const detail::ModelImpl> load_model(OwnedBytes bytes) {
  auto package = std::make_shared<Package>(Package::load(std::move(bytes)));
  const ByteSpan program_bytes = package->program_bytes();
  auto program = std::make_shared<Program>(
      Program::load(program_bytes.data(), program_bytes.size()));
  validate_program_state(*program);

  auto impl = std::make_shared<detail::ModelImpl>();
  impl->package = std::move(package);
  impl->program = std::move(program);
  impl->method_names = impl->program->method_names();
  for (const std::string& name : impl->method_names) {
    const Method& method = impl->program->get_method(name);
    impl->method_info.emplace(name, MethodMeta::from_method(method));
  }
  return impl;
}

bool same_extents(
    std::span<const int64_t> expected,
    std::span<const int64_t> actual) {
  return expected.size() == actual.size() &&
      std::equal(expected.begin(), expected.end(), actual.begin());
}

size_t validate_dynamic_layout(
    const TensorInfo& spec,
    std::span<const int64_t> sizes,
    std::span<const int64_t> strides) {
  if (sizes.size() != spec.sizes().size() || strides.size() != sizes.size()) {
    throw std::invalid_argument("tensor rank does not match");
  }
  int64_t stride = 1;
  bool empty = false;
  for (const auto dim : std::views::reverse(spec.dim_order())) {
    const int64_t extent = sizes[dim];
    if (extent < spec.lower_bounds()[dim] || extent > spec.sizes()[dim]) {
      throw std::invalid_argument(
          "tensor shape is outside the method's bounds");
    }
    if (strides[dim] != stride) {
      throw std::invalid_argument("tensor strides do not match its layout");
    }
    // TensorInfo checked the stride product at the upper bounds.
    stride *= std::max<int64_t>(extent, 1);
    empty |= extent == 0;
  }
  return empty ? 0 : static_cast<size_t>(stride);
}

template <typename View>
size_t validate_view(const TensorInfo& spec, const View& view) {
  if (spec.dtype() != view.dtype()) {
    throw std::invalid_argument("tensor dtype does not match");
  }
  size_t numel = spec.numel();
  if (spec.lower_bounds().empty()) {
    if (!same_extents(spec.sizes(), view.sizes()) ||
        !same_extents(spec.strides(), view.strides())) {
      throw std::invalid_argument("tensor shape or strides do not match");
    }
  } else {
    numel = validate_dynamic_layout(spec, view.sizes(), view.strides());
  }
  const size_t nbytes = numel * element_size(spec.dtype());
  if (view.nbytes() < nbytes || (nbytes != 0 && view.data() == nullptr)) {
    throw std::invalid_argument("tensor storage is too small or null");
  }
  return numel;
}

std::vector<detail::DynamicInput> validate_executable(
    const MethodInfo& info,
    const EngineExecutable& executable) {
  if (executable.num_inputs() != info.inputs().size() ||
      executable.num_outputs() != info.outputs().size()) {
    throw std::runtime_error(
        "engine executable signature count does not match the method");
  }
  std::vector<detail::DynamicInput> dynamic_inputs;
  for (size_t i = 0; i < info.inputs().size(); ++i) {
    auto sizes = executable.input_sizes(i);
    if (executable.input_dtype(i) != info.inputs()[i].dtype() ||
        !same_extents(info.inputs()[i].sizes(), sizes)) {
      throw std::runtime_error(
          "engine executable input does not match the method");
    }
    if (!info.inputs()[i].lower_bounds().empty()) {
      dynamic_inputs.push_back({i, std::move(sizes)});
    }
  }
  for (size_t i = 0; i < info.outputs().size(); ++i) {
    const TensorInfo& output = info.outputs()[i];
    if (executable.output_dtype(i) != output.dtype() ||
        (output.lower_bounds().empty() &&
         !same_extents(output.sizes(), executable.output_sizes(i)))) {
      throw std::runtime_error(
          "engine executable output does not match the method");
    }
  }
  return dynamic_inputs;
}

void resize_inputs(
    detail::PreparedMethod& method,
    std::span<const ConstTensorView> inputs) {
  for (auto& [index, current] : method.dynamic_inputs) {
    // A failed resize may have changed the engine's shape. Dynamic inputs
    // always have positive rank, so an empty vector marks an unknown shape.
    if (current.empty()) {
      current = method.executable->input_sizes(index);
    }
    const auto sizes = inputs[index].sizes();
    if (!same_extents(current, sizes)) {
      auto next = std::exchange(current, {});
      next.assign(sizes.begin(), sizes.end());
      method.executable->resize_input(index, next);
      current = std::move(next);
    }
  }
}

const Package& package_of(
    const std::shared_ptr<const detail::ModelImpl>& impl) {
  if (impl == nullptr) {
    throw std::logic_error("model has been moved from");
  }
  return *impl->package;
}

} // namespace

Model::Model(std::shared_ptr<const detail::ModelImpl> impl)
    : impl_(std::move(impl)) {}

Model::Model(const Model&) = default;
Model& Model::operator=(const Model&) = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;
Model::~Model() = default;

Model Model::load_file(std::string_view path, FileMode mode) {
  if (path.find('\0') != std::string_view::npos) {
    throw std::invalid_argument("model path contains a null byte");
  }
  return Model(load_model(OwnedBytes::from_file(
      std::string(path), mode == FileMode::Mmap, detail::kMaxPackageBytes)));
}

Model Model::load_bytes(std::vector<uint8_t> bytes) {
  return Model(load_model(OwnedBytes::from_vector(std::move(bytes))));
}

std::span<const std::string> Model::method_names() const {
  return impl_ == nullptr ? std::span<const std::string>{}
                          : std::span<const std::string>(impl_->method_names);
}

MethodInfo Model::method_info(std::string_view name) const {
  if (impl_ == nullptr) {
    throw std::logic_error("model has been moved from");
  }
  const auto it = impl_->method_info.find(std::string(name));
  if (it == impl_->method_info.end()) {
    throw std::invalid_argument("unknown method name");
  }
  return it->second;
}

std::optional<int64_t> Model::metadata_int(std::string_view name) const {
  return package_of(impl_).metadata_int(std::string(name));
}

std::optional<double> Model::metadata_double(std::string_view name) const {
  return package_of(impl_).metadata_double(std::string(name));
}

std::optional<std::string> Model::metadata_string(std::string_view name) const {
  return package_of(impl_).metadata_string(std::string(name));
}

std::optional<std::vector<int64_t>> Model::metadata_ints(
    std::string_view name) const {
  return package_of(impl_).metadata_ints(std::string(name));
}

Session Model::create_session(EngineHost& host) const {
  if (impl_ == nullptr) {
    throw std::logic_error("model has been moved from");
  }
  std::unique_ptr<EngineContext> context =
      host.create_context(impl_->program, impl_->package);
  if (context == nullptr) {
    throw std::runtime_error("engine host returned a null context");
  }
  return Session(
      std::make_unique<detail::SessionImpl>(impl_, std::move(context)));
}

OutputShapeMismatch::OutputShapeMismatch(
    size_t output_index,
    std::vector<int64_t> actual_sizes)
    : std::runtime_error("output shape mismatch after execution"),
      output_index_(output_index),
      actual_sizes_(std::move(actual_sizes)) {}

Session::Session(std::unique_ptr<detail::SessionImpl> impl)
    : impl_(std::move(impl)) {}

Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;
Session::~Session() = default;

void Session::prepare(std::string_view method_name) {
  if (impl_ == nullptr) {
    throw std::logic_error("session has been moved from");
  }
  const std::string name(method_name);
  if (impl_->executables.contains(name)) {
    return;
  }
  const auto metadata = impl_->model->method_info.find(name);
  if (metadata == impl_->model->method_info.end()) {
    throw std::invalid_argument("unknown method name");
  }
  std::unique_ptr<EngineExecutable> executable = impl_->context->compile(name);
  if (executable == nullptr) {
    throw std::runtime_error("engine context returned a null executable");
  }
  auto dynamic_inputs = validate_executable(metadata->second, *executable);
  impl_->executables.emplace(
      name,
      detail::PreparedMethod{std::move(executable), std::move(dynamic_inputs)});
}

void Session::release(std::string_view method_name) {
  if (impl_ == nullptr) {
    throw std::logic_error("session has been moved from");
  }
  const std::string name(method_name);
  if (!impl_->model->method_info.contains(name)) {
    throw std::invalid_argument("unknown method name");
  }
  impl_->executables.erase(name);
}

bool Session::is_prepared(std::string_view method_name) const {
  return impl_ != nullptr &&
      impl_->executables.contains(std::string(method_name));
}

void Session::run(
    std::string_view method_name,
    std::span<const ConstTensorView> inputs,
    std::span<MutableTensorView> outputs) {
  if (impl_ == nullptr) {
    throw std::logic_error("session has been moved from");
  }
  const std::string name(method_name);
  const auto metadata = impl_->model->method_info.find(name);
  if (metadata == impl_->model->method_info.end()) {
    throw std::invalid_argument("unknown method name");
  }
  const MethodInfo& info = metadata->second;
  if (inputs.size() != info.inputs().size() ||
      outputs.size() != info.outputs().size()) {
    throw std::invalid_argument("tensor argument count does not match");
  }
  auto& input_numel = impl_->input_numel;
  input_numel.resize(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    input_numel[i] = validate_view(info.inputs()[i], inputs[i]);
  }
  auto& output_numel = impl_->output_numel;
  output_numel.resize(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    output_numel[i] = validate_view(info.outputs()[i], outputs[i]);
  }

  prepare(name);
  auto& method = impl_->executables.at(name);
  resize_inputs(method, inputs);
  EngineExecutable& executable = *method.executable;
  for (size_t i = 0; i < inputs.size(); ++i) {
    executable.set_input(
        i, inputs[i].data(), input_numel[i], inputs[i].dtype());
  }
  executable.execute();

  for (size_t i = 0; i < outputs.size(); ++i) {
    if (info.outputs()[i].lower_bounds().empty()) {
      continue;
    }
    auto actual = executable.output_sizes(i);
    if (!same_extents(actual, outputs[i].sizes())) {
      throw OutputShapeMismatch(i, std::move(actual));
    }
  }
  std::vector<std::vector<uint8_t>> pending;
  pending.reserve(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    const ScalarType dtype = outputs[i].dtype();
    pending.emplace_back(output_numel[i] * element_size(dtype));
    executable.get_output(i, pending.back().data(), output_numel[i], dtype);
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (!pending.at(i).empty()) {
      std::memcpy(
          outputs[i].data(), pending.at(i).data(), pending.at(i).size());
    }
  }
}

} // namespace ptn

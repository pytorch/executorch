/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/common/Program.h>

#include <algorithm>
#include <functional>
#include <iterator>
#include <numeric>

namespace executorch::extension::audio {
namespace {

template <typename... Fs>
struct Overloaded : Fs... {
  using Fs::operator()...;
};

std::vector<int64_t> contiguous_strides(const std::vector<int64_t>& sizes) {
  std::vector<int64_t> strides(sizes.size());
  int64_t stride = 1;
  for (size_t i = sizes.size(); i-- > 0;) {
    strides[i] = stride;
    stride *= sizes[i];
  }
  return strides;
}

size_t nbytes(const TensorArg& arg) {
  return static_cast<size_t>(std::accumulate(
             arg.sizes.begin(),
             arg.sizes.end(),
             int64_t{1},
             std::multiplies<>())) *
      ptn::element_size(arg.dtype);
}

TensorShape shape_of(const ptn::TensorInfo& info) {
  return {
      info.dtype(),
      {info.sizes().begin(), info.sizes().end()},
      std::vector<int64_t>(
          info.lower_bounds().begin(), info.lower_bounds().end())};
}

std::vector<TensorShape> shapes_of(const std::vector<ptn::TensorInfo>& infos) {
  std::vector<TensorShape> shapes;
  shapes.reserve(infos.size());
  std::transform(
      infos.begin(), infos.end(), std::back_inserter(shapes), shape_of);
  return shapes;
}

std::optional<MethodSignature> signature_of(
    const ptn::Model& model,
    std::string_view method) {
  const auto names = model.method_names();
  if (std::find(names.begin(), names.end(), method) == names.end()) {
    return std::nullopt;
  }
  const ptn::MethodInfo info = model.method_info(method);
  return MethodSignature{shapes_of(info.inputs()), shapes_of(info.outputs())};
}

void run_on(
    ptn::Session& session,
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs) {
  std::vector<std::vector<int64_t>> strides;
  strides.reserve(inputs.size() + outputs.size());
  std::vector<ptn::ConstTensorView> in;
  in.reserve(inputs.size());
  for (const TensorArg& arg : inputs) {
    // cppcheck-suppress useStlAlgorithm ; the loop also stores strides
    in.emplace_back(
        arg.dtype,
        arg.sizes,
        strides.emplace_back(contiguous_strides(arg.sizes)),
        arg.data,
        nbytes(arg));
  }
  std::vector<ptn::MutableTensorView> out;
  out.reserve(outputs.size());
  for (const TensorArg& arg : outputs) {
    // cppcheck-suppress useStlAlgorithm ; the loop also stores strides
    out.emplace_back(
        arg.dtype,
        arg.sizes,
        strides.emplace_back(contiguous_strides(arg.sizes)),
        arg.data,
        nbytes(arg));
  }
  session.run(method, in, out);
}

} // namespace

std::optional<int64_t> ProgramRef::metadata_int(std::string_view key) const {
  return std::visit(
      Overloaded{
          [&](const ptn::Model* model) { return model->metadata_int(key); },
          [&](const Program* program) { return program->metadata_int(key); }},
      target_);
}

std::optional<double> ProgramRef::metadata_double(std::string_view key) const {
  return std::visit(
      Overloaded{
          [&](const ptn::Model* model) { return model->metadata_double(key); },
          [&](const Program* program) {
            return program->metadata_double(key);
          }},
      target_);
}

std::optional<MethodSignature> ProgramRef::signature(
    std::string_view method) const {
  return std::visit(
      Overloaded{
          [&](const ptn::Model* model) { return signature_of(*model, method); },
          [&](const Program* program) { return program->signature(method); }},
      target_);
}

void RunnerRef::run(
    std::string_view method,
    const std::vector<TensorArg>& inputs,
    const std::vector<TensorArg>& outputs) const {
  std::visit(
      Overloaded{
          [&](ptn::Session* session) {
            run_on(*session, method, inputs, outputs);
          },
          [&](Program* program) { program->run(method, inputs, outputs); }},
      target_);
}

} // namespace executorch::extension::audio

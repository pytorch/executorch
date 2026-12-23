// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <executorch/backends/native/runtime/vulkan/VulkanEngine.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffers.h>

#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>
#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/backends/native/runtime/native_graph_generated.h>

namespace ptn::vulkan_test {

namespace fbs = ::native_backend;

inline flatbuffers::Offset<
    flatbuffers::Vector<flatbuffers::Offset<flatbuffers::String>>>
create_strings(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<std::string>& values) {
  return builder.CreateVectorOfStrings(values);
}

inline flatbuffers::Offset<fbs::TensorMeta> create_tensor_meta(
    flatbuffers::FlatBufferBuilder& builder,
    fbs::ScalarType dtype,
    const std::vector<int64_t>& shape,
    const std::vector<int64_t>& lower_bounds = {},
    const std::vector<int32_t>& dim_order = {}) {
  std::vector<flatbuffers::Offset<fbs::Dim>> sizes;
  sizes.reserve(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    const int64_t lower = lower_bounds.empty() ? shape[i] : lower_bounds.at(i);
    sizes.push_back(fbs::CreateDim(builder, lower, shape[i]));
  }
  return fbs::CreateTensorMeta(
      builder,
      dtype,
      builder.CreateVector(sizes),
      builder.CreateVector(dim_order));
}

inline flatbuffers::Offset<fbs::TensorMeta> create_tensor_meta(
    flatbuffers::FlatBufferBuilder& builder,
    fbs::ScalarType dtype) {
  return create_tensor_meta(builder, dtype, {4});
}

inline flatbuffers::Offset<fbs::Argument> create_tensor_arg(
    flatbuffers::FlatBufferBuilder& builder,
    const char* value_name) {
  const auto value = fbs::CreateTensorArgDirect(builder, value_name);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::TensorArg, value.Union());
}

inline flatbuffers::Offset<fbs::Argument> create_int_arg(
    flatbuffers::FlatBufferBuilder& builder,
    int64_t value) {
  const auto argument = fbs::CreateIntArg(builder, value);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::IntArg, argument.Union());
}

inline flatbuffers::Offset<fbs::Argument> create_int_list_arg(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<int64_t>& values) {
  const auto argument = fbs::CreateIntListArgDirect(builder, &values);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::IntListArg, argument.Union());
}

inline flatbuffers::Offset<fbs::Argument> create_bool_arg(
    flatbuffers::FlatBufferBuilder& builder,
    bool value) {
  const auto argument = fbs::CreateBoolArg(builder, value);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::BoolArg, argument.Union());
}

inline flatbuffers::Offset<fbs::Argument> create_float_arg(
    flatbuffers::FlatBufferBuilder& builder,
    double value) {
  return fbs::CreateArgument(
      builder,
      fbs::ArgumentValue::FloatArg,
      fbs::CreateFloatArg(builder, value).Union());
}

inline flatbuffers::Offset<fbs::Argument> create_none_arg(
    flatbuffers::FlatBufferBuilder& builder) {
  const auto argument = fbs::CreateNoneArg(builder);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::NoneArg, argument.Union());
}

inline std::vector<uint8_t> finish_program(
    flatbuffers::FlatBufferBuilder& builder,
    flatbuffers::Offset<fbs::Graph> graph,
    const std::vector<flatbuffers::Offset<fbs::OutputSpec>>& output_specs,
    const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>>& constants = {},
    const std::vector<flatbuffers::Offset<fbs::MutableBufferSpec>>&
        mutable_buffers = {}) {
  const auto method = fbs::CreateMethod(
      builder,
      builder.CreateString("forward"),
      graph,
      constants.empty() ? 0 : builder.CreateVector(constants),
      builder.CreateVector(output_specs),
      mutable_buffers.empty() ? 0 : builder.CreateVector(mutable_buffers));
  const auto program = fbs::CreateProgram(
      builder,
      builder.CreateString("1.0"),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<fbs::Method>>{method}));
  fbs::FinishProgramBuffer(builder, program);
  return {
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize()};
}

// A program of single-output tensor calls.
class CallProgram {
 public:
  using Arg = flatbuffers::Offset<fbs::NamedArgument>;

  void input(
      const char* name,
      const std::vector<int64_t>& sizes,
      fbs::ScalarType dtype = fbs::ScalarType::FLOAT,
      const std::vector<int64_t>& lower_bounds = {}) {
    tensor(name, sizes, dtype, {}, lower_bounds);
    placeholder(name);
    inputs_.emplace_back(name);
  }
  void constant(
      const char* name,
      const std::vector<int64_t>& sizes,
      fbs::ScalarType dtype = fbs::ScalarType::FLOAT) {
    stored_tensor(
        name, sizes, fbs::InputKind::PARAMETER, dtype, /*mutated=*/false);
  }
  void zero_buffer(
      const char* name,
      const std::vector<int64_t>& sizes,
      const std::vector<int32_t>& dim_order = {}) {
    tensor(name, sizes, fbs::ScalarType::FLOAT, dim_order);
    placeholder(name);
    mutable_buffers_.push_back(
        fbs::CreateMutableBufferSpecDirect(builder_, name, name));
  }
  void buffer(
      const char* name,
      const std::vector<int64_t>& sizes,
      bool mutated = true) {
    stored_tensor(
        name, sizes, fbs::InputKind::BUFFER, fbs::ScalarType::FLOAT, mutated);
  }
  void call(
      const char* name,
      const char* target,
      const std::vector<int64_t>& sizes,
      const std::vector<Arg>& args,
      const char* alias_of = nullptr,
      const std::vector<int32_t>& dim_order = {},
      fbs::ScalarType dtype = fbs::ScalarType::FLOAT,
      const std::vector<int64_t>& lower_bounds = {}) {
    tensor(name, sizes, dtype, dim_order, lower_bounds);
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder_, name, alias_of)};
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_, name, fbs::OpKind::CALL_FUNCTION, target, &args, &outputs));
  }
  Arg tensor_arg(const char* param, const char* value, bool mutated = false) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_tensor_arg(builder_, value), mutated);
  }
  Arg tensors_arg(const char* param, const std::vector<std::string>& values) {
    const auto list =
        fbs::CreateTensorListArg(builder_, create_strings(builder_, values));
    return fbs::CreateNamedArgumentDirect(
        builder_,
        param,
        fbs::CreateArgument(
            builder_, fbs::ArgumentValue::TensorListArg, list.Union()));
  }
  Arg int_arg(const char* param, int64_t value) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_int_arg(builder_, value));
  }
  Arg bool_arg(const char* param, bool value) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_bool_arg(builder_, value));
  }
  Arg float_arg(const char* param, double value) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_float_arg(builder_, value));
  }
  Arg ints_arg(const char* param, const std::vector<int64_t>& values) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_int_list_arg(builder_, values));
  }
  Arg last_dim_indices_arg(const char* index, size_t rank = 2) {
    std::vector<std::string> names(rank);
    std::vector<uint8_t> present(rank, 0);
    names.back() = index;
    present.back() = 1;
    const auto indices = fbs::CreateOptionalTensorListArg(
        builder_,
        create_strings(builder_, names),
        builder_.CreateVector(present));
    return fbs::CreateNamedArgumentDirect(
        builder_,
        "indices",
        fbs::CreateArgument(
            builder_,
            fbs::ArgumentValue::OptionalTensorListArg,
            indices.Union()));
  }
  std::vector<uint8_t> finish(
      const std::vector<std::string>& outputs,
      const std::vector<std::string>& mutation_targets = {}) {
    std::vector<Arg> output_inputs;
    std::vector<flatbuffers::Offset<fbs::OutputSpec>> output_specs;
    for (const std::string& output : outputs) {
      output_inputs.push_back(fbs::CreateNamedArgumentDirect(
          builder_, "", create_tensor_arg(builder_, output.c_str())));
      const size_t i = output_specs.size();
      if (mutation_targets.empty() || mutation_targets.at(i).empty()) {
        output_specs.push_back(
            fbs::CreateOutputSpecDirect(builder_, output.c_str()));
      } else {
        output_specs.push_back(fbs::CreateOutputSpecDirect(
            builder_,
            output.c_str(),
            fbs::OutputKind::BUFFER_MUTATION,
            mutation_targets.at(i).c_str()));
      }
    }
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
    const auto graph = fbs::CreateGraph(
        builder_,
        builder_.CreateVector(nodes_),
        create_strings(builder_, inputs_),
        create_strings(builder_, outputs),
        builder_.CreateVector(values_));
    return finish_program(
        builder_, graph, output_specs, constants_, mutable_buffers_);
  }

 private:
  void stored_tensor(
      const char* name,
      const std::vector<int64_t>& sizes,
      fbs::InputKind kind,
      fbs::ScalarType dtype,
      bool mutated) {
    tensor(name, sizes, dtype);
    placeholder(name);
    constants_.push_back(fbs::CreateNamedTensorRefDirect(
        builder_,
        name,
        name,
        create_tensor_meta(builder_, dtype, sizes),
        kind,
        mutated));
  }

  void tensor(
      const char* name,
      const std::vector<int64_t>& sizes,
      fbs::ScalarType dtype,
      const std::vector<int32_t>& dim_order = {},
      const std::vector<int64_t>& lower_bounds = {}) {
    values_.push_back(fbs::CreateTensorValueDirect(
        builder_,
        name,
        create_tensor_meta(builder_, dtype, sizes, lower_bounds, dim_order)));
  }
  void placeholder(const char* name) {
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder_, name)};
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_, name, fbs::OpKind::PLACEHOLDER, "", nullptr, &outputs));
  }

  flatbuffers::FlatBufferBuilder builder_;
  std::vector<flatbuffers::Offset<fbs::TensorValue>> values_;
  std::vector<flatbuffers::Offset<fbs::Node>> nodes_;
  std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants_;
  std::vector<flatbuffers::Offset<fbs::MutableBufferSpec>> mutable_buffers_;
  std::vector<std::string> inputs_;
};

struct StoredFloats {
  std::string name;
  std::vector<int64_t> sizes;
  std::vector<float> values;
};

// Safetensors holding `constants` as F32.
inline std::vector<uint8_t> stored_floats(
    const std::vector<StoredFloats>& constants) {
  std::string header = "{";
  size_t offset = 0;
  for (const StoredFloats& constant : constants) {
    std::string shape;
    for (const int64_t size : constant.sizes) {
      shape += (shape.empty() ? "" : ",") + std::to_string(size);
    }
    const size_t end = offset + constant.values.size() * sizeof(float);
    header += (offset == 0 ? "\"" : ",\"") + constant.name +
        R"(":{"dtype":"F32","shape":[)" + shape + R"(],"data_offsets":[)" +
        std::to_string(offset) + "," + std::to_string(end) + "]}";
    offset = end;
  }
  header += "}";
  std::vector<uint8_t> tensors = testing::make_safetensors(header, offset);
  uint8_t* data = tensors.data() + sizeof(uint64_t) + header.size();
  for (const StoredFloats& constant : constants) {
    std::memcpy(
        data, constant.values.data(), constant.values.size() * sizeof(float));
    data += constant.values.size() * sizeof(float);
  }
  return tensors;
}

struct CompiledProgram {
  std::unique_ptr<VulkanEngineHost> host;
  std::shared_ptr<const Program> program;
  std::shared_ptr<const Package> package;
  std::unique_ptr<VulkanEngineContext> context;
  std::unique_ptr<EngineExecutable> executable;
};

inline CompiledProgram compile_program(
    const std::vector<uint8_t>& program_bytes,
    std::vector<uint8_t> tensors = {},
    const std::string& method_name = "forward",
    const std::string& aliases = {}) {
  std::vector<testing::StoredMember> members = {{kProgramEntry, program_bytes}};
  if (!tensors.empty()) {
    members.push_back({kSafeTensorsEntry, std::move(tensors)});
  }
  if (!aliases.empty()) {
    members.push_back(
        {kAliasesEntry, std::vector<uint8_t>(aliases.begin(), aliases.end())});
  }
  CompiledProgram result;
  result.host = VulkanEngineHost::create();
  result.program = std::make_shared<const Program>(
      Program::load(program_bytes.data(), program_bytes.size()));
  result.package = std::make_shared<const Package>(
      Package::load(OwnedBytes::from_vector(testing::make_zip(members))));
  result.context =
      result.host->create_vulkan_context(result.program, result.package);
  result.executable = result.context->compile(method_name);
  return result;
}

} // namespace ptn::vulkan_test

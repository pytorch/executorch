// cppcheck-suppress-file useStlAlgorithm

// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// Programs and packages that engine tests assemble value by value.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>
#include <executorch/backends/native/runtime/native_graph_generated.h>
#include <flatbuffers/flatbuffers.h>

namespace ptn::testing {

namespace fbs = ::native_backend;

inline flatbuffers::Offset<
    flatbuffers::Vector<flatbuffers::Offset<flatbuffers::String>>>
create_strings(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<std::string>& values) {
  std::vector<flatbuffers::Offset<flatbuffers::String>> strings;
  strings.reserve(values.size());
  for (const std::string& value : values) {
    strings.push_back(builder.CreateString(value));
  }
  return builder.CreateVector(strings);
}

inline flatbuffers::Offset<fbs::TensorMeta> create_tensor_meta(
    flatbuffers::FlatBufferBuilder& builder,
    fbs::ScalarType dtype,
    const std::vector<int64_t>& shape,
    flatbuffers::Offset<fbs::QuantSpec> quant = 0) {
  std::vector<flatbuffers::Offset<fbs::Dim>> sizes;
  sizes.reserve(shape.size());
  for (const int64_t size : shape) {
    sizes.push_back(fbs::CreateDim(builder, size, size));
  }
  return fbs::CreateTensorMeta(
      builder, dtype, builder.CreateVector(sizes), 0, quant);
}

inline flatbuffers::Offset<fbs::Argument> create_tensor_arg(
    flatbuffers::FlatBufferBuilder& builder,
    const char* name) {
  const auto value = fbs::CreateTensorArgDirect(builder, name);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::TensorArg, value.Union());
}

inline flatbuffers::Offset<fbs::Argument> create_none_arg(
    flatbuffers::FlatBufferBuilder& builder) {
  const auto value = fbs::CreateNoneArg(builder);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::NoneArg, value.Union());
}

inline constexpr size_t kQ4KBlockBytes = 144;

// A package of `program_bytes` and one block_q4_K constant: `weight_key`
// names the block; `aliases` maps other keys to it.
inline std::shared_ptr<const Package> make_package(
    const std::vector<uint8_t>& program_bytes,
    const std::string& weight_key = "weight",
    const std::string& aliases = "",
    uint8_t nibbles = 0x21) {
  // One block_q4_K: d = 1.0 (fp16), dmin = 0, every sub-block scale 1 and
  // min 0, and by default nibbles 1 (low) / 2 (high), so half the weights
  // are 1 and half are 2.
  std::vector<uint8_t> packed_weight(kQ4KBlockBytes, nibbles);
  std::fill_n(packed_weight.begin(), 16, uint8_t{0});
  packed_weight[1] = 0x3C;
  std::fill_n(packed_weight.begin() + 4, 4, uint8_t{1});
  std::fill_n(packed_weight.begin() + 12, 4, uint8_t{1});
  std::vector<uint8_t> safetensors = testing::make_safetensors(
      "{\"" + weight_key +
          R"(":{"dtype":"U8","shape":[144],"data_offsets":[0,144]}})",
      packed_weight.size());
  std::copy(
      packed_weight.begin(),
      packed_weight.end(),
      safetensors.end() - packed_weight.size());
  std::vector<testing::StoredMember> entries = {
      {kProgramEntry, program_bytes},
      {kSafeTensorsEntry, std::move(safetensors)},
  };
  if (!aliases.empty()) {
    entries.push_back(
        {kAliasesEntry, std::vector<uint8_t>(aliases.begin(), aliases.end())});
  }
  return std::make_shared<const Package>(
      Package::load(OwnedBytes::from_vector(testing::make_zip(entries))));
}

inline std::shared_ptr<const Program> load_program(
    const std::vector<uint8_t>& program_bytes) {
  return std::make_shared<const Program>(
      Program::load(program_bytes.data(), program_bytes.size()));
}

// A bool argument, wrapped so that string literals never convert to it.
struct BoolValue {
  bool value = false;
};

// An optional tensor list: a tensor name per entry, or nullopt for None.
using TestOptionalTensors = std::vector<std::optional<std::string>>;

// A tensor (by name), an int, a float, an int list, None, a bool, or an
// optional tensor list.
using TestArg = std::variant<
    std::string,
    int64_t,
    double,
    std::vector<int64_t>,
    std::monostate,
    BoolValue,
    TestOptionalTensors>;

// A one-method program assembled value by value; every node's output value
// carries the node's name.
class TestProgram {
 private:
  flatbuffers::Offset<fbs::TensorMeta> create_range_meta(
      const std::vector<int64_t>& min,
      const std::vector<int64_t>& max) {
    std::vector<flatbuffers::Offset<fbs::Dim>> sizes;
    sizes.reserve(min.size());
    for (size_t i = 0; i < min.size(); ++i) {
      sizes.push_back(fbs::CreateDim(builder_, min[i], max[i]));
    }
    return fbs::CreateTensorMeta(
        builder_, fbs::ScalarType::FLOAT, builder_.CreateVector(sizes));
  }

 public:
  void input(
      const std::string& name,
      fbs::ScalarType dtype,
      const std::vector<int64_t>& shape,
      const char* packed_codec = nullptr) {
    const auto quant = packed_codec == nullptr
        ? flatbuffers::Offset<fbs::QuantSpec>()
        : fbs::CreateQuantSpec(
              builder_,
              fbs::QuantScheme::PackedQuant,
              fbs::CreatePackedQuantDirect(builder_, packed_codec).Union());
    placeholder(name, create_tensor_meta(builder_, dtype, shape, quant));
    inputs_.push_back(name);
  }

  // An F32 input whose dim i ranges from min[i] to max[i].
  void dynamic_input(
      const std::string& name,
      const std::vector<int64_t>& min,
      const std::vector<int64_t>& max) {
    placeholder(name, create_range_meta(min, max));
    inputs_.push_back(name);
  }

  // A call with an F32 output whose dim i ranges from min[i] to max[i].
  void dynamic_call(
      const std::string& name,
      const char* target,
      const std::vector<std::pair<std::string, TestArg>>& args,
      const std::vector<int64_t>& min,
      const std::vector<int64_t>& max) {
    std::vector<flatbuffers::Offset<fbs::NamedArgument>> named;
    named.reserve(args.size());
    for (const auto& [arg_name, arg] : args) {
      named.push_back(fbs::CreateNamedArgumentDirect(
          builder_, arg_name.c_str(), create_arg(arg)));
    }
    values_.push_back(fbs::CreateTensorValueDirect(
        builder_, name.c_str(), create_range_meta(min, max)));
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder_, name.c_str())};
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_,
        name.c_str(),
        fbs::OpKind::CALL_FUNCTION,
        target,
        &named,
        &outputs));
  }

  void buffer(
      const std::string& name,
      const std::vector<int64_t>& shape,
      fbs::ScalarType dtype = fbs::ScalarType::FLOAT) {
    placeholder(name, create_tensor_meta(builder_, dtype, shape));
    buffers_.push_back(fbs::CreateMutableBufferSpecDirect(
        builder_, name.c_str(), name.c_str()));
  }

  // A buffer whose initial value is the package's constant `name`, written by
  // this method if `mutated`.
  void persistent_buffer(
      const std::string& name,
      const std::vector<int64_t>& shape,
      bool mutated) {
    const auto meta =
        create_tensor_meta(builder_, fbs::ScalarType::FLOAT, shape);
    placeholder(name, meta);
    bindings_.push_back(fbs::CreateNamedTensorRefDirect(
        builder_,
        name.c_str(),
        name.c_str(),
        meta,
        fbs::InputKind::BUFFER,
        mutated));
  }

  // A float constant whose bytes are the package's `name`.
  void float_constant(
      const std::string& name,
      const std::vector<int64_t>& shape) {
    const auto meta =
        create_tensor_meta(builder_, fbs::ScalarType::FLOAT, shape);
    placeholder(name, meta);
    bindings_.push_back(fbs::CreateNamedTensorRefDirect(
        builder_,
        name.c_str(),
        name.c_str(),
        meta,
        fbs::InputKind::CONSTANT_TENSOR));
  }

  // An int64 constant whose bytes are the package's `name`.
  void long_constant(
      const std::string& name,
      const std::vector<int64_t>& shape) {
    const auto meta =
        create_tensor_meta(builder_, fbs::ScalarType::LONG, shape);
    placeholder(name, meta);
    bindings_.push_back(fbs::CreateNamedTensorRefDirect(
        builder_,
        name.c_str(),
        name.c_str(),
        meta,
        fbs::InputKind::CONSTANT_TENSOR));
  }

  // Each execution ends by writing value `value` to buffer `name`.
  void mutate(const std::string& name, const std::string& value) {
    mutations_.emplace_back(name, value);
  }

  // A packed parameter of `shape`, by default one block_q4_K row [1, 256],
  // whose data is the package's `data_key`, labeled with `codec`.
  void q4_k_weight(
      const std::string& name,
      const std::vector<int64_t>& shape = {1, 256},
      const char* codec = "gguf:q4_k",
      const char* data_key = "weight") {
    const auto quant = fbs::CreateQuantSpec(
        builder_,
        fbs::QuantScheme::PackedQuant,
        fbs::CreatePackedQuantDirect(builder_, codec).Union());
    const auto meta =
        create_tensor_meta(builder_, fbs::ScalarType::BYTE, shape, quant);
    placeholder(name, meta);
    bindings_.push_back(fbs::CreateNamedTensorRefDirect(
        builder_, name.c_str(), data_key, meta, fbs::InputKind::PARAMETER));
  }

  // A parameter whose data is the package's constant `name`, packed with
  // `packed_codec` if given; a buffer the graph writes if `mutated`.
  void constant(
      const std::string& name,
      fbs::ScalarType dtype,
      const std::vector<int64_t>& shape,
      const char* packed_codec = nullptr,
      bool mutated = false) {
    const auto quant = packed_codec == nullptr
        ? flatbuffers::Offset<fbs::QuantSpec>()
        : fbs::CreateQuantSpec(
              builder_,
              fbs::QuantScheme::PackedQuant,
              fbs::CreatePackedQuantDirect(builder_, packed_codec).Union());
    const auto meta = create_tensor_meta(builder_, dtype, shape, quant);
    placeholder(name, meta);
    bindings_.push_back(fbs::CreateNamedTensorRefDirect(
        builder_,
        name.c_str(),
        name.c_str(),
        meta,
        mutated ? fbs::InputKind::BUFFER : fbs::InputKind::PARAMETER,
        mutated));
  }

  // Symmetric int4 AffineGroup weights `weight` with float scales
  // `weight_scale` per group of 32, in a persistent buffer if `mutated`.
  void affine_weight(
      const std::string& name,
      const std::vector<int64_t>& shape,
      bool mutated = false) {
    const auto quant = fbs::CreateQuantSpec(
        builder_,
        fbs::QuantScheme::AffineGroup,
        fbs::CreateAffineGroupDirect(
            builder_, "weight_scale", fbs::ScalarType::FLOAT, -8, 7, 32)
            .Union());
    const auto meta =
        create_tensor_meta(builder_, fbs::ScalarType::BYTE, shape, quant);
    placeholder(name, meta);
    bindings_.push_back(fbs::CreateNamedTensorRefDirect(
        builder_,
        name.c_str(),
        "weight",
        meta,
        mutated ? fbs::InputKind::BUFFER : fbs::InputKind::PARAMETER,
        mutated));
    const std::string scale = name + "_scale";
    const auto scale_meta = create_tensor_meta(
        builder_, fbs::ScalarType::FLOAT, {shape.at(0), shape.at(1) / 32});
    placeholder(scale, scale_meta);
    bindings_.push_back(fbs::CreateNamedTensorRefDirect(
        builder_,
        scale.c_str(),
        "weight_scale",
        scale_meta,
        fbs::InputKind::PARAMETER));
  }

  void call(
      const std::string& name,
      const char* target,
      const std::vector<std::pair<std::string, TestArg>>& args,
      fbs::ScalarType dtype,
      const std::vector<int64_t>& shape) {
    std::vector<flatbuffers::Offset<fbs::NamedArgument>> named;
    named.reserve(args.size());
    for (const auto& [arg_name, arg] : args) {
      named.push_back(fbs::CreateNamedArgumentDirect(
          builder_, arg_name.c_str(), create_arg(arg)));
    }
    values_.push_back(fbs::CreateTensorValueDirect(
        builder_, name.c_str(), create_tensor_meta(builder_, dtype, shape)));
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder_, name.c_str())};
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_,
        name.c_str(),
        fbs::OpKind::CALL_FUNCTION,
        target,
        &named,
        &outputs));
  }

  // A node producing one tensor list whose elements, named `names`, are F32
  // tensors of `shape`.
  void call_list(
      const std::string& name,
      const char* target,
      const std::vector<std::pair<std::string, TestArg>>& args,
      const std::vector<std::string>& names,
      const std::vector<int64_t>& shape) {
    std::vector<flatbuffers::Offset<fbs::NamedArgument>> named;
    named.reserve(args.size());
    for (const auto& [arg_name, arg] : args) {
      named.push_back(fbs::CreateNamedArgumentDirect(
          builder_, arg_name.c_str(), create_arg(arg)));
    }
    for (const std::string& element : names) {
      values_.push_back(fbs::CreateTensorValueDirect(
          builder_,
          element.c_str(),
          create_tensor_meta(builder_, fbs::ScalarType::FLOAT, shape)));
    }
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutput(
            builder_,
            builder_.CreateString(""),
            0,
            fbs::OutputValueKind::TENSOR_LIST,
            create_strings(builder_, names))};
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_,
        name.c_str(),
        fbs::OpKind::CALL_FUNCTION,
        target,
        &named,
        &outputs));
  }

  std::vector<uint8_t> finish(
      const std::string& output,
      fbs::OutputKind kind = fbs::OutputKind::USER_OUTPUT,
      const char* target = "") {
    end_method("forward", output, kind, target);
    return finish_program();
  }

  // Ends the method built so far as `name`; later calls build the program's
  // next method.
  void end_method(
      const std::string& method_name,
      const std::string& output,
      fbs::OutputKind kind = fbs::OutputKind::USER_OUTPUT,
      const char* target = "") {
    const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
        fbs::CreateNamedArgumentDirect(
            builder_, "", create_tensor_arg(builder_, output.c_str()))};
    std::vector<std::string> outputs = {output};
    std::vector<flatbuffers::Offset<fbs::NamedArgument>> returned =
        output_inputs;
    for (const auto& [name, value] : mutations_) {
      outputs.push_back(value);
      returned.push_back(fbs::CreateNamedArgumentDirect(
          builder_, "", create_tensor_arg(builder_, value.c_str())));
    }
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_, "output", fbs::OpKind::OUTPUT, "", &returned));
    const auto graph = fbs::CreateGraph(
        builder_,
        builder_.CreateVector(nodes_),
        create_strings(builder_, inputs_),
        create_strings(builder_, outputs),
        builder_.CreateVector(values_));
    const auto output_spec =
        fbs::CreateOutputSpecDirect(builder_, output.c_str(), kind, target);
    methods_.push_back(fbs::CreateMethod(
        builder_,
        builder_.CreateString(method_name),
        graph,
        builder_.CreateVector(bindings_),
        builder_.CreateVector(output_specs(output_spec)),
        builder_.CreateVector(buffers_)));
    inputs_.clear();
    nodes_.clear();
    values_.clear();
    bindings_.clear();
    buffers_.clear();
    mutations_.clear();
  }

  std::vector<uint8_t> finish_program() {
    const auto program = fbs::CreateProgram(
        builder_,
        builder_.CreateString("1.0"),
        builder_.CreateVector(methods_));
    fbs::FinishProgramBuffer(builder_, program);
    return {
        builder_.GetBufferPointer(),
        builder_.GetBufferPointer() + builder_.GetSize()};
  }

 private:
  void placeholder(
      const std::string& name,
      flatbuffers::Offset<fbs::TensorMeta> meta) {
    values_.push_back(
        fbs::CreateTensorValueDirect(builder_, name.c_str(), meta));
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder_, name.c_str())};
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_,
        name.c_str(),
        fbs::OpKind::PLACEHOLDER,
        "",
        nullptr,
        &outputs));
  }

  // `user_output`, then one BufferMutation spec per mutate().
  std::vector<flatbuffers::Offset<fbs::OutputSpec>> output_specs(
      flatbuffers::Offset<fbs::OutputSpec> user_output) {
    std::vector<flatbuffers::Offset<fbs::OutputSpec>> specs = {user_output};
    for (const auto& [name, value] : mutations_) {
      specs.push_back(fbs::CreateOutputSpecDirect(
          builder_,
          value.c_str(),
          fbs::OutputKind::BUFFER_MUTATION,
          name.c_str()));
    }
    return specs;
  }

  flatbuffers::Offset<fbs::Argument> create_arg(const TestArg& arg) {
    if (const auto* tensor = std::get_if<std::string>(&arg)) {
      return create_tensor_arg(builder_, tensor->c_str());
    }
    if (const auto* integer = std::get_if<int64_t>(&arg)) {
      return fbs::CreateArgument(
          builder_,
          fbs::ArgumentValue::IntArg,
          fbs::CreateIntArgDirect(builder_, *integer).Union());
    }
    if (std::holds_alternative<std::monostate>(arg)) {
      return create_none_arg(builder_);
    }
    if (const auto* flag = std::get_if<BoolValue>(&arg)) {
      return fbs::CreateArgument(
          builder_,
          fbs::ArgumentValue::BoolArg,
          fbs::CreateBoolArgDirect(builder_, flag->value).Union());
    }
    if (const auto* list = std::get_if<std::vector<int64_t>>(&arg)) {
      return fbs::CreateArgument(
          builder_,
          fbs::ArgumentValue::IntListArg,
          fbs::CreateIntListArgDirect(builder_, list).Union());
    }
    if (const auto* tensors = std::get_if<TestOptionalTensors>(&arg)) {
      std::vector<flatbuffers::Offset<flatbuffers::String>> names;
      std::vector<uint8_t> has_value;
      for (const auto& name : *tensors) {
        names.push_back(builder_.CreateString(name.value_or("")));
        has_value.push_back(name.has_value());
      }
      return fbs::CreateArgument(
          builder_,
          fbs::ArgumentValue::OptionalTensorListArg,
          fbs::CreateOptionalTensorListArg(
              builder_,
              builder_.CreateVector(names),
              builder_.CreateVector(has_value))
              .Union());
    }
    return fbs::CreateArgument(
        builder_,
        fbs::ArgumentValue::FloatArg,
        fbs::CreateFloatArgDirect(builder_, std::get<double>(arg)).Union());
  }

  flatbuffers::FlatBufferBuilder builder_;
  std::vector<std::string> inputs_;
  std::vector<flatbuffers::Offset<fbs::Node>> nodes_;
  std::vector<flatbuffers::Offset<fbs::TensorValue>> values_;
  std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> bindings_;
  std::vector<flatbuffers::Offset<fbs::MutableBufferSpec>> buffers_;
  std::vector<std::pair<std::string, std::string>> mutations_;
  std::vector<flatbuffers::Offset<fbs::Method>> methods_;
};

struct FloatConstant {
  std::string name;
  std::string shape;
  std::vector<float> values;
};

// The safetensors JSON header of float `constants`, laid out back to back.
inline std::string float_constants_header(
    const std::vector<FloatConstant>& constants) {
  std::string header = "{";
  size_t offset = 0;
  for (const auto& [name, shape, values] : constants) {
    const size_t end = offset + values.size() * sizeof(float);
    header += offset == 0 ? "\"" : ",\"";
    header += name;
    header += R"(":{"dtype":"F32","shape":[)";
    header += shape;
    header += R"(],"data_offsets":[)";
    header += std::to_string(offset);
    header += ',';
    header += std::to_string(end);
    header += "]}";
    offset = end;
  }
  return header + "}";
}

// program.safetensors of float `constants` under their header.
inline std::vector<uint8_t> float_constants_safetensors(
    const std::vector<FloatConstant>& constants) {
  size_t payload_bytes = 0;
  for (const FloatConstant& constant : constants) {
    payload_bytes += constant.values.size() * sizeof(float);
  }
  std::vector<uint8_t> safetensors = testing::make_safetensors(
      float_constants_header(constants), payload_bytes);
  uint8_t* payload = safetensors.data() + safetensors.size() - payload_bytes;
  for (const auto& [name, shape, values] : constants) {
    std::memcpy(payload, values.data(), values.size() * sizeof(float));
    payload += values.size() * sizeof(float);
  }
  return safetensors;
}

// A package of `program_bytes` holding float `constants`.
inline std::shared_ptr<const Package> make_float_constant_package(
    const std::vector<uint8_t>& program_bytes,
    const std::vector<FloatConstant>& constants) {
  return std::make_shared<const Package>(
      Package::load(OwnedBytes::from_vector(testing::make_zip({
          {kProgramEntry, program_bytes},
          {kSafeTensorsEntry, float_constants_safetensors(constants)},
      }))));
}

inline std::vector<float> iota_floats(size_t count, float start) {
  std::vector<float> values(count);
  std::iota(values.begin(), values.end(), start);
  return values;
}

} // namespace ptn::testing

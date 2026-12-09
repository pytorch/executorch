// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/cpu/runtime/CPUPlan.h>
#include <executorch/backends/cpu/runtime/providers/reference/ReferenceProvider.h>
#include <executorch/backends/cpu/runtime/providers/xnnpack/XNNPACKProvider.h>
#include <executorch/devtools/etdump/etdump_flatcc.h>
#include <executorch/devtools/etdump/etdump_schema_flatcc_reader.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace executorch::backends::cpu {
namespace {
using namespace executorch::runtime;

struct TraceRun {
  std::vector<std::string> delegates;
  std::vector<std::string> metadata;
  std::vector<std::string> kernels;
};

std::vector<TraceRun> read_trace(etdump::ETDumpGen& tracer) {
  const auto result = tracer.get_etdump_data();
  std::unique_ptr<void, decltype(&free)> data(result.buf, &free);
  std::vector<TraceRun> runs;
  if (!data) {
    return runs;
  }
  size_t size = 0;
  const auto run_data =
      etdump_ETDump_run_data(etdump_ETDump_as_root_with_identifier(
          flatbuffers_read_size_prefix(result.buf, &size),
          etdump_ETDump_file_identifier));
  for (size_t run = 0; run < etdump_RunData_vec_len(run_data); ++run) {
    auto& trace = runs.emplace_back();
    const auto events =
        etdump_RunData_events(etdump_RunData_vec_at(run_data, run));
    for (size_t index = 0; index < etdump_Event_vec_len(events); ++index) {
      const auto event =
          etdump_Event_profile_event(etdump_Event_vec_at(events, index));
      EXPECT_LE(
          etdump_ProfileEvent_start_time(event),
          etdump_ProfileEvent_end_time(event));
      if (const auto name = etdump_ProfileEvent_delegate_debug_id_str(event)) {
        trace.delegates.emplace_back(name);
        const auto bytes = etdump_ProfileEvent_delegate_debug_metadata(event);
        trace.metadata.emplace_back(
            reinterpret_cast<const char*>(bytes),
            flatbuffers_uint8_vec_len(bytes));
      } else {
        trace.kernels.emplace_back(etdump_ProfileEvent_name(event));
      }
    }
  }
  return runs;
}

class CPUPlanTest : public ::testing::Test {
 protected:
  void value(const char* name, bool input = false) {
    graph.values.emplace_back(
        name, ptn::ScalarType::Float, std::vector<int64_t>{11});
    if (input) {
      graph.input_ids.push_back(
          static_cast<ptn::ValueId>(graph.values.size() - 1));
      graph.values.back().role = ptn::ValueRole::UserInput;
    }
  }
  void add(const char* name, ptn::ValueId a, ptn::ValueId b, ptn::ValueId out) {
    ptn::Node node;
    node.name = name;
    node.target = "torch.ops.aten.add.Tensor";
    node.inputs = {
        {"self", ptn::TensorArg{a}},
        {"other", ptn::TensorArg{b}},
        {"alpha", ptn::IntArg{1}}};
    node.outputs = {{ptn::OutputValueKind::Tensor, out, {}}};
    graph.nodes.push_back(std::move(node));
  }
  void gelu(const char* name, ptn::ValueId in, ptn::ValueId out) {
    ptn::Node node;
    node.name = name;
    node.target = "torch.ops.aten.gelu.default";
    node.inputs = {
        {"self", ptn::TensorArg{in}}, {"approximate", ptn::StringArg{"tanh"}}};
    node.outputs = {{ptn::OutputValueKind::Tensor, out, {}}};
    graph.nodes.push_back(std::move(node));
  }
  void sum_gelu_out() {
    value("x", true);
    value("y", true);
    value("sum");
    value("gelu");
    value("out");
    add("sum", 0, 1, 2);
    gelu("gelu", 2, 3);
    add("out", 2, 3, 4);
    finish({4});
  }
  void finish(std::vector<ptn::ValueId> outputs) {
    graph.output_ids = std::move(outputs);
    graph.initialize_schedule();
    graph.rebuild_def_use();
    buffers.resize(graph.values.size());
  }
  static float gelu(float x) {
    return x * 0.5f *
        (1 + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
  }
  template <size_t Capacity>
  BackendInitContext context_for(BackendOptions<Capacity>& options) {
    const auto values = options.view();
    return BackendInitContext(
        &allocator, nullptr, nullptr, nullptr, {values.data(), values.size()});
  }
  alignas(128) std::array<uint8_t, 65536> storage{};
  MemoryAllocator allocator{
      static_cast<uint32_t>(storage.size()),
      storage.data()};
  ptn::Graph graph;
  std::vector<Buffer> buffers;
  ExecutionContext execution;
  const std::array<ProviderFactory, 2> factories{
      create_xnnpack_provider,
      create_reference_provider};
  RuntimeConfiguration configuration{
      {factories.data(), factories.size()},
      {},
      false};
};

// Cppcheck cannot expand GTest fixture macros without build headers.
// cppcheck-suppress-begin syntaxError
class XNNLayoutTest : public CPUPlanTest {
 protected:
  ptn::ValueId tensor(
      std::vector<int64_t> shape,
      ptn::ValueRole role = ptn::ValueRole::Intermediate) {
    const auto id = static_cast<ptn::ValueId>(graph.values.size());
    graph.values.emplace_back(
        std::to_string(id), ptn::ScalarType::Float, std::move(shape));
    graph.values.back().role = role;
    if (role == ptn::ValueRole::UserInput) {
      graph.input_ids.push_back(id);
    }
    return id;
  }

  ptn::ValueId operation(
      const char* target,
      std::vector<ptn::Argument> arguments,
      std::vector<int64_t> shape) {
    const auto output = tensor(std::move(shape));
    ptn::Node node;
    node.name = "layout_" + std::to_string(graph.nodes.size());
    node.target = target;
    for (auto& argument : arguments) {
      node.inputs.push_back({"", std::move(argument)});
    }
    node.outputs = {{ptn::OutputValueKind::Tensor, output, {}}};
    graph.nodes.push_back(std::move(node));
    return output;
  }

  ptn::ValueId convolution(
      ptn::ValueId input,
      ptn::ValueId weight,
      ptn::ValueId bias,
      int64_t groups = 1) {
    auto shape = graph.value(input).tensor_meta().sizes;
    const auto filter = graph.value(weight).tensor_meta().sizes;
    shape[1] = filter[0];
    return operation(
        "torch.ops.aten.convolution.default",
        {ptn::TensorArg{input},
         ptn::TensorArg{weight},
         bias == ptn::kInvalid ? ptn::Argument(ptn::NoneArg{})
                               : ptn::Argument(ptn::TensorArg{bias}),
         ptn::IntListArg{{1, 1}, {}},
         ptn::IntListArg{{filter[2] / 2, filter[3] / 2}, {}},
         ptn::IntListArg{{1, 1}, {}},
         ptn::BoolArg{false},
         ptn::IntListArg{{0, 0}, {}},
         ptn::IntArg{groups}},
        shape);
  }

  ptn::ValueId activation(const char* target, ptn::ValueId input) {
    return operation(
        target,
        {ptn::TensorArg{input}},
        graph.value(input).tensor_meta().sizes);
  }

  ptn::ValueId binary(
      const char* target,
      ptn::ValueId lhs,
      ptn::ValueId rhs,
      const std::vector<int64_t>& shape) {
    std::vector<ptn::Argument> arguments{
        ptn::TensorArg{lhs}, ptn::TensorArg{rhs}};
    if (std::string_view(target) == "torch.ops.aten.add.Tensor") {
      arguments.emplace_back(ptn::IntArg{1});
    }
    return operation(target, std::move(arguments), shape);
  }

  void check(
      std::vector<ptn::ValueId> outputs,
      const std::vector<std::string>& providers = {"XNNPACK"}) {
    finish(std::move(outputs));
    alignas(128) std::array<uint8_t, 256 * 1024> memory{};
    MemoryAllocator test_allocator(memory.size(), memory.data());
    std::vector<Buffer> reference_buffers(graph.values.size());
    for (size_t id = 0; id < graph.values.size(); ++id) {
      const auto role = graph.values[id].role;
      if (role != ptn::ValueRole::Parameter &&
          role != ptn::ValueRole::ConstantTensor &&
          role != ptn::ValueRole::Buffer) {
        continue;
      }
      const auto bytes = tensor_bytes(graph.values[id]).get();
      auto constant = allocate_buffer(test_allocator, bytes);
      auto reference_constant = allocate_buffer(test_allocator, bytes);
      ASSERT_TRUE(constant.ok());
      ASSERT_TRUE(reference_constant.ok());
      buffers[id] = constant.get();
      reference_buffers[id] = reference_constant.get();
      auto* data = static_cast<float*>(constant->data);
      for (size_t index = 0; index < graph.values[id].tensor_meta().numel();
           ++index) {
        data[index] = (float((index * 7 + id) % 17) - 8) / 32;
      }
      std::memcpy(reference_constant->data, constant->data, bytes);
    }
    CPUPlan plan(graph, buffers, configuration, execution);
    auto reference_configuration = configuration;
    reference_configuration.preferences = {{"Reference", ""}};
    reference_configuration.force = true;
    CPUPlan reference(
        graph, reference_buffers, reference_configuration, ExecutionContext{});
    ASSERT_EQ(reference.select(), Error::Ok);
    ASSERT_EQ(plan.select(), Error::Ok);
    ASSERT_EQ(plan.steps().size(), providers.size());
    for (size_t index = 0; index < providers.size(); ++index) {
      EXPECT_EQ(plan.steps()[index].provider->name(), providers[index]);
    }
    for (auto id : preparation_only_constants) {
      EXPECT_FALSE(plan.can_release_constant(id));
    }
    ASSERT_EQ(plan.prepare(test_allocator), Error::Ok);
    ASSERT_EQ(reference.prepare(test_allocator), Error::Ok);
    for (auto id : runtime_constants) {
      EXPECT_FALSE(plan.can_release_constant(id)) << id;
    }
    for (auto id : preparation_only_constants) {
      ASSERT_TRUE(plan.can_release_constant(id)) << id;
      std::memset(buffers[id].data, 0xFF, buffers[id].readable_bytes);
      buffers[id] = {};
    }
    auto binding_ids = graph.input_ids;
    for (auto id : graph.output_ids) {
      const auto role = graph.value(id).role;
      if (role != ptn::ValueRole::Parameter &&
          role != ptn::ValueRole::ConstantTensor &&
          role != ptn::ValueRole::Buffer) {
        binding_ids.push_back(id);
      }
    }
    std::vector<Buffer> originals;
    std::vector<Buffer> replacements;
    for (auto id : binding_ids) {
      originals.push_back(buffers[id]);
      auto replacement =
          allocate_buffer(test_allocator, tensor_bytes(graph.value(id)).get());
      ASSERT_TRUE(replacement.ok());
      replacements.push_back(replacement.get());
    }
    for (int run = 0; run < 3; ++run) {
      for (size_t binding = 0; binding < binding_ids.size(); ++binding) {
        buffers[binding_ids[binding]] =
            run == 1 ? replacements[binding] : originals[binding];
      }
      for (size_t input = 0; input < graph.input_ids.size(); ++input) {
        const auto id = graph.input_ids[input];
        const auto count = graph.value(id).tensor_meta().numel();
        for (size_t index = 0; index < count; ++index) {
          const float value =
              (float((index * 13 + input) % 31) - 15) / 8 + float(run) / 4;
          static_cast<float*>(buffers[id].data)[index] = value;
          static_cast<float*>(reference_buffers[id].data)[index] = value;
        }
      }
      ASSERT_EQ(plan.execute(execution), Error::Ok);
      ASSERT_EQ(reference.execute(ExecutionContext{}), Error::Ok);
      for (auto id : graph.output_ids) {
        SCOPED_TRACE(id);
        EXPECT_TRUE(graph.value(id).tensor_meta().is_contiguous());
        const auto* actual = static_cast<const float*>(buffers[id].data);
        const auto* expected =
            static_cast<const float*>(reference_buffers[id].data);
        for (size_t index = 0; index < graph.value(id).tensor_meta().numel();
             ++index) {
          EXPECT_NEAR(
              actual[index],
              expected[index],
              2e-5f * std::max(1.0f, std::abs(expected[index])))
              << index;
        }
      }
    }
    for (auto id : runtime_constants) {
      const bool required = std::any_of(
          plan.steps().begin(), plan.steps().end(), [id](const auto& step) {
            return std::any_of(
                step.storage.values.begin(),
                step.storage.values.end(),
                [id](const auto& value) {
                  return value.id == id && !value.preparation_only;
                });
          });
      if (required) {
        const auto original = buffers[id];
        buffers[id] = {};
        EXPECT_EQ(plan.execute(execution), Error::InvalidArgument) << id;
        buffers[id] = original;
      }
    }
  }

  std::vector<ptn::ValueId> preparation_only_constants;
  std::vector<ptn::ValueId> runtime_constants;
};

TEST_F(XNNLayoutTest, ConvolutionPackedConstantsSurvivePoisoningAndRebinding) {
  struct Case {
    int64_t channels, output_channels, groups, kernel;
  };
  const std::array<Case, 7> cases{
      {{3, 3, 1, 3},
       {3, 3, 1, 1},
       {3, 3, 3, 3},
       {3, 3, 3, 1},
       {1, 1, 1, 3},
       {4, 4, 2, 3},
       {3, 6, 3, 3}}};
  for (const auto& [channels, output_channels, groups, kernel] : cases) {
    for (const bool with_bias : {false, true}) {
      SCOPED_TRACE(::testing::PrintToString(std::make_tuple(
          channels, output_channels, groups, kernel, with_bias)));
      graph = {};
      buffers.clear();
      const auto input = tensor({2, channels, 4, 5}, ptn::ValueRole::UserInput);
      const auto weight = tensor(
          {output_channels, channels / groups, kernel, kernel},
          ptn::ValueRole::Parameter);
      const auto bias = with_bias
          ? tensor({output_channels}, ptn::ValueRole::Buffer)
          : ptn::kInvalid;
      preparation_only_constants = {weight};
      if (with_bias) {
        preparation_only_constants.push_back(bias);
      }
      check({convolution(input, weight, bias, groups)});
    }
  }
}

TEST_F(XNNLayoutTest, ConvolutionSharesPackedWeightsAndBiasAcrossRegions) {
  for (const bool depthwise : {false, true}) {
    for (const int64_t kernel : {1, 3}) {
      SCOPED_TRACE(::testing::PrintToString(std::make_pair(depthwise, kernel)));
      graph = {};
      buffers.clear();
      const auto input = tensor({2, 3, 4, 5}, ptn::ValueRole::UserInput);
      const auto weight = tensor(
          {3, depthwise ? 1 : 3, kernel, kernel},
          ptn::ValueRole::ConstantTensor);
      const auto bias = tensor({3}, ptn::ValueRole::Parameter);
      const auto first = convolution(input, weight, bias, depthwise ? 3 : 1);
      const auto middle = operation(
          "torch.ops.aten.gelu.default",
          {ptn::TensorArg{first}, ptn::StringArg{"tanh"}},
          {2, 3, 4, 5});
      preparation_only_constants = {weight, bias};
      check(
          {first, convolution(middle, weight, bias, depthwise ? 3 : 1)},
          {"XNNPACK", "Reference", "XNNPACK"});
    }
  }
}

TEST_F(XNNLayoutTest, ConvolutionAndLinearSharePackedBias) {
  const auto input = tensor({2, 3, 4, 5}, ptn::ValueRole::UserInput);
  const auto weight = tensor({3, 3, 3, 3}, ptn::ValueRole::Parameter);
  const auto bias = tensor({3}, ptn::ValueRole::ConstantTensor);
  const auto first = convolution(input, weight, bias);
  const auto linear_weight = tensor({3, 5}, ptn::ValueRole::Parameter);
  const auto output = operation(
      "torch.ops.aten.linear.default",
      {ptn::TensorArg{first},
       ptn::TensorArg{linear_weight},
       ptn::TensorArg{bias}},
      {2, 3, 4, 3});
  preparation_only_constants = {weight, bias, linear_weight};
  check({first, output});
}

TEST_F(XNNLayoutTest, ConvolutionRetainsMixedPackedAndUnpackedConsumers) {
  for (const std::string use :
       {"unary",
        "nhwc_binary",
        "linear_input",
        "conv_input",
        "bias_binary",
        "bias_linear_input",
        "reference",
        "output"}) {
    SCOPED_TRACE(use);
    graph = {};
    buffers.clear();
    const std::vector<int64_t> shape{3, 3, 3, 3};
    const auto input = tensor(shape, ptn::ValueRole::UserInput);
    const auto weight = tensor(shape, ptn::ValueRole::Parameter);
    const auto bias = tensor({3}, ptn::ValueRole::ConstantTensor);
    const auto first = convolution(input, weight, bias);
    std::vector<ptn::ValueId> outputs{first};
    std::vector<std::string> providers{"XNNPACK"};
    preparation_only_constants = {bias};
    runtime_constants = {weight};
    if (use == "unary") {
      outputs.push_back(activation("torch.ops.aten.relu.default", weight));
      providers.emplace_back("XNNPACK");
    } else if (use == "nhwc_binary") {
      outputs.push_back(
          binary("torch.ops.aten.add.Tensor", first, weight, shape));
    } else if (use == "linear_input") {
      const auto linear_weight = tensor({3, 3}, ptn::ValueRole::Parameter);
      preparation_only_constants.push_back(linear_weight);
      outputs.push_back(operation(
          "torch.ops.aten.linear.default",
          {ptn::TensorArg{weight},
           ptn::TensorArg{linear_weight},
           ptn::TensorArg{bias}},
          shape));
      providers.emplace_back("XNNPACK");
    } else if (use == "conv_input") {
      outputs.push_back(convolution(weight, weight, bias));
      providers.emplace_back("XNNPACK");
    } else if (use == "bias_binary") {
      outputs.push_back(
          binary("torch.ops.aten.add.Tensor", first, bias, shape));
      preparation_only_constants = {weight};
      runtime_constants = {bias};
    } else if (use == "bias_linear_input") {
      const auto linear_weight = tensor({3, 3}, ptn::ValueRole::Parameter);
      outputs.push_back(operation(
          "torch.ops.aten.linear.default",
          {ptn::TensorArg{bias},
           ptn::TensorArg{linear_weight},
           ptn::TensorArg{bias}},
          {3}));
      providers.emplace_back("XNNPACK");
      preparation_only_constants = {weight, linear_weight};
      runtime_constants = {bias};
    } else if (use == "reference") {
      for (auto id : {weight, bias}) {
        outputs.push_back(operation(
            "torch.ops.aten.gelu.default",
            {ptn::TensorArg{id}, ptn::StringArg{"tanh"}},
            graph.value(id).tensor_meta().sizes));
        providers.emplace_back("Reference");
      }
      preparation_only_constants.clear();
      runtime_constants = {weight, bias};
    } else {
      outputs.push_back(weight);
      outputs.push_back(bias);
      preparation_only_constants.clear();
      runtime_constants = {weight, bias};
    }
    check(outputs, providers);
  }
}

TEST_F(XNNLayoutTest, DepthwiseRetainsWeightUsedByPrivateBroadcastTranspose) {
  const auto input = tensor({3, 3, 3, 3}, ptn::ValueRole::UserInput);
  const auto weight = tensor({3, 1, 3, 3}, ptn::ValueRole::Parameter);
  const auto bias = tensor({3}, ptn::ValueRole::ConstantTensor);
  const auto first = convolution(input, weight, bias, 3);
  const auto output =
      binary("torch.ops.aten.mul.Tensor", first, weight, {3, 3, 3, 3});
  const auto last = convolution(output, weight, bias, 3);
  preparation_only_constants = {bias};
  runtime_constants = {weight};
  check({first, last});
}

TEST_F(XNNLayoutTest, DepthwiseRetainsSharedBiasAndConstantOutputs) {
  for (const bool expose_constants : {false, true}) {
    SCOPED_TRACE(expose_constants);
    graph = {};
    buffers.clear();
    const std::vector<int64_t> shape{2, 3, 4, 3};
    const auto input = tensor(shape, ptn::ValueRole::UserInput);
    const auto weight = tensor({3, 1, 3, 3}, ptn::ValueRole::Parameter);
    const auto bias = tensor({3}, ptn::ValueRole::ConstantTensor);
    const auto first = convolution(input, weight, bias, 3);
    if (expose_constants) {
      preparation_only_constants.clear();
      runtime_constants = {weight, bias};
      check({first, weight, bias});
    } else {
      preparation_only_constants = {weight};
      runtime_constants = {bias};
      check({binary("torch.ops.aten.add.Tensor", first, bias, shape)});
    }
  }
}

TEST_F(XNNLayoutTest, BmmReleasesOnlyAConstantRightHandSide) {
  const std::vector<int64_t> shape{2, 3, 3};
  for (const std::string use : {"rhs", "lhs", "both"}) {
    SCOPED_TRACE(use);
    graph = {};
    buffers.clear();
    const auto input = tensor(shape, ptn::ValueRole::UserInput);
    const auto constant = tensor(shape, ptn::ValueRole::Parameter);
    const auto lhs = use == "rhs" ? input : constant;
    const auto rhs = use == "lhs" ? input : constant;
    auto output = operation(
        "torch.ops.aten.bmm.default",
        {ptn::TensorArg{lhs}, ptn::TensorArg{rhs}},
        shape);
    if (use == "both") {
      output = binary("torch.ops.aten.add.Tensor", output, input, shape);
    }
    preparation_only_constants.clear();
    runtime_constants.clear();
    if (use == "rhs") {
      preparation_only_constants.push_back(constant);
    } else {
      runtime_constants.push_back(constant);
    }
    check({output});
  }
}

TEST_F(XNNLayoutTest, DecomposedHardswishStaysInOneRegion) {
  const std::vector<int64_t> shape{2, 3, 4};
  const auto input = tensor(shape, ptn::ValueRole::UserInput);
  const auto three =
      tensor(std::vector<int64_t>{}, ptn::ValueRole::ConstantTensor);
  const auto six =
      tensor(std::vector<int64_t>{}, ptn::ValueRole::ConstantTensor);
  const auto shifted = binary("torch.ops.aten.add.Tensor", input, three, shape);
  const auto lower = operation(
      "torch.ops.aten.clamp.default",
      {ptn::TensorArg{shifted}, ptn::IntArg{0}, ptn::NoneArg{}},
      shape);
  const auto upper = operation(
      "torch.ops.aten.clamp.default",
      {ptn::TensorArg{lower}, ptn::NoneArg{}, ptn::IntArg{6}},
      shape);
  const auto product = binary("torch.ops.aten.mul.Tensor", input, upper, shape);
  check({binary("torch.ops.aten.div.Tensor", product, six, shape)});
}

TEST_F(XNNLayoutTest, GlobalAveragePoolMatchesReferenceAndRebinds) {
  const auto input = tensor({2, 3, 5, 7}, ptn::ValueRole::UserInput);
  const auto output = operation(
      "torch.ops.aten.avg_pool2d.default",
      {ptn::TensorArg{input},
       ptn::IntListArg{{5, 7}, {}},
       ptn::IntListArg{{}, {}},
       ptn::IntListArg{{0, 0}, {}},
       ptn::BoolArg{false},
       ptn::BoolArg{true},
       ptn::NoneArg{}},
      {2, 3, 1, 1});
  check({output});
}

TEST_F(XNNLayoutTest, AveragePoolPaddingAndCeilModeMatchReference) {
  struct Case {
    std::vector<int64_t> input, kernel, stride, padding, output;
    bool ceil_mode;
  };
  const Case cases[] = {
      {{2, 3, 5, 7}, {2, 3}, {2, 2}, {0, 0}, {2, 3, 2, 3}, false},
      {{1, 2, 6, 6}, {3}, {2}, {1}, {1, 2, 3, 3}, false},
      {{1, 3, 4, 4}, {3, 3}, {2, 2}, {1, 1}, {1, 3, 3, 3}, true},
      {{1, 2, 3, 3}, {2, 2}, {2, 2}, {1, 1}, {1, 2, 2, 2}, true},
      {{1, 2, 5, 7}, {2, 3}, {2, 3}, {0, 0}, {1, 2, 3, 3}, true},
      {{1, 3, 8, 8}, {2}, {3}, {0}, {1, 3, 3, 3}, false},
      {{1, 2, 7, 5}, {1, 1}, {1, 1}, {0}, {1, 2, 7, 5}, false},
      {{1, 2, 1, 1}, {3, 3}, {1, 1}, {1, 1}, {1, 2, 1, 1}, false},
      {{2, 2, 6, 8}, {2, 2}, {}, {0}, {2, 2, 3, 4}, false},
      {{1, 3, 5, 5}, {3, 3}, {2, 2}, {1, 1}, {1, 3, 3, 3}, true},
      {{1, 2, 4, 5}, {3, 2}, {2, 2}, {1, 0}, {1, 2, 3, 3}, true},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(&test - cases);
    for (const bool count_include_pad : {false, true}) {
      SCOPED_TRACE(count_include_pad);
      graph = {};
      buffers.clear();
      const auto input = tensor(test.input, ptn::ValueRole::UserInput);
      const auto output = operation(
          "torch.ops.aten.avg_pool2d.default",
          {ptn::TensorArg{input},
           ptn::IntListArg{test.kernel, {}},
           ptn::IntListArg{test.stride, {}},
           ptn::IntListArg{test.padding, {}},
           ptn::BoolArg{test.ceil_mode},
           ptn::BoolArg{count_include_pad},
           ptn::NoneArg{}},
          test.output);
      check({output});
    }
  }
}

TEST_F(XNNLayoutTest, AveragePoolKeepsConvolutionAndFanoutInOneRegion) {
  const auto input = tensor({1, 3, 5, 7}, ptn::ValueRole::UserInput);
  const auto weight = tensor({4, 3, 3, 3}, ptn::ValueRole::Parameter);
  const auto bias = tensor({4}, ptn::ValueRole::Parameter);
  const auto conv = convolution(input, weight, bias);
  const auto pooled = operation(
      "torch.ops.aten.avg_pool2d.default",
      {ptn::TensorArg{conv},
       ptn::IntListArg{{5, 7}, {}},
       ptn::IntListArg{{}, {}},
       ptn::IntListArg{{0, 0}, {}},
       ptn::BoolArg{false},
       ptn::BoolArg{true},
       ptn::NoneArg{}},
      {1, 4, 1, 1});
  check({conv, pooled, activation("torch.ops.aten.relu.default", pooled)});
}

TEST_F(XNNLayoutTest, AveragePoolDivisorOverrideUsesReference) {
  const auto input = tensor({1, 2, 4, 4}, ptn::ValueRole::UserInput);
  const auto output = operation(
      "torch.ops.aten.avg_pool2d.default",
      {ptn::TensorArg{input},
       ptn::IntListArg{{2, 2}, {}},
       ptn::IntListArg{{2, 2}, {}},
       ptn::IntListArg{{0, 0}, {}},
       ptn::BoolArg{false},
       ptn::BoolArg{true},
       ptn::IntArg{3}},
      {1, 2, 2, 2});
  check({output}, {"Reference"});
}

class ReferenceSubsetProvider final : public KernelProvider,
                                      public KernelImplementation {
 public:
  static constexpr std::string_view kNode = "reference_subset_cut";
  std::string_view name() const override {
    return "reference_subset";
  }
  std::vector<KernelImplementation*> implementations() override {
    return {this};
  }
  int priority() const override {
    return 0;
  }
  Support supports(
      const Kernel& kernel,
      const ptn::Graph& graph,
      const ExecutionContext& context) const override {
    if (kernel.name != kNode) {
      return {false, "outside the preferred Reference subset"};
    }
    return registry_->supports(kernel, graph, context);
  }
  Result<StorageRequirements> requirements(
      const KernelRegion& region,
      const ptn::Graph& graph,
      const ExecutionContext& context) const override {
    return registry_->requirements(region, graph, context);
  }
  Result<std::unique_ptr<Executable>> compile(
      const KernelRegion& region,
      PreparationContext& context) override {
    return registry_->compile(region, context);
  }
  Error finish() override {
    return reference_->finish();
  }

 private:
  std::unique_ptr<KernelProvider> reference_ = create_reference_provider();
  KernelImplementation* registry_ = reference_->implementations().front();
};

std::unique_ptr<KernelProvider> create_reference_subset_provider() {
  return std::make_unique<ReferenceSubsetProvider>();
}

// Explicit NHWC semantics, shared by both providers.
class ChannelsLastXNNTest : public XNNLayoutTest {
 protected:
  static constexpr std::string_view kTranspose = "Transpose (ND, X32)";
  static constexpr std::string_view kReshape = "Static Reshape (NC)";
  static constexpr std::string_view kConvolution = "Convolution (NHWC, ";
  static constexpr std::string_view kPermuteKernel =
      "native_call_permute_copy.out";
  static constexpr std::string_view kConvolutionKernel =
      "native_call_convolution.out";

  struct Geometry {
    std::vector<int64_t> stride{1, 1};
    std::vector<int64_t> padding{0, 0};
    std::vector<int64_t> dilation{1, 1};
  };

  struct Convolution {
    ptn::ValueId weight = ptn::kInvalid;
    ptn::ValueId bias = ptn::kInvalid;
    Geometry geometry;
    bool channels_last = false;
  };

  struct Pool {
    std::vector<int64_t> kernel;
    std::vector<int64_t> stride;
    std::vector<int64_t> padding{0, 0};
    std::optional<int64_t> divisor;
  };

  ptn::ValueId permute(ptn::ValueId input, std::vector<int64_t> order) {
    std::vector<int64_t> shape;
    for (const auto dimension : order) {
      shape.push_back(graph.value(input).tensor_meta().sizes.at(dimension));
    }
    return operation(
        "torch.ops.aten.permute_copy.default",
        {ptn::TensorArg{input}, ptn::IntListArg{std::move(order), {}}},
        std::move(shape));
  }

  ptn::ValueId convolution2d(
      ptn::ValueId input,
      ptn::ValueId weight,
      ptn::ValueId bias,
      const Geometry& geometry) {
    const auto in = graph.value(input).tensor_meta().sizes;
    const auto filter = graph.value(weight).tensor_meta().sizes;
    std::vector<int64_t> shape{in[0], filter[0], 0, 0};
    for (size_t axis = 0; axis < 2; ++axis) {
      shape[axis + 2] = (in[axis + 2] + 2 * geometry.padding[axis] -
                         geometry.dilation[axis] * (filter[axis + 2] - 1) - 1) /
              geometry.stride[axis] +
          1;
    }
    return operation(
        "torch.ops.aten.convolution.default",
        {ptn::TensorArg{input},
         ptn::TensorArg{weight},
         bias == ptn::kInvalid ? ptn::Argument(ptn::NoneArg{})
                               : ptn::Argument(ptn::TensorArg{bias}),
         ptn::IntListArg{geometry.stride, {}},
         ptn::IntListArg{geometry.padding, {}},
         ptn::IntListArg{geometry.dilation, {}},
         ptn::BoolArg{false},
         ptn::IntListArg{{0, 0}, {}},
         ptn::IntArg{1}},
        std::move(shape));
  }

  static std::vector<ptn::Argument> qparams(size_t count) {
    std::vector<ptn::Argument> result;
    for (size_t i = 0; i < count; ++i) {
      for (const ptn::Argument arg :
           {ptn::Argument(ptn::NoneArg{}),
            ptn::Argument(ptn::NoneArg{}),
            ptn::Argument(ptn::ScalarTypeArg{ptn::ScalarType::Float}),
            ptn::Argument(ptn::IntArg{0}),
            ptn::Argument(ptn::IntArg{0})})
        result.push_back(arg);
    }
    return result;
  }

  ptn::ValueId channels_last_convolution(
      ptn::ValueId input,
      const Convolution& layer,
      int64_t groups = 1) {
    const auto in = graph.value(input).tensor_meta().sizes;
    const auto filter = graph.value(layer.weight).tensor_meta().sizes;
    auto shape = in;
    shape.back() = filter[0];
    for (size_t axis = 0; axis < layer.geometry.stride.size(); ++axis) {
      shape[axis + 1] =
          (in[axis + 1] + 2 * layer.geometry.padding[axis] -
           layer.geometry.dilation[axis] * (filter[axis + 1] - 1) - 1) /
              layer.geometry.stride[axis] +
          1;
    }
    std::vector<ptn::Argument> args{
        ptn::TensorArg{input},
        ptn::TensorArg{layer.weight},
        layer.bias == ptn::kInvalid
            ? ptn::Argument(ptn::NoneArg{})
            : ptn::Argument(ptn::TensorArg{layer.bias})};
    const auto identity = qparams(4);
    args.insert(args.end(), identity.begin(), identity.end());
    args.insert(
        args.end(),
        {ptn::IntListArg{layer.geometry.stride, {}},
         ptn::IntListArg{layer.geometry.padding, {}},
         ptn::IntListArg{layer.geometry.dilation, {}},
         ptn::BoolArg{false},
         ptn::IntListArg{
             std::vector<int64_t>(layer.geometry.stride.size(), 0), {}},
         ptn::IntArg{groups}});
    return operation(
        "torch.ops.fused_quant.convolution_channels_last.default",
        std::move(args),
        shape);
  }

  ptn::ValueId convolution2d(ptn::ValueId input, const Convolution& layer) {
    return layer.channels_last
        ? channels_last_convolution(input, layer)
        : convolution2d(input, layer.weight, layer.bias, layer.geometry);
  }

  void chain_parameters() {
    input = tensor({2, 3, 6, 7}, ptn::ValueRole::UserInput);
    first = {
        tensor({5, 3, 3, 3}, ptn::ValueRole::Parameter),
        tensor({5}, ptn::ValueRole::ConstantTensor),
        {{1, 1}, {1, 1}, {1, 1}}};
    second = {
        tensor({4, 5, 3, 2}, ptn::ValueRole::Parameter),
        tensor({4}, ptn::ValueRole::Buffer),
        {{2, 1}, {1, 1}, {1, 2}}};
  }

  ptn::ValueId channels_last_chain(bool split = false) {
    chain_parameters();
    auto value = permute(input, to_nhwc);
    for (auto* layer : {&first, &second}) {
      auto& sizes = graph.values[layer->weight].tensor_meta().sizes;
      sizes = {sizes[0], sizes[2], sizes[3], sizes[1]};
      layer->channels_last = true;
      if (split && layer == &second) {
        const auto shape = graph.value(value).tensor_meta().sizes;
        value = operation(
            "torch.ops.aten.slice_copy.Tensor",
            {ptn::TensorArg{value},
             ptn::IntArg{1},
             ptn::IntArg{0},
             ptn::IntArg{shape[1]},
             ptn::IntArg{1}},
            shape);
      }
      convolutions.push_back(static_cast<KernelId>(graph.nodes.size()));
      value = activation(
          "torch.ops.aten.relu.default", convolution2d(value, *layer));
    }
    return permute(value, to_nchw);
  }

  ptn::ValueId nchw_chain() {
    chain_parameters();
    auto value = input;
    for (const auto* layer : {&first, &second}) {
      value = activation(
          "torch.ops.aten.relu.default", convolution2d(value, *layer));
    }
    return value;
  }

  void execute(
      std::vector<ptn::ValueId> outputs,
      RuntimeConfiguration plan_configuration) {
    plan.reset();
    reference.reset();
    tracer = std::make_unique<etdump::ETDumpGen>();
    arena.reset();
    finish(std::move(outputs));
    reference_buffers.assign(graph.values.size(), Buffer{});
    for (size_t id = 0; id < graph.values.size(); ++id) {
      const auto role = graph.values[id].role;
      if (role != ptn::ValueRole::Parameter &&
          role != ptn::ValueRole::ConstantTensor &&
          role != ptn::ValueRole::Buffer) {
        continue;
      }
      const auto bytes = tensor_bytes(graph.values[id]).get();
      auto constant = allocate_buffer(arena, bytes);
      auto reference_constant = allocate_buffer(arena, bytes);
      ASSERT_TRUE(constant.ok());
      ASSERT_TRUE(reference_constant.ok());
      buffers[id] = constant.get();
      reference_buffers[id] = reference_constant.get();
      auto* data = static_cast<float*>(constant->data);
      for (size_t index = 0; index < graph.values[id].tensor_meta().numel();
           ++index) {
        data[index] = (float((index * 7 + id) % 17) - 8) / 32;
      }
      std::memcpy(reference_constant->data, constant->data, bytes);
    }
    traced = execution;
    traced.event_tracer = tracer.get();
    plan = std::make_unique<CPUPlan>(
        graph, buffers, std::move(plan_configuration), traced);
    auto reference_configuration = configuration;
    reference_configuration.preferences = {{"Reference", ""}};
    reference_configuration.force = true;
    reference = std::make_unique<CPUPlan>(
        graph,
        reference_buffers,
        std::move(reference_configuration),
        ExecutionContext{});
    ASSERT_EQ(plan->select(), Error::Ok);
    ASSERT_EQ(reference->select(), Error::Ok);
    ASSERT_EQ(plan->prepare(arena), Error::Ok);
    ASSERT_EQ(reference->prepare(arena), Error::Ok);
    for (auto id : preparation_only_constants) {
      ASSERT_TRUE(plan->can_release_constant(id)) << id;
      std::memset(buffers[id].data, 0xFF, buffers[id].readable_bytes);
      buffers[id] = {};
    }
    auto binding_ids = graph.input_ids;
    for (auto id : graph.output_ids) {
      if (graph.value(id).role == ptn::ValueRole::Intermediate) {
        binding_ids.push_back(id);
      }
    }
    std::vector<Buffer> replacements;
    for (auto id : binding_ids) {
      auto replacement =
          allocate_buffer(arena, tensor_bytes(graph.value(id)).get());
      ASSERT_TRUE(replacement.ok());
      replacements.push_back(replacement.get());
    }
    for (int run = 0; run < 2; ++run) {
      if (run == 1) {
        for (size_t index = 0; index < binding_ids.size(); ++index) {
          buffers[binding_ids[index]] = replacements[index];
        }
      }
      inputs.assign(graph.values.size(), {});
      for (size_t index = 0; index < graph.input_ids.size(); ++index) {
        const auto id = graph.input_ids[index];
        for (size_t element = 0;
             element < graph.value(id).tensor_meta().numel();
             ++element) {
          const float value =
              (float((element * 13 + index) % 31) - 15) / 8 + float(run) / 4;
          static_cast<float*>(buffers[id].data)[element] = value;
          static_cast<float*>(reference_buffers[id].data)[element] = value;
          inputs[id].push_back(value);
        }
      }
      tracer->create_event_block("forward");
      ASSERT_EQ(plan->execute(traced), Error::Ok);
      ASSERT_EQ(reference->execute(ExecutionContext{}), Error::Ok);
      for (auto id : graph.output_ids) {
        SCOPED_TRACE(id);
        if (graph.value(id).tensor_meta().dtype == ptn::ScalarType::Long) {
          const auto* actual = static_cast<const int64_t*>(buffers[id].data);
          const auto* expected =
              static_cast<const int64_t*>(reference_buffers[id].data);
          const auto count = graph.value(id).tensor_meta().numel();
          EXPECT_EQ(
              std::vector<int64_t>(actual, actual + count),
              std::vector<int64_t>(expected, expected + count));
          continue;
        }
        const auto* actual = static_cast<const float*>(buffers[id].data);
        const auto* expected =
            static_cast<const float*>(reference_buffers[id].data);
        for (size_t element = 0;
             element < graph.value(id).tensor_meta().numel();
             ++element) {
          EXPECT_NEAR(
              actual[element],
              expected[element],
              2e-5f * std::max(1.0f, std::abs(expected[element])))
              << element;
        }
      }
    }
    runs = read_trace(*tracer);
  }

  std::vector<float> reference_values(ptn::ValueId id) const {
    const auto* data = static_cast<const float*>(reference_buffers.at(id).data);
    return {data, data + graph.value(id).tensor_meta().numel()};
  }

  std::vector<float> source_values(ptn::ValueId id) const {
    return graph.value(id).role == ptn::ValueRole::UserInput
        ? inputs.at(id)
        : reference_values(id);
  }

  static std::vector<float> eager_permute(
      const std::vector<float>& values,
      std::vector<int64_t>& shape,
      const std::vector<int64_t>& order) {
    std::vector<int64_t> out(order.size());
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t axis = shape.size() - 1; axis > 0; --axis) {
      strides[axis - 1] = strides[axis] * shape[axis];
    }
    for (size_t axis = 0; axis < order.size(); ++axis) {
      out[axis] = shape[order[axis]];
    }
    std::vector<float> output(values.size());
    for (size_t index = 0; index < output.size(); ++index) {
      size_t remainder = index;
      size_t source = 0;
      for (size_t axis = out.size(); axis > 0; --axis) {
        source += (remainder % out[axis - 1]) * strides[order[axis - 1]];
        remainder /= out[axis - 1];
      }
      output[index] = values[source];
    }
    shape = std::move(out);
    return output;
  }

  std::vector<float> eager_convolution(
      const std::vector<float>& input_values,
      std::vector<int64_t>& shape,
      const Convolution& layer,
      bool relu = true,
      int64_t groups = 1) const {
    auto filter = graph.value(layer.weight).tensor_meta().sizes;
    auto weight = reference_values(layer.weight);
    if (layer.channels_last)
      weight = eager_permute(weight, filter, to_nchw);
    const auto bias = layer.bias == ptn::kInvalid
        ? std::vector<float>(filter[0])
        : reference_values(layer.bias);
    const auto& [stride, padding, dilation] = layer.geometry;
    std::vector<int64_t> out{shape[0], filter[0], 0, 0};
    for (size_t axis = 0; axis < 2; ++axis) {
      out[axis + 2] = (shape[axis + 2] + 2 * padding[axis] -
                       dilation[axis] * (filter[axis + 2] - 1) - 1) /
              stride[axis] +
          1;
    }
    std::vector<float> output(out[0] * out[1] * out[2] * out[3]);
    for (int64_t n = 0; n < out[0]; ++n) {
      for (int64_t o = 0; o < out[1]; ++o) {
        for (int64_t y = 0; y < out[2]; ++y) {
          for (int64_t x = 0; x < out[3]; ++x) {
            float sum = bias[o];
            const auto first_channel = o / (filter[0] / groups) * filter[1];
            for (int64_t c = 0; c < filter[1]; ++c) {
              for (int64_t ky = 0; ky < filter[2]; ++ky) {
                for (int64_t kx = 0; kx < filter[3]; ++kx) {
                  const auto iy = y * stride[0] - padding[0] + ky * dilation[0];
                  const auto ix = x * stride[1] - padding[1] + kx * dilation[1];
                  if (iy < 0 || iy >= shape[2] || ix < 0 || ix >= shape[3]) {
                    continue;
                  }
                  sum += input_values
                             [((n * shape[1] + first_channel + c) * shape[2] +
                               iy) *
                                  shape[3] +
                              ix] *
                      weight[((o * filter[1] + c) * filter[2] + ky) *
                                 filter[3] +
                             kx];
                }
              }
            }
            output[((n * out[1] + o) * out[2] + y) * out[3] + x] =
                relu ? std::max(sum, 0.0f) : sum;
          }
        }
      }
    }
    shape = std::move(out);
    return output;
  }

  // relu(conv2(relu(conv1(x)))) in NCHW, computed without any provider.
  void expect_eager_chain(ptn::ValueId output) const {
    auto shape = graph.value(input).tensor_meta().sizes;
    auto expected = eager_convolution(inputs.at(input), shape, first);
    expected = eager_convolution(expected, shape, second);
    expect_values(output, expected, shape);
  }

  // aten.avg_pool2d with count_include_pad, evaluated on NHWC values.
  std::vector<float> eager_avg_pool(
      ptn::ValueId input,
      ptn::ValueId output,
      const Pool& pool) const {
    const auto& in = graph.value(input).tensor_meta().sizes;
    const auto& out = graph.value(output).tensor_meta().sizes;
    const auto values = source_values(input);
    std::vector<float> result;
    for (int64_t n = 0; n < out[0]; ++n) {
      for (int64_t y = 0; y < out[1]; ++y) {
        for (int64_t x = 0; x < out[2]; ++x) {
          const auto y0 = y * pool.stride[0] - pool.padding[0];
          const auto x0 = x * pool.stride[1] - pool.padding[1];
          const auto y1 =
              std::min(y0 + pool.kernel[0], in[1] + pool.padding[0]);
          const auto x1 =
              std::min(x0 + pool.kernel[1], in[2] + pool.padding[1]);
          for (int64_t c = 0; c < out[3]; ++c) {
            float sum = 0;
            for (auto iy = std::max<int64_t>(y0, 0); iy < std::min(y1, in[1]);
                 ++iy) {
              for (auto ix = std::max<int64_t>(x0, 0); ix < std::min(x1, in[2]);
                   ++ix) {
                sum += values[((n * in[1] + iy) * in[2] + ix) * in[3] + c];
              }
            }
            result.push_back(
                sum / float(pool.divisor.value_or((y1 - y0) * (x1 - x0))));
          }
        }
      }
    }
    return result;
  }

  // aten.max_pool2d_with_indices evaluated on NHWC values. Each index is the
  // flat h * W + w offset of the maximum within its input plane.
  std::pair<std::vector<float>, std::vector<int64_t>> eager_max_pool(
      ptn::ValueId input,
      ptn::ValueId output,
      const Pool& pool,
      const std::vector<int64_t>& dilation) const {
    const auto& in = graph.value(input).tensor_meta().sizes;
    const auto& out = graph.value(output).tensor_meta().sizes;
    const auto values = source_values(input);
    std::pair<std::vector<float>, std::vector<int64_t>> result;
    for (int64_t n = 0; n < out[0]; ++n) {
      for (int64_t y = 0; y < out[1]; ++y) {
        for (int64_t x = 0; x < out[2]; ++x) {
          for (int64_t c = 0; c < out[3]; ++c) {
            float best = 0;
            int64_t index = -1;
            for (int64_t ky = 0; ky < pool.kernel[0]; ++ky) {
              for (int64_t kx = 0; kx < pool.kernel[1]; ++kx) {
                const auto iy =
                    y * pool.stride[0] - pool.padding[0] + ky * dilation[0];
                const auto ix =
                    x * pool.stride[1] - pool.padding[1] + kx * dilation[1];
                if (iy < 0 || iy >= in[1] || ix < 0 || ix >= in[2]) {
                  continue;
                }
                const auto value =
                    values[((n * in[1] + iy) * in[2] + ix) * in[3] + c];
                if (index < 0 || value > best) {
                  best = value;
                  index = iy * in[2] + ix;
                }
              }
            }
            result.first.push_back(best);
            result.second.push_back(index);
          }
        }
      }
    }
    return result;
  }

  void expect_values(
      ptn::ValueId output,
      const std::vector<float>& expected,
      const std::vector<int64_t>& shape) const {
    SCOPED_TRACE(output);
    ASSERT_EQ(shape, graph.value(output).tensor_meta().sizes);
    const auto* actual = static_cast<const float*>(buffers.at(output).data);
    for (size_t index = 0; index < expected.size(); ++index) {
      EXPECT_NEAR(
          actual[index],
          expected[index],
          1e-4f * std::max(1.0f, std::abs(expected[index])))
          << index;
    }
  }

  std::vector<std::string> providers() const {
    std::vector<std::string> names;
    for (const auto& step : plan->steps()) {
      names.emplace_back(step.provider->name());
    }
    return names;
  }

  const PlanStep& step_of(KernelId node) const {
    const auto& steps = plan->steps();
    return *std::find_if(steps.begin(), steps.end(), [node](const auto& step) {
      return std::find(
                 step.region.nodes.begin(), step.region.nodes.end(), node) !=
          step.region.nodes.end();
    });
  }

  size_t operators(std::string_view prefix) const {
    const auto& names = runs.back().delegates;
    return std::count_if(names.begin(), names.end(), [prefix](const auto& n) {
      return n.rfind(prefix, 0) == 0;
    });
  }

  // XNNPACK operator events; plan step events are provider/implementation.
  size_t xnn_operators() const {
    const auto& names = runs.back().delegates;
    return std::count_if(names.begin(), names.end(), [](const auto& n) {
      return n.find('/') == std::string::npos;
    });
  }

  size_t kernels(std::string_view name) const {
    const auto& names = runs.back().kernels;
    return std::count_if(names.begin(), names.end(), [name](const auto& n) {
      return n == name;
    });
  }

  std::string trace_text() const {
    std::string text;
    for (const auto* names : {&runs.back().delegates, &runs.back().kernels}) {
      for (const auto& name : *names) {
        text += name + "; ";
      }
    }
    return text;
  }

  // First input shape of each XNNPACK convolution operator, in run order.
  std::vector<std::string> convolution_inputs() const {
    constexpr std::string_view prefix = "{\"inputs\":[";
    std::vector<std::string> shapes;
    const auto& run = runs.back();
    for (size_t index = 0; index < run.delegates.size(); ++index) {
      if (run.delegates[index].rfind(kConvolution, 0) == 0) {
        const auto& metadata = run.metadata[index];
        const auto end = metadata.find(']', prefix.size());
        shapes.push_back(metadata.substr(
            prefix.size(),
            end == std::string::npos ? end : end + 1 - prefix.size()));
      }
    }
    return shapes;
  }

  const std::vector<int64_t> to_nhwc{0, 2, 3, 1};
  const std::vector<int64_t> to_nchw{0, 3, 1, 2};
  const std::array<ProviderFactory, 3> subset_factories{
      create_reference_subset_provider,
      create_xnnpack_provider,
      create_reference_provider};
  ptn::ValueId input = ptn::kInvalid;
  Convolution first;
  Convolution second;
  std::vector<KernelId> convolutions;
  alignas(128) std::array<uint8_t, 1 << 20> memory{};
  MemoryAllocator arena{static_cast<uint32_t>(memory.size()), memory.data()};
  std::vector<Buffer> reference_buffers;
  std::unique_ptr<etdump::ETDumpGen> tracer;
  ExecutionContext traced;
  std::unique_ptr<CPUPlan> plan;
  std::unique_ptr<CPUPlan> reference;
  std::vector<std::vector<float>> inputs;
  std::vector<TraceRun> runs;
};

TEST_F(ChannelsLastXNNTest, ChannelsLastChainKeepsOnlyEntryAndExitTransposes) {
  const auto output = channels_last_chain();
  ASSERT_NO_FATAL_FAILURE(execute({output}, configuration));
  expect_eager_chain(output);
  ASSERT_EQ(providers(), (std::vector<std::string>{"XNNPACK"}));
  EXPECT_EQ(
      plan->steps()[0].region.nodes, (std::vector<KernelId>{0, 1, 2, 3, 4, 5}));
  EXPECT_EQ(
      plan->steps()[0].region.outputs, (std::vector<ptn::ValueId>{output}));
#ifdef ET_EVENT_TRACER_ENABLED
  ASSERT_EQ(runs.size(), 2);
  EXPECT_EQ(runs[1].delegates, runs[0].delegates);
  EXPECT_EQ(operators(kConvolution), 2) << trace_text();
  EXPECT_EQ(operators(kTranspose), 2) << trace_text();
  EXPECT_EQ(kernels(kPermuteKernel), 0) << trace_text();
#ifdef ENABLE_CPU_XNNPACK_OPERATOR_SHAPES
  EXPECT_EQ(
      convolution_inputs(),
      (std::vector<std::string>{"[2,6,7,3]", "[2,6,7,5]"}));
#endif
#endif
}

TEST_F(ChannelsLastXNNTest, BroadcastChannelGateUsesNhwcWithoutTransposes) {
  const auto spatial = tensor({2, 4, 5, 3}, ptn::ValueRole::UserInput);
  const Convolution layer{tensor({3, 1, 1, 3}, ptn::ValueRole::Parameter)};
  const auto spatial_value = channels_last_convolution(spatial, layer);
  const auto pooled = operation(
      "torch.ops.aten.mean.dim",
      {ptn::TensorArg{spatial_value},
       ptn::IntListArg{{1, 2}, {}},
       ptn::BoolArg{true},
       ptn::NoneArg{}},
      {2, 1, 1, 3});
  const auto gate = channels_last_convolution(pooled, layer);
  const auto output =
      binary("torch.ops.aten.mul.Tensor", spatial_value, gate, {2, 4, 5, 3});
  ASSERT_NO_FATAL_FAILURE(execute({output}, configuration));
  EXPECT_EQ(providers(), std::vector<std::string>{"XNNPACK"});
#ifdef ET_EVENT_TRACER_ENABLED
  EXPECT_EQ(operators(kTranspose), 0) << trace_text();
#endif
}

TEST_F(ChannelsLastXNNTest, NlcConv1dUsesUnitHeight) {
  const auto input = tensor({2, 17, 4}, ptn::ValueRole::UserInput);
  const Convolution layer{
      tensor({6, 3, 2}, ptn::ValueRole::Parameter),
      tensor({6}, ptn::ValueRole::Buffer),
      {{2}, {2}, {2}}};
  const auto output = channels_last_convolution(input, layer, 2);
  ASSERT_NO_FATAL_FAILURE(execute({output}, configuration));
  EXPECT_EQ(providers(), std::vector<std::string>{"XNNPACK"});
#ifdef ET_EVENT_TRACER_ENABLED
  ASSERT_EQ(runs.size(), 2);
  EXPECT_EQ(operators(kTranspose), 0) << trace_text();
  EXPECT_EQ(operators(kConvolution), 1) << trace_text();
  EXPECT_EQ(operators(kReshape), 2) << trace_text();
#ifdef ENABLE_CPU_XNNPACK_OPERATOR_SHAPES
  EXPECT_EQ(convolution_inputs(), std::vector<std::string>{"[2,1,17,4]"});
#endif
#endif
}

TEST_F(ChannelsLastXNNTest, GroupedNhwcWeightsMatchEagerConvolution) {
  struct Case {
    const char* name;
    std::vector<int64_t> input;
    std::vector<int64_t> weight;
    int64_t groups;
    bool bias;
  };
  for (const auto& [name, input_shape, weight_shape, groups, bias] :
       {Case{"depthwise", {2, 6, 7, 3}, {3, 2, 4, 1}, 3, false},
        Case{"depthwise_multiplier", {2, 6, 7, 3}, {6, 2, 4, 1}, 3, true},
        Case{"grouped", {2, 6, 7, 4}, {6, 3, 2, 2}, 2, true}}) {
    SCOPED_TRACE(name);
    graph = {};
    buffers.clear();
    const auto value = tensor(input_shape, ptn::ValueRole::UserInput);
    const Convolution layer{
        tensor(weight_shape, ptn::ValueRole::Parameter),
        bias ? tensor({weight_shape[0]}, ptn::ValueRole::ConstantTensor)
             : ptn::kInvalid,
        {{1, 1}, {1, 1}, {1, 1}},
        true};
    const auto output = channels_last_convolution(value, layer, groups);
    preparation_only_constants = {layer.weight};
    if (bias) {
      preparation_only_constants.push_back(layer.bias);
    }
    ASSERT_NO_FATAL_FAILURE(execute({output}, configuration));
    auto shape = graph.value(value).tensor_meta().sizes;
    auto expected = eager_permute(inputs.at(value), shape, to_nchw);
    expected = eager_convolution(expected, shape, layer, false, groups);
    expected = eager_permute(expected, shape, to_nhwc);
    expect_values(output, expected, shape);
    EXPECT_EQ(providers(), std::vector<std::string>{"XNNPACK"});
    const bool depthwise =
        groups == weight_shape[0] && weight_shape.back() == 1;
    EXPECT_EQ(plan->released_private_constant_bytes() > 0, depthwise);
    EXPECT_EQ(plan->private_constant_bytes(), 0);
#ifdef ET_EVENT_TRACER_ENABLED
    EXPECT_EQ(operators(kTranspose), 0) << trace_text();
#endif
  }
}

TEST_F(ChannelsLastXNNTest, NhwcAveragePoolHandlesGlobalPaddingAndFallback) {
  for (const int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    graph = {};
    buffers.clear();
    const auto input = tensor({2, 6, 9, 3}, ptn::ValueRole::UserInput);
    const bool global = mode == 0;
    const Pool pool{
        global ? std::vector<int64_t>{6, 9} : std::vector<int64_t>{3, 3},
        {2, 2},
        global ? std::vector<int64_t>{0, 0} : std::vector<int64_t>{1, 1},
        mode == 2 ? std::optional<int64_t>{3} : std::nullopt};
    std::vector<ptn::Argument> args{ptn::TensorArg{input}};
    const auto identity = qparams(2);
    args.insert(args.end(), identity.begin(), identity.end());
    args.insert(
        args.end(),
        {ptn::IntListArg{pool.kernel, {}},
         ptn::IntListArg{pool.stride, {}},
         ptn::IntListArg{pool.padding, {}},
         ptn::BoolArg{!global},
         ptn::BoolArg{true},
         pool.divisor ? ptn::Argument(ptn::IntArg{*pool.divisor})
                      : ptn::Argument(ptn::NoneArg{})});
    const auto output = operation(
        "torch.ops.fused_quant.avg_pool2d_channels_last.default",
        args,
        global ? std::vector<int64_t>{2, 1, 1, 3}
               : std::vector<int64_t>{2, 4, 5, 3});
    ASSERT_NO_FATAL_FAILURE(execute({output}, configuration));
    expect_values(
        output,
        eager_avg_pool(input, output, pool),
        graph.value(output).tensor_meta().sizes);
    EXPECT_EQ(
        providers(),
        std::vector<std::string>{mode == 2 ? "Reference" : "XNNPACK"});
    EXPECT_EQ(plan->scratch_bytes(), 0);
#ifdef ET_EVENT_TRACER_ENABLED
    EXPECT_EQ(kernels(kPermuteKernel), 0) << trace_text();
    EXPECT_EQ(operators(kTranspose), 0) << trace_text();
#endif
  }
}

TEST_F(ChannelsLastXNNTest, NhwcMaxPoolFallsBackWhenIndicesAreLive) {
  const Pool pool{{2, 2}, {2, 2}, {1, 1}};
  const std::vector<int64_t> dilation{2, 2};
  for (const bool indices_live : {false, true}) {
    SCOPED_TRACE(indices_live);
    graph = {};
    buffers.clear();
    const auto input = tensor({2, 6, 8, 4}, ptn::ValueRole::UserInput);
    std::vector<ptn::Argument> args{ptn::TensorArg{input}};
    const auto identity = qparams(2);
    args.insert(args.end(), identity.begin(), identity.end());
    args.insert(
        args.end(),
        {ptn::IntListArg{pool.kernel, {}},
         ptn::IntListArg{pool.stride, {}},
         ptn::IntListArg{pool.padding, {}},
         ptn::IntListArg{dilation, {}},
         ptn::BoolArg{true}});
    const auto values = operation(
        "torch.ops.fused_quant.max_pool2d_with_indices_channels_last.default",
        args,
        {2, 4, 5, 4});
    const auto indices = tensor({2, 4, 5, 4});
    graph.values[indices].tensor_meta().dtype = ptn::ScalarType::Long;
    graph.nodes.back().outputs.push_back(
        {ptn::OutputValueKind::Tensor, indices, {}});
    ASSERT_NO_FATAL_FAILURE(execute(
        indices_live ? std::vector<ptn::ValueId>{values, indices}
                     : std::vector<ptn::ValueId>{values},
        configuration));
    const auto [expected_values, expected_indices] =
        eager_max_pool(input, values, pool, dilation);
    expect_values(
        values, expected_values, graph.value(values).tensor_meta().sizes);
    if (indices_live) {
      const auto* actual =
          static_cast<const int64_t*>(buffers.at(indices).data);
      EXPECT_EQ(
          std::vector<int64_t>(actual, actual + expected_indices.size()),
          expected_indices);
    }
    EXPECT_EQ(
        providers(),
        std::vector<std::string>{indices_live ? "Reference" : "XNNPACK"});
    EXPECT_EQ(plan->scratch_bytes(), 0);
#ifdef ET_EVENT_TRACER_ENABLED
    EXPECT_EQ(operators(kTranspose), 0) << trace_text();
    EXPECT_EQ(kernels(kPermuteKernel), 0) << trace_text();
#endif
  }
}

TEST_F(
    ChannelsLastXNNTest,
    ChannelsLastAcceptsAbsentQparamsAndRejectsMalformedSchemas) {
  const auto input = tensor({2, 4, 5, 3}, ptn::ValueRole::UserInput);
  const Convolution layer{
      tensor({4, 1, 1, 3}, ptn::ValueRole::Parameter),
      tensor({4}, ptn::ValueRole::ConstantTensor)};
  channels_last_convolution(input, layer);
  const auto convolution = graph.nodes.back();
  std::vector<ptn::Argument> pool_args{ptn::TensorArg{input}};
  const auto identity = qparams(2);
  pool_args.insert(pool_args.end(), identity.begin(), identity.end());
  pool_args.insert(
      pool_args.end(),
      {ptn::IntListArg{{2, 2}, {}},
       ptn::IntListArg{{2, 2}, {}},
       ptn::IntListArg{{0, 0}, {}}});
  auto average_args = pool_args;
  average_args.insert(
      average_args.end(),
      {ptn::BoolArg{false}, ptn::BoolArg{true}, ptn::NoneArg{}});
  operation(
      "torch.ops.fused_quant.avg_pool2d_channels_last.default",
      std::move(average_args),
      {2, 2, 2, 3});
  const auto average_pool = graph.nodes.back();
  pool_args.insert(
      pool_args.end(), {ptn::IntListArg{{1, 1}, {}}, ptn::BoolArg{false}});
  operation(
      "torch.ops.fused_quant.max_pool2d_with_indices_channels_last.default",
      std::move(pool_args),
      {2, 2, 2, 3});
  const auto indices = tensor({2, 2, 2, 3});
  graph.values[indices].tensor_meta().dtype = ptn::ScalarType::Long;
  graph.nodes.back().outputs.push_back(
      {ptn::OutputValueKind::Tensor, indices, {}});
  const auto max_pool = graph.nodes.back();
  auto xnn = create_xnnpack_provider();
  auto reference = create_reference_provider();
  const auto expect = [&](const Kernel& node, bool supported) {
    for (auto* provider : {xnn.get(), reference.get()}) {
      EXPECT_EQ(
          provider->implementations()[0]
              ->supports(node, graph, execution)
              .supported,
          supported)
          << provider->name();
    }
  };
  const auto consumers = {&convolution, &average_pool, &max_pool};
  for (const auto* node : consumers) {
    SCOPED_TRACE(node->target);
    expect(*node, true);
    auto invalid = *node;
    invalid.inputs.pop_back();
    expect(invalid, false);
    invalid = *node;
    invalid.inputs[0].mutated = true;
    expect(invalid, false);
    const size_t first = node == &convolution ? 3 : 1;
    const size_t blocks = node == &convolution ? 4 : 2;
    invalid = *node;
    invalid.inputs.erase(
        invalid.inputs.begin() + first,
        invalid.inputs.begin() + first + 5 * blocks);
    expect(invalid, false);
    for (size_t index = first; index < first + 5 * blocks; ++index) {
      SCOPED_TRACE(index);
      auto variant = *node;
      variant.inputs[index].arg = ptn::TensorArg{input};
      expect(variant, false);
      const auto slot = (index - first) % 5;
      if (slot == 2) {
        variant.inputs[index].arg = ptn::ScalarTypeArg{ptn::ScalarType::Char};
        expect(variant, true);
      } else if (slot > 2) {
        variant.inputs[index].arg = ptn::IntArg{slot == 3 ? -128 : 127};
        expect(variant, true);
        variant.inputs[index].arg = ptn::IntArg{0, input};
        expect(variant, false);
      }
    }
  }
  auto transposed = convolution;
  transposed.inputs[26].arg = ptn::BoolArg{true, input};
  expect(transposed, false);
  const auto expect_tensor = [&](ptn::ValueId id,
                                 auto mutate,
                                 std::initializer_list<const Kernel*> nodes) {
    auto& meta = graph.values[id].tensor_meta();
    const auto original = meta;
    mutate(meta);
    for (const auto* node : nodes) {
      expect(*node, false);
    }
    meta = original;
  };
  expect_tensor(
      input, [](auto& meta) { meta.dtype = ptn::ScalarType::Char; }, consumers);
  expect_tensor(
      input,
      [](auto& meta) { meta.quant = ptn::AffineGroupQuant{}; },
      consumers);
  expect_tensor(
      layer.weight, [](auto& meta) { meta.sizes = {4, 3}; }, {&convolution});
  expect_tensor(
      indices,
      [](auto& meta) { meta.dtype = ptn::ScalarType::Float; },
      {&max_pool});
}

TEST_F(ChannelsLastXNNTest, ForcedReferenceUsesOnlyGraphPermutes) {
  const auto output = channels_last_chain();
  auto forced = configuration;
  forced.preferences = {{"Reference", ""}};
  forced.force = true;
  ASSERT_NO_FATAL_FAILURE(execute({output}, forced));
  expect_eager_chain(output);
  EXPECT_EQ(providers(), std::vector<std::string>(6, "Reference"));
  EXPECT_FALSE(plan->can_release_constant(first.weight));
  EXPECT_FALSE(plan->can_release_constant(second.weight));
  EXPECT_EQ(plan->private_constant_bytes(), 0);
  EXPECT_EQ(plan->scratch_bytes(), 0);
#ifdef ET_EVENT_TRACER_ENABLED
  ASSERT_EQ(runs.size(), 2);
  EXPECT_EQ(kernels(kPermuteKernel), 2) << trace_text();
  EXPECT_EQ(kernels(kConvolutionKernel), 2) << trace_text();
  EXPECT_EQ(kernels("native_call_relu.out"), 2) << trace_text();
  EXPECT_EQ(runs.back().delegates.size(), 6) << trace_text();
  EXPECT_EQ(operators("Reference/registry:"), 6) << trace_text();
#endif
}

TEST_F(ChannelsLastXNNTest, RuntimeNhwcWeightsUseReboundBuffers) {
  const auto value = tensor({2, 6, 7, 3}, ptn::ValueRole::UserInput);
  first = {
      tensor({5, 3, 3, 3}, ptn::ValueRole::UserInput),
      tensor({5}, ptn::ValueRole::ConstantTensor),
      {{1, 1}, {1, 1}, {1, 1}},
      true};
  const auto output = channels_last_convolution(value, first);
  ASSERT_NO_FATAL_FAILURE(execute({output}, configuration));
  auto shape = graph.value(value).tensor_meta().sizes;
  auto expected = eager_permute(inputs.at(value), shape, to_nchw);
  expected = eager_convolution(expected, shape, first, false);
  expected = eager_permute(expected, shape, to_nhwc);
  expect_values(output, expected, shape);
  EXPECT_EQ(providers(), std::vector<std::string>{"Reference"});
  EXPECT_EQ(plan->private_constant_bytes(), 0);
  EXPECT_EQ(plan->scratch_bytes(), 0);
#ifdef ET_EVENT_TRACER_ENABLED
  EXPECT_EQ(kernels(kPermuteKernel), 0) << trace_text();
#endif
}

TEST_F(ChannelsLastXNNTest, ReferenceIslandBreaksKeepTheirEntryAndExitCopies) {
  for (const bool slice : {false, true}) {
    SCOPED_TRACE(slice ? "unsupported_slice" : "preferred_convolution");
    graph = {};
    buffers.clear();
    convolutions.clear();
    const auto output = channels_last_chain(slice);
    auto selected = configuration;
    if (!slice) {
      graph.nodes[convolutions[1]].name = ReferenceSubsetProvider::kNode;
      selected.providers = {subset_factories.data(), subset_factories.size()};
      selected.preferences = {{"reference_subset", ""}, {"XNNPACK", ""}};
    }
    ASSERT_NO_FATAL_FAILURE(execute({output}, selected));
    expect_eager_chain(output);
    const KernelId cut = slice ? 3 : convolutions[1];
    EXPECT_EQ(
        step_of(cut).provider->name(),
        slice ? "Reference" : "reference_subset");
    EXPECT_EQ(step_of(cut).region.nodes, (std::vector<KernelId>{cut}));
    for (const auto& step : plan->steps()) {
      if (&step != &step_of(cut)) {
        EXPECT_EQ(step.provider->name(), "XNNPACK");
      }
    }
    const size_t xnn_convolutions = slice ? 2 : 1;
#ifdef ET_EVENT_TRACER_ENABLED
    ASSERT_EQ(runs.size(), 2);
    EXPECT_EQ(operators(kConvolution), xnn_convolutions) << trace_text();
    EXPECT_EQ(kernels(kConvolutionKernel), 2 - xnn_convolutions)
        << trace_text();
    EXPECT_EQ(kernels(kPermuteKernel), 0) << trace_text();
    EXPECT_EQ(operators(kTranspose), 2) << trace_text();
#endif
  }
}

TEST_F(ChannelsLastXNNTest, NchwConvolutionChainKeepsPrivateTransposes) {
  const auto output = nchw_chain();
  ASSERT_NO_FATAL_FAILURE(execute({output}, configuration));
  expect_eager_chain(output);
  EXPECT_EQ(providers(), (std::vector<std::string>{"XNNPACK"}));
#ifdef ET_EVENT_TRACER_ENABLED
  ASSERT_EQ(runs.size(), 2);
  EXPECT_EQ(operators(kConvolution), 2) << trace_text();
  EXPECT_EQ(operators(kTranspose), 4) << trace_text();
  EXPECT_EQ(kernels(kPermuteKernel), 0) << trace_text();
#endif
}

TEST_F(ChannelsLastXNNTest, NhwcGraphBoundariesFeedOneDirectConvolution) {
  for (const auto role :
       {ptn::ValueRole::UserInput, ptn::ValueRole::Parameter}) {
    SCOPED_TRACE(role == ptn::ValueRole::UserInput ? "input" : "constant");
    graph = {};
    buffers.clear();
    const auto nhwc = tensor({2, 6, 7, 3}, role);
    first = {
        tensor({5, 3, 3, 3}, ptn::ValueRole::Parameter),
        tensor({5}, ptn::ValueRole::ConstantTensor),
        {{2, 1}, {1, 1}, {1, 2}},
        true};
    const auto output = channels_last_convolution(nhwc, first);
    preparation_only_constants = {first.weight, first.bias};
    ASSERT_NO_FATAL_FAILURE(execute({output}, configuration));
    auto shape = graph.value(nhwc).tensor_meta().sizes;
    auto expected = eager_permute(source_values(nhwc), shape, to_nchw);
    expected = eager_convolution(expected, shape, first, false);
    expected = eager_permute(expected, shape, to_nhwc);
    expect_values(output, expected, shape);
    EXPECT_EQ(providers(), (std::vector<std::string>{"XNNPACK"}));
#ifdef ET_EVENT_TRACER_ENABLED
    ASSERT_EQ(runs.size(), 2);
    EXPECT_EQ(operators(kConvolution), 1) << trace_text();
    EXPECT_EQ(operators(kTranspose), 0) << trace_text();
    EXPECT_EQ(xnn_operators(), 1) << trace_text();
#endif
  }
}

TEST_F(ChannelsLastXNNTest, UnitAxisLayoutPermutesLowerWithoutTranspose) {
  for (const bool to_channels_last : {true, false}) {
    SCOPED_TRACE(to_channels_last);
    graph = {};
    buffers.clear();
    const auto value = tensor(
        to_channels_last ? std::vector<int64_t>{2, 1, 3, 4}
                         : std::vector<int64_t>{2, 3, 4, 1},
        ptn::ValueRole::UserInput);
    const auto& order = to_channels_last ? to_nhwc : to_nchw;
    const auto output = permute(value, order);
    ASSERT_NO_FATAL_FAILURE(execute({output}, configuration));
    auto shape = graph.value(value).tensor_meta().sizes;
    expect_values(output, eager_permute(inputs.at(value), shape, order), shape);
    EXPECT_EQ(providers(), (std::vector<std::string>{"XNNPACK"}));
#ifdef ET_EVENT_TRACER_ENABLED
    ASSERT_EQ(runs.size(), 2);
    EXPECT_EQ(operators(kTranspose), 0) << trace_text();
    EXPECT_EQ(operators(kReshape), 1) << trace_text();
    EXPECT_EQ(xnn_operators(), 1) << trace_text();
#endif
  }
}

TEST_F(CPUPlanTest, MaxPool2dPreservesReferenceFallbackAndSkipsUnusedIndices) {
  graph.values.emplace_back(
      "input", ptn::ScalarType::Float, std::vector<int64_t>{1, 1, 4, 4});
  graph.values[0].role = ptn::ValueRole::UserInput;
  graph.values.emplace_back(
      "output", ptn::ScalarType::Float, std::vector<int64_t>{1, 1, 2, 2});
  graph.values.emplace_back(
      "indices", ptn::ScalarType::Long, std::vector<int64_t>{1, 1, 2, 2});
  ptn::Node node;
  node.name = "pool";
  node.target = "torch.ops.aten.max_pool2d_with_indices.default";
  node.inputs = {
      {"self", ptn::TensorArg{0}},
      {"kernel_size", ptn::IntListArg{{2, 2}, {}}},
      {"stride", ptn::IntListArg{{2, 2}, {}}},
      {"padding", ptn::IntListArg{{0, 0}, {}}},
      {"dilation", ptn::IntListArg{{1, 1}, {}}},
      {"ceil_mode", ptn::BoolArg{false}}};
  node.outputs = {
      {ptn::OutputValueKind::Tensor, 1}, {ptn::OutputValueKind::Tensor, 2}};
  graph.nodes.push_back(std::move(node));
  graph.input_ids = {0};
  finish({1});
  for (const bool reference_only : {false, true}) {
    if (reference_only) {
      configuration.providers = {factories.data() + 1, 1};
    }
    buffers.assign(graph.values.size(), Buffer{});
    CPUPlan plan(graph, buffers, configuration, execution);
    ASSERT_EQ(plan.select(), Error::Ok);
    ASSERT_EQ(plan.steps().size(), 1);
    EXPECT_EQ(
        plan.steps()[0].provider->name(),
        reference_only ? "Reference" : "XNNPACK");
    ASSERT_EQ(plan.prepare(allocator), Error::Ok);
    EXPECT_EQ(buffers[2].data != nullptr, reference_only);
    for (int i = 0; i < 16; ++i) {
      static_cast<float*>(buffers[0].data)[i] = i;
    }
    ASSERT_EQ(plan.execute(execution), Error::Ok);
    const std::array<float, 4> expected{5, 7, 13, 15};
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_FLOAT_EQ(static_cast<float*>(buffers[1].data)[i], expected[i]);
    }
  }
}

TEST_F(
    CPUPlanTest,
    MixedRegionsPreserveFanoutOutputsAndReuseArenaAcrossInvocations) {
  value("x", true);
  value("y", true);
  for (const auto* name : {"sum", "gelu", "skip", "second_gelu", "out"}) {
    value(name);
  }
  add("sum", 0, 1, 2);
  gelu("gelu", 2, 3);
  add("skip", 2, 3, 4);
  gelu("second_gelu", 4, 5);
  add("out", 3, 5, 6);
  finish({2, 6});
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 5);
  EXPECT_EQ(plan.steps()[0].provider->name(), "XNNPACK");
  EXPECT_EQ(plan.steps()[1].provider->name(), "Reference");
  EXPECT_EQ(plan.steps()[2].region.inputs, (std::vector<ptn::ValueId>{2, 3}));
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  EXPECT_LT(plan.arena_bytes(), 7 * 128);
  EXPECT_NE(buffers[0].data, buffers[2].data);
  EXPECT_NE(buffers[1].data, buffers[2].data);
  EXPECT_NE(buffers[3].data, buffers[4].data);
  EXPECT_NE(buffers[4].data, buffers[5].data);
  EXPECT_NE(buffers[2].data, buffers[6].data);
  for (float input : {1.0f, -0.25f, 2.0f}) {
    std::fill_n(static_cast<float*>(buffers[0].data), 11, input);
    std::fill_n(static_cast<float*>(buffers[1].data), 11, input);
    ASSERT_EQ(plan.execute(execution), Error::Ok);
    EXPECT_FLOAT_EQ(static_cast<float*>(buffers[2].data)[10], 2 * input);
    EXPECT_NEAR(
        static_cast<float*>(buffers[6].data)[10],
        gelu(2 * input) + gelu(2 * input + gelu(2 * input)),
        1e-5);
  }
  const float before = static_cast<float*>(buffers[6].data)[0];
  buffers[5].readable_bytes = 0;
  EXPECT_EQ(plan.execute(execution), Error::InvalidArgument);
  EXPECT_FLOAT_EQ(static_cast<float*>(buffers[6].data)[0], before);
}

TEST_F(CPUPlanTest, ConnectedRegionsExposeIntermediateModelOutputs) {
  value("x", true);
  value("y", true);
  value("sum");
  value("out");
  add("sum", 0, 1, 2);
  add("out", 2, 1, 3);
  finish({2, 3});
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 1);
  EXPECT_EQ(plan.steps()[0].region.outputs, (std::vector<ptn::ValueId>{2, 3}));
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  std::fill_n(static_cast<float*>(buffers[0].data), 11, 1);
  std::fill_n(static_cast<float*>(buffers[1].data), 11, 2);
  ASSERT_EQ(plan.execute(execution), Error::Ok);
  EXPECT_FLOAT_EQ(static_cast<float*>(buffers[2].data)[0], 3);
  EXPECT_FLOAT_EQ(static_cast<float*>(buffers[3].data)[0], 5);
}

TEST_F(CPUPlanTest, ActivationsStayInXNNPACKRegionAndPreserveFanout) {
  value("x", true);
  value("y", true);
  for (const auto* name : {"sum", "relu", "sigmoid", "out"}) {
    value(name);
  }
  add("sum", 0, 1, 2);
  for (const auto* target :
       {"torch.ops.aten.relu.default", "torch.ops.aten.sigmoid.default"}) {
    const ptn::ValueId input = graph.nodes.size() + 1;
    ptn::Node node;
    node.name = target;
    node.target = target;
    node.inputs = {{"self", ptn::TensorArg{input}}};
    node.outputs = {{ptn::OutputValueKind::Tensor, input + 1}};
    graph.nodes.push_back(std::move(node));
  }
  add("out", 2, 4, 5);
  finish({2, 3, 5});
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 1);
  EXPECT_EQ(plan.steps()[0].provider->name(), "XNNPACK");
  EXPECT_EQ(plan.steps()[0].region.nodes, (std::vector<KernelId>{0, 1, 2, 3}));
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  for (float shift : {-1.0f, 1.0f}) {
    for (size_t index = 0; index < 11; ++index) {
      static_cast<float*>(buffers[0].data)[index] = float(index) - 5;
      static_cast<float*>(buffers[1].data)[index] = shift;
    }
    ASSERT_EQ(plan.execute(execution), Error::Ok);
    for (size_t index = 0; index < 11; ++index) {
      const float sum = float(index) - 5 + shift;
      const float relu = std::max(0.0f, sum);
      EXPECT_FLOAT_EQ(static_cast<float*>(buffers[2].data)[index], sum);
      EXPECT_FLOAT_EQ(static_cast<float*>(buffers[3].data)[index], relu);
      EXPECT_NEAR(
          static_cast<float*>(buffers[5].data)[index],
          sum + 1.0f / (1.0f + std::exp(-relu)),
          1e-6);
    }
  }
}

TEST_F(CPUPlanTest, BatchedMatrixMultiplyUsesXNNPACKForDynamicOperands) {
  graph.values.emplace_back(
      "lhs", ptn::ScalarType::Float, std::vector<int64_t>{2, 2, 3});
  graph.values.emplace_back(
      "rhs", ptn::ScalarType::Float, std::vector<int64_t>{2, 3, 2});
  graph.values.emplace_back(
      "output", ptn::ScalarType::Float, std::vector<int64_t>{2, 2, 2});
  graph.values[0].role = ptn::ValueRole::UserInput;
  graph.values[1].role = ptn::ValueRole::UserInput;
  graph.input_ids = {0, 1};
  ptn::Node bmm;
  bmm.name = "bmm";
  bmm.target = "torch.ops.aten.bmm.default";
  bmm.inputs = {{"self", ptn::TensorArg{0}}, {"mat2", ptn::TensorArg{1}}};
  bmm.outputs = {{ptn::OutputValueKind::Tensor, 2, {}}};
  graph.nodes.push_back(std::move(bmm));
  finish({2});

  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 1);
  EXPECT_EQ(plan.steps()[0].provider->name(), "XNNPACK");
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  const std::array<float, 12> lhs{1, 2, 3, 4, 5, 6, 1, 0, 2, 0, 1, 3};
  const std::array<float, 12> rhs{1, 2, 3, 4, 5, 6, 2, 0, 0, 3, 4, 5};
  std::copy(lhs.begin(), lhs.end(), static_cast<float*>(buffers[0].data));
  std::copy(rhs.begin(), rhs.end(), static_cast<float*>(buffers[1].data));
  ASSERT_EQ(plan.execute(execution), Error::Ok);
  const auto* result = static_cast<const float*>(buffers[2].data);
  EXPECT_EQ(
      (std::vector<float>(result, result + 8)),
      (std::vector<float>{22, 28, 49, 64, 10, 10, 12, 18}));
}

TEST_F(CPUPlanTest, LastDimensionSoftmaxUsesXNNPACKForDynamicInput) {
  graph.values.emplace_back(
      "input", ptn::ScalarType::Float, std::vector<int64_t>{2, 2, 3});
  graph.values.back().role = ptn::ValueRole::UserInput;
  graph.values.emplace_back(
      "output", ptn::ScalarType::Float, std::vector<int64_t>{2, 2, 3});
  graph.input_ids = {0};
  ptn::Node softmax;
  softmax.name = "softmax";
  softmax.target = "torch.ops.aten._softmax.default";
  softmax.inputs = {
      {"self", ptn::TensorArg{0}},
      {"dim", ptn::IntArg{-1}},
      {"half_to_float", ptn::BoolArg{false}}};
  softmax.outputs = {{ptn::OutputValueKind::Tensor, 1}};
  graph.nodes.push_back(std::move(softmax));
  finish({1});

  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 1);
  EXPECT_EQ(plan.steps()[0].provider->name(), "XNNPACK");
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  const std::array<float, 12> input{
      0, 0, 0, 0, 1, 2, 1000, 1000, 1000, -1000, -999, -998};
  std::copy(input.begin(), input.end(), static_cast<float*>(buffers[0].data));
  ASSERT_EQ(plan.execute(execution), Error::Ok);
  const float denominator = 1 + std::exp(1.0f) + std::exp(2.0f);
  const std::array<float, 12> expected{
      1.0f / 3,
      1.0f / 3,
      1.0f / 3,
      1 / denominator,
      std::exp(1.0f) / denominator,
      std::exp(2.0f) / denominator,
      1.0f / 3,
      1.0f / 3,
      1.0f / 3,
      1 / denominator,
      std::exp(1.0f) / denominator,
      std::exp(2.0f) / denominator};
  const auto* result = static_cast<const float*>(buffers[1].data);
  for (size_t index = 0; index < expected.size(); ++index) {
    EXPECT_NEAR(result[index], expected[index], 1e-5) << index;
  }
}

TEST_F(CPUPlanTest, MixedRegionsRetainSharedPackedWeightsAfterCompilation) {
  for (const auto* name :
       {"input", "weight", "bias", "linear", "gelu", "out"}) {
    graph.values.emplace_back(
        name, ptn::ScalarType::Float, std::vector<int64_t>{1, 3});
  }
  graph.values[0].role = ptn::ValueRole::UserInput;
  graph.values[1] = ptn::Value("weight", ptn::ScalarType::Float, {3, 3});
  graph.values[1].role = ptn::ValueRole::Parameter;
  graph.values[2] = ptn::Value("bias", ptn::ScalarType::Float, {3});
  graph.values[2].role = ptn::ValueRole::ConstantTensor;
  graph.input_ids = {0};
  ptn::Node linear;
  linear.name = "first";
  linear.target = "torch.ops.aten.linear.default";
  linear.inputs = {
      {"input", ptn::TensorArg{0}},
      {"weight", ptn::TensorArg{1}},
      {"bias", ptn::TensorArg{2}}};
  linear.outputs = {{ptn::OutputValueKind::Tensor, 3, {}}};
  graph.nodes.push_back(linear);
  gelu("gelu", 3, 4);
  linear.name = "second";
  linear.inputs[0].arg = ptn::TensorArg{4};
  linear.outputs[0].value_id = 5;
  graph.nodes.push_back(std::move(linear));
  finish({5});
  const std::array<float, 9> weight{1, 0, 0, 0, 2, 0, 0, 0, 3};
  const std::array<float, 3> bias{0.25f, -0.5f, 1};
  for (auto id : {1, 2}) {
    auto buffer =
        allocate_buffer(allocator, tensor_bytes(graph.value(id)).get());
    ASSERT_TRUE(buffer.ok());
    buffers[id] = buffer.get();
    std::memcpy(
        buffer->data,
        id == 1 ? weight.data() : bias.data(),
        id == 1 ? sizeof(weight) : sizeof(bias));
    buffers[id].writable_bytes = 0;
  }
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 3);
  EXPECT_EQ(plan.steps()[0].provider->name(), "XNNPACK");
  EXPECT_EQ(plan.steps()[1].provider->name(), "Reference");
  EXPECT_EQ(plan.steps()[2].provider->name(), "XNNPACK");
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  for (auto id : {1, 2}) {
    ASSERT_TRUE(plan.can_release_constant(id));
    std::memset(buffers[id].data, 0, buffers[id].readable_bytes);
    buffers[id] = {};
  }
  const auto original_input = buffers[0];
  const auto original_output = buffers[5];
  auto replacement_input = allocate_buffer(allocator, 3 * sizeof(float));
  auto replacement_output = allocate_buffer(allocator, 3 * sizeof(float));
  ASSERT_TRUE(replacement_input.ok());
  ASSERT_TRUE(replacement_output.ok());
  for (int run = 0; run < 3; ++run) {
    buffers[0] = run == 1 ? replacement_input.get() : original_input;
    buffers[5] = run == 1 ? replacement_output.get() : original_output;
    const std::array<float, 3> input{
        float(run), float(run) - 1, float(run) - 2};
    std::copy(input.begin(), input.end(), static_cast<float*>(buffers[0].data));
    ASSERT_EQ(plan.execute(execution), Error::Ok);
    const auto* output = static_cast<const float*>(buffers[5].data);
    for (size_t index = 0; index < 3; ++index) {
      const float scale = weight[index * 3 + index];
      EXPECT_NEAR(
          output[index],
          scale * gelu(scale * input[index] + bias[index]) + bias[index],
          1e-5);
    }
  }
}

TEST_F(CPUPlanTest, RetainsConstantsWithRuntimeConsumersOrGraphOutputs) {
  for (const std::string use : {"add", "gelu", "output"}) {
    SCOPED_TRACE(use);
    graph = {};
    buffers.clear();
    for (const auto* name : {"input", "weight", "bias", "linear", "out"}) {
      graph.values.emplace_back(
          name, ptn::ScalarType::Float, std::vector<int64_t>{1, 3});
    }
    graph.values[0].role = ptn::ValueRole::UserInput;
    graph.values[1] = ptn::Value("weight", ptn::ScalarType::Float, {3, 3});
    graph.values[1].role = ptn::ValueRole::Parameter;
    graph.values[2] = ptn::Value("bias", ptn::ScalarType::Float, {3});
    graph.values[2].role = ptn::ValueRole::ConstantTensor;
    graph.input_ids = {0};
    ptn::Node linear;
    linear.name = "linear";
    linear.target = "torch.ops.aten.linear.default";
    linear.inputs = {
        {"input", ptn::TensorArg{0}},
        {"weight", ptn::TensorArg{1}},
        {"bias", ptn::TensorArg{2}}};
    linear.outputs = {{ptn::OutputValueKind::Tensor, 3}};
    graph.nodes.push_back(std::move(linear));
    if (use == "add") {
      add("out", 3, 2, 4);
      finish({4});
    } else if (use == "gelu") {
      graph.values[4] = ptn::Value("out", ptn::ScalarType::Float, {3});
      gelu("out", 2, 4);
      finish({3, 4});
    } else {
      finish({3, 1, 2});
    }
    for (auto id : {1, 2}) {
      auto constant =
          allocate_buffer(allocator, tensor_bytes(graph.value(id)).get());
      ASSERT_TRUE(constant.ok());
      buffers[id] = constant.get();
      std::fill_n(
          static_cast<float*>(buffers[id].data),
          id == 1 ? 9 : 3,
          id == 1 ? 2.0f : 3.0f);
    }
    CPUPlan plan(graph, buffers, configuration, execution);
    ASSERT_EQ(plan.select(), Error::Ok);
    ASSERT_EQ(plan.prepare(allocator), Error::Ok);
    EXPECT_EQ(plan.steps().size(), use == "gelu" ? 2 : 1);
    EXPECT_FALSE(plan.can_release_constant(2));
    EXPECT_EQ(plan.can_release_constant(1), use != "output");
    if (plan.can_release_constant(1)) {
      std::memset(buffers[1].data, 0, buffers[1].readable_bytes);
      buffers[1] = {};
    }
    for (float input : {1.0f, -1.0f}) {
      std::fill_n(static_cast<float*>(buffers[0].data), 3, input);
      ASSERT_EQ(plan.execute(execution), Error::Ok);
      const auto* result =
          static_cast<const float*>(buffers[use == "add" ? 4 : 3].data);
      for (size_t index = 0; index < 3; ++index) {
        EXPECT_FLOAT_EQ(result[index], input * 6 + (use == "add" ? 6 : 3));
        if (use == "gelu") {
          EXPECT_NEAR(
              static_cast<const float*>(buffers[4].data)[index], gelu(3), 1e-5);
        }
      }
    }
    buffers[2].readable_bytes = 0;
    if (use != "output") {
      EXPECT_EQ(plan.execute(execution), Error::InvalidArgument);
    }
  }
}

TEST_F(CPUPlanTest, TracesEveryStepAndXNNPACKOperatorOnEachExecution) {
#ifndef ET_EVENT_TRACER_ENABLED
  GTEST_SKIP() << "Requires -c executorch.event_tracer_enabled=true";
#endif
  sum_gelu_out();
  etdump::ETDumpGen tracer;
  execution.event_tracer = &tracer;
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  for (int run = 0; run < 2; ++run) {
    tracer.create_event_block("forward");
    ASSERT_EQ(plan.execute(execution), Error::Ok);
  }

  const auto runs = read_trace(tracer);
  ASSERT_EQ(runs.size(), 2);
  const auto& names = runs[0].delegates;
  EXPECT_EQ(
      runs[0].kernels, (std::vector<std::string>{"native_call_gelu.out"}));
  ASSERT_EQ(names.size(), 5);
  EXPECT_EQ(names[0], "XNNPACK/subgraph:sum");
  EXPECT_EQ(names[2], "Reference/registry:gelu");
  EXPECT_EQ(names[3], "XNNPACK/subgraph:out");
  const auto suffix = names[1].rfind(" #1");
  ASSERT_EQ(suffix, names[1].size() - 3) << names[1];
  EXPECT_EQ(names[4], names[1].substr(0, suffix) + " #2");
#ifdef ENABLE_CPU_XNNPACK_OPERATOR_SHAPES
  const std::string add_shapes = R"({"inputs":[[11],[11]],"outputs":[[11]]})";
#else
  const std::string add_shapes;
#endif
  EXPECT_EQ(runs[0].metadata[1], add_shapes);
  EXPECT_EQ(runs[0].metadata[4], add_shapes);
  EXPECT_EQ(runs[1].delegates, names);
  EXPECT_EQ(runs[1].metadata, runs[0].metadata);
}

TEST_F(CPUPlanTest, MethodOnlyProfilingTracesStepsWithoutXNNPACKOperators) {
#ifndef ET_EVENT_TRACER_ENABLED
  GTEST_SKIP() << "Requires -c executorch.event_tracer_enabled=true";
#endif
  sum_gelu_out();
  etdump::ETDumpGen tracer;
  tracer.set_event_tracer_profiling_level(
      EventTracerProfilingLevel::kProfileMethodOnly);
  execution.event_tracer = &tracer;
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  tracer.create_event_block("forward");
  ASSERT_EQ(plan.execute(execution), Error::Ok);

  const auto runs = read_trace(tracer);
  ASSERT_EQ(runs.size(), 1);
  EXPECT_EQ(
      runs[0].delegates,
      (std::vector<std::string>{
          "XNNPACK/subgraph:sum",
          "Reference/registry:gelu",
          "XNNPACK/subgraph:out"}));
  EXPECT_TRUE(runs[0].kernels.empty());
}

TEST_F(CPUPlanTest, XNNPACKRunSubmitsTraceLeftOpenByPreviousRun) {
#ifndef ET_EVENT_TRACER_ENABLED
  GTEST_SKIP() << "Requires -c executorch.event_tracer_enabled=true";
#endif
  value("x", true);
  value("y", true);
  value("sum");
  add("sum", 0, 1, 2);
  finish({2});
  etdump::ETDumpGen tracer;
  execution.event_tracer = &tracer;
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  tracer.create_event_block("forward");
  ASSERT_EQ(plan.execute(execution), Error::Ok);
  auto& executable = *plan.steps()[0].executable;
  ASSERT_EQ(executable.run(execution), Error::Ok);
  ASSERT_EQ(executable.run(execution), Error::Ok);
  executable.submit_trace();

  const auto runs = read_trace(tracer);
  ASSERT_EQ(runs.size(), 1);
  const auto& names = runs[0].delegates;
  ASSERT_EQ(names.size(), 4);
  EXPECT_EQ(names[0], "XNNPACK/subgraph:sum");
  EXPECT_EQ(names[2], names[1]);
  EXPECT_EQ(names[3], names[1]);
}

TEST_F(CPUPlanTest, StepTraceNameCountsTheRegionsRemainingNodes) {
#ifndef ET_EVENT_TRACER_ENABLED
  GTEST_SKIP() << "Requires -c executorch.event_tracer_enabled=true";
#endif
  value("x", true);
  value("y", true);
  value("sum");
  value("out");
  add("sum", 0, 1, 2);
  add("out", 2, 1, 3);
  finish({3});
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 1);
  EXPECT_EQ(plan.steps()[0].trace_name, "XNNPACK/subgraph:sum+1");
  EXPECT_NE(
      plan.describe(0).find("\"trace_name\":\"XNNPACK/subgraph:sum+1\""),
      std::string::npos);
}

TEST_F(XNNLayoutTest, TracesEachXNNPACKOperatorWithItsOwnShapes) {
#ifndef ET_EVENT_TRACER_ENABLED
  GTEST_SKIP() << "Requires -c executorch.event_tracer_enabled=true";
#endif
  const auto x = tensor({2, 3}, ptn::ValueRole::UserInput);
  const auto y = tensor({1, 3}, ptn::ValueRole::UserInput);
  const auto sum = binary("torch.ops.aten.add.Tensor", x, y, {2, 3});
  // XNNPACK merges the reshapes into one operator, so events follow XNNPACK's
  // operators rather than the region's nodes.
  const auto flat = operation(
      "torch.ops.aten.view_copy.default",
      {ptn::TensorArg{sum}, ptn::IntListArg{{6}, {}}},
      {6});
  const auto tall = operation(
      "torch.ops.aten.view_copy.default",
      {ptn::TensorArg{flat}, ptn::IntListArg{{3, 2}, {}}},
      {3, 2});
  const auto out = operation(
      "torch.ops.aten.permute_copy.default",
      {ptn::TensorArg{tall}, ptn::IntListArg{{1, 0}, {}}},
      {2, 3});
  finish({out});
  etdump::ETDumpGen tracer;
  execution.event_tracer = &tracer;
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 1);
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  tracer.create_event_block("forward");
  ASSERT_EQ(plan.execute(execution), Error::Ok);

  const auto runs = read_trace(tracer);
  ASSERT_EQ(runs.size(), 1);
  const auto& names = runs[0].delegates;
  ASSERT_EQ(names.size(), 4);
  EXPECT_EQ(names[0], "XNNPACK/subgraph:layout_0+3");
  EXPECT_EQ(names[1].rfind("Add", 0), 0) << names[1];
  EXPECT_EQ(names[2].rfind("Static Reshape", 0), 0) << names[2];
  EXPECT_EQ(names[3].rfind("Transpose", 0), 0) << names[3];
#ifdef ENABLE_CPU_XNNPACK_OPERATOR_SHAPES
  const std::vector<std::string> metadata{
      "",
      R"({"inputs":[[2,3],[1,3]],"outputs":[[2,3]]})",
      R"({"inputs":[[2,3]],"outputs":[[3,2]]})",
      R"({"inputs":[[3,2]],"outputs":[[2,3]]})"};
#else
  const std::vector<std::string> metadata(4);
#endif
  EXPECT_EQ(runs[0].metadata, metadata);
}

TEST_F(
    CPUPlanTest,
    DisconnectedBranchesRemainSeparateAndRejectNonTopologicalSchedule) {
  value("x", true);
  value("y", true);
  value("a");
  value("b");
  value("out");
  add("a", 0, 1, 2);
  add("b", 0, 1, 3);
  add("out", 2, 3, 4);
  finish({4});
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 2);
  EXPECT_EQ(plan.steps()[0].region.nodes, (std::vector<KernelId>{0}));
  EXPECT_EQ(plan.steps()[1].region.nodes, (std::vector<KernelId>{1, 2}));
  graph.schedule = {2, 0, 1};
  CPUPlan invalid(graph, buffers, configuration, execution);
  EXPECT_EQ(invalid.select(), Error::InvalidProgram);
}

TEST_F(CPUPlanTest, PreferenceForceAndExecutionSignatureAreChecked) {
  value("x", true);
  value("y", true);
  value("out");
  add("out", 0, 1, 2);
  finish({2});
  configuration.preferences = {{"Reference", ""}};
  configuration.force = true;
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  EXPECT_EQ(plan.steps()[0].provider->name(), "Reference");
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  auto changed = execution;
  changed.threads = 2;
  EXPECT_EQ(plan.execute(changed), Error::NotSupported);
  configuration.preferences = {{"unlinked", ""}};
  CPUPlan missing(graph, buffers, configuration, execution);
  EXPECT_EQ(missing.select(), Error::InvalidArgument);
  configuration.preferences = {{"XNNPACK", ""}};
  graph.nodes[0].inputs[2].arg = ptn::IntArg{2};
  CPUPlan unmatched(graph, buffers, configuration, execution);
  EXPECT_EQ(unmatched.select(), Error::NotSupported);
}

class SelectionImplementation final : public KernelImplementation {
 public:
  SelectionImplementation(const char* name, const char* target, int priority)
      : name_(name), target_(target), priority_(priority) {}
  std::string_view name() const override {
    return name_;
  }
  int priority() const override {
    return priority_;
  }
  Support supports(
      const Kernel& kernel,
      const ptn::Graph&,
      const ExecutionContext&) const override {
    return {
        target_.empty() || kernel.target == target_, "test selection route"};
  }
  Result<std::unique_ptr<Executable>> compile(
      const KernelRegion&,
      PreparationContext&) override {
    return Error::NotSupported;
  }

 private:
  std::string_view name_;
  std::string_view target_;
  int priority_;
};

class SelectionProvider final : public KernelProvider {
 public:
  std::string_view name() const override {
    return "selection_test";
  }
  std::vector<KernelImplementation*> implementations() override {
    return {&general_, &add_};
  }

 private:
  SelectionImplementation general_{"general", "", 1000};
  SelectionImplementation add_{"add", "torch.ops.aten.add.Tensor", -1000};
};

std::unique_ptr<KernelProvider> create_selection_provider() {
  return std::make_unique<SelectionProvider>();
}

class TiedProvider final : public KernelProvider {
 public:
  std::string_view name() const override {
    return "tied_test";
  }
  std::vector<KernelImplementation*> implementations() override {
    return {&first_, &second_};
  }

 private:
  SelectionImplementation first_{"first", "", 5};
  SelectionImplementation second_{"second", "", 5};
};

std::unique_ptr<KernelProvider> create_tied_provider() {
  return std::make_unique<TiedProvider>();
}

TEST_F(CPUPlanTest, EqualEligibleCandidatesRequireAPreference) {
  value("x", true);
  value("out");
  gelu("out", 0, 1);
  finish({1});
  const std::array<ProviderFactory, 1> providers{create_tied_provider};
  configuration.providers = {providers.data(), providers.size()};
  CPUPlan tied(graph, buffers, configuration, execution);
  EXPECT_EQ(tied.select(), Error::InvalidArgument);
  configuration.preferences = {{"tied_test", "second"}};
  CPUPlan preferred(graph, buffers, configuration, execution);
  ASSERT_EQ(preferred.select(), Error::Ok);
  EXPECT_EQ(preferred.steps()[0].implementation->name(), "second");
}

TEST_F(CPUPlanTest, SpecificImplementationsPrecedeAProviderWideFallback) {
  value("x", true);
  value("y", true);
  for (const auto* name : {"sum", "exact", "approximate"}) {
    value(name);
  }
  add("sum", 0, 1, 2);
  gelu("exact", 2, 3);
  graph.nodes.back().inputs[1].arg = ptn::StringArg{"none"};
  gelu("approximate", 3, 4);
  finish({4});
  const std::array<ProviderFactory, 3> providers{
      create_selection_provider,
      create_xnnpack_provider,
      create_reference_provider};
  configuration.providers = {providers.data(), providers.size()};
  configuration.preferences = {
      {"selection_test", "add"}, {"XNNPACK", "subgraph"}, {"Reference", ""}};
  configuration.force = true;
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 3);
  EXPECT_EQ(plan.steps()[0].implementation->name(), "add");
  EXPECT_EQ(plan.steps()[1].provider->name(), "XNNPACK");
  EXPECT_EQ(plan.steps()[2].provider->name(), "Reference");
}

TEST_F(CPUPlanTest, UnbindableReferenceNodesFallBackDuringSelection) {
  value("x", true);
  value("out");
  add("out", 0, 0, 1);
  finish({1});
  const std::array<ProviderFactory, 2> providers{
      create_reference_provider, create_selection_provider};
  configuration.providers = {providers.data(), providers.size()};
  configuration.preferences = {{"Reference", ""}};
  CPUPlan supported(graph, buffers, configuration, execution);
  ASSERT_EQ(supported.select(), Error::Ok);
  ASSERT_EQ(supported.steps().size(), 1);
  EXPECT_EQ(supported.steps()[0].provider->name(), "Reference");

  auto& node = graph.nodes[0];
  node.inputs[2].arg = ptn::FloatArg{1.0, 0};
  CPUPlan dynamic_argument(graph, buffers, configuration, execution);
  ASSERT_EQ(dynamic_argument.select(), Error::Ok);
  ASSERT_EQ(dynamic_argument.steps().size(), 1);
  EXPECT_EQ(dynamic_argument.steps()[0].provider->name(), "selection_test");

  graph.values[1] = ptn::Value("out", ptn::ScalarType::Float, {5});
  node.target = "torch.ops.aten.split_with_sizes_copy.default";
  node.inputs = {
      {"self", ptn::TensorArg{0}},
      {"split_sizes", ptn::IntListArg{{5, 6}, {}}},
      {"dim", ptn::IntArg{0}}};
  node.outputs = {
      {ptn::OutputValueKind::TensorList, ptn::kInvalid, {1, ptn::kInvalid}}};
  graph.rebuild_def_use();
  CPUPlan sparse_outputs(graph, buffers, configuration, execution);
  ASSERT_EQ(sparse_outputs.select(), Error::Ok);
  ASSERT_EQ(sparse_outputs.steps().size(), 1);
  EXPECT_EQ(sparse_outputs.steps()[0].provider->name(), "selection_test");
}

TEST_F(CPUPlanTest, FirstMatchingPreferenceWinsBeforeNumericPriority) {
  value("x", true);
  value("y", true);
  value("out");
  add("out", 0, 1, 2);
  finish({2});
  const std::array<ProviderFactory, 2> providers{
      create_selection_provider, create_reference_provider};
  configuration.providers = {providers.data(), providers.size()};
  configuration.preferences = {{"Reference", ""}, {"selection_test", "add"}};
  CPUPlan reference_first(graph, buffers, configuration, execution);
  ASSERT_EQ(reference_first.select(), Error::Ok);
  EXPECT_EQ(reference_first.steps()[0].provider->name(), "Reference");
  configuration.preferences = {{"selection_test", "add"}, {"Reference", ""}};
  CPUPlan specific_first(graph, buffers, configuration, execution);
  ASSERT_EQ(specific_first.select(), Error::Ok);
  EXPECT_EQ(specific_first.steps()[0].implementation->name(), "add");
  configuration.preferences = {
      {"selection_test", ""}, {"selection_test", "add"}};
  CPUPlan wildcard_first(graph, buffers, configuration, execution);
  ASSERT_EQ(wildcard_first.select(), Error::Ok);
  EXPECT_EQ(wildcard_first.steps()[0].implementation->name(), "general");
  configuration.preferences = {
      {"selection_test", "add"}, {"selection_test", ""}};
  CPUPlan wildcard_last(graph, buffers, configuration, execution);
  ASSERT_EQ(wildcard_last.select(), Error::Ok);
  EXPECT_EQ(wildcard_last.steps()[0].implementation->name(), "add");
}

TEST_F(CPUPlanTest, UnmatchedPreferencesFallBackAndInvalidNamesAreRejected) {
  value("x", true);
  value("out");
  gelu("out", 0, 1);
  finish({1});
  const std::array<ProviderFactory, 2> providers{
      create_selection_provider, create_reference_provider};
  configuration.providers = {providers.data(), providers.size()};
  configuration.preferences = {{"selection_test", "add"}};
  CPUPlan fallback(graph, buffers, configuration, execution);
  ASSERT_EQ(fallback.select(), Error::Ok);
  EXPECT_EQ(fallback.steps()[0].implementation->name(), "general");
  configuration.force = true;
  CPUPlan forced(graph, buffers, configuration, execution);
  EXPECT_EQ(forced.select(), Error::NotSupported);
  configuration.preferences.push_back({"Reference", ""});
  CPUPlan later_match(graph, buffers, configuration, execution);
  ASSERT_EQ(later_match.select(), Error::Ok);
  EXPECT_EQ(later_match.steps()[0].provider->name(), "Reference");
  configuration.preferences.push_back({"selection_test", "missing"});
  CPUPlan unknown(graph, buffers, configuration, execution);
  EXPECT_EQ(unknown.select(), Error::InvalidArgument);
  configuration.preferences = {{"", "add"}};
  CPUPlan empty_provider(graph, buffers, configuration, execution);
  EXPECT_EQ(empty_provider.select(), Error::InvalidArgument);
  configuration.preferences.clear();
  CPUPlan empty_forced(graph, buffers, configuration, execution);
  EXPECT_EQ(empty_forced.select(), Error::InvalidArgument);
}

TEST_F(CPUPlanTest, IndexedLoadPreferencesReplaceDefaultsAndOwnTheirStrings) {
  value("x", true);
  value("y", true);
  value("out");
  add("out", 0, 1, 2);
  finish({2});
  configuration.preferences = {{"XNNPACK", ""}};
  BackendOptions<5> options;
  ASSERT_EQ(options.set_option("preference_count", 2), Error::Ok);
  ASSERT_EQ(options.set_option("preferred_provider_0", "Reference"), Error::Ok);
  ASSERT_EQ(options.set_option("preferred_provider_1", "XNNPACK"), Error::Ok);
  ASSERT_EQ(
      options.set_option("preferred_implementation_1", "subgraph"), Error::Ok);
  ASSERT_EQ(options.set_option("force", true), Error::Ok);
  auto context = context_for(options);
  ASSERT_EQ(configuration.apply_options(context), Error::Ok);
  ASSERT_EQ(options.set_option("preferred_provider_0", "unlinked"), Error::Ok);
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  EXPECT_EQ(plan.steps()[0].provider->name(), "Reference");
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  std::fill_n(static_cast<float*>(buffers[0].data), 11, 1);
  std::fill_n(static_cast<float*>(buffers[1].data), 11, 2);
  ASSERT_EQ(plan.execute(execution), Error::Ok);
  EXPECT_FLOAT_EQ(static_cast<float*>(buffers[2].data)[0], 3);
  BackendOptions<2> clear;
  ASSERT_EQ(clear.set_option("preference_count", 0), Error::Ok);
  ASSERT_EQ(clear.set_option("force", false), Error::Ok);
  auto clear_context = context_for(clear);
  ASSERT_EQ(configuration.apply_options(clear_context), Error::Ok);
  CPUPlan baseline(graph, buffers, configuration, execution);
  ASSERT_EQ(baseline.select(), Error::Ok);
  EXPECT_EQ(baseline.steps()[0].provider->name(), "XNNPACK");
}

TEST_F(CPUPlanTest, SinglePairLoadOptionsRemainAShorthand) {
  value("x", true);
  value("y", true);
  value("out");
  add("out", 0, 1, 2);
  finish({2});
  configuration.preferences = {{"XNNPACK", ""}, {"Reference", ""}};
  BackendInitContext absent(&allocator);
  ASSERT_EQ(configuration.apply_options(absent), Error::Ok);
  CPUPlan defaults(graph, buffers, configuration, execution);
  ASSERT_EQ(defaults.select(), Error::Ok);
  EXPECT_EQ(defaults.steps()[0].provider->name(), "XNNPACK");
  BackendOptions<1> options;
  ASSERT_EQ(options.set_option("preferred_provider", "Reference"), Error::Ok);
  auto context = context_for(options);
  ASSERT_EQ(configuration.apply_options(context), Error::Ok);
  CPUPlan loaded(graph, buffers, configuration, execution);
  ASSERT_EQ(loaded.select(), Error::Ok);
  EXPECT_EQ(loaded.steps()[0].provider->name(), "Reference");
  ASSERT_EQ(configuration.preferences.size(), 1);
}

TEST_F(CPUPlanTest, LoadPreferencesRejectMalformedListsAndMixedForms) {
  BackendOptions<4> options;
  ASSERT_EQ(options.set_option("preference_count", "1"), Error::Ok);
  auto context = context_for(options);
  EXPECT_EQ(configuration.apply_options(context), Error::InvalidArgument);
  ASSERT_EQ(options.set_option("preference_count", -1), Error::Ok);
  EXPECT_EQ(configuration.apply_options(context), Error::InvalidArgument);
  ASSERT_EQ(options.set_option("preference_count", 1), Error::Ok);
  EXPECT_EQ(configuration.apply_options(context), Error::InvalidArgument);
  ASSERT_EQ(options.set_option("preferred_provider_0", ""), Error::Ok);
  context = context_for(options);
  EXPECT_EQ(configuration.apply_options(context), Error::InvalidArgument);
  ASSERT_EQ(options.set_option("preferred_provider_0", "Reference"), Error::Ok);
  ASSERT_EQ(options.set_option("preferred_implementation_0", true), Error::Ok);
  context = context_for(options);
  EXPECT_EQ(configuration.apply_options(context), Error::InvalidArgument);
  ASSERT_EQ(options.set_option("preferred_implementation_0", ""), Error::Ok);
  ASSERT_EQ(options.set_option("preferred_provider", "XNNPACK"), Error::Ok);
  context = context_for(options);
  EXPECT_EQ(configuration.apply_options(context), Error::InvalidArgument);
}

struct ProbeState {
  int enumerations = 0;
  int compiled = 0;
  int destroyed = 0;
  bool fail_second = false;
  std::vector<void*> scratch;
};

class ProbeExecutable final : public Executable {
 public:
  explicit ProbeExecutable(std::shared_ptr<ProbeState> state)
      : state_(std::move(state)) {}
  ~ProbeExecutable() override {
    ++state_->destroyed;
  }
  Error reshape() override {
    return Error::Ok;
  }
  Error bind(const Buffer& scratch) override {
    state_->scratch.push_back(scratch.data);
    return scratch.accepts({640, 512, 128}) ? Error::Ok
                                            : Error::InvalidArgument;
  }
  Error run(const ExecutionContext&) override {
    return Error::Ok;
  }

 private:
  std::shared_ptr<ProbeState> state_;
};

class ProbeProvider final : public KernelProvider, public KernelImplementation {
 public:
  std::string_view name() const override {
    return "probe";
  }
  std::vector<KernelImplementation*> implementations() override {
    ++state_->enumerations;
    return {this};
  }
  int priority() const override {
    return 100;
  }
  Support supports(const Kernel&, const ptn::Graph&, const ExecutionContext&)
      const override {
    return {true, "test route"};
  }
  Result<StorageRequirements> requirements(
      const KernelRegion& region,
      const ptn::Graph& graph,
      const ExecutionContext& execution) const override {
    auto storage = KernelImplementation::requirements(region, graph, execution);
    if (!storage.ok()) {
      return storage.error();
    }
    for (auto& value : storage->values) {
      value.buffer.alignment = 128;
      value.buffer.readable_bytes += 128;
    }
    storage->scratch = {640, 512, 128};
    return storage;
  }
  Result<std::unique_ptr<Executable>> compile(
      const KernelRegion&,
      PreparationContext&) override {
    ++state_->compiled;
    if (state_->fail_second && state_->compiled == 2) {
      return Error::MemoryAllocationFailed;
    }
    return std::unique_ptr<Executable>(new ProbeExecutable(state_));
  }
  std::shared_ptr<ProbeState> state() const {
    return state_;
  }

 private:
  std::shared_ptr<ProbeState> state_ = std::make_shared<ProbeState>();
};
std::unique_ptr<KernelProvider> create_probe() {
  return std::make_unique<ProbeProvider>();
}

TEST_F(CPUPlanTest, DeclaredStoragePrecedesCompilationAndScratchIsShared) {
  value("x", true);
  value("y", true);
  value("a");
  value("b");
  add("a", 0, 1, 2);
  add("b", 2, 1, 3);
  finish({3});
  const ProviderFactory factory = create_probe;
  CPUPlan plan(graph, buffers, {{&factory, 1}, {}, false}, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  const auto probe =
      static_cast<ProbeProvider*>(plan.steps().at(0).provider)->state();
  EXPECT_EQ(probe->enumerations, 1);
  EXPECT_EQ(probe->compiled, 0);
  ASSERT_EQ(plan.prepare(allocator), Error::Ok);
  EXPECT_EQ(plan.scratch_bytes(), 640);
  for (const auto& buffer : buffers) {
    EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer.data) % 128, 0);
    EXPECT_GE(buffer.readable_bytes, 44 + 64 + 128);
  }
  ASSERT_EQ(plan.execute(execution), Error::Ok);
  ASSERT_EQ(probe->scratch.size(), 2);
  EXPECT_EQ(probe->scratch[0], probe->scratch[1]);
}

TEST_F(CPUPlanTest, PreparationFailureCleansUpAndCannotExecute) {
  std::shared_ptr<ProbeState> probe;
  value("x", true);
  value("y", true);
  value("a");
  value("b");
  add("a", 0, 1, 2);
  add("b", 2, 1, 3);
  finish({3});
  const ProviderFactory factory = create_probe;
  {
    CPUPlan plan(graph, buffers, {{&factory, 1}, {}, false}, execution);
    ASSERT_EQ(plan.select(), Error::Ok);
    probe = static_cast<ProbeProvider*>(plan.steps().at(0).provider)->state();
    probe->fail_second = true;
    EXPECT_EQ(plan.prepare(allocator), Error::MemoryAllocationFailed);
    EXPECT_EQ(plan.execute(execution), Error::InvalidState);
  }
  EXPECT_EQ(probe->destroyed, 1);
  buffers.assign(graph.values.size(), {});
  CPUPlan plan(graph, buffers, {{&factory, 1}, {}, false}, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  probe = static_cast<ProbeProvider*>(plan.steps().at(0).provider)->state();
  MemoryAllocator empty(0, nullptr);
  EXPECT_EQ(plan.prepare(empty), Error::MemoryAllocationFailed);
  EXPECT_EQ(probe->compiled, 0);
  graph.values[1].role = ptn::ValueRole::Parameter;
  buffers[1] = {storage.data(), 44 + kReadableTail, 0, 128};
  CPUPlan short_constant(graph, buffers, {{&factory, 1}, {}, false}, execution);
  ASSERT_EQ(short_constant.select(), Error::Ok);
  probe = static_cast<ProbeProvider*>(short_constant.steps().at(0).provider)
              ->state();
  EXPECT_EQ(short_constant.prepare(allocator), Error::InvalidArgument);
  EXPECT_EQ(probe->compiled, 0);
}

TEST_F(CPUPlanTest, TensorListOutputsPlanAgainstReferenceRegistry) {
  value("x", true);
  value("first");
  value("second");
  ptn::Node split;
  split.name = "split";
  split.target = "torch.ops.aten.split_with_sizes_copy.default";
  split.inputs = {
      {"self", ptn::TensorArg{0}},
      {"split_sizes", ptn::IntListArg{{5, 6}, {}}},
      {"dim", ptn::IntArg{0}}};
  split.outputs = {{ptn::OutputValueKind::TensorList, ptn::kInvalid, {1, 2}}};
  graph.nodes.push_back(std::move(split));
  finish({1, 2});
  CPUPlan plan(graph, buffers, configuration, execution);
  ASSERT_EQ(plan.select(), Error::Ok);
  ASSERT_EQ(plan.steps().size(), 1);
  EXPECT_EQ(plan.steps()[0].provider->name(), "Reference");
  EXPECT_EQ(plan.steps()[0].implementation->name(), "registry");
}
// cppcheck-suppress-end syntaxError
} // namespace
} // namespace executorch::backends::cpu

// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/test/runtime/vulkan/VulkanTestProgram.h>

#include <array>
#include <cmath>

#include <gtest/gtest.h>

#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>
#include <executorch/backends/vulkan/runtime/vk_api/Runtime.h>

namespace ptn::vulkan_test {
namespace {

std::vector<CallProgram::Arg> rope_args(
    CallProgram& p,
    const char* input,
    const char* positions,
    bool interleaved = false,
    double scale = 1.0) {
  return {
      p.tensor_arg("input", input),
      p.tensor_arg("position_ids", positions),
      p.tensor_arg("inv_freq", "freq"),
      p.bool_arg("interleaved", interleaved),
      p.float_arg("attention_scale", scale)};
}

// cppcheck-suppress-begin syntaxError
TEST(VulkanEngineTest, StandaloneRopeRotatesPrefixAtSuppliedPositions) {
  const std::vector<int64_t> shape = {2, 2, 3, 5};
  const std::vector<float> frequencies = {1.0f, 0.25f};
  const float scale = 0.75f;
  for (const bool interleaved : {false, true}) {
    for (const int64_t position_batches : {1, 2}) {
      SCOPED_TRACE(interleaved);
      SCOPED_TRACE(position_batches);
      CallProgram p;
      p.input("x", shape);
      p.input("pos", {position_batches, 3}, fbs::ScalarType::LONG);
      p.constant("freq", {2});
      for (const auto& [name, input] :
           {std::pair{"rope", "x"}, std::pair{"second", "rope"}}) {
        p.call(
            name,
            "torch.ops.native.rope.default",
            shape,
            rope_args(p, input, "pos", interleaved, scale));
      }
      auto compiled = compile_program(
          p.finish({"rope", "second"}),
          stored_floats({{"freq", {2}, frequencies}}));
      std::vector<float> x(60);
      for (int i = 0; i < 60; ++i) {
        x[i] = (i - 30) / 64.0f;
      }
      const std::vector<int64_t> pos = {5, 0, 3, 1, 8, 2};
      compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
      compiled.executable->set_input(
          1, pos.data(), position_batches * 3, ScalarType::Long);
      compiled.executable->execute();
      std::vector<float> out(x.size());
      for (int rotations : {1, 2}) {
        compiled.executable->get_output(
            rotations - 1, out.data(), out.size(), ScalarType::Float);
        const float gain = rotations == 1 ? scale : scale * scale;
        for (int row = 0; row < 12; ++row) {
          const int start = row * 5;
          const auto position =
              pos[(position_batches == 1 ? 0 : row / 6 * 3) + row % 3];
          for (int f = 0; f < 2; ++f) {
            const int a = start + (interleaved ? 2 * f : f);
            const int b = a + (interleaved ? 1 : 2);
            const float phase = rotations * position * frequencies[f];
            const float c = std::cos(phase) * gain;
            const float sn = std::sin(phase) * gain;
            EXPECT_NEAR(out[a], x[a] * c - x[b] * sn, 1e-3);
            EXPECT_NEAR(out[b], x[b] * c + x[a] * sn, 1e-3);
          }
          EXPECT_EQ(out[start + 4], x[start + 4]);
        }
      }
    }
  }
}

TEST(VulkanEngineTest, StandaloneRopeStridedBuffersAndRuntimeFrequencies) {
  using namespace vkcompute;
  ComputeGraph graph(GraphConfig{});
  const auto input = graph.add_input_tensor(
      {24}, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  const auto output = graph.add_tensor(
      {24}, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  const std::vector<int64_t> shape = {1, 2, 3, 4};
  const auto x = graph.add_tensor_view(input.value, shape, {0, 2, 3, 1});
  const auto out = graph.add_tensor_view(output, shape, {0, 3, 1, 2});
  const auto pos = graph.add_input_tensor({1, 3}, vkapi::kInt, utils::kBuffer);
  const auto freq =
      graph.add_input_tensor({2}, vkapi::kFloat, utils::kTexture3D);
  VK_GET_OP_FN("native.rope.default")
  (graph,
   {x,
    pos.value,
    freq.value,
    graph.add_scalar(false),
    graph.add_scalar(1.0),
    out});
  const auto staging = graph.set_output_tensor(output);
  graph.prepare();
  graph.prepack();

  std::array<float, 24> values{};
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i + 1) / 32.0f;
  }
  const std::array<int32_t, 3> positions = {2, 0, 5};
  graph.maybe_cast_and_copy_into_staging(
      input.staging, values.data(), values.size(), vkapi::kFloat);
  graph.maybe_cast_and_copy_into_staging(
      pos.staging, positions.data(), positions.size(), vkapi::kInt);
  for (const std::array<float, 2>& frequencies :
       {std::array<float, 2>{1.0f, 0.25f}, {0.5f, 0.75f}}) {
    graph.maybe_cast_and_copy_into_staging(
        freq.staging, frequencies.data(), frequencies.size(), vkapi::kFloat);
    graph.execute();
    std::array<float, 24> result{};
    graph.maybe_cast_and_copy_from_staging(
        staging, result.data(), result.size(), vkapi::kFloat);
    for (int h = 0; h < 2; ++h) {
      for (int s = 0; s < 3; ++s) {
        for (int f = 0; f < 2; ++f) {
          const float phase = positions[s] * frequencies[f];
          // Input is [S, D, H] and output is [D, H, S] in physical memory.
          const float a = values[(s * 4 + f) * 2 + h];
          const float b = values[(s * 4 + f + 2) * 2 + h];
          EXPECT_NEAR(
              result[(f * 2 + h) * 3 + s],
              a * std::cos(phase) - b * std::sin(phase),
              1e-3f);
          EXPECT_NEAR(
              result[((f + 2) * 2 + h) * 3 + s],
              b * std::cos(phase) + a * std::sin(phase),
              1e-3f);
        }
      }
    }
  }
}

TEST(VulkanEngineTest, StandaloneRopeRotatesLargePhases) {
  const std::vector<int64_t> positions = {1000, 4097, 60000, 250000};
  const std::vector<float> frequencies = {1.0f, 0.3f};
  const int64_t seq = static_cast<int64_t>(positions.size());
  const std::vector<int64_t> shape = {1, 1, seq, 4};
  for (const auto dtype : {fbs::ScalarType::FLOAT, fbs::ScalarType::HALF}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    CallProgram p;
    p.input("x", shape, dtype);
    p.input("pos", {1, seq}, fbs::ScalarType::LONG);
    p.constant("freq", {2});
    p.call(
        "rope",
        "torch.ops.native.rope.default",
        shape,
        rope_args(p, "x", "pos"),
        /*alias_of=*/nullptr,
        /*dim_order=*/{},
        dtype);
    auto compiled = compile_program(
        p.finish({"rope"}), stored_floats({{"freq", {2}, frequencies}}));
    std::vector<float> x(seq * 4);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = 0.25f * static_cast<float>(i % 9) - 1.0f;
    }
    compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
    compiled.executable->set_input(
        1, positions.data(), positions.size(), ScalarType::Long);
    compiled.executable->execute();
    std::vector<float> out(x.size());
    compiled.executable->get_output(
        0, out.data(), out.size(), ScalarType::Float);
    const float tolerance = dtype == fbs::ScalarType::HALF ? 2e-3f : 1e-3f;
    for (int64_t row = 0; row < seq; ++row) {
      SCOPED_TRACE(positions[row]);
      for (int f = 0; f < 2; ++f) {
        const float phase = static_cast<float>(positions[row]) * frequencies[f];
        const double c = std::cos(static_cast<double>(phase));
        const double s = std::sin(static_cast<double>(phase));
        const int64_t a = row * 4 + f;
        const int64_t b = a + 2;
        EXPECT_NEAR(out[a], x[a] * c - x[b] * s, tolerance);
        EXPECT_NEAR(out[b], x[b] * c + x[a] * s, tolerance);
      }
    }
  }
}

TEST(VulkanEngineTest, StandaloneRopeReplaysDistinctQueryAndKeyPositions) {
  const int64_t texture_limit =
      vkcompute::vkapi::runtime()->get_adapter_p()->max_texture3d_dim();
  for (const int64_t max_seq : {int64_t{4}, texture_limit + 1}) {
    SCOPED_TRACE(max_seq);
    const std::vector<int64_t> q_shape = {1, 1, max_seq, 2};
    const std::vector<int64_t> q_min = {1, 1, 1, 2};
    const std::vector<int64_t> k_shape = {1, 1, 2, 2};
    CallProgram p;
    p.input("q", q_shape, fbs::ScalarType::FLOAT, q_min);
    p.input("q_pos", {1, max_seq}, fbs::ScalarType::INT, {1, 1});
    p.input("k", k_shape, fbs::ScalarType::HALF);
    p.constant("k_pos", {1, 2}, fbs::ScalarType::INT);
    p.constant("freq", {1}, fbs::ScalarType::HALF);
    p.call(
        "rq",
        "torch.ops.native.rope.default",
        q_shape,
        rope_args(p, "q", "q_pos"),
        /*alias_of=*/nullptr,
        /*dim_order=*/{},
        fbs::ScalarType::FLOAT,
        q_min);
    p.call(
        "rk",
        "torch.ops.native.rope.default",
        k_shape,
        rope_args(p, "k", "k_pos"),
        /*alias_of=*/nullptr,
        /*dim_order=*/{},
        fbs::ScalarType::HALF);

    const std::string header =
        R"({"k_pos":{"dtype":"I32","shape":[1,2],"data_offsets":[0,8]},)"
        R"("freq":{"dtype":"F16","shape":[1],"data_offsets":[8,10]}})";
    auto tensors = testing::make_safetensors(header, 10);
    const size_t data = sizeof(uint64_t) + header.size();
    testing::write_le<uint32_t>(tensors, data, 3);
    testing::write_le<uint32_t>(tensors, data + 4, 7);
    testing::write_le<uint16_t>(tensors, data + 8, 0x3800); // FP16 0.5
    auto compiled = compile_program(p.finish({"rq", "rk"}), std::move(tensors));
    const std::array<float, 4> key = {0, 1, 0, 1};
    for (const int64_t seq : {int64_t{3}, max_seq, int64_t{1}}) {
      SCOPED_TRACE(seq);
      const std::vector<int64_t> shape = {1, 1, seq, 2};
      compiled.executable->resize_input(0, shape);
      compiled.executable->resize_input(1, {1, seq});
      std::vector<float> query(2 * seq, 0.0f);
      std::vector<int32_t> positions(seq);
      for (int64_t i = 0; i < seq; ++i) {
        query[2 * i] = 1.0f;
        positions[i] = 1 + i % 17;
      }
      compiled.executable->set_input(
          0, query.data(), query.size(), ScalarType::Float);
      compiled.executable->set_input(
          1, positions.data(), positions.size(), ScalarType::Int);
      compiled.executable->set_input(
          2, key.data(), key.size(), ScalarType::Float);
      compiled.executable->execute();

      ASSERT_EQ(compiled.executable->output_sizes(0), shape);
      ASSERT_EQ(compiled.executable->output_sizes(1), k_shape);
      std::vector<float> rotated_query(query.size());
      compiled.executable->get_output(
          0, rotated_query.data(), rotated_query.size(), ScalarType::Float);
      for (int64_t i = 0; i < seq; ++i) {
        const float phase = 0.5f * positions[i];
        ASSERT_NEAR(rotated_query[2 * i], std::cos(phase), 1e-3f) << i;
        ASSERT_NEAR(rotated_query[2 * i + 1], std::sin(phase), 1e-3f) << i;
      }
      std::array<float, 4> rotated_key{};
      compiled.executable->get_output(
          1, rotated_key.data(), rotated_key.size(), ScalarType::Float);
      EXPECT_NEAR(rotated_key[0], -std::sin(1.5f), 1e-3f);
      EXPECT_NEAR(rotated_key[1], std::cos(1.5f), 1e-3f);
      EXPECT_NEAR(rotated_key[2], -std::sin(3.5f), 1e-3f);
      EXPECT_NEAR(rotated_key[3], std::cos(3.5f), 1e-3f);
    }
  }
}
TEST(VulkanEngineTest, RopeBufferNeighboursConvertStorage) {
  // RoPE pins q and its output to buffers, so the slice reads a texture and
  // the bmm reads a buffer operand for a texture output.
  CallProgram p;
  p.input("qkv", {1, 2, 3, 8});
  p.input("pos", {1, 3}, fbs::ScalarType::LONG);
  p.input("keys", {2, 4, 5});
  p.constant("freq", {2});
  p.call(
      "q",
      "torch.ops.aten.slice_copy.Tensor",
      {1, 2, 3, 4},
      {p.tensor_arg("self", "qkv"),
       p.int_arg("dim", 3),
       p.int_arg("start", 0),
       p.int_arg("end", 4),
       p.int_arg("step", 1)});
  p.call("rope", "torch.ops.native.rope.default", {1, 2, 3, 4}, rope_args(p, "q", "pos"));
  p.call(
      "flat",
      "torch.ops.aten.view.default",
      {2, 3, 4},
      {p.tensor_arg("self", "rope"), p.ints_arg("size", {2, 3, 4})},
      "rope");
  p.call(
      "scores",
      "torch.ops.aten.bmm.default",
      {2, 3, 5},
      {p.tensor_arg("self", "flat"), p.tensor_arg("mat2", "keys")});
  auto compiled = compile_program(
      p.finish({"scores"}), stored_floats({{"freq", {2}, {1.0f, 0.25f}}}));

  std::vector<float> qkv(48);
  std::vector<float> keys(40);
  for (size_t i = 0; i < qkv.size(); ++i) {
    qkv[i] = (static_cast<int>(i % 11) - 5) / 16.0f;
  }
  for (size_t i = 0; i < keys.size(); ++i) {
    keys[i] = (static_cast<int>(i % 7) - 3) / 8.0f;
  }
  const std::vector<int64_t> zero_positions = {0, 0, 0};
  compiled.executable->set_input(0, qkv.data(), qkv.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, zero_positions.data(), zero_positions.size(), ScalarType::Long);
  compiled.executable->set_input(2, keys.data(), keys.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> out(30);
  compiled.executable->get_output(0, out.data(), out.size(), ScalarType::Float);
  for (int h = 0; h < 2; ++h) {
    for (int s = 0; s < 3; ++s) {
      for (int n = 0; n < 5; ++n) {
        float expected = 0;
        for (int d = 0; d < 4; ++d) {
          expected += qkv[(h * 3 + s) * 8 + d] * keys[(h * 4 + d) * 5 + n];
        }
        EXPECT_NEAR(out[(h * 3 + s) * 5 + n], expected, 1e-3);
      }
    }
  }
}
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn::vulkan_test

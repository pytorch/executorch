/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests for MetalKernelNode kernel-function reuse: nodes that run the same
// kernel share one function, executions after the first reuse it, and
// metal_kernel_key() separates kernels on every field that shapes them.
//
// Must run on Apple Silicon: MLX needs the Metal backend.

#include "MLXInterpreter.h"
#include "mlx_fragq2_test_kernel.h"

#include <mlx/mlx.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace ::executorch::backends::mlx;

namespace {

constexpr uint32_t kA = 0; // input tids
constexpr uint32_t kB = 1;
constexpr int kN = 64;

const char* const kAdd =
    "uint i = thread_position_in_grid.x; out[i] = a[i] + b[i];";
const char* const kSub =
    "uint i = thread_position_in_grid.x; out[i] = a[i] - b[i];";

MetalKernelNode make_node(const char* source, uint32_t out) {
  MetalKernelNode n;
  n.name = "binary";
  n.source = std::make_shared<const std::string>(source);
  n.inputs = {Tid{kA}, Tid{kB}};
  n.outputs = {Tid{out}};
  n.grid = {int64_t{kN}, int64_t{1}, int64_t{1}};
  n.threadgroup = {int64_t{kN}, int64_t{1}, int64_t{1}};
  n.input_names = {"a", "b"};
  n.output_names = {"out"};
  n.ensure_row_contiguous = true;
  n.atomic_outputs = false;
  n.output_shapes_flat = {int64_t{kN}};
  n.output_shape_lengths = {1};
  n.output_dtypes = {6}; // ET ScalarType::Float
  return n;
}

Instruction make_instruction(MetalKernelNode node) {
  Instruction instr;
  instr.op = OpCode::METAL_KERNEL;
  instr.node = std::move(node);
  return instr;
}

constexpr int kFragq2Rows = 5;
constexpr int kFragq2Cols = 8;

MetalKernelNode make_fragq2_node() {
  MetalKernelNode n;
  n.name = "packed_8da4w_fragq2_test";
  n.source = std::make_shared<const std::string>(kFragq2TestSource);
  n.header = std::make_shared<const std::string>(kFragq2TestHeader);
  n.inputs = {Tid{0}, Tid{1}, Tid{2}, Tid{3}, Tid{4}};
  n.outputs = {Tid{5}};
  n.grid = {int64_t{4}, int64_t{8}, int64_t{1}};
  n.threadgroup = {int64_t{4}, int64_t{8}, int64_t{1}};
  n.input_names = {"w16", "sc", "off", "xq", "s"};
  n.output_names = {"out"};
  n.ensure_row_contiguous = true;
  n.atomic_outputs = false;
  n.output_shapes_flat = {int64_t{kFragq2Rows}, int64_t{kFragq2Cols}};
  n.output_shape_lengths = {2};
  n.output_dtypes = {15};
  return n;
}

std::vector<float> run_fragq2(
    const ::mlx::core::array& w16,
    const ::mlx::core::array& sc,
    const ::mlx::core::array& off,
    const ::mlx::core::array& xq,
    const ::mlx::core::array& s) {
  MLXProgram program;
  program.num_input_tensors = 5;
  program.num_output_tensors = 1;
  program.instruction_chains.push_back({make_instruction(make_fragq2_node())});
  program.main_chain_idx = 0;

  ConstantData constants;
  MutableBufferData bufs;
  ExecutionState st;
  st.bind(program, constants, bufs);
  st.set_tensor(Tid{0}, w16);
  st.set_tensor(Tid{1}, sc);
  st.set_tensor(Tid{2}, off);
  st.set_tensor(Tid{3}, xq);
  st.set_tensor(Tid{4}, s);

  Interpreter interp;
  interp.run(program, st);
  auto y =
      ::mlx::core::astype(st.const_tensor_ref(Tid{5}), ::mlx::core::float32);
  ::mlx::core::eval(y);
  return {y.data<float>(), y.data<float>() + y.size()};
}

} // namespace

// Two nodes run one kernel and a third another. The first execution builds two
// functions for the three nodes, the second reuses each node's function, and
// binding the program again drops them.
TEST(MLXMetalKernelReuse, ExecutionsReuseSharedFunctions) {
#ifndef ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
  GTEST_SKIP() << "custom kernel execution is disabled";
#else
  MLXProgram program;
  program.num_input_tensors = 2;
  program.num_output_tensors = 3;
  program.instruction_chains.push_back({
      make_instruction(make_node(kAdd, 2)),
      make_instruction(make_node(kAdd, 3)),
      make_instruction(make_node(kSub, 4)),
  });
  program.main_chain_idx = 0;

  ConstantData constants;
  MutableBufferData bufs;
  ExecutionState st;
  st.bind(program, constants, bufs);
  Interpreter interp;

  std::vector<const ::mlx::core::fast::CustomKernelFunction*> first;
  for (int run = 0; run < 2; ++run) {
    st.reset();
    st.set_tensor(Tid{kA}, ::mlx::core::full({kN}, 3.0f, ::mlx::core::float32));
    st.set_tensor(Tid{kB}, ::mlx::core::full({kN}, 1.0f, ::mlx::core::float32));
    interp.run(program, st);

    EXPECT_EQ(st.metal_kernels.size(), 2u);
    EXPECT_EQ(st.metal_kernel_of_node.size(), 3u);
    std::vector<const ::mlx::core::fast::CustomKernelFunction*> functions;
    for (const auto& instr : program.instruction_chains[0]) {
      functions.push_back(
          st.metal_kernel_of_node.at(&std::get<MetalKernelNode>(instr.node)));
    }
    EXPECT_EQ(functions[0], functions[1]);
    EXPECT_NE(functions[0], functions[2]);
    if (run == 0) {
      first = functions;
    } else {
      EXPECT_EQ(functions, first);
    }

    for (const auto& [out, expected] :
         {std::pair{2u, 4.0f}, std::pair{3u, 4.0f}, std::pair{4u, 2.0f}}) {
      const auto& y = st.tensors[st.tensor_index(Tid{out})].value();
      ::mlx::core::eval(y);
      EXPECT_EQ(y.data<float>()[0], expected);
      EXPECT_EQ(y.data<float>()[kN - 1], expected);
    }
  }

  st.bind(program, constants, bufs);
  EXPECT_TRUE(st.metal_kernels.empty());
  EXPECT_TRUE(st.metal_kernel_of_node.empty());
#endif
}

// Nodes that differ in any field metal_kernel() reads, or in the order of
// their template argument names, get separate keys; launch arguments don't
// split a kernel.
TEST(MLXMetalKernelReuse, KeyCoversEveryKernelField) {
  const MetalKernelNode base = make_node(kAdd, 2);
  std::vector<MetalKernelNode> variants(9, base);
  variants[0].name = "other";
  variants[1].input_names = {"b", "a"};
  variants[2].output_names = {"y"};
  variants[3].source = std::make_shared<const std::string>(kSub);
  variants[4].header = std::make_shared<const std::string>("// header");
  variants[5].ensure_row_contiguous = false;
  variants[6].atomic_outputs = true;
  variants[7].template_arg_names = {"X", "Y"};
  variants[8].template_arg_names = {"Y", "X"};

  std::set<std::string> keys{ops::metal_kernel_key(base)};
  for (const auto& variant : variants) {
    keys.insert(ops::metal_kernel_key(variant));
  }
  EXPECT_EQ(keys.size(), variants.size() + 1);

  MetalKernelNode launch = base;
  launch.outputs = {Tid{3}};
  launch.grid = {int64_t{32}, int64_t{2}, int64_t{1}};
  launch.output_shapes_flat = {int64_t{32}, int64_t{2}};
  launch.output_shape_lengths = {2};
  EXPECT_EQ(ops::metal_kernel_key(launch), ops::metal_kernel_key(base));
}

TEST(MLXMetalKernelReuse, HalfFragmentMmaHeader) {
  const std::string header =
      "inline void _helion_w4a8_fragq2_body() {\n"
      "simdgroup_float8x8 acc[1];\n"
      "simdgroup_float8x8 _frag_a[1];\n"
      "simdgroup_float8x8 _frag_b0[1];\n"
      "auto v_12 = static_cast<float>(load_1);\n"
      "auto v_13 = static_cast<float>(load_2);\n"
      "auto v_15 = static_cast<float>(v_9);\n"
      "auto v_17 = metal::fma(v_15, v_12, v_14);\n"
      "auto _mask_to_1 = (m ? v_17 : static_cast<float>(0));\n"
      "auto _mpp_fv_0 = static_cast<float>(_mask_to_1);\n"
      "_frag_b0[_fi >> 1].thread_elements()[_fi & 1] = "
      "static_cast<float>(xq[...]);\n"
      "_frag_a[_fi >> 1].thread_elements()[_fi & 1] = "
      "static_cast<float>(_mpp_fv_0);\n"
      "auto v_20 = static_cast<bfloat>(static_cast<float>(v_19));\n"
      "}\n";
  const std::string rewritten = ops::half_fragment_mma_header(header);
  EXPECT_NE(rewritten.find("simdgroup_float8x8 acc[1]"), std::string::npos);
  EXPECT_NE(rewritten.find("simdgroup_half8x8 _frag_a[1]"), std::string::npos);
  EXPECT_NE(rewritten.find("simdgroup_half8x8 _frag_b0[1]"), std::string::npos);
  EXPECT_EQ(rewritten.find("simdgroup_float8x8 _frag_"), std::string::npos);
  EXPECT_NE(
      rewritten.find("auto v_12 = static_cast<float>(load_1);"),
      std::string::npos);
  EXPECT_NE(
      rewritten.find("auto _mask_to_1 = (m ? v_17 : static_cast<float>(0));"),
      std::string::npos);
  EXPECT_NE(
      rewritten.find("auto _mpp_fv_0 = static_cast<float>(_mask_to_1);"),
      std::string::npos);
  EXPECT_NE(
      rewritten.find("static_cast<bfloat>(static_cast<float>(v_19))"),
      std::string::npos);
  EXPECT_NE(
      rewritten.find(
          "_frag_b0[_fi >> 1].thread_elements()[_fi & 1] = "
          "static_cast<half>(xq[...]);"),
      std::string::npos);
  EXPECT_NE(
      rewritten.find(
          "_frag_a[_fi >> 1].thread_elements()[_fi & 1] = "
          "static_cast<half>(_mpp_fv_0);"),
      std::string::npos);
  EXPECT_EQ(
      ops::half_fragment_mma_header("inline void other() {}"),
      "inline void other() {}");
}

TEST(MLXMetalKernelReuse, HalfFragmentMmaZeroGroup) {
#ifndef ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
  GTEST_SKIP() << "custom kernel execution is disabled";
#else
  constexpr size_t kWordCount = 8 * 16;
  std::vector<int16_t> words(kWordCount, static_cast<int16_t>(-30584));
  const auto w16 = ::mlx::core::array(words.data(), {8, 16});
  const auto sc = ::mlx::core::full({2, 8}, 8192.0f, ::mlx::core::float16);
  const auto off = ::mlx::core::full({2, 8}, -8.0f, ::mlx::core::float16);
  const auto xq = ::mlx::core::full({5, 64}, 127.0f, ::mlx::core::float16);
  const auto s = ::mlx::core::full({5}, 1.0f, ::mlx::core::float32);
  const auto out = run_fragq2(w16, sc, off, xq, s);
  ASSERT_EQ(
      out.size(),
      static_cast<size_t>(kFragq2Rows) * static_cast<size_t>(kFragq2Cols));
  for (float value : out) {
    EXPECT_EQ(value, 0.0f);
  }
#endif
}

TEST(MLXMetalKernelReuse, HalfFragmentMmaFp32AccumulationAndEpilogue) {
#ifndef ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
  GTEST_SKIP() << "custom kernel execution is disabled";
#else
  constexpr size_t kWordCount = 8 * 16;
  std::vector<int16_t> words(kWordCount, static_cast<int16_t>(-1));
  const auto w16 = ::mlx::core::array(words.data(), {8, 16});
  const auto sc = ::mlx::core::full({2, 8}, 4096.0f, ::mlx::core::float16);
  const auto off = ::mlx::core::full({2, 8}, -8.0f, ::mlx::core::float16);
  const auto xq = ::mlx::core::full({5, 64}, 4.0f, ::mlx::core::float16);
  const std::vector<float> scales = {
      0x1p-16f, 0x1p-15f, 0x1p-17f, 0x1p-14f, 0x1p-18f};
  const auto s = ::mlx::core::array(scales.data(), {5});
  const auto out = run_fragq2(w16, sc, off, xq, s);
  const std::vector<float> expected = {112.0f, 224.0f, 56.0f, 448.0f, 28.0f};
  ASSERT_EQ(out.size(), expected.size() * static_cast<size_t>(kFragq2Cols));
  for (size_t row = 0; row < expected.size(); ++row) {
    for (size_t col = 0; col < static_cast<size_t>(kFragq2Cols); ++col) {
      EXPECT_NEAR(
          out[row * static_cast<size_t>(kFragq2Cols) + col],
          expected[row],
          1e-4f);
    }
  }
#endif
}

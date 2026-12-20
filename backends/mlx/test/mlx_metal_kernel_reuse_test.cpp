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
#include <cmath>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

// Restores an environment variable on scope exit, so a test that flips a
// switch cannot clobber the runner's own configuration or leak its setting
// into the tests that follow. The destructor runs on early returns from
// failed ASSERTs as well.
class EnvRestore {
 public:
  explicit EnvRestore(std::string name) : name_(std::move(name)) {
    if (const char* v = std::getenv(name_.c_str())) {
      value_ = v;
      had_value_ = true;
    }
  }
  ~EnvRestore() {
    if (had_value_) {
      ::setenv(name_.c_str(), value_.c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::string value_;
  bool had_value_ = false;
};

} // namespace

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
  // The test controls the switch explicitly so the runner's environment
  // cannot flip it between the rewritten and the as-captured expectations,
  // and restores whatever the runner set once it is done.
  EnvRestore env("ET_MLX_FP16_FRAGQ2_MMA");
  ASSERT_EQ(::setenv("ET_MLX_FP16_FRAGQ2_MMA", "1", 1), 0);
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
  // ET_MLX_FP16_FRAGQ2_MMA=0 keeps the header exactly as captured.
  ASSERT_EQ(::setenv("ET_MLX_FP16_FRAGQ2_MMA", "0", 1), 0);
  EXPECT_EQ(ops::half_fragment_mma_header(header), header);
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

// Inexact weights with cancellation. FP16(0.1) scales make q=15 dequantize to
// 0.6998291015625, which half rounds to 0.69970703125, while q=0 and q=8 stay
// exact; with codes eight 15s, seven 0s, and 49 8s the groups cancel the bias
// exactly, so the FP32 reference is 0 and only the narrowing can drift. The
// drift stays within the worst case of one 2^-11 relative rounding per weight
// and two orders below the model's own code granularity (one code flip moves
// the output by xq * sc * s).
TEST(MLXMetalKernelReuse, HalfFragmentMmaInexactWeightRounding) {
#ifndef ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
  GTEST_SKIP() << "custom kernel execution is disabled";
#else
  const double sc = 0.0999755859375; // FP16(0.1), the narrow fp16 value
  const double off = -8.0;
  std::vector<int16_t> words(8 * 16, 0);
  for (size_t n = 0; n < 8; ++n) {
    for (size_t k = 0; k < 64; ++k) {
      const int q = k < 8 ? 15 : k < 15 ? 0 : 8;
      words[n * 16 + k / 4] |= static_cast<int16_t>(q << (4 * (k % 4)));
    }
  }
  const auto w16 = ::mlx::core::array(words.data(), {8, 16});
  const auto sc16 = ::mlx::core::full({2, 8}, 0.1f, ::mlx::core::float16);
  const auto off16 = ::mlx::core::full({2, 8}, -8.0f, ::mlx::core::float16);
  const auto xq = ::mlx::core::full({5, 64}, 127.0f, ::mlx::core::float16);
  const auto s = ::mlx::core::full({5}, 1.0f / 32.0f, ::mlx::core::float32);
  const auto out = run_fragq2(w16, sc16, off16, xq, s);
  // Worst-case drift: |xq| * sum_k |deq_k| * 2^-11 * s, with deq(q) = (q+off)*sc.
  double worst = 0.0;
  for (size_t k = 0; k < 64; ++k) {
    const int q = k < 8 ? 15 : k < 15 ? 0 : 8;
    worst += 127.0 * std::fabs((q + off) * sc);
  }
  worst *= std::pow(2.0, -11) / 32.0;
  // One code flip of the w4 weights moves the reference output this far.
  const double code_step = 127.0 * sc / 32.0;
  ASSERT_EQ(
      out.size(),
      static_cast<size_t>(kFragq2Rows) * static_cast<size_t>(kFragq2Cols));
  for (float value : out) {
    EXPECT_LE(std::fabs(value), worst);
    EXPECT_LT(std::fabs(value), code_step);
  }
#endif
}

// Random inexact weights without cancellation: the drift of the narrowed
// kernel from the FP32 reference stays within one half rounding of the
// product magnitudes (plus the kernel's own bfloat16 output rounding).
TEST(MLXMetalKernelReuse, HalfFragmentMmaRandomWeightsWithinRoundingBound) {
#ifndef ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
  GTEST_SKIP() << "custom kernel execution is disabled";
#else
  uint32_t state = 0x12345678u;
  auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  std::vector<int16_t> words(8 * 16);
  std::vector<float> sc_flat(2 * 8), off_flat(2 * 8);
  for (size_t n = 0; n < 8; ++n) {
    for (size_t w = 0; w < 16; ++w) {
      int16_t word = 0;
      for (size_t nibble = 0; nibble < 4; ++nibble) {
        word |= static_cast<int16_t>(next() % 16 << (4 * nibble));
      }
      words[n * 16 + w] = word;
    }
  }
  for (size_t g = 0; g < 2; ++g) {
    for (size_t n = 0; n < 8; ++n) {
      // Scales that are inexact in FP16, like real per-group amax scales.
      sc_flat[g * 8 + n] = 0.05f + (next() % 1000) / 1000.0f * 0.15f;
      off_flat[g * 8 + n] = -8.0f;
    }
  }
  std::vector<float> xq_flat(5 * 64), s_flat(5);
  for (size_t m = 0; m < 5; ++m) {
    for (size_t k = 0; k < 64; ++k) {
      xq_flat[m * 64 + k] = static_cast<float>(next() % 256);
    }
    s_flat[m] = 0.01f + (next() % 100) / 100.0f * 0.04f;
  }
  const auto w16 = ::mlx::core::array(words.data(), {8, 16});
  const auto sc16 = ::mlx::core::astype(
      ::mlx::core::array(sc_flat.data(), {2, 8}), ::mlx::core::float16);
  const auto off16 = ::mlx::core::astype(
      ::mlx::core::array(off_flat.data(), {2, 8}), ::mlx::core::float16);
  const auto xq16 = ::mlx::core::astype(
      ::mlx::core::array(xq_flat.data(), {5, 64}), ::mlx::core::float16);
  const auto s = ::mlx::core::array(s_flat.data(), {5});
  const auto out = run_fragq2(w16, sc16, off16, xq16, s);
  // FP32 reference and the L1 scale of the products per output element.
  std::vector<double> reference(kFragq2Rows * kFragq2Cols, 0.0);
  std::vector<double> product_scale(kFragq2Rows * kFragq2Cols, 0.0);
  // fp16 -> fp32 is exact, so the host sees the same scales the kernel loads.
  auto sc32 = ::mlx::core::astype(sc16, ::mlx::core::float32);
  ::mlx::core::eval(sc32);
  const auto* sc_host = sc32.data<float>();
  for (size_t m = 0; m < kFragq2Rows; ++m) {
    for (size_t n = 0; n < kFragq2Cols; ++n) {
      double acc = 0.0;
      for (size_t k = 0; k < 64; ++k) {
        const int q = (words[n * 16 + k / 4] >> (4 * (k % 4))) & 0xF;
        const double deq = (q - 8.0) * sc_host[(k / 32) * 8 + n];
        acc += xq_flat[m * 64 + k] * deq;
        product_scale[m * kFragq2Cols + n] +=
            std::fabs(xq_flat[m * 64 + k] * deq);
      }
      reference[m * kFragq2Cols + n] = acc * s_flat[m];
    }
  }
  ASSERT_EQ(
      out.size(),
      static_cast<size_t>(kFragq2Rows) * static_cast<size_t>(kFragq2Cols));
  for (size_t m = 0; m < kFragq2Rows; ++m) {
    for (size_t n = 0; n < kFragq2Cols; ++n) {
      const double drift = std::fabs(
          out[m * kFragq2Cols + n] - reference[m * kFragq2Cols + n]);
      // 2^-8 of this element's product L1 after the row scale covers the
      // 2^-11 per-weight rounding with margin, plus the kernel's own
      // bfloat16 output rounding.
      EXPECT_LE(
          drift,
          std::pow(2.0, -8) *
              (product_scale[m * kFragq2Cols + n] * std::fabs(s_flat[m])));
    }
  }
#endif
}

// Fractional zero-points can dequantize an accepted code into fp16's
// subnormal range, where a narrowed weight keeps only the absolute 2^-25
// half-ulp of the subnormal grid instead of the 2^-11 relative bound of the
// normal range. With q=8, off=-7.99609375, and sc=3*2^-17 every term
// dequantizes to 3*2^-25, which half stores as 2*2^-24; 64 identical terms
// with xq=1 and row scale 1 then move the BF16 output from 5.7e-6 to 7.6e-6,
// the 33% relative drift the rewrite's contract predicts for this range (an
// exporter rejects these coefficients - packed_int4_linear.py requires the
// nearest nonzero weight to be zero or at least 2^-24 - but the runtime
// itself has no validator, so the behavior is pinned here).
TEST(MLXMetalKernelReuse, HalfFragmentMmaSubnormalWeightRounding) {
#ifndef ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
  GTEST_SKIP() << "custom kernel execution is disabled";
#else
  std::vector<int16_t> words(8 * 16, static_cast<int16_t>(0x8888));
  const auto w16 = ::mlx::core::array(words.data(), {8, 16});
  const auto sc = ::mlx::core::full(
      {2, 8}, 3.0 * std::pow(2.0, -17), ::mlx::core::float16);
  const auto off = ::mlx::core::full({2, 8}, -7.99609375, ::mlx::core::float16);
  const auto xq = ::mlx::core::full({5, 64}, 1.0f, ::mlx::core::float16);
  const auto s = ::mlx::core::full({5}, 1.0f, ::mlx::core::float32);
  const auto out = run_fragq2(w16, sc, off, xq, s);
  // FP32 reference per term: 3*2^-25, so 64 terms sum to 5.7220458984375e-6.
  const double reference = 64.0 * 3.0 * std::pow(2.0, -25);
  // Each narrowed term may round within half a subnormal ulp, plus the
  // kernel's own bfloat16 output rounding on both sides of the comparison.
  const double bound = 64.0 * std::pow(2.0, -25) + std::pow(2.0, -24);
  ASSERT_EQ(
      out.size(),
      static_cast<size_t>(kFragq2Rows) * static_cast<size_t>(kFragq2Cols));
  for (float value : out) {
    EXPECT_LE(std::fabs(value - reference), bound);
  }
#endif
}

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Native test for dynamic tensor shapes (Option 2). One graph is built at the
// upper-bound seq-len MAXS and run at several live S; the output must match the
// torch golden at each S (allocate-at-max + per-op resize hooks + output-EValue
// resize). Cases:
//   A  dyn_rms at S=MAXS                  -> golden (static-equivalent)
//   B  dyn_rms at S < MAXS (64, 8, 1)     -> golden (resize shrinks dispatch)
//   C  ONE loaded graph reused across S   -> all golden (buffers never moved =>
//                                            bind groups stayed valid)
//   D  static_rms (no dynamic dim)        -> golden (static path unchanged)
//   F  dyn_rms_chain (rms(rms(x))) at 3 S -> golden (resize CASCADE, DD-4)
//   G  rms+residual  H rms*x  I dyn_linear  J sdpa_dyn  K emb_dyn  L rope_dyn
//   M  dyn_sigmoid   N dyn_select (select_copy(0,-1), dynamic S)
//   O  ONE dyn_conv1d graph reused across live input lengths
//   P  ONE dyn_gelu graph reused above -> at -> above the old 1D dispatch cap
//   Q  dyn_layer_norm(_rows)   R dyn_mean_keepdim   S dyn_elu_silu (reused)
//   S2 dyn_erf_gelu (reused)   S3 dyn_mul_scalar (reused)
//   S4 dyn_view_family (reused)   S5 dyn_bool_reduce (reused)
//   S6 dyn_split_with_sizes (reused)   S7 dyn_linear_8da4w (reused)
// .pte + goldens from test/ops/dynamic_shape/test_dynamic_shape_export.py.
//
// Artifacts dir: $WEBGPU_DYNAMIC_SHAPE_DIR, else argv[1], else
// /tmp/dynamic_shape.

#include <executorch/backends/webgpu/runtime/WebGPUDevice.h>
#include <executorch/backends/webgpu/runtime/WebGPUQueryPool.h>
#include <executorch/backends/webgpu/runtime/passes/QkvBk64.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/backend/backend_options_map.h>
#include <executorch/runtime/backend/options.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace executorch::backends::webgpu;
using namespace executorch::extension;
using namespace executorch::runtime;

namespace {

constexpr int kHidden = 64;

// Artifacts directory; set from env/argv in main() before RUN_ALL_TESTS().
std::string g_dir; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

#ifdef WGPU_BACKEND_ENABLE_PROFILING
std::vector<std::string> current_profile_names() {
  const auto* context = get_default_webgpu_context();
  if (context == nullptr || context->querypool == nullptr) {
    return {};
  }
  std::vector<std::string> names;
  for (const auto& duration : context->querypool->results()) {
    names.push_back(duration.kernel_name);
  }
  return names;
}

bool contains_name(
    const std::vector<std::string>& names,
    const std::string& expected) {
  return std::find(names.begin(), names.end(), expected) != names.end();
}
#endif

std::vector<float> read_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    return {};
  }
  const std::streamsize n = f.tellg();
  if (n < 0) {
    return {};
  }
  f.seekg(0);
  std::vector<float> v(static_cast<size_t>(n) / sizeof(float));
  f.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}

float max_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) {
    return 1e30f;
  }
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); i++) {
    m = std::fmax(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

// Run a [1,1,S,kHidden] input through `m` and compare to the golden. Shared by
// every single-output rms-shaped case (A-H, M).
void check_s(Module& m, const std::string& prefix, int s) {
  const std::string base = g_dir + "/" + prefix + ".S" + std::to_string(s);
  auto input = read_bin(base + ".input.bin");
  ASSERT_FALSE(input.empty()) << "missing input: " << prefix << ".S" << s;
  ASSERT_EQ(input.size(), static_cast<size_t>(s) * kHidden)
      << "wrong input size: " << prefix << ".S" << s;
  auto t = make_tensor_ptr({1, 1, s, kHidden}, std::move(input));
  auto r = m.forward({EValue(t)});
  ASSERT_TRUE(r.ok() && !r.get().empty() && r.get()[0].isTensor())
      << prefix << " S=" << s
      << " forward failed (err=" << (r.ok() ? 0 : (int)r.error()) << ")";
  const auto& out = r.get()[0].toTensor();
  const size_t numel = static_cast<size_t>(s) * kHidden;
  // Output EValue must have been resized to the live shape.
  ASSERT_EQ(static_cast<size_t>(out.numel()), numel)
      << prefix << " S=" << s << " output numel mismatch";
  const float* d = out.const_data_ptr<float>();
  std::vector<float> got(d, d + numel);
  auto golden = read_bin(base + ".golden.bin");
  const float e = max_err(got, golden);
  EXPECT_LT(e, 1e-3f) << prefix << " S=" << s << " max_err=" << e
                      << " (got.size=" << got.size()
                      << " golden.size=" << golden.size() << ")";
}

void expect_output(
    const executorch::aten::Tensor& out,
    const std::vector<int64_t>& expected_sizes,
    const std::string& golden_path,
    float tol,
    const std::string& label) {
  const std::vector<int64_t> sizes(out.sizes().begin(), out.sizes().end());
  ASSERT_EQ(sizes, expected_sizes) << label << " output shape";
  const float* d = out.const_data_ptr<float>();
  const std::vector<float> got(d, d + out.numel());
  const float e = max_err(got, read_bin(golden_path));
  EXPECT_LT(e, tol) << label << " max_err=" << e;
}

// Runs <prefix>.S<s>.input.bin through `m` and checks every output's shape and
// values against <prefix>.S<s>.golden<i>.bin.
void check_outputs(
    Module& m,
    const std::string& prefix,
    int s,
    const std::vector<int64_t>& in_shape,
    const std::vector<std::vector<int64_t>>& out_shapes,
    float tol) {
  const std::string base =
      g_dir + "/" + prefix + ".S" + std::to_string(s) + ".";
  const std::string label = prefix + " S=" + std::to_string(s);
  auto input = read_bin(base + "input.bin");
  size_t numel = 1;
  for (int64_t d : in_shape) {
    numel *= static_cast<size_t>(d);
  }
  ASSERT_EQ(input.size(), numel) << label << " input size";
  std::vector<executorch::aten::SizesType> sizes(
      in_shape.begin(), in_shape.end());
  auto t = make_tensor_ptr(sizes, std::move(input));
  auto r = m.forward({EValue(t)});
  ASSERT_TRUE(r.ok()) << label << " forward failed";
  ASSERT_EQ(r.get().size(), out_shapes.size()) << label << " output count";
  for (size_t i = 0; i < out_shapes.size(); ++i) {
    ASSERT_TRUE(r.get()[i].isTensor()) << label << " output " << i;
    expect_output(
        r.get()[i].toTensor(),
        out_shapes[i],
        base + "golden" + std::to_string(i) + ".bin",
        tol,
        label + " output " + std::to_string(i));
  }
}

constexpr int kConv1dInChannels = 3;
constexpr int kConv1dOutChannels = 4;
constexpr int kConv1dKernel = 3;
constexpr int kConv1dStride = 2;
constexpr int kConv1dPadding = 1;
constexpr int kConv1dDilation = 2;

void check_conv1d(Module& module, int length) {
  const std::string prefix = g_dir + "/dyn_conv1d.S" + std::to_string(length);
  auto input = read_bin(prefix + ".input.bin");
  auto golden = read_bin(prefix + ".golden.bin");
  ASSERT_EQ(input.size(), static_cast<size_t>(kConv1dInChannels * length));
  ASSERT_FALSE(golden.empty());
  auto tensor =
      make_tensor_ptr({1, kConv1dInChannels, length}, std::move(input));
  auto result = module.forward({EValue(tensor)});
  ASSERT_TRUE(
      result.ok() && result.get().size() == 1 && result.get()[0].isTensor())
      << "conv1d length=" << length << " forward failed";
  const auto& output = result.get()[0].toTensor();
  const int output_length = (length + 2 * kConv1dPadding -
                             kConv1dDilation * (kConv1dKernel - 1) - 1) /
          kConv1dStride +
      1;
  ASSERT_EQ(output.dim(), 3);
  ASSERT_EQ(output.size(0), 1);
  ASSERT_EQ(output.size(1), kConv1dOutChannels);
  ASSERT_EQ(output.size(2), output_length);
  const size_t numel = static_cast<size_t>(kConv1dOutChannels * output_length);
  ASSERT_EQ(static_cast<size_t>(output.numel()), numel);
  std::vector<float> got(
      output.const_data_ptr<float>(), output.const_data_ptr<float>() + numel);
  const float error = max_err(got, golden);
  EXPECT_LT(error, 1e-3f) << "conv1d length=" << length << " max_err=" << error;
}

constexpr int kGeluOld1dDispatchCap = 4 * 64 * 65535;
constexpr int kGelu2dDispatchBoundary = kGeluOld1dDispatchCap + 1;
constexpr int kGeluPatternSize = 257;

void check_gelu_2d(Module& module, int elements) {
  std::array<float, kGeluPatternSize> golden = {};
  std::vector<float> input(static_cast<size_t>(elements));
  for (int i = 0; i < kGeluPatternSize; i++) {
    const float value = -4.0f + 8.0f * i / (kGeluPatternSize - 1);
    golden[i] = 0.5f * value * (1.0f + std::erf(value * 0.7071067811865476f));
  }
  for (int i = 0; i < elements; i++) {
    input[i] = -4.0f + 8.0f * (i % kGeluPatternSize) / (kGeluPatternSize - 1);
  }
  auto tensor = make_tensor_ptr({elements}, std::move(input));
  auto result = module.forward({EValue(tensor)});
  ASSERT_TRUE(
      result.ok() && result.get().size() == 1 && result.get()[0].isTensor())
      << "gelu elements=" << elements << " forward failed";
  const auto& output = result.get()[0].toTensor();
  ASSERT_EQ(output.dim(), 1);
  ASSERT_EQ(output.size(0), elements);
  ASSERT_EQ(output.numel(), elements);
  const float* data = output.const_data_ptr<float>();
  float error = 0.0f;
  for (int i = 0; i < elements; i++) {
    error = std::fmax(error, std::fabs(data[i] - golden[i % kGeluPatternSize]));
  }
  EXPECT_LT(error, 1e-4f) << "gelu elements=" << elements
                          << " max_err=" << error;
}

// Dynamic quantized linear: input [M, kLinK] -> output [M, n]. kLinN is the
// register-tiled/bicol config; kLinNShmem (N>=2048) routes to the shmem GEMM.
constexpr int kLinK = 64;
constexpr int kLinAltK = 72;
constexpr int kLinN = 128;
constexpr int kLinNShmem = 2048;
constexpr int kFp32LinearN = 32;
// Run <prefix> at [m_rows, kLinK] on an already-loaded module (so it can be
// reused across M without a fresh load), and compare to the golden.
void run_linear(
    Module& m,
    int m_rows,
    const char* prefix,
    int n,
    int k = kLinK,
    float atol = 5e-3f,
    float rtol = 0.0f,
    float nrmse_limit = -1.0f,
    float tail_nrmse_limit = -1.0f) {
  const std::string base = g_dir + "/" + prefix + ".S" + std::to_string(m_rows);
  auto input = read_bin(base + ".input.bin");
  auto golden = read_bin(base + ".golden.bin");
  ASSERT_FALSE(input.empty()) << "missing " << prefix << ".S" << m_rows;
  auto t = make_tensor_ptr({m_rows, k}, std::move(input));
  auto r = m.forward({EValue(t)});
  ASSERT_TRUE(r.ok() && !r.get().empty() && r.get()[0].isTensor())
      << prefix << " M=" << m_rows << " forward failed";
  const auto& out = r.get()[0].toTensor();
  const size_t numel = static_cast<size_t>(m_rows) * n;
  ASSERT_EQ(static_cast<size_t>(out.numel()), numel)
      << prefix << " M=" << m_rows << " output numel mismatch";
  std::vector<float> got(
      out.const_data_ptr<float>(), out.const_data_ptr<float>() + numel);
  ASSERT_EQ(got.size(), golden.size());
  float max_abs = 0.0f;
  float max_rel = 0.0f;
  double error_sq_sum = 0.0;
  double golden_sq_sum = 0.0;
  bool within_tolerance = true;
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_TRUE(std::isfinite(got[i]))
        << prefix << " M=" << m_rows << " i=" << i;
    ASSERT_TRUE(std::isfinite(golden[i]))
        << prefix << " M=" << m_rows << " golden i=" << i;
    const float abs_err = std::fabs(got[i] - golden[i]);
    const float rel_err = abs_err / std::fmax(std::fabs(golden[i]), 1e-6f);
    max_abs = std::fmax(max_abs, abs_err);
    max_rel = std::fmax(max_rel, rel_err);
    if (abs_err > atol && rel_err > rtol) {
      within_tolerance = false;
    }
    error_sq_sum += static_cast<double>(abs_err) * abs_err;
    golden_sq_sum += static_cast<double>(golden[i]) * golden[i];
  }
  EXPECT_TRUE(within_tolerance)
      << prefix << " M=" << m_rows << " max_abs=" << max_abs
      << " max_rel=" << max_rel << " tolerances=" << atol << "/" << rtol;
  if (nrmse_limit > 0.0f) {
    ASSERT_GT(golden_sq_sum, 0.0)
        << prefix << " M=" << m_rows << " zero golden norm (NRMSE undefined)";
    const double nrmse = std::sqrt(error_sq_sum / golden_sq_sum);
    EXPECT_LT(nrmse, nrmse_limit)
        << prefix << " M=" << m_rows << " full-output NRMSE";
    std::printf(
        "%s M=%d max_abs=%g max_rel=%g nrmse=%g\n",
        prefix,
        m_rows,
        max_abs,
        max_rel,
        nrmse);
  }
  if (tail_nrmse_limit > 0.0f) {
    double tail_error_sq_sum = 0.0;
    double tail_golden_sq_sum = 0.0;
    const size_t tail_begin = static_cast<size_t>(m_rows - 1) * n;
    for (size_t i = tail_begin; i < got.size(); ++i) {
      const double error = static_cast<double>(got[i]) - golden[i];
      tail_error_sq_sum += error * error;
      tail_golden_sq_sum += static_cast<double>(golden[i]) * golden[i];
    }
    ASSERT_GT(tail_golden_sq_sum, 0.0)
        << prefix << " M=" << m_rows << " zero final-row golden norm";
    const double tail_nrmse = std::sqrt(tail_error_sq_sum / tail_golden_sq_sum);
    EXPECT_LT(tail_nrmse, tail_nrmse_limit)
        << prefix << " M=" << m_rows << " final-row NRMSE";
    std::printf("%s M=%d final_row_nrmse=%g\n", prefix, m_rows, tail_nrmse);
  }
}

void check_linear(int m_rows) {
  Module m(g_dir + "/dyn_linear.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_linear.pte";
  run_linear(m, m_rows, "dyn_linear", kLinN);
}

void check_linear_shmem(int m_rows) {
  Module m(g_dir + "/dyn_linear_shmem.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_linear_shmem.pte";
  run_linear(m, m_rows, "dyn_linear_shmem", kLinNShmem, kLinAltK);
}

void check_linear_tiled(int m_rows) {
  Module m(g_dir + "/dyn_linear_tiled.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_linear_tiled.pte";
  run_linear(m, m_rows, "dyn_linear_tiled", kLinN, kLinAltK);
}

void check_fp32_linear_reused(const char* prefix, int k) {
  Module module(g_dir + "/" + prefix + ".pte");
  ASSERT_EQ(module.load_forward(), Error::Ok) << "load " << prefix << ".pte";
  for (int m_rows : {128, 32, 1, 128}) {
    run_linear(module, m_rows, prefix, kFp32LinearN, k, 1e-3f);
  }
}

constexpr int kQkvNq = 2048;
constexpr int kQkvNk = 512;
constexpr int kQkvNv = 512;
constexpr int kQkvMaxM = 16;

void run_qkv_routes(Module& m, int m_rows) {
  const std::string base =
      g_dir + "/qkv_routes.S" + std::to_string(m_rows) + ".";
  auto input = read_bin(base + "input.bin");
  ASSERT_FALSE(input.empty()) << "missing qkv_routes.S" << m_rows;
  auto tensor = make_tensor_ptr({m_rows, kLinK}, std::move(input));
  auto result = m.forward({EValue(tensor)});
  ASSERT_TRUE(result.ok()) << "qkv_routes M=" << m_rows << " forward failed";
  ASSERT_EQ(result.get().size(), 3u);

  const int widths[] = {kQkvNq, kQkvNk, kQkvNv};
  const char* names[] = {"q", "k", "v"};
  for (size_t i = 0; i < 3; i++) {
    ASSERT_TRUE(result.get()[i].isTensor());
    const auto& output = result.get()[i].toTensor();
    ASSERT_EQ(output.dim(), 2);
    ASSERT_EQ(output.size(0), m_rows);
    ASSERT_EQ(output.size(1), widths[i]);
    const size_t numel = static_cast<size_t>(m_rows) * widths[i];
    std::vector<float> got(
        output.const_data_ptr<float>(), output.const_data_ptr<float>() + numel);
    auto golden = read_bin(base + names[i] + ".bin");
    ASSERT_EQ(golden.size(), numel);
    EXPECT_LT(max_err(got, golden), 1e-2f)
        << "qkv_routes " << names[i] << " M=" << m_rows;
  }
}

constexpr int kQkvBk64K = 2048;
constexpr int kQkvBk64MaxM = 128;

void run_qkv_bk64_routes(Module& module, int m_rows) {
  const std::string path =
      g_dir + "/qkv_bk64_routes.S" + std::to_string(m_rows) + ".input.bin";
  auto input = read_bin(path);
  ASSERT_EQ(input.size(), static_cast<size_t>(m_rows) * kQkvBk64K);
  auto tensor = make_tensor_ptr({m_rows, kQkvBk64K}, std::move(input));
  auto result = module.forward({EValue(tensor)});
  ASSERT_TRUE(result.ok()) << "qkv_bk64_routes M=" << m_rows;
  ASSERT_EQ(result.get().size(), 3u);
  const int widths[] = {kQkvNq, kQkvNk, kQkvNv};
  for (size_t i = 0; i < 3; i++) {
    ASSERT_TRUE(result.get()[i].isTensor());
    const auto& output = result.get()[i].toTensor();
    EXPECT_EQ(
        static_cast<size_t>(output.numel()),
        static_cast<size_t>(m_rows) * widths[i]);
  }
}

constexpr int kBk64K = 2048;
constexpr int kBk64N = 2048;
constexpr int kBk64KvN = 512;
constexpr int kBk64GateN = 8192;
constexpr int kBk64DownK = 8192;
constexpr float kBk64Atol = 5e-2f;
constexpr float kBk64Rtol = 3e-2f;
constexpr float kBk64Nrmse = 7.5e-3f;
constexpr float kBk64TailNrmse = 1e-2f;
// silu(gate) * up of two bk64 projections; measured 9.6e-3 at M=128.
constexpr float kBk64GatedNrmse = 1.5e-2f;
constexpr float kBk64DownAtol = 5e-2f;
constexpr float kBk64DownRtol = 8e-2f;
constexpr float kBk64DownNrmse = 1.5e-2f;
constexpr float kBk64DownTailNrmse = 2e-2f;

void expect_bk64_tensor(
    const executorch::aten::Tensor& output,
    const std::vector<float>& golden,
    int m_rows,
    int width,
    const std::string& label,
    float atol = kBk64Atol,
    float rtol = kBk64Rtol,
    float nrmse = kBk64Nrmse,
    float tail_nrmse = kBk64TailNrmse) {
  const size_t numel = static_cast<size_t>(m_rows) * width;
  ASSERT_EQ(static_cast<size_t>(output.numel()), numel) << label;
  ASSERT_EQ(golden.size(), numel) << label;
  const float* data = output.const_data_ptr<float>();
  double error_sq_sum = 0.0;
  double golden_sq_sum = 0.0;
  double tail_error_sq_sum = 0.0;
  double tail_golden_sq_sum = 0.0;
  bool within_tolerance = true;
  const size_t tail_begin = static_cast<size_t>(m_rows - 1) * width;
  for (size_t i = 0; i < numel; ++i) {
    ASSERT_TRUE(std::isfinite(data[i])) << label << " i=" << i;
    ASSERT_TRUE(std::isfinite(golden[i])) << label << " golden i=" << i;
    const double error = static_cast<double>(data[i]) - golden[i];
    const float abs_error = std::fabs(static_cast<float>(error));
    const float rel_error = abs_error / std::fmax(std::fabs(golden[i]), 1e-6f);
    within_tolerance &= abs_error <= atol || rel_error <= rtol;
    error_sq_sum += error * error;
    golden_sq_sum += static_cast<double>(golden[i]) * golden[i];
    if (i >= tail_begin) {
      tail_error_sq_sum += error * error;
      tail_golden_sq_sum += static_cast<double>(golden[i]) * golden[i];
    }
  }
  EXPECT_TRUE(within_tolerance) << label << " hybrid tolerance";
  ASSERT_GT(golden_sq_sum, 0.0) << label << " zero golden norm";
  EXPECT_LT(std::sqrt(error_sq_sum / golden_sq_sum), nrmse)
      << label << " full-output NRMSE";
  ASSERT_GT(tail_golden_sq_sum, 0.0) << label << " zero final-row golden norm";
  EXPECT_LT(std::sqrt(tail_error_sq_sum / tail_golden_sq_sum), tail_nrmse)
      << label << " final-row NRMSE";

  for (size_t i :
       {size_t{0}, static_cast<size_t>(width - 1), tail_begin, numel - 1}) {
    const float abs_error = std::fabs(data[i] - golden[i]);
    const float rel_error = abs_error / std::fmax(std::fabs(golden[i]), 1e-6f);
    EXPECT_TRUE(abs_error <= atol || rel_error <= rtol)
        << label << " boundary i=" << i;
  }
}

void run_bk64_qkv(
    Module& module,
    int m_rows,
    const char* prefix,
    int q_width = kBk64N,
    int k_width = kBk64KvN,
    int v_width = kBk64KvN,
    bool separate_v_input = false) {
  const std::string base =
      g_dir + "/" + prefix + ".S" + std::to_string(m_rows) + ".";
  auto input = read_bin(base + "input.bin");
  ASSERT_EQ(input.size(), static_cast<size_t>(m_rows) * kBk64K);
  auto input_tensor = make_tensor_ptr({m_rows, kBk64K}, std::move(input));
  std::vector<EValue> inputs{EValue(input_tensor)};
  decltype(input_tensor) v_input_tensor;
  if (separate_v_input) {
    auto v_input = read_bin(base + "v_input.bin");
    ASSERT_EQ(v_input.size(), static_cast<size_t>(m_rows) * kBk64K);
    v_input_tensor = make_tensor_ptr({m_rows, kBk64K}, std::move(v_input));
    inputs.emplace_back(v_input_tensor);
  }
  auto result = module.forward(inputs);
  ASSERT_TRUE(result.ok()) << prefix << " M=" << m_rows;
  ASSERT_EQ(result.get().size(), 3) << prefix << " M=" << m_rows;
  const int widths[] = {q_width, k_width, v_width};
  const char* names[] = {"q", "k", "v"};
  for (size_t i = 0; i < 3; ++i) {
    ASSERT_TRUE(result.get()[i].isTensor()) << prefix << " output " << names[i];
    expect_bk64_tensor(
        result.get()[i].toTensor(),
        read_bin(base + names[i] + ".bin"),
        m_rows,
        widths[i],
        std::string(prefix) + " M=" + std::to_string(m_rows) + " " + names[i]);
  }
}

void run_bk64_linear(
    Module& module,
    int m_rows,
    const char* prefix,
    int k = kBk64K,
    int n = kBk64N,
    float atol = kBk64Atol,
    float rtol = kBk64Rtol,
    float nrmse = kBk64Nrmse,
    float tail_nrmse = kBk64TailNrmse) {
  run_linear(module, m_rows, prefix, n, k, atol, rtol, nrmse, tail_nrmse);
}

constexpr int kSwiGluWidth = 8192;
constexpr int kSwiGluSmallWidth = 64;
constexpr int kSwiGluQkvOverlapWidth = 512;
constexpr int kSwiGluK = 64;

void run_swiglu(
    Module& module,
    int m_rows,
    const char* prefix,
    int width,
    bool separate_inputs = false) {
  const std::string base =
      g_dir + "/" + prefix + ".S" + std::to_string(m_rows) + ".";
  auto input = read_bin(base + "input.bin");
  auto golden = read_bin(base + "golden.bin");
  ASSERT_FALSE(input.empty() || golden.empty())
      << "missing " << prefix << ".S" << m_rows;
  auto input_tensor = make_tensor_ptr({m_rows, kSwiGluK}, std::move(input));
  std::vector<EValue> inputs{EValue(input_tensor)};
  decltype(input_tensor) up_input_tensor;
  if (separate_inputs) {
    auto up_input = read_bin(base + "up_input.bin");
    ASSERT_FALSE(up_input.empty());
    up_input_tensor = make_tensor_ptr({m_rows, kSwiGluK}, std::move(up_input));
    inputs.emplace_back(up_input_tensor);
  }
  auto result = module.forward(inputs);
  ASSERT_TRUE(
      result.ok() && result.get().size() == 1 && result.get()[0].isTensor())
      << prefix << " M=" << m_rows << " forward failed";
  const auto& output = result.get()[0].toTensor();
  const size_t numel = static_cast<size_t>(m_rows) * width;
  ASSERT_EQ(static_cast<size_t>(output.numel()), numel);
  std::vector<float> got(
      output.const_data_ptr<float>(), output.const_data_ptr<float>() + numel);
  EXPECT_LT(max_err(got, golden), 1e-2f) << prefix << " M=" << m_rows;
}

void run_swiglu_outputs(
    Module& module,
    int m_rows,
    const char* prefix,
    size_t output_count) {
  const std::string base =
      g_dir + "/" + prefix + ".S" + std::to_string(m_rows) + ".";
  auto input = read_bin(base + "input.bin");
  ASSERT_FALSE(input.empty());
  auto input_tensor = make_tensor_ptr({m_rows, kSwiGluK}, std::move(input));
  auto result = module.forward({EValue(input_tensor)});
  ASSERT_TRUE(result.ok());
  ASSERT_EQ(result.get().size(), output_count);
  const size_t numel = static_cast<size_t>(m_rows) * kSwiGluSmallWidth;
  for (size_t index = 0; index < result.get().size(); ++index) {
    ASSERT_TRUE(result.get()[index].isTensor());
    const auto& output = result.get()[index].toTensor();
    ASSERT_EQ(static_cast<size_t>(output.numel()), numel);
    std::vector<float> got(
        output.const_data_ptr<float>(), output.const_data_ptr<float>() + numel);
    const auto golden =
        read_bin(base + "golden" + std::to_string(index) + ".bin");
    EXPECT_LT(max_err(got, golden), 1e-2f) << "output " << index;
  }
}

void run_swiglu_graph_outputs(Module& module, int m_rows) {
  run_swiglu_outputs(module, m_rows, "dyn_swiglu_graph_outputs", 4);
}

void run_swiglu_qkv_overlap(Module& module, int m_rows) {
  const std::string base =
      g_dir + "/dyn_swiglu_qkv_overlap.S" + std::to_string(m_rows) + ".";
  auto input = read_bin(base + "input.bin");
  ASSERT_FALSE(input.empty());
  auto input_tensor = make_tensor_ptr({m_rows, kBk64K}, std::move(input));
  auto result = module.forward({EValue(input_tensor)});
  ASSERT_TRUE(result.ok());
  ASSERT_EQ(result.get().size(), 2u);
  const int widths[] = {2048, kSwiGluQkvOverlapWidth};
  // Q, gate and up run through the fused bk64 Q/K/V kernel (f16 accumulation)
  // when the device supports it. Output 0 is sigmoid(Q), which shrinks Q's
  // error; output 1 is silu(gate) * up, which compounds two projections' error.
  const float nrmse_limits[] = {kBk64Nrmse, kBk64GatedNrmse};
  const auto* context = get_default_webgpu_context();
  const bool fused =
      context != nullptr && passes::qkv_bk64_device_supported(context->device);
  for (size_t index = 0; index < 2; index++) {
    ASSERT_TRUE(result.get()[index].isTensor());
    const auto& output = result.get()[index].toTensor();
    const auto golden =
        read_bin(base + "golden" + std::to_string(index) + ".bin");
    const std::string label = "overlap output " + std::to_string(index);
    if (fused) {
      expect_bk64_tensor(
          output,
          golden,
          m_rows,
          widths[index],
          label,
          kBk64Atol,
          kBk64Rtol,
          nrmse_limits[index],
          kBk64TailNrmse);
    } else {
      const size_t numel = static_cast<size_t>(m_rows) * widths[index];
      ASSERT_EQ(static_cast<size_t>(output.numel()), numel) << label;
      std::vector<float> got(
          output.const_data_ptr<float>(),
          output.const_data_ptr<float>() + numel);
      EXPECT_LT(max_err(got, golden), 1e-2f) << label;
    }
  }
}

// Dynamic SDPA (GQA prefill, input_pos=0): q[1,s,hq,d] k/v[1,s,hkv,d]
// caches[1,cmax,hkv,d]; attn output [1,s,hq,d] selected by shape (3 outputs).
constexpr int kSdHq = 8, kSdHkv = 2, kSdD = 16, kSdCmax = 64;
void run_sdpa_case(
    Module& m,
    int s,
    const char* prefix,
    int hq,
    int hkv,
    int d,
    int cmax,
    float max_error_limit = 2e-3f) {
  const std::string b = g_dir + "/" + prefix + ".S" + std::to_string(s) + ".";
  auto q = read_bin(b + "q.bin");
  auto k = read_bin(b + "k.bin");
  auto v = read_bin(b + "v.bin");
  auto kc = read_bin(b + "kc.bin");
  auto vc = read_bin(b + "vc.bin");
  auto golden = read_bin(b + "golden.bin");
  ASSERT_FALSE(
      q.empty() || k.empty() || v.empty() || kc.empty() || vc.empty() ||
      golden.empty())
      << "missing sdpa_dyn.S" << s;
  auto tq = make_tensor_ptr({1, s, hq, d}, std::move(q));
  auto tk = make_tensor_ptr({1, s, hkv, d}, std::move(k));
  auto tv = make_tensor_ptr({1, s, hkv, d}, std::move(v));
  auto tkc = make_tensor_ptr({1, cmax, hkv, d}, std::move(kc));
  auto tvc = make_tensor_ptr({1, cmax, hkv, d}, std::move(vc));
  auto r =
      m.forward({EValue(tq), EValue(tk), EValue(tv), EValue(tkc), EValue(tvc)});
  ASSERT_TRUE(r.ok()) << "sdpa S=" << s
                      << " forward failed (err=" << (int)r.error() << ")";
  // Select the attn output by full shape [1,s,hq,d] (never numel).
  const float* attn = nullptr;
  const size_t numel = static_cast<size_t>(s) * hq * d;
  for (size_t i = 0; i < r.get().size(); i++) {
    if (!r.get()[i].isTensor()) {
      continue;
    }
    const auto& t = r.get()[i].toTensor();
    if (t.dim() == 4 && t.size(1) == s && t.size(2) == hq && t.size(3) == d) {
      attn = t.const_data_ptr<float>();
      break;
    }
  }
  ASSERT_NE(attn, nullptr) << "sdpa S=" << s << ": no attn output of shape [1,"
                           << s << "," << hq << "," << d << "]";
  std::vector<float> got(attn, attn + numel);
  const float e = max_err(got, golden);
  EXPECT_LT(e, max_error_limit)
      << prefix << " S=" << s << " full-output max_err=" << e;
}

void run_sdpa(Module& m, int s) {
  run_sdpa_case(m, s, "sdpa_dyn", kSdHq, kSdHkv, kSdD, kSdCmax);
}

void check_sdpa(int s) {
  Module m(g_dir + "/sdpa_dyn.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "sdpa_dyn S=" << s << " load";
  run_sdpa(m, s);
}

constexpr int kK16Hq = 32;
constexpr int kK16Hkv = 8;
constexpr int kK16D = 64;
constexpr int kQwen3Hq = 16;
constexpr int kQwen3Hkv = 8;
constexpr int kQwen3D = 128;

bool k16_device_supported() {
  const auto* context = get_default_webgpu_context();
  WGPULimits limits = {};
  return context != nullptr && context->shader_f16_supported &&
      wgpuDeviceGetLimits(context->device, &limits) == WGPUStatus_Success &&
      limits.maxComputeInvocationsPerWorkgroup >= 128u &&
      limits.maxComputeWorkgroupSizeX >= 32u &&
      limits.maxComputeWorkgroupSizeY >= 4u &&
      limits.maxComputeWorkgroupStorageSize >= 14720u;
}

bool qwen3_q16_device_supported() {
  constexpr uint32_t kQ16StorageBytes = 512u * 4u * sizeof(float) +
      512u * 4u * sizeof(uint16_t) + 128u * 2u * sizeof(float) +
      3u * 16u * sizeof(float);
  const auto* context = get_default_webgpu_context();
  WGPULimits limits = {};
  return context != nullptr && context->shader_f16_supported &&
      wgpuDeviceGetLimits(context->device, &limits) == WGPUStatus_Success &&
      limits.maxComputeWorkgroupSizeX >= 16u &&
      limits.maxComputeWorkgroupSizeY >= 8u &&
      limits.maxComputeInvocationsPerWorkgroup >= 128u &&
      limits.maxComputeWorkgroupStorageSize >= kQ16StorageBytes &&
      limits.maxStorageBuffersPerShaderStage >= 4u;
}

void load_sdpa_module(Module& module, bool f16_kv) {
  if (!f16_kv) {
    ASSERT_EQ(module.load_forward(), Error::Ok);
    return;
  }
  executorch::runtime::BackendOptions<1> options;
  ASSERT_EQ(options.set_option("enable_f16_kv_cache", true), Error::Ok);
  executorch::runtime::LoadBackendOptionsMap option_map;
  ASSERT_EQ(option_map.set_options("VulkanBackend", options.view()), Error::Ok);
  ASSERT_EQ(module.load_forward(nullptr, nullptr, &option_map), Error::Ok);
}

void run_k16_sdpa(
    Module& module,
    int s,
    const char* prefix,
    int hq = kK16Hq,
    int hkv = kK16Hkv,
    int d = kK16D,
    bool prime = false,
    float max_error_limit = 3e-3f,
    bool initial = false) {
  const std::string suffix = initial ? ".initial."
      : prime                        ? ".prime."
                                     : ".S" + std::to_string(s) + ".";
  const std::string base = g_dir + "/" + prefix + suffix;
  auto q = read_bin(base + "q.bin");
  auto k = read_bin(base + "k.bin");
  auto v = read_bin(base + "v.bin");
  auto control = read_bin(base + "control.bin");
  auto golden = read_bin(base + "golden.bin");
  ASSERT_FALSE(
      q.empty() || k.empty() || v.empty() || control.empty() || golden.empty());
  auto tq = make_tensor_ptr({1, s, hq, d}, std::move(q));
  auto tk = make_tensor_ptr({1, s, hkv, d}, std::move(k));
  auto tv = make_tensor_ptr({1, s, hkv, d}, std::move(v));
  const int control_size = static_cast<int>(control.size());
  auto tcontrol = make_tensor_ptr({1, control_size}, std::move(control));
  auto result =
      module.forward({EValue(tq), EValue(tk), EValue(tv), EValue(tcontrol)});
  ASSERT_TRUE(
      result.ok() && result.get().size() == 1 && result.get()[0].isTensor())
      << prefix << " S=" << s << " forward failed";
  const auto& output = result.get()[0].toTensor();
  const size_t token_width = static_cast<size_t>(hq) * d;
  const size_t numel = static_cast<size_t>(s) * token_width;
  ASSERT_EQ(static_cast<size_t>(output.numel()), numel);
  std::vector<float> got(
      output.const_data_ptr<float>(), output.const_data_ptr<float>() + numel);
  ASSERT_EQ(got.size(), golden.size());
  EXPECT_LT(max_err(got, golden), max_error_limit)
      << prefix << " S=" << s << " full output";
  const std::set<int> tokens = {
      0, std::min(15, s - 1), std::min(16, s - 1), s - 1};
  for (int token : tokens) {
    float token_error = 0.0f;
    const size_t begin = static_cast<size_t>(token) * token_width;
    for (size_t i = begin; i < begin + token_width; ++i) {
      token_error = std::fmax(token_error, std::fabs(got[i] - golden[i]));
    }
    EXPECT_LT(token_error, max_error_limit)
        << prefix << " S=" << s << " causal token=" << token;
  }
}

void prime_k16_sdpa(
    Module& module,
    const char* prefix,
    int hq = kK16Hq,
    int hkv = kK16Hkv,
    int d = kK16D,
    float max_error_limit = 3e-3f) {
  run_k16_sdpa(module, 12, prefix, hq, hkv, d, true, max_error_limit);
}

#ifdef WGPU_BACKEND_ENABLE_PROFILING
void expect_sdpa_route(
    const std::vector<std::string>& names,
    int s,
    bool expect_k16,
    const char* k16_kernel_name = "sdpa_streaming_attention_k16_causal_bound") {
  const bool expect_fd = s == 1;
  const bool expect_materialized = !expect_fd && !expect_k16;
  EXPECT_EQ(std::count(names.begin(), names.end(), "update_cache"), 2);
  EXPECT_EQ(
      std::count(names.begin(), names.end(), k16_kernel_name),
      expect_k16 ? 1 : 0);
  EXPECT_EQ(
      std::count(names.begin(), names.end(), "fd_split"), expect_fd ? 1 : 0);
  EXPECT_EQ(
      std::count(names.begin(), names.end(), "fd_reduce"), expect_fd ? 1 : 0);
  EXPECT_EQ(
      std::count(names.begin(), names.end(), "sdpa_compute_attn_weights"),
      expect_materialized ? 1 : 0);
  EXPECT_EQ(
      std::count(names.begin(), names.end(), "sdpa_softmax"),
      expect_materialized ? 1 : 0);
  EXPECT_EQ(
      std::count(names.begin(), names.end(), "sdpa_compute_out"),
      expect_materialized ? 1 : 0);
  EXPECT_EQ(
      names.size(),
      static_cast<size_t>(2 + (expect_k16 ? 1 : (expect_fd ? 2 : 3))));
}
#endif

void run_combined_routes(Module& m, int s) {
  const std::string b = g_dir + "/combined_routes.S" + std::to_string(s) + ".";
  auto x = read_bin(b + "x.bin");
  auto q = read_bin(b + "q.bin");
  auto k = read_bin(b + "k.bin");
  auto v = read_bin(b + "v.bin");
  auto kc = read_bin(b + "kc.bin");
  auto vc = read_bin(b + "vc.bin");
  auto golden = read_bin(b + "golden.bin");
  ASSERT_FALSE(
      x.empty() || q.empty() || k.empty() || v.empty() || kc.empty() ||
      vc.empty() || golden.empty())
      << "missing combined_routes.S" << s;
  auto tx = make_tensor_ptr({s, kLinK}, std::move(x));
  auto tq = make_tensor_ptr({1, s, kSdHq, kSdD}, std::move(q));
  auto tk = make_tensor_ptr({1, s, kSdHkv, kSdD}, std::move(k));
  auto tv = make_tensor_ptr({1, s, kSdHkv, kSdD}, std::move(v));
  auto tkc = make_tensor_ptr({1, kSdCmax, kSdHkv, kSdD}, std::move(kc));
  auto tvc = make_tensor_ptr({1, kSdCmax, kSdHkv, kSdD}, std::move(vc));
  auto result = m.forward(
      {EValue(tx),
       EValue(tq),
       EValue(tk),
       EValue(tv),
       EValue(tkc),
       EValue(tvc)});
  ASSERT_TRUE(result.ok()) << "combined routes S=" << s
                           << " forward failed (err=" << (int)result.error()
                           << ")";
  const float* attn = nullptr;
  const size_t numel = static_cast<size_t>(s) * kSdHq * kSdD;
  for (const auto& output : result.get()) {
    if (!output.isTensor()) {
      continue;
    }
    const auto& tensor = output.toTensor();
    if (tensor.dim() == 4 && tensor.size(1) == s && tensor.size(2) == kSdHq &&
        tensor.size(3) == kSdD) {
      attn = tensor.const_data_ptr<float>();
      break;
    }
  }
  ASSERT_NE(attn, nullptr);
  const std::vector<float> got(attn, attn + numel);
  EXPECT_LT(max_err(got, golden), 1e-2f) << "combined_routes S=" << s;
}

// Dynamic embedding: int64 token ids [N] -> [N, kEmbDim] fp32. The int64 host
// input exercises copy_inputs' int64->int32 narrow path under dynamic shapes.
constexpr int kEmbDim = 64;
// Run emb_dyn at N tokens on an already-loaded module (so it can be reused
// across N), and compare to the golden.
void run_embedding(Module& m, int n, const char* prefix = "emb_dyn") {
  const std::string b = g_dir + "/" + prefix + ".S" + std::to_string(n) + ".";
  std::ifstream f(b + "idx.bin", std::ios::binary | std::ios::ate);
  ASSERT_TRUE(f.good()) << "missing " << prefix << ".S" << n;
  const std::streamsize nb = f.tellg();
  ASSERT_GE(nb, 0) << "missing " << prefix << ".S" << n;
  f.seekg(0);
  std::vector<int64_t> idx(static_cast<size_t>(nb) / sizeof(int64_t));
  f.read(reinterpret_cast<char*>(idx.data()), nb);
  ASSERT_EQ(idx.size(), static_cast<size_t>(n))
      << "wrong " << prefix << " idx size S" << n;
  auto golden = read_bin(b + "golden.bin");
  auto t = make_tensor_ptr({n}, std::move(idx)); // int64 (Long) host input
  auto r = m.forward({EValue(t)});
  ASSERT_TRUE(r.ok() && !r.get().empty() && r.get()[0].isTensor())
      << prefix << " N=" << n
      << " forward failed (err=" << (r.ok() ? 0 : (int)r.error()) << ")";
  const auto& out = r.get()[0].toTensor();
  const size_t numel = static_cast<size_t>(n) * kEmbDim;
  ASSERT_EQ(static_cast<size_t>(out.numel()), numel)
      << prefix << " N=" << n << " output numel mismatch";
  std::vector<float> got(
      out.const_data_ptr<float>(), out.const_data_ptr<float>() + numel);
  const float e = max_err(got, golden);
  EXPECT_LT(e, 5e-3f) << prefix << " N=" << n << " max_err=" << e;
}

void check_embedding(int n) {
  Module m(g_dir + "/emb_dyn.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load emb_dyn.pte";
  run_embedding(m, n);
}

// Dynamic RoPE: xq[1,s,nh,hd] xk[1,s,nkv,hd] freqs[s,hd/2] -> xq_out/xk_out
// (2 outputs, selected by head count nh != nkv).
constexpr int kRopeNH = 8, kRopeNKV = 2, kRopeHD = 64;
// Run rope_dyn at seq-len s on an already-loaded module (so it can be reused
// across s), comparing xq_out/xk_out (selected by head count) to the goldens.
void run_rope(Module& m, int s) {
  const std::string b = g_dir + "/rope_dyn.S" + std::to_string(s) + ".";
  auto xq = read_bin(b + "xq.bin");
  auto xk = read_bin(b + "xk.bin");
  auto fc = read_bin(b + "fc.bin");
  auto fs = read_bin(b + "fs.bin");
  auto gq = read_bin(b + "gq.bin");
  auto gk = read_bin(b + "gk.bin");
  ASSERT_FALSE(
      xq.empty() || xk.empty() || fc.empty() || fs.empty() || gq.empty() ||
      gk.empty())
      << "missing rope_dyn.S" << s;
  auto txq = make_tensor_ptr({1, s, kRopeNH, kRopeHD}, std::move(xq));
  auto txk = make_tensor_ptr({1, s, kRopeNKV, kRopeHD}, std::move(xk));
  auto tfc = make_tensor_ptr({s, kRopeHD / 2}, std::move(fc));
  auto tfs = make_tensor_ptr({s, kRopeHD / 2}, std::move(fs));
  auto r = m.forward({EValue(txq), EValue(txk), EValue(tfc), EValue(tfs)});
  ASSERT_TRUE(r.ok()) << "rope S=" << s
                      << " forward failed (err=" << (int)r.error() << ")";
  // Select xq_out (nh heads) and xk_out (nkv heads) by shape.
  const float *oq = nullptr, *okp = nullptr;
  for (size_t i = 0; i < r.get().size(); i++) {
    if (!r.get()[i].isTensor()) {
      continue;
    }
    const auto& t = r.get()[i].toTensor();
    if (t.dim() == 4 && t.size(1) == s && t.size(3) == kRopeHD) {
      if (t.size(2) == kRopeNH) {
        oq = t.const_data_ptr<float>();
      } else if (t.size(2) == kRopeNKV) {
        okp = t.const_data_ptr<float>();
      }
    }
  }
  ASSERT_TRUE(oq != nullptr && okp != nullptr)
      << "rope S=" << s << ": missing xq_out/xk_out by shape";
  std::vector<float> gotq(oq, oq + static_cast<size_t>(s) * kRopeNH * kRopeHD);
  std::vector<float> gotk(
      okp, okp + static_cast<size_t>(s) * kRopeNKV * kRopeHD);
  const float e = std::fmax(max_err(gotq, gq), max_err(gotk, gk));
  EXPECT_LT(e, 1e-3f) << "rope_dyn S=" << s << " max_err=" << e;
}

void check_rope(int s) {
  Module m(g_dir + "/rope_dyn.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load rope_dyn.pte";
  run_rope(m, s);
}

// Dynamic select_copy(0,-1): input [2,1,S,kHidden] -> output [1,S,kHidden]. The
// negative index resolves against the (static) leading dim live; the dynamic S
// flows to the output, so the resize hook recomputes its dispatch each S.
constexpr int kSelLead = 2;
// Run dyn_select at seq-len s on an already-loaded module (so it can be reused
// across s), and compare to the golden.
void run_select(Module& m, int s) {
  const std::string base = g_dir + "/dyn_select.S" + std::to_string(s);
  auto input = read_bin(base + ".input.bin");
  auto golden = read_bin(base + ".golden.bin");
  ASSERT_FALSE(input.empty() || golden.empty()) << "missing dyn_select.S" << s;
  auto t = make_tensor_ptr({kSelLead, 1, s, kHidden}, std::move(input));
  auto r = m.forward({EValue(t)});
  ASSERT_TRUE(r.ok() && !r.get().empty() && r.get()[0].isTensor())
      << "select S=" << s
      << " forward failed (err=" << (r.ok() ? 0 : (int)r.error()) << ")";
  const auto& out = r.get()[0].toTensor();
  const size_t numel = static_cast<size_t>(s) * kHidden;
  ASSERT_EQ(static_cast<size_t>(out.numel()), numel)
      << "select S=" << s << " output numel mismatch";
  std::vector<float> got(
      out.const_data_ptr<float>(), out.const_data_ptr<float>() + numel);
  const float e = max_err(got, golden);
  EXPECT_LT(e, 1e-3f) << "dyn_select S=" << s << " max_err=" << e;
}

void check_select(int s) {
  Module m(g_dir + "/dyn_select.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_select.pte";
  run_select(m, s);
}

} // namespace

// A + B: single dynamic rms_norm at S = MAXS .. 1 (fresh module load each S).
TEST(DynamicShape, RmsNormFreshLoad) {
  for (int s : {128, 64, 8, 1}) {
    Module m(g_dir + "/dyn_rms.pte");
    ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_rms.pte";
    check_s(m, "dyn_rms", s);
  }
}

// C: ONE loaded graph reused across S (buffers must not move => bind groups
// stay valid).
TEST(DynamicShape, RmsNormReusedGraph) {
  Module m(g_dir + "/dyn_rms.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_rms.pte";
  for (int s : {128, 1, 64, 8, 128}) {
    check_s(m, "dyn_rms", s);
  }
}

TEST(DynamicShape, Conv1dReusedGraph) {
  Module module(g_dir + "/dyn_conv1d.pte");
  ASSERT_EQ(module.load_forward(), Error::Ok) << "load dyn_conv1d.pte";
  for (int length : {16, 9, 5, 16}) {
    check_conv1d(module, length);
  }
}

TEST(DynamicShape, GeluCrosses2dDispatchBoundary) {
  if (std::getenv("WEBGPU_TEST_HEAVY") == nullptr) {
    GTEST_SKIP() << "WEBGPU_TEST_HEAVY not set";
  }
  Module module(g_dir + "/dyn_gelu_2d.pte");
  ASSERT_EQ(module.load_forward(), Error::Ok) << "load dyn_gelu_2d.pte";
  for (int elements :
       {kGelu2dDispatchBoundary,
        kGeluOld1dDispatchCap,
        kGelu2dDispatchBoundary}) {
    check_gelu_2d(module, elements);
  }
}

// E: expand_copy with SymInt targets, -1 targets, a bool attention mask
// expanded to [1, -1, S, S], and a fixed-shape input following a SymInt target,
// on ONE loaded graph shrinking and growing S.
TEST(DynamicShape, ExpandCopyReusedGraph) {
  Module m(g_dir + "/dyn_expand_copy.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_expand_copy.pte";
  for (int s : {128, 7, 1, 125, 7}) {
    check_outputs(
        m,
        "dyn_expand_copy",
        s,
        {1, 1, s, kHidden},
        {{1, 3, s, kHidden}, {1, 1, s, s}, {2, 1, s, 1}},
        1e-6f);
  }
}

// E2: arange(S) with a SymInt end and sum / S with a SymInt divisor
// (scalar_tensor(sym_size)) on ONE loaded graph shrinking and growing S.
TEST(DynamicShape, SymIntScalarsReusedGraph) {
  Module m(g_dir + "/dyn_symint_scalars.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_symint_scalars.pte";
  for (int s : {128, 7, 1, 125, 7}) {
    check_outputs(
        m,
        "dyn_symint_scalars",
        s,
        {1, 1, s, kHidden},
        {{1, 1, s, kHidden}, {1, 1, 1, kHidden}},
        1e-4f);
  }
}

// E3: int64 tokens [1, S] -> embedding -> view + permute into heads ->
// softmax(q q^T) @ q (contracting over the dynamic S) + full_like -> permute
// back, on ONE loaded graph shrinking and growing S.
constexpr int kAttnHidden = 32;
TEST(DynamicShape, TokenAttentionReusedGraph) {
  Module m(g_dir + "/dyn_token_attention.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_token_attention.pte";
  for (int s : {16, 5, 1, 12, 5}) {
    const std::string b =
        g_dir + "/dyn_token_attention.S" + std::to_string(s) + ".";
    std::ifstream f(b + "idx.bin", std::ios::binary);
    ASSERT_TRUE(f.good()) << "missing dyn_token_attention.S" << s;
    std::vector<int64_t> idx(static_cast<size_t>(s));
    f.read(reinterpret_cast<char*>(idx.data()), s * sizeof(int64_t));
    auto t = make_tensor_ptr({1, s}, std::move(idx));
    auto r = m.forward({EValue(t)});
    ASSERT_TRUE(r.ok()) << "dyn_token_attention S=" << s << " forward failed";
    expect_output(
        r.get()[0].toTensor(),
        {1, s, kAttnHidden},
        b + "golden.bin",
        1e-4f,
        "dyn_token_attention S=" + std::to_string(s));
  }
}

// C2: grow-only reuse — one loaded rms graph run smallest -> largest, so the
// FIRST resize grows the dispatch (every other reuse test starts at MAXS and
// only shrinks; this catches a hook with a shrink-only short-circuit).
TEST(DynamicShape, RmsNormGrowReused) {
  Module m(g_dir + "/dyn_rms.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_rms.pte";
  for (int s : {1, 8, 64, 128}) {
    check_s(m, "dyn_rms", s);
  }
}

// D: static rms_norm (no dynamic dim) — regression that the static path is
// unchanged.
TEST(DynamicShape, StaticRmsNorm) {
  Module m(g_dir + "/static_rms.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load static_rms.pte";
  check_s(m, "static_rms", 8);
}

// F: 2-op chain rms(rms(x)) — resize cascade.
TEST(DynamicShape, RmsChainCascade) {
  for (int s : {128, 16, 1}) {
    Module m(g_dir + "/dyn_rms_chain.pte");
    ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_rms_chain.pte";
    check_s(m, "dyn_rms_chain", s);
  }
}

// F2: cascade graph REUSED across S — one loaded rms(rms(x)) graph run across S
// (op1's output-resize feeds op2's input-resize on a persistent graph; the
// single-op reuse tests don't cover an inter-op resize cascade under reuse).
TEST(DynamicShape, RmsChainCascadeReusedGraph) {
  Module m(g_dir + "/dyn_rms_chain.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_rms_chain.pte";
  for (int s : {128, 16, 1, 128}) {
    check_s(m, "dyn_rms_chain", s);
  }
}

// G: rms(x)+x residual — cross-op (rms -> add) cascade.
TEST(DynamicShape, RmsResidualCascade) {
  for (int s : {128, 32, 1}) {
    Module m(g_dir + "/dyn_residual.pte");
    ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_residual.pte";
    check_s(m, "dyn_residual", s);
  }
}

// H: rms(x)*x — exercises the mul op resize.
TEST(DynamicShape, RmsMul) {
  for (int s : {128, 32, 1}) {
    Module m(g_dir + "/dyn_rmsmul.pte");
    ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_rmsmul.pte";
    check_s(m, "dyn_rmsmul", s);
  }
}

// I0: dynamic fp32 linear preserves bias across repeated resizes.
TEST(DynamicShape, Fp32LinearVec4BiasedReusedGraph) {
  check_fp32_linear_reused("dyn_linear_fp32_vec4_bias", 64);
}

TEST(DynamicShape, Fp32LinearVec4UnbiasedReusedGraph) {
  check_fp32_linear_reused("dyn_linear_fp32_vec4_no_bias", 64);
}

TEST(DynamicShape, Fp32LinearTiledBiasedReusedGraph) {
  check_fp32_linear_reused("dyn_linear_fp32_tiled_bias", 63);
}

TEST(DynamicShape, Fp32LinearTiledUnbiasedReusedGraph) {
  check_fp32_linear_reused("dyn_linear_fp32_tiled_no_bias", 63);
}

// I: dynamic 4-bit quantized linear (prefill GEMM) at several M.
TEST(DynamicShape, QuantizedLinear) {
  for (int m_rows : {128, 32, 1}) {
    check_linear(m_rows);
  }
}

// I2: dynamic linear reusing ONE loaded graph across M (buffers must not move
// => bind groups stay valid; the resize hook recomputes dispatch each M).
TEST(DynamicShape, QuantizedLinearReusedGraph) {
  Module m(g_dir + "/dyn_linear.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_linear.pte";
  for (int m_rows : {128, 32, 1, 128}) {
    run_linear(m, m_rows, "dyn_linear", kLinN);
  }
}

// I3: K=72 disables Steel; N=2048 forces shmem for M>1 and bicol for M=1.
TEST(DynamicShape, QuantizedLinearShmem) {
  for (int m_rows : {128, 32, 1}) {
    check_linear_shmem(m_rows);
  }
}

// I4: shmem-routed linear reusing ONE loaded graph across M.
TEST(DynamicShape, QuantizedLinearShmemReusedGraph) {
  Module m(g_dir + "/dyn_linear_shmem.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_linear_shmem.pte";
  for (int m_rows : {128, 32, 1, 128}) {
    run_linear(m, m_rows, "dyn_linear_shmem", kLinNShmem, kLinAltK);
  }
}

// I4b: one loaded graph across every 4-bit linear route band: the multi-token
// subgroup GEMV (M <= 8), short-M split-K (M <= 64), split-K (M <= 256), the
// tiled GEMM, and decode.
TEST(DynamicShape, QuantizedLinearRouteBandsReusedGraph) {
  Module m(g_dir + "/dyn_linear_routes.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_linear_routes.pte";
  for (int m_rows :
       {300, 256, 200, 65, 64, 25, 24, 20, 9, 8, 7, 2, 1, 300, 1, 20}) {
    run_linear(m, m_rows, "dyn_linear_routes", 512, 1024);
  }
}

// I5: K=72 disables Steel; N=128 keeps the tiled fallback for M>1.
TEST(DynamicShape, QuantizedLinearTiled) {
  for (int m_rows : {128, 32, 1}) {
    check_linear_tiled(m_rows);
  }
}

TEST(DynamicShape, QuantizedLinearTiledReusedGraph) {
  Module m(g_dir + "/dyn_linear_tiled.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_linear_tiled.pte";
  for (int m_rows : {128, 1, 32, 1, 128}) {
    run_linear(m, m_rows, "dyn_linear_tiled", kLinN, kLinAltK);
  }
}

// The first max-shape execution does not invoke resize hooks. This sequence
// therefore checks both initial QKV route selection and max/decode transitions.
TEST(DynamicShape, QkvRoutesReusedGraph) {
  Module m(g_dir + "/qkv_routes.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load qkv_routes.pte";
  for (int m_rows : {kQkvMaxM, 1, kQkvMaxM}) {
    run_qkv_routes(m, m_rows);
  }
}

TEST(DynamicShape, QuantizedLinearBk64ReusedGraphAndFallbacks) {
  Module candidate(g_dir + "/dyn_linear_bk64.pte");
  ASSERT_EQ(candidate.load_forward(), Error::Ok) << "load dyn_linear_bk64.pte";
  for (int m_rows : {512, 511, 508, 128, 127, 1, 508, 512}) {
    run_bk64_linear(candidate, m_rows, "dyn_linear_bk64");
  }

  Module gate(g_dir + "/dyn_linear_bk64_gate.pte");
  ASSERT_EQ(gate.load_forward(), Error::Ok);
  for (int m_rows : {512, 508, 128}) {
    run_bk64_linear(gate, m_rows, "dyn_linear_bk64_gate", kBk64K, kBk64GateN);
  }

  Module down(g_dir + "/dyn_linear_bk64_down.pte");
  ASSERT_EQ(down.load_forward(), Error::Ok);
  for (int m_rows : {512, 508, 128}) {
    run_bk64_linear(
        down,
        m_rows,
        "dyn_linear_bk64_down",
        kBk64DownK,
        kBk64N,
        kBk64DownAtol,
        kBk64DownRtol,
        kBk64DownNrmse,
        kBk64DownTailNrmse);
  }

  Module group32(g_dir + "/dyn_linear_bk64_group32.pte");
  ASSERT_EQ(group32.load_forward(), Error::Ok);
  run_bk64_linear(group32, 128, "dyn_linear_bk64_group32");

  Module bias(g_dir + "/dyn_linear_bk64_bias.pte");
  ASSERT_EQ(bias.load_forward(), Error::Ok);
  run_bk64_linear(bias, 128, "dyn_linear_bk64_bias");

  Module kv_shape(g_dir + "/dyn_linear_bk64_kv_shape.pte");
  ASSERT_EQ(kv_shape.load_forward(), Error::Ok);
  run_bk64_linear(kv_shape, 128, "dyn_linear_bk64_kv_shape", kBk64K, kBk64KvN);
}

TEST(DynamicShape, QuantizedLinearBk64QkvReusedGraphAndFallbacks) {
  Module candidate(g_dir + "/dyn_qkv_bk64.pte");
  ASSERT_EQ(candidate.load_forward(), Error::Ok) << "load dyn_qkv_bk64.pte";
  for (int m_rows : {512, 511, 508, 128, 127, 16, 2, 1, 508, 512}) {
    run_bk64_qkv(candidate, m_rows, "dyn_qkv_bk64");
  }

  Module group32(g_dir + "/dyn_qkv_bk64_group32.pte");
  ASSERT_EQ(group32.load_forward(), Error::Ok);
  run_bk64_qkv(group32, 128, "dyn_qkv_bk64_group32");

  Module bias(g_dir + "/dyn_qkv_bk64_bias.pte");
  ASSERT_EQ(bias.load_forward(), Error::Ok);
  run_bk64_qkv(bias, 128, "dyn_qkv_bk64_bias");

  Module wrong_width(g_dir + "/dyn_qkv_bk64_wrong_width.pte");
  ASSERT_EQ(wrong_width.load_forward(), Error::Ok);
  run_bk64_qkv(
      wrong_width, 128, "dyn_qkv_bk64_wrong_width", kBk64N, kBk64N, kBk64KvN);

  Module different_input(g_dir + "/dyn_qkv_bk64_different_input.pte");
  ASSERT_EQ(different_input.load_forward(), Error::Ok);
  run_bk64_qkv(
      different_input,
      128,
      "dyn_qkv_bk64_different_input",
      kBk64N,
      kBk64KvN,
      kBk64KvN,
      true);

  Module fallback_max_m(g_dir + "/dyn_qkv_bk64_maxm511.pte");
  ASSERT_EQ(fallback_max_m.load_forward(), Error::Ok)
      << "load dyn_qkv_bk64_maxm511.pte";
  for (int m_rows : {511, 1}) {
    run_bk64_qkv(fallback_max_m, m_rows, "dyn_qkv_bk64_maxm511");
  }
}

#ifdef WGPU_BACKEND_ENABLE_PROFILING
TEST(DynamicShape, QkvLiveRoutesProfile) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !context->shader_f16_supported) {
    GTEST_SKIP() << "timestamp queries or shader-f16 unavailable";
  }
  Module m(g_dir + "/qkv_routes.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load qkv_routes.pte";
  for (int m_rows : {kQkvMaxM, 1, kQkvMaxM}) {
    run_qkv_routes(m, m_rows);
    const auto names = current_profile_names();
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "linear_q4gsw_bk64_qkv"), 0);
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "linear_q4gsw_coop4_bicol"),
        m_rows == 1 ? 3 : 0);
    EXPECT_EQ(
        std::count_if(
            names.begin(),
            names.end(),
            [](const std::string& name) {
              return name.rfind("linear_q4gsw", 0) == 0;
            }),
        3);
  }
}

TEST(DynamicShape, QkvBk64LiveRoutesProfile) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !context->shader_f16_supported) {
    GTEST_SKIP() << "timestamp queries or shader-f16 unavailable";
  }
  WGPULimits limits = {};
  if (wgpuDeviceGetLimits(context->device, &limits) != WGPUStatus_Success ||
      limits.maxComputeInvocationsPerWorkgroup < 256u ||
      limits.maxComputeWorkgroupSizeX < 16u ||
      limits.maxComputeWorkgroupSizeY < 16u ||
      limits.maxComputeWorkgroupStorageSize < 16384u ||
      limits.maxComputeWorkgroupsPerDimension < 384u) {
    GTEST_SKIP() << "BK64 workgroup limits unavailable";
  }
  Module module(g_dir + "/qkv_bk64_routes.pte");
  ASSERT_EQ(module.load_forward(), Error::Ok);
  for (int m_rows : {kQkvBk64MaxM, 1, kQkvBk64MaxM}) {
    run_qkv_bk64_routes(module, m_rows);
    const auto names = current_profile_names();
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "linear_q4gsw_bk64_qkv"),
        m_rows > 1 ? 1 : 0);
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "linear_q4gsw_coop4_bicol"),
        m_rows == 1 ? 3 : 0);
    EXPECT_EQ(std::count(names.begin(), names.end(), "linear_q4gsw_bk64"), 0);
    EXPECT_EQ(std::count(names.begin(), names.end(), "linear_q4gsw_steel"), 0);
    EXPECT_EQ(std::count(names.begin(), names.end(), "linear_q4gsw_shmem"), 0);
    EXPECT_EQ(std::count(names.begin(), names.end(), "linear_q4gsw_tiled"), 0);
  }
}

void expect_single_q4_profile(
    const char* expected_name,
    uint32_t expected_x,
    const char* fixture,
    int m_rows) {
  const auto* context = get_default_webgpu_context();
  ASSERT_NE(context, nullptr);
  ASSERT_NE(context->querypool, nullptr);
  const auto& profile = context->querypool->results();
  const auto is_q4 = [](const auto& duration) {
    return duration.kernel_name.rfind("linear_q4gsw", 0) == 0;
  };
  ASSERT_EQ(std::count_if(profile.begin(), profile.end(), is_q4), 1)
      << fixture << " M=" << m_rows;
  const auto active = std::find_if(profile.begin(), profile.end(), is_q4);
  ASSERT_NE(active, profile.end());
  EXPECT_EQ(active->kernel_name, expected_name) << fixture << " M=" << m_rows;
  EXPECT_EQ(active->global_wg[0], expected_x) << fixture << " M=" << m_rows;
  EXPECT_EQ(active->global_wg[1], 1u) << fixture << " M=" << m_rows;
}

TEST(DynamicShape, QuantizedLinearBk64ProfileSoleWriter) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !context->shader_f16_supported) {
    GTEST_SKIP() << "BK64 timestamp or shader-f16 capability unavailable";
  }
  WGPULimits limits = {};
  if (wgpuDeviceGetLimits(context->device, &limits) != WGPUStatus_Success ||
      limits.maxComputeInvocationsPerWorkgroup < 256u ||
      limits.maxComputeWorkgroupStorageSize < 16384u ||
      limits.maxComputeWorkgroupsPerDimension < 1024u) {
    GTEST_SKIP() << "BK64 workgroup limits unavailable";
  }

  Module candidate(g_dir + "/dyn_linear_bk64.pte");
  ASSERT_EQ(candidate.load_forward(), Error::Ok);
  for (int m_rows : {512, 511, 508, 128, 127, 1, 508, 512}) {
    run_bk64_linear(candidate, m_rows, "dyn_linear_bk64");
    const char* expected = m_rows == 1 ? "linear_q4gsw_coop4_bicol"
        : (m_rows == 128 || m_rows == 508 || m_rows == 512)
        ? "linear_q4gsw_bk64"
        : "linear_q4gsw_steel";
    const uint32_t expected_x = m_rows == 1 ? 1024u
        : (m_rows == 128 || m_rows == 127)  ? 64u
                                            : 256u;
    expect_single_q4_profile(expected, expected_x, "dyn_linear_bk64", m_rows);
  }

  Module gate(g_dir + "/dyn_linear_bk64_gate.pte");
  ASSERT_EQ(gate.load_forward(), Error::Ok);
  for (int m_rows : {512, 508, 128}) {
    run_bk64_linear(gate, m_rows, "dyn_linear_bk64_gate", kBk64K, kBk64GateN);
    expect_single_q4_profile(
        "linear_q4gsw_bk64",
        m_rows == 128 ? 256u : 1024u,
        "dyn_linear_bk64_gate",
        m_rows);
  }

  Module down(g_dir + "/dyn_linear_bk64_down.pte");
  ASSERT_EQ(down.load_forward(), Error::Ok);
  for (int m_rows : {512, 508, 128}) {
    run_bk64_linear(
        down,
        m_rows,
        "dyn_linear_bk64_down",
        kBk64DownK,
        kBk64N,
        kBk64DownAtol,
        kBk64DownRtol,
        kBk64DownNrmse,
        kBk64DownTailNrmse);
    expect_single_q4_profile(
        "linear_q4gsw_bk64",
        m_rows == 128 ? 64u : 256u,
        "dyn_linear_bk64_down",
        m_rows);
  }

  struct NegativeRoute {
    const char* fixture;
    int n;
    uint32_t expected_x;
  };
  for (const auto& negative : std::vector<NegativeRoute>{
           {"dyn_linear_bk64_group32", kBk64N, 64u},
           {"dyn_linear_bk64_bias", kBk64N, 64u},
           {"dyn_linear_bk64_kv_shape", kBk64KvN, 16u}}) {
    Module module(g_dir + "/" + negative.fixture + ".pte");
    ASSERT_EQ(module.load_forward(), Error::Ok) << negative.fixture;
    run_bk64_linear(module, 128, negative.fixture, kBk64K, negative.n);
    expect_single_q4_profile(
        "linear_q4gsw_steel", negative.expected_x, negative.fixture, 128);
  }
}

TEST(DynamicShape, QuantizedLinearBk64QkvProfileSoleWriter) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !context->shader_f16_supported) {
    GTEST_SKIP() << "QKV timestamp or shader-f16 capability unavailable";
  }
  WGPULimits limits = {};
  if (wgpuDeviceGetLimits(context->device, &limits) != WGPUStatus_Success ||
      limits.maxComputeInvocationsPerWorkgroup < 256u ||
      limits.maxComputeWorkgroupSizeX < 16u ||
      limits.maxComputeWorkgroupSizeY < 16u ||
      limits.maxComputeWorkgroupStorageSize < 16384u ||
      limits.maxComputeWorkgroupsPerDimension < 384u) {
    GTEST_SKIP() << "QKV workgroup limits unavailable";
  }
  const auto q4_profiles = [&]() {
    std::vector<std::string> names;
    for (const auto& duration : context->querypool->results()) {
      if (duration.kernel_name.rfind("linear_q4gsw", 0) == 0) {
        names.push_back(duration.kernel_name);
      }
    }
    return names;
  };

  Module candidate(g_dir + "/dyn_qkv_bk64.pte");
  ASSERT_EQ(candidate.load_forward(), Error::Ok);
  for (int m_rows : {512, 508, 128}) {
    run_bk64_qkv(candidate, m_rows, "dyn_qkv_bk64");
    const auto names = q4_profiles();
    ASSERT_EQ(names.size(), 1) << "M=" << m_rows;
    EXPECT_EQ(names[0], "linear_q4gsw_bk64_qkv") << "M=" << m_rows;
    const auto& profile = context->querypool->results();
    const auto active =
        std::find_if(profile.begin(), profile.end(), [](const auto& d) {
          return d.kernel_name == "linear_q4gsw_bk64_qkv";
        });
    ASSERT_NE(active, profile.end());
    EXPECT_EQ(active->global_wg[0], m_rows == 128 ? 96u : 384u);
    EXPECT_EQ(active->global_wg[1], 1u);
  }

  for (int m_rows : {511, 127, 16, 2}) {
    run_bk64_qkv(candidate, m_rows, "dyn_qkv_bk64");
    const auto names = q4_profiles();
    ASSERT_EQ(names.size(), 3) << "M=" << m_rows;
    EXPECT_FALSE(contains_name(names, "linear_q4gsw_bk64_qkv"));
    EXPECT_EQ(std::count(names.begin(), names.end(), "linear_q4gsw_steel"), 3)
        << "M=" << m_rows;
  }

  run_bk64_qkv(candidate, 1, "dyn_qkv_bk64");
  const auto decode_names = q4_profiles();
  ASSERT_EQ(decode_names.size(), 3);
  EXPECT_EQ(
      std::count(
          decode_names.begin(), decode_names.end(), "linear_q4gsw_coop4_bicol"),
      3);
  EXPECT_FALSE(contains_name(decode_names, "linear_q4gsw_bk64_qkv"));

  for (int m_rows : {508, 512}) {
    run_bk64_qkv(candidate, m_rows, "dyn_qkv_bk64");
    const auto names = q4_profiles();
    ASSERT_EQ(names.size(), 1) << "re-entry M=" << m_rows;
    EXPECT_EQ(names[0], "linear_q4gsw_bk64_qkv") << "re-entry M=" << m_rows;
  }

  struct NegativeRoute {
    const char* fixture;
    int q_width;
    int k_width;
    bool separate_v_input;
  };
  for (const auto& negative : std::vector<NegativeRoute>{
           {"dyn_qkv_bk64_group32", kBk64N, kBk64KvN, false},
           {"dyn_qkv_bk64_bias", kBk64N, kBk64KvN, false},
           {"dyn_qkv_bk64_wrong_width", kBk64N, kBk64N, false},
           {"dyn_qkv_bk64_different_input", kBk64N, kBk64KvN, true}}) {
    Module module(g_dir + "/" + negative.fixture + ".pte");
    ASSERT_EQ(module.load_forward(), Error::Ok) << negative.fixture;
    run_bk64_qkv(
        module,
        128,
        negative.fixture,
        negative.q_width,
        negative.k_width,
        kBk64KvN,
        negative.separate_v_input);
    const auto names = q4_profiles();
    ASSERT_EQ(names.size(), 3) << negative.fixture;
    EXPECT_FALSE(contains_name(names, "linear_q4gsw_bk64_qkv"))
        << negative.fixture;
  }
}

TEST(DynamicShape, CombinedLiveRoutesProfile) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !k16_device_supported()) {
    GTEST_SKIP() << "timestamp queries or K16 device limits unavailable";
  }
  Module m(g_dir + "/combined_routes.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load combined_routes.pte";
  for (int s : {64, 1, 16, 1, 64}) {
    run_combined_routes(m, s);
    const auto names = current_profile_names();
    ASSERT_EQ(names.size(), s == 1 ? 6 : 7);
    EXPECT_EQ(std::count(names.begin(), names.end(), "add"), 1);
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "linear_q4gsw_coop4_bicol"),
        s == 1 ? 1 : 0);
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "linear_q4gsw_steel"),
        s != 1 ? 1 : 0);
    EXPECT_FALSE(contains_name(names, "linear_q4gsw_shmem"));
    EXPECT_FALSE(contains_name(names, "linear_q4gsw_tiled"));
    EXPECT_EQ(std::count(names.begin(), names.end(), "update_cache"), 2);
    EXPECT_EQ(std::count(names.begin(), names.end(), "fd_split"), s == 1);
    EXPECT_EQ(std::count(names.begin(), names.end(), "fd_reduce"), s == 1);
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "sdpa_compute_attn_weights"),
        s != 1);
    EXPECT_EQ(std::count(names.begin(), names.end(), "sdpa_softmax"), s != 1);
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "sdpa_compute_out"), s != 1);
  }
}

TEST(DynamicShape, StaticRouteProfiles) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported) {
    GTEST_SKIP() << "timestamp queries unavailable";
  }

  Module linear_m1(g_dir + "/static_linear_m1.pte");
  ASSERT_EQ(linear_m1.load_forward(), Error::Ok);
  run_linear(linear_m1, 1, "static_linear_m1", kLinN);
  auto names = current_profile_names();
  ASSERT_EQ(names.size(), 1);
  EXPECT_EQ(
      std::count(names.begin(), names.end(), "linear_q4gsw_coop4_bicol"), 1);

  Module linear_m32(g_dir + "/static_linear_m32.pte");
  ASSERT_EQ(linear_m32.load_forward(), Error::Ok);
  run_linear(linear_m32, 32, "static_linear_m32", kLinN);
  names = current_profile_names();
  ASSERT_EQ(names.size(), 1);
  EXPECT_EQ(std::count(names.begin(), names.end(), "linear_q4gsw_steel"), 1);

  Module linear_shmem(g_dir + "/dyn_linear_shmem.pte");
  ASSERT_EQ(linear_shmem.load_forward(), Error::Ok);
  run_linear(linear_shmem, 128, "dyn_linear_shmem", kLinNShmem, kLinAltK);
  names = current_profile_names();
  ASSERT_EQ(names.size(), 1);
  EXPECT_EQ(std::count(names.begin(), names.end(), "linear_q4gsw_shmem"), 1);

  Module linear_tiled(g_dir + "/dyn_linear_tiled.pte");
  ASSERT_EQ(linear_tiled.load_forward(), Error::Ok);
  run_linear(linear_tiled, 128, "dyn_linear_tiled", kLinN, kLinAltK);
  names = current_profile_names();
  ASSERT_EQ(names.size(), 1);
  EXPECT_EQ(std::count(names.begin(), names.end(), "linear_q4gsw_tiled"), 1);

  Module sdpa_s1(g_dir + "/static_sdpa_s1.pte");
  ASSERT_EQ(sdpa_s1.load_forward(), Error::Ok);
  run_sdpa_case(sdpa_s1, 1, "static_sdpa_s1", kSdHq, kSdHkv, kSdD, kSdCmax);
  names = current_profile_names();
  ASSERT_EQ(names.size(), 4);
  EXPECT_EQ(std::count(names.begin(), names.end(), "fd_split"), 1);
  EXPECT_EQ(std::count(names.begin(), names.end(), "fd_reduce"), 1);

  Module sdpa_s16(g_dir + "/static_sdpa_s16.pte");
  ASSERT_EQ(sdpa_s16.load_forward(), Error::Ok);
  run_sdpa_case(sdpa_s16, 16, "static_sdpa_s16", kSdHq, kSdHkv, kSdD, kSdCmax);
  names = current_profile_names();
  ASSERT_EQ(names.size(), 5);
  EXPECT_EQ(
      std::count(names.begin(), names.end(), "sdpa_compute_attn_weights"), 1);
  EXPECT_EQ(std::count(names.begin(), names.end(), "sdpa_softmax"), 1);
  EXPECT_EQ(std::count(names.begin(), names.end(), "sdpa_compute_out"), 1);
}
#endif

// J: dynamic SDPA reuses one graph across prefill and FlashDecoding shapes.
TEST(DynamicShape, Sdpa) {
  for (int s : {64, 16, 1}) {
    check_sdpa(s);
  }
}

TEST(DynamicShape, SdpaReusedGraph) {
  Module m(g_dir + "/sdpa_dyn.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load sdpa_dyn.pte";
  for (int s : {64, 1, 16, 1, 64}) {
    run_sdpa(m, s);
  }
}

TEST(DynamicShape, CombinedLiveRoutes) {
  Module m(g_dir + "/combined_routes.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load combined_routes.pte";
  for (int s : {64, 1, 16, 1, 64}) {
    run_combined_routes(m, s);
  }
}

// Additive sliding-window attn_mask on the materialized prefill route and on
// the FlashDecoding decode route (cache pre-seeded to position 9).
TEST(DynamicShape, MaskedSdpaPrefill) {
  Module m(g_dir + "/sdpa_mask_prefill.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load sdpa_mask_prefill.pte";
  run_sdpa_case(m, 12, "sdpa_mask_prefill", kSdHq, kSdHkv, kSdD, kSdCmax);
}

TEST(DynamicShape, MaskedSdpaDecode) {
  Module m(g_dir + "/sdpa_mask_decode.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load sdpa_mask_decode.pte";
  run_sdpa_case(m, 1, "sdpa_mask_decode", kSdHq, kSdHkv, kSdD, kSdCmax);
}

TEST(DynamicShape, SdpaWideMaterializedOnly) {
  Module m(g_dir + "/sdpa_wide.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load sdpa_wide.pte";
  for (int s : {16, 1, 16}) {
    run_sdpa_case(m, s, "sdpa_wide", 8, 2, 132, 16);
  }
}

TEST(DynamicShape, K16CausalNumericsReusedGraph) {
  if (!k16_device_supported()) {
    GTEST_SKIP() << "K16 device limits unavailable";
  }
  Module module(g_dir + "/sdpa_k16_llama.pte");
  load_sdpa_module(module, true);
  prime_k16_sdpa(module, "sdpa_k16_llama");
  for (int s : {512, 1, 508, 128, 127, 16, 1, 512}) {
    run_k16_sdpa(module, s, "sdpa_k16_llama");
  }
}

TEST(DynamicShape, Qwen3K16CausalNumericsReusedGraph) {
  if (!qwen3_q16_device_supported()) {
    GTEST_SKIP() << "Qwen3 Q16 K16 device limits unavailable";
  }
  constexpr float kQwen3MaxError = 1e-2f;
  Module module(g_dir + "/sdpa_k16_qwen3.pte");
  load_sdpa_module(module, true);
  prime_k16_sdpa(
      module, "sdpa_k16_qwen3", kQwen3Hq, kQwen3Hkv, kQwen3D, kQwen3MaxError);
  for (int s : {128, 1, 17, 1, 128}) {
    run_k16_sdpa(
        module,
        s,
        "sdpa_k16_qwen3",
        kQwen3Hq,
        kQwen3Hkv,
        kQwen3D,
        false,
        kQwen3MaxError);
  }
}

TEST(DynamicShape, Qwen3InitializedConstantCachePreserved) {
  if (!qwen3_q16_device_supported()) {
    GTEST_SKIP() << "Qwen3 Q16 K16 device limits unavailable";
  }
  Module module(g_dir + "/sdpa_k16_qwen3.pte");
  load_sdpa_module(module, true);
  run_k16_sdpa(
      module,
      17,
      "sdpa_k16_qwen3",
      kQwen3Hq,
      kQwen3Hkv,
      kQwen3D,
      false,
      1e-2f,
      true);
}

TEST(DynamicShape, K16CacheHeadMismatchRejectedAtLoad) {
  executorch::runtime::BackendOptions<1> options;
  ASSERT_EQ(options.set_option("enable_f16_kv_cache", true), Error::Ok);
  executorch::runtime::LoadBackendOptionsMap option_map;
  ASSERT_EQ(option_map.set_options("VulkanBackend", options.view()), Error::Ok);
  Module module(g_dir + "/sdpa_k16_bad_cache_heads.pte");
  EXPECT_NE(module.load_forward(nullptr, nullptr, &option_map), Error::Ok);
}

#ifdef WGPU_BACKEND_ENABLE_PROFILING
TEST(DynamicShape, SdpaLiveRoutesProfile) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported) {
    GTEST_SKIP() << "timestamp queries unavailable";
  }
  Module m(g_dir + "/sdpa_dyn.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load sdpa_dyn.pte";
  for (int s : {64, 1, 16, 1, 64}) {
    run_sdpa(m, s);
    const auto names = current_profile_names();
    ASSERT_EQ(names.size(), s == 1 ? 4 : 5);
    EXPECT_EQ(std::count(names.begin(), names.end(), "update_cache"), 2);
    EXPECT_EQ(std::count(names.begin(), names.end(), "fd_split"), s == 1);
    EXPECT_EQ(std::count(names.begin(), names.end(), "fd_reduce"), s == 1);
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "sdpa_compute_attn_weights"),
        s != 1);
    EXPECT_EQ(std::count(names.begin(), names.end(), "sdpa_softmax"), s != 1);
    EXPECT_EQ(
        std::count(names.begin(), names.end(), "sdpa_compute_out"), s != 1);
  }
}

TEST(DynamicShape, K16CausalLiveRoutesProfile) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !k16_device_supported()) {
    GTEST_SKIP() << "timestamp queries or K16 device limits unavailable";
  }
  Module module(g_dir + "/sdpa_k16_llama.pte");
  load_sdpa_module(module, true);
  prime_k16_sdpa(module, "sdpa_k16_llama");
  expect_sdpa_route(current_profile_names(), 12, true);
  for (int s : {512, 128, 1, 508, 127, 1, 512}) {
    run_k16_sdpa(module, s, "sdpa_k16_llama");
    expect_sdpa_route(current_profile_names(), s, s > 1);
  }
}

TEST(DynamicShape, Qwen3K16CausalLiveRoutesProfile) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !qwen3_q16_device_supported()) {
    GTEST_SKIP() << "timestamp queries or Qwen3 Q16 K16 limits unavailable";
  }
  constexpr float kQwen3MaxError = 1e-2f;
  constexpr const char* kQwen3Kernel =
      "sdpa_streaming_attention_qwen3_k16_causal_bound";
  Module module(g_dir + "/sdpa_k16_qwen3.pte");
  load_sdpa_module(module, true);
  prime_k16_sdpa(
      module, "sdpa_k16_qwen3", kQwen3Hq, kQwen3Hkv, kQwen3D, kQwen3MaxError);
  expect_sdpa_route(current_profile_names(), 12, true, kQwen3Kernel);
  for (int s : {128, 1, 17, 1, 128}) {
    run_k16_sdpa(
        module,
        s,
        "sdpa_k16_qwen3",
        kQwen3Hq,
        kQwen3Hkv,
        kQwen3D,
        false,
        kQwen3MaxError);
    expect_sdpa_route(current_profile_names(), s, s > 1, kQwen3Kernel);
  }
}

TEST(DynamicShape, Qwen3NearScaleFallsBackToExistingRoutes) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !qwen3_q16_device_supported()) {
    GTEST_SKIP() << "timestamp queries or Qwen3 Q16 K16 limits unavailable";
  }
  constexpr float kQwen3MaxError = 1e-2f;
  Module module(g_dir + "/sdpa_k16_qwen3_near_scale.pte");
  load_sdpa_module(module, true);
  prime_k16_sdpa(
      module,
      "sdpa_k16_qwen3_near_scale",
      kQwen3Hq,
      kQwen3Hkv,
      kQwen3D,
      kQwen3MaxError);
  expect_sdpa_route(current_profile_names(), 12, false);
  for (int s : {128, 1, 128}) {
    run_k16_sdpa(
        module,
        s,
        "sdpa_k16_qwen3_near_scale",
        kQwen3Hq,
        kQwen3Hkv,
        kQwen3D,
        false,
        kQwen3MaxError);
    expect_sdpa_route(current_profile_names(), s, false);
  }
}

TEST(DynamicShape, K16F32KvFallsBackToExistingRoutes) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !k16_device_supported()) {
    GTEST_SKIP() << "timestamp queries or K16 device limits unavailable";
  }
  Module module(g_dir + "/sdpa_k16_llama.pte");
  load_sdpa_module(module, false);
  prime_k16_sdpa(module, "sdpa_k16_llama");
  expect_sdpa_route(current_profile_names(), 12, false);
  for (int s : {128, 1, 128}) {
    run_k16_sdpa(module, s, "sdpa_k16_llama");
    expect_sdpa_route(current_profile_names(), s, false);
  }
}

TEST(DynamicShape, K16MetadataFallsBackToExistingRoutes) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !k16_device_supported()) {
    GTEST_SKIP() << "timestamp queries or K16 device limits unavailable";
  }
  struct NegativeCase {
    const char* prefix;
    int hq;
    int hkv;
    int d;
  };
  for (const auto& negative : std::vector<NegativeCase>{
           {"sdpa_k16_wrong_geometry", 14, 2, 64},
           {"sdpa_k16_wrong_d", 32, 8, 128},
           {"sdpa_k16_wrong_scale", 32, 8, 64}}) {
    Module module(g_dir + "/" + negative.prefix + ".pte");
    load_sdpa_module(module, true);
    prime_k16_sdpa(
        module, negative.prefix, negative.hq, negative.hkv, negative.d);
    expect_sdpa_route(current_profile_names(), 12, false);
    for (int s : {128, 1, 128}) {
      run_k16_sdpa(
          module, s, negative.prefix, negative.hq, negative.hkv, negative.d);
      expect_sdpa_route(current_profile_names(), s, false);
    }
  }
}
#endif

// K: dynamic embedding (int64 token ids) at several token counts.
TEST(DynamicShape, Embedding) {
  for (int n : {16, 8, 1}) {
    check_embedding(n);
  }
}

// K2: dynamic embedding reusing ONE loaded graph across N (buffers must not
// move
// => the multi-buffer bind group stays valid; resize recomputes blocks each N).
TEST(DynamicShape, EmbeddingReusedGraph) {
  Module m(g_dir + "/emb_dyn.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load emb_dyn.pte";
  for (int n : {16, 8, 1, 16}) {
    run_embedding(m, n);
  }
}

// K3: linear/nonlinear-packed reuse must preserve nibble order across resizes.
TEST(DynamicShape, EmbeddingLayoutsReusedGraph) {
  for (const char* prefix : {"emb_dyn_linear", "emb_dyn_nonlinear"}) {
    Module m(g_dir + "/" + prefix + ".pte");
    ASSERT_EQ(m.load_forward(), Error::Ok) << "load " << prefix << ".pte";
    for (int n : {16, 8, 1, 16}) {
      run_embedding(m, n, prefix);
    }
  }
}

// L: dynamic RoPE (two outputs) at several seq-len S.
TEST(DynamicShape, Rope) {
  for (int s : {16, 8, 1}) {
    check_rope(s);
  }
}

// L2: dynamic RoPE reusing ONE loaded graph across S (buffers must not move =>
// bind groups stay valid; the resize hook recomputes both outputs each S).
TEST(DynamicShape, RopeReusedGraph) {
  Module m(g_dir + "/rope_dyn.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load rope_dyn.pte";
  for (int s : {16, 8, 1, 16}) {
    run_rope(m, s);
  }
}

// M: dynamic sigmoid (elementwise) at several S.
TEST(DynamicShape, Sigmoid) {
  for (int s : {128, 32, 1}) {
    Module m(g_dir + "/dyn_sigmoid.pte");
    ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_sigmoid.pte";
    check_s(m, "dyn_sigmoid", s);
  }
}

// M2: dynamic sigmoid reusing ONE loaded graph across S.
TEST(DynamicShape, SigmoidReusedGraph) {
  Module m(g_dir + "/dyn_sigmoid.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_sigmoid.pte";
  for (int s : {128, 32, 1, 128}) {
    check_s(m, "dyn_sigmoid", s);
  }
}

// Q: native_layer_norm (out + x, mean, rstd) on ONE loaded graph built at
// S = 128, run at S = 7 -> 1 -> 125 -> 128 -> 7. Without a resize hook its
// outputs stay at S = 128 and the add fails to resize.
TEST(DynamicShape, LayerNormReusedGraph) {
  Module m(g_dir + "/dyn_layer_norm.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_layer_norm.pte";
  for (int s : {7, 1, 125, 128, 7}) {
    check_outputs(
        m,
        "dyn_layer_norm",
        s,
        {1, 1, s, kHidden},
        {{1, 1, s, kHidden}, {1, 1, s, 1}, {1, 1, s, 1}},
        1e-4f);
  }
}

// Q2: native_layer_norm built at 70000 rows (a 2D row grid past the 65535
// limit), run at 1000 -> 1 -> 70000 -> 1000 rows on ONE loaded graph.
TEST(DynamicShape, LayerNormRowGridReusedGraph) {
  Module m(g_dir + "/dyn_layer_norm_rows.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_layer_norm_rows.pte";
  for (int s : {1000, 1, 70000, 1000}) {
    check_outputs(
        m,
        "dyn_layer_norm_rows",
        s,
        {1, s, 4},
        {{1, s, 4}, {1, s, 1}, {1, s, 1}},
        1e-4f);
  }
}

// R: mean.dim(keepdim=True) over the hidden dim ([1,1,S,1]) and the dynamic S
// dim ([1,1,1,kHidden]), x - mean(x, -1, keepdim=True), and a keepdim=False
// mean ([1,1,S]) on ONE loaded graph. keepdim is serialized as a Bool, so a
// resize that ignored it would drop the kept dim.
TEST(DynamicShape, MeanKeepdimReusedGraph) {
  Module m(g_dir + "/dyn_mean_keepdim.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_mean_keepdim.pte";
  for (int s : {7, 1, 125, 128, 7}) {
    check_outputs(
        m,
        "dyn_mean_keepdim",
        s,
        {1, 1, s, kHidden},
        {{1, 1, s, 1}, {1, 1, 1, kHidden}, {1, 1, s, kHidden}, {1, 1, s}},
        1e-5f);
  }
}

// S: elu(x, alpha=0.5) + silu(x) on ONE loaded graph across S.
TEST(DynamicShape, EluSiluReusedGraph) {
  Module m(g_dir + "/dyn_elu_silu.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_elu_silu.pte";
  for (int s : {128, 32, 1, 128}) {
    check_s(m, "dyn_elu_silu", s);
  }
}

// S2: x * 0.5 * (1 + erf(x / sqrt(2))) on ONE loaded graph, shrinking and
// growing S.
TEST(DynamicShape, ErfGeluReusedGraph) {
  Module m(g_dir + "/dyn_erf_gelu.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_erf_gelu.pte";
  for (int s : {128, 7, 1, 125, 7}) {
    check_s(m, "dyn_erf_gelu", s);
  }
}

// S3: aten.mul.Scalar(x, 0.125) on ONE loaded graph, shrinking and growing S.
TEST(DynamicShape, MulScalarReusedGraph) {
  Module m(g_dir + "/dyn_mul_scalar.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_mul_scalar.pte";
  for (int s : {128, 7, 1, 125, 7}) {
    check_s(m, "dyn_mul_scalar", s);
  }
}

// S4: views with one and two dynamic dims, unsqueeze / squeeze / clone and a
// bool view on ONE loaded graph. Each output's live shape must follow its op's
// shape rule; a numel-only guess cannot split S * S.
TEST(DynamicShape, ViewFamilyReusedGraph) {
  Module m(g_dir + "/dyn_view_family.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_view_family.pte";
  for (int s : {128, 7, 1, 125, 7}) {
    check_outputs(
        m,
        "dyn_view_family",
        s,
        {1, 1, s, kHidden},
        {{1, 1, s, s}, {1, s * s}, {s, s}},
        1e-6f);
  }
}

// S5: any(x > 0, -1, keepdim), (x > 0).sum(-1) and any(x > 0, 2) on ONE
// loaded graph; the last reduces the dynamic S itself.
TEST(DynamicShape, BoolReduceReusedGraph) {
  Module m(g_dir + "/dyn_bool_reduce.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_bool_reduce.pte";
  for (int s : {128, 7, 1, 125, 7}) {
    check_outputs(
        m,
        "dyn_bool_reduce",
        s,
        {1, 1, s, kHidden},
        {{1, 1, s, 1}, {1, 1, s}, {1, 1, kHidden}},
        1e-6f);
  }
}

// S6: split_with_sizes over the static hidden dim of a dynamic S on ONE
// loaded graph; every output follows the live input.
TEST(DynamicShape, SplitWithSizesReusedGraph) {
  Module m(g_dir + "/dyn_split_with_sizes.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_split_with_sizes.pte";
  for (int s : {128, 7, 1, 125, 7}) {
    check_outputs(
        m,
        "dyn_split_with_sizes",
        s,
        {1, 1, s, kHidden},
        {{1, 1, s, 24}, {1, 1, s, kHidden - 24}},
        1e-6f);
  }
}

// S7: 8da4w linear (per-row activation qparams + int8 x int4 GEMM) over a
// dynamic row count on ONE loaded graph.
TEST(DynamicShape, Linear8da4wReusedGraph) {
  Module m(g_dir + "/dyn_linear_8da4w.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_linear_8da4w.pte";
  for (int rows : {128, 32, 1, 128}) {
    check_outputs(
        m, "dyn_linear_8da4w", rows, {rows, 64}, {{rows, 128}}, 1e-3f);
  }
}

TEST(DynamicShape, SwiGluReusedGraph) {
  Module module(g_dir + "/dyn_swiglu.pte");
  ASSERT_EQ(module.load_forward(), Error::Ok) << "load dyn_swiglu.pte";
  for (int m_rows : {512, 128, 1, 512}) {
    run_swiglu(module, m_rows, "dyn_swiglu", kSwiGluWidth);
  }
}

TEST(DynamicShape, SwiGluCommutativeAndOwnership) {
  for (const char* prefix :
       {"dyn_swiglu_inner_reversed", "dyn_swiglu_outer_reversed"}) {
    Module module(g_dir + "/" + prefix + ".pte");
    ASSERT_EQ(module.load_forward(), Error::Ok) << "load " << prefix;
    run_swiglu(module, 128, prefix, kSwiGluSmallWidth);
  }

  Module negative(g_dir + "/dyn_swiglu_extra_gate_consumer.pte");
  ASSERT_EQ(negative.load_forward(), Error::Ok)
      << "load dyn_swiglu_extra_gate_consumer";
  run_swiglu(
      negative, 128, "dyn_swiglu_extra_gate_consumer", kSwiGluSmallWidth);

  Module graph_outputs(g_dir + "/dyn_swiglu_graph_outputs.pte");
  ASSERT_EQ(graph_outputs.load_forward(), Error::Ok)
      << "load dyn_swiglu_graph_outputs";
  run_swiglu_graph_outputs(graph_outputs, 128);

  for (const char* prefix :
       {"dyn_swiglu_extra_sigmoid_consumer",
        "dyn_swiglu_extra_silu_consumer"}) {
    Module module(g_dir + "/" + prefix + ".pte");
    ASSERT_EQ(module.load_forward(), Error::Ok) << "load " << prefix;
    run_swiglu(module, 128, prefix, kSwiGluSmallWidth);
  }

  for (const char* prefix :
       {"dyn_swiglu_gate_graph_output",
        "dyn_swiglu_sigmoid_graph_output",
        "dyn_swiglu_silu_graph_output"}) {
    Module module(g_dir + "/" + prefix + ".pte");
    ASSERT_EQ(module.load_forward(), Error::Ok) << "load " << prefix;
    run_swiglu_outputs(module, 128, prefix, 2);
  }

  Module different_inputs(g_dir + "/dyn_swiglu_different_inputs.pte");
  ASSERT_EQ(different_inputs.load_forward(), Error::Ok);
  run_swiglu(
      different_inputs,
      128,
      "dyn_swiglu_different_inputs",
      kSwiGluSmallWidth,
      true);

  Module interleaved(g_dir + "/dyn_swiglu_interleaved_q4.pte");
  ASSERT_EQ(interleaved.load_forward(), Error::Ok);
  run_swiglu(interleaved, 128, "dyn_swiglu_interleaved_q4", kSwiGluSmallWidth);

  Module overlap(g_dir + "/dyn_swiglu_qkv_overlap.pte");
  ASSERT_EQ(overlap.load_forward(), Error::Ok);
  run_swiglu_qkv_overlap(overlap, 128);
}

#ifdef WGPU_BACKEND_ENABLE_PROFILING
void expect_swiglu_profile(
    Module& module,
    int m_rows,
    const char* prefix,
    int width,
    bool expect_2d) {
  run_swiglu(module, m_rows, prefix, width);
  const auto* context = get_default_webgpu_context();
  ASSERT_NE(context, nullptr);
  ASSERT_NE(context->querypool, nullptr);
  const auto& profile = context->querypool->results();
  ASSERT_EQ(profile.size(), 3)
      << "two q4 projections plus one fused SwiGLU dispatch expected";
  EXPECT_EQ(
      std::count_if(
          profile.begin(),
          profile.end(),
          [](const auto& duration) {
            return duration.kernel_name == "silu_mul_fused";
          }),
      1);
  EXPECT_EQ(
      std::count_if(
          profile.begin(),
          profile.end(),
          [](const auto& duration) {
            return duration.kernel_name == "mul" ||
                duration.kernel_name == "sigmoid";
          }),
      0);
  const auto fused =
      std::find_if(profile.begin(), profile.end(), [](const auto& duration) {
        return duration.kernel_name == "silu_mul_fused";
      });
  ASSERT_NE(fused, profile.end());
  EXPECT_EQ(fused->global_wg[1] > 1, expect_2d);
}

TEST(DynamicShape, SwiGluFusionProfile) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported) {
    GTEST_SKIP() << "timestamp queries unavailable";
  }

  for (const char* prefix :
       {"dyn_swiglu_inner_reversed", "dyn_swiglu_outer_reversed"}) {
    Module module(g_dir + "/" + prefix + ".pte");
    ASSERT_EQ(module.load_forward(), Error::Ok) << prefix;
    expect_swiglu_profile(module, 128, prefix, kSwiGluSmallWidth, false);
  }

  Module canonical(g_dir + "/dyn_swiglu.pte");
  ASSERT_EQ(canonical.load_forward(), Error::Ok);
  for (int m_rows : {1, 128, 512}) {
    expect_swiglu_profile(
        canonical, m_rows, "dyn_swiglu", kSwiGluWidth, m_rows == 512);
  }

  // gate stays materialized for its extra consumer, so the pattern still fuses.
  Module extra_gate_consumer(g_dir + "/dyn_swiglu_extra_gate_consumer.pte");
  ASSERT_EQ(extra_gate_consumer.load_forward(), Error::Ok);
  run_swiglu(
      extra_gate_consumer,
      128,
      "dyn_swiglu_extra_gate_consumer",
      kSwiGluSmallWidth);
  const auto names = current_profile_names();
  EXPECT_EQ(std::count(names.begin(), names.end(), "silu_mul_fused"), 1);
  EXPECT_EQ(std::count(names.begin(), names.end(), "mul"), 0);

  Module graph_outputs(g_dir + "/dyn_swiglu_graph_outputs.pte");
  ASSERT_EQ(graph_outputs.load_forward(), Error::Ok);
  run_swiglu_graph_outputs(graph_outputs, 128);
  const auto graph_output_names = current_profile_names();
  EXPECT_FALSE(contains_name(graph_output_names, "silu_mul_fused"));
  EXPECT_EQ(
      std::count(graph_output_names.begin(), graph_output_names.end(), "mul"),
      2);

  for (const char* prefix :
       {"dyn_swiglu_extra_sigmoid_consumer",
        "dyn_swiglu_extra_silu_consumer"}) {
    Module module(g_dir + "/" + prefix + ".pte");
    ASSERT_EQ(module.load_forward(), Error::Ok) << prefix;
    run_swiglu(module, 128, prefix, kSwiGluSmallWidth);
    const auto consumer_names = current_profile_names();
    EXPECT_FALSE(contains_name(consumer_names, "silu_mul_fused")) << prefix;
    EXPECT_EQ(
        std::count(consumer_names.begin(), consumer_names.end(), "mul"), 2)
        << prefix;
  }

  Module gate_graph_output(g_dir + "/dyn_swiglu_gate_graph_output.pte");
  ASSERT_EQ(gate_graph_output.load_forward(), Error::Ok);
  run_swiglu_outputs(gate_graph_output, 128, "dyn_swiglu_gate_graph_output", 2);
  const auto gate_output_names = current_profile_names();
  EXPECT_EQ(
      std::count(
          gate_output_names.begin(), gate_output_names.end(), "silu_mul_fused"),
      1);
  EXPECT_EQ(
      std::count(gate_output_names.begin(), gate_output_names.end(), "mul"), 0);

  for (const char* prefix :
       {"dyn_swiglu_sigmoid_graph_output", "dyn_swiglu_silu_graph_output"}) {
    Module module(g_dir + "/" + prefix + ".pte");
    ASSERT_EQ(module.load_forward(), Error::Ok) << prefix;
    run_swiglu_outputs(module, 128, prefix, 2);
    const auto output_names = current_profile_names();
    EXPECT_FALSE(contains_name(output_names, "silu_mul_fused")) << prefix;
    EXPECT_EQ(std::count(output_names.begin(), output_names.end(), "mul"), 2)
        << prefix;
  }

  Module different_inputs(g_dir + "/dyn_swiglu_different_inputs.pte");
  ASSERT_EQ(different_inputs.load_forward(), Error::Ok);
  run_swiglu(
      different_inputs,
      128,
      "dyn_swiglu_different_inputs",
      kSwiGluSmallWidth,
      true);
  const auto different_input_names = current_profile_names();
  EXPECT_EQ(
      std::count(
          different_input_names.begin(),
          different_input_names.end(),
          "silu_mul_fused"),
      1);
  EXPECT_EQ(
      std::count(
          different_input_names.begin(), different_input_names.end(), "mul"),
      0);

  Module interleaved(g_dir + "/dyn_swiglu_interleaved_q4.pte");
  ASSERT_EQ(interleaved.load_forward(), Error::Ok);
  run_swiglu(interleaved, 128, "dyn_swiglu_interleaved_q4", kSwiGluSmallWidth);
  const auto interleaved_names = current_profile_names();
  EXPECT_EQ(interleaved_names.size(), 5);
  EXPECT_EQ(
      std::count(
          interleaved_names.begin(), interleaved_names.end(), "silu_mul_fused"),
      1);
  EXPECT_EQ(
      std::count(interleaved_names.begin(), interleaved_names.end(), "mul"), 0);
}

TEST(DynamicShape, SwiGluQkvOverlapProfile) {
  const auto* context = get_default_webgpu_context();
  if (std::getenv("WEBGPU_TIMESTAMP_QUERY") == nullptr || context == nullptr ||
      !context->timestamp_supported || !context->shader_f16_supported) {
    GTEST_SKIP() << "timestamp queries or shader-f16 unavailable";
  }
  WGPULimits limits = {};
  if (wgpuDeviceGetLimits(context->device, &limits) != WGPUStatus_Success ||
      limits.maxComputeInvocationsPerWorkgroup < 256u ||
      limits.maxComputeWorkgroupSizeX < 16u ||
      limits.maxComputeWorkgroupSizeY < 16u ||
      limits.maxComputeWorkgroupStorageSize < 16384u ||
      limits.maxComputeWorkgroupsPerDimension < 384u) {
    GTEST_SKIP() << "QKV workgroup limits unavailable";
  }
  Module overlap(g_dir + "/dyn_swiglu_qkv_overlap.pte");
  ASSERT_EQ(overlap.load_forward(), Error::Ok);
  run_swiglu_qkv_overlap(overlap, 128);
  const auto names = current_profile_names();
  EXPECT_EQ(std::count(names.begin(), names.end(), "linear_q4gsw_bk64_qkv"), 1);
  EXPECT_EQ(std::count(names.begin(), names.end(), "silu_mul_fused"), 1);
  EXPECT_EQ(std::count(names.begin(), names.end(), "mul"), 0);
}
#endif

// N: dynamic select_copy(0,-1) at several S.
TEST(DynamicShape, Select) {
  for (int s : {128, 32, 1}) {
    check_select(s);
  }
}

// N2: dynamic select_copy reusing ONE loaded graph across S (the resize hook
// re-resolves the negative index against the LIVE leading dim each call).
TEST(DynamicShape, SelectReusedGraph) {
  Module m(g_dir + "/dyn_select.pte");
  ASSERT_EQ(m.load_forward(), Error::Ok) << "load dyn_select.pte";
  for (int s : {128, 32, 1, 128}) {
    run_select(m, s);
  }
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);

  // Artifacts dir: env wins, else first positional arg, else default (gtest
  // flags were already stripped by InitGoogleTest above).
  g_dir = "/tmp/dynamic_shape";
  if (argc > 1) {
    g_dir = argv[1];
  }
  if (const char* env = std::getenv("WEBGPU_DYNAMIC_SHAPE_DIR")) {
    g_dir = env;
  }

  WebGPUContext ctx;
  try {
    ctx = create_webgpu_context();
  } catch (const std::exception& e) {
    std::printf("SKIP: no WebGPU device (%s)\n", e.what());
    return 0;
  }
  set_default_webgpu_context(&ctx);

  const int rc = RUN_ALL_TESTS();
  set_default_webgpu_context(nullptr);
  destroy_webgpu_context(ctx);
  return rc;
}

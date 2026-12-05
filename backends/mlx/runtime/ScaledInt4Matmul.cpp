/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "ScaledInt4Matmul.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include <mlx/allocator.h>
#include <mlx/backend/metal/device.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>

namespace executorch::backends::mlx {
namespace {
namespace mx = ::mlx::core;
constexpr int kPanelChannels = 4096;

constexpr char kSource[] = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void unpack_panel(
    device const ushort2* codes [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const half* offsets [[buffer(2)]],
    device half4* weights [[buffer(3)]],
    constant uint& K [[buffer(4)]], constant uint& N [[buffer(5)]],
    constant uint& first [[buffer(6)]], constant int& shift [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint n = first + row;
    for (uint k = tid * 8; k < K; k += 128 * 8) {
        uint g = k / 256;
        float scale = ldexp(float(scales[size_t(g) * N + n]), shift);
        float offset = offsets[size_t(n) * (K / 256) + g];
        ushort2 packed = codes[(size_t(n) * K + k) / 8] ^ ushort2(0x8888);
        for (uint i = 0; i < 2; ++i) {
            ushort p = packed[i];
            float4 q(p & 15, (p >> 4) & 15, (p >> 8) & 15, p >> 12);
            weights[(size_t(row) * K + k) / 4 + i] =
                half4(float4(bfloat4((q + offset) * scale)));
        }
    }
}

template <int B, int SG>
kernel void multiply_panel(
    device half* a [[buffer(0)]], device half* weights [[buffer(1)]],
    device const float* gain [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant uint& K [[buffer(4)]], constant uint& N [[buffer(5)]],
    constant uint& M [[buffer(6)]], constant uint& first [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint m0 = tg.y * B, n0 = tg.x * B;
    using Mat = tensor<device half, dextents<int, 2>, tensor_inline>;
    Mat lhs(a + size_t(m0) * K, dextents<int, 2>(K, B), array<int, 2>{1, int(K)});
    Mat rhs(weights + size_t(n0) * K, dextents<int, 2>(K, B), array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(
        B, B, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> mm;
    threadgroup float tile[B * B];
    tensor<threadgroup float, extents<int, B, B>, tensor_inline>
        acc(tile, extents<int, B, B>{});
    auto l = lhs.slice(0, 0), r = rhs.slice(0, 0);
    mm.run(l, r, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < B * B; i += 32 * SG) {
        uint m = m0 + i / B;
        if (m < M) out[size_t(m) * N + first + n0 + i % B] = bfloat(tile[i] * gain[m]);
    }
}

template [[host_name("multiply_panel_16")]] kernel void multiply_panel<16, 1>(
    device half*, device half*, device const float*, device bfloat*,
    constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint);
template [[host_name("multiply_panel_64")]] kernel void multiply_panel<64, 4>(
    device half*, device half*, device const float*, device bfloat*,
    constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint);
)metal";

class ScaledInt4Matmul final : public mx::UnaryPrimitive {
 public:
  ScaledInt4Matmul(mx::Stream stream, int shift)
      : UnaryPrimitive(stream), shift_(shift) {}
  const char* name() const override {
    return "ScaledInt4Matmul";
  }
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error(
        "ScaledInt4Matmul requires Metal tensor operations");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    const auto& a = inputs[0];
    const auto& gain = inputs[1];
    const auto& codes = inputs[2];
    const auto& scales = inputs[3];
    const auto& offsets = inputs[4];
    int n = codes.shape(0), k = codes.shape(1) * 2;
    int m = static_cast<int>(out.size() / n);
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (m == 0)
      return;
    int width = std::min(kPanelChannels, n);
    mx::array panel({width, k}, mx::float16, nullptr, {});
    panel.set_data(mx::allocator::malloc(panel.nbytes()));

    auto& device = mx::metal::device(stream().device);
    auto library = device.get_library(
        "executorch_scaled_int4_matmul", [] { return std::string(kSource); });
    auto unpack = device.get_kernel("unpack_panel", library);
    // A short prefill needs more independent output tiles to occupy the GPU.
    const bool short_prefill = m <= 64;
    const int tile = short_prefill ? 16 : 64;
    auto multiply = device.get_kernel(
        short_prefill ? "multiply_panel_16" : "multiply_panel_64", library);
    auto& enc = mx::metal::get_command_encoder(stream());
    for (int first = 0; first < n; first += width) {
      int count = std::min(width, n - first);
      enc.set_compute_pipeline_state(unpack);
      enc.set_input_array(codes, 0);
      enc.set_input_array(scales, 1);
      enc.set_input_array(offsets, 2);
      enc.set_output_array(panel, 3);
      enc.set_bytes(k, 4);
      enc.set_bytes(n, 5);
      enc.set_bytes(first, 6);
      enc.set_bytes(shift_, 7);
      enc.dispatch_threadgroups(MTL::Size(count, 1, 1), MTL::Size(128, 1, 1));
      enc.set_compute_pipeline_state(multiply);
      enc.set_input_array(a, 0);
      enc.set_input_array(panel, 1);
      enc.set_input_array(gain, 2);
      enc.set_output_array(out, 3);
      enc.set_bytes(k, 4);
      enc.set_bytes(n, 5);
      enc.set_bytes(m, 6);
      enc.set_bytes(first, 7);
      enc.dispatch_threadgroups(
          MTL::Size(count / tile, (m + tile - 1) / tile, 1),
          MTL::Size(short_prefill ? 32 : 128, 1, 1));
    }
    // Keep this invocation's one scratch buffer alive through GPU completion.
    enc.add_temporary(std::move(panel));
  }

 private:
  int shift_;
};
} // namespace

mx::array scaled_int4_matmul(
    const mx::array& activations,
    const mx::array& gain,
    const mx::array& codes,
    const mx::array& scales,
    const mx::array& offsets,
    mx::Shape shape,
    int weight_shift,
    mx::StreamOrDevice stream) {
  if (codes.ndim() != 2 || codes.dtype() != mx::uint8 || codes.shape(0) <= 0 ||
      codes.shape(0) % 64 || codes.shape(1) <= 0 || codes.shape(1) % 128 ||
      codes.size() >= (size_t{1} << 30) || shape.empty() ||
      shape.back() != codes.shape(0)) {
    throw std::invalid_argument(
        "ScaledInt4Matmul: invalid packed weights or output channels");
  }
  int n = codes.shape(0), k = codes.shape(1) * 2;
  size_t rows = 1;
  for (size_t i = 0; i + 1 < shape.size(); ++i) {
    if (shape[i] < 0 ||
        (shape[i] &&
         rows > (std::numeric_limits<int>::max() - 63) / size_t(shape[i]))) {
      throw std::invalid_argument(
          "ScaledInt4Matmul: invalid output dimensions");
    }
    rows *= shape[i];
  }
  int padded = static_cast<int>((rows + 63) / 64 * 64);
  if (scales.dtype() != mx::float16 || offsets.dtype() != mx::float16 ||
      scales.shape() != mx::Shape{k / 256, n} ||
      offsets.shape() != mx::Shape{n, k / 256} ||
      activations.dtype() != mx::int8 ||
      activations.shape() != mx::Shape{padded, 2 * k} ||
      gain.dtype() != mx::float32 || gain.shape() != mx::Shape{padded}) {
    throw std::invalid_argument(
        "ScaledInt4Matmul: incompatible activations, gain or group metadata");
  }
  return mx::array(
      std::move(shape),
      mx::bfloat16,
      std::make_shared<ScaledInt4Matmul>(mx::to_stream(stream), weight_shift),
      {mx::contiguous(activations, false, stream),
       mx::contiguous(gain, false, stream),
       mx::contiguous(codes, false, stream),
       mx::contiguous(scales, false, stream),
       mx::contiguous(offsets, false, stream)});
}
} // namespace executorch::backends::mlx

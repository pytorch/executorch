/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "PackedInt4Qmm.h"

#include <limits>
#include <stdexcept>

#include <mlx/allocator.h>
#include <mlx/backend/metal/device.h>
#include <mlx/backend/metal/jit/includes.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>

namespace executorch::backends::mlx {
namespace {
namespace mx = ::mlx::core;
constexpr char kSource[] = R"metal(
constant int et_torchao_channels [[function_constant(300)]];
// This specialization lives only in the delegate's own JIT library.
template <>
struct QuantizedBlockLoader<bfloat, 32, 32, 40, 1, 128, 256, 4> {
    using Native = QuantizedBlockLoader<half, 32, 32, 40, 1, 128, 256, 4>;
    Native packed;
    const device half* scale;

    QuantizedBlockLoader(const device uchar* w, const device bfloat* s,
                         const device bfloat* z, int k, threadgroup bfloat* dst,
                         ushort sg, ushort lane) thread
        : packed(w, (const device half*)z, (const device half*)z, k,
                 (threadgroup half*)dst, sg, lane),
          scale((const device half*)s + packed.bi) {}

    void load_unsafe() const thread {
        const float s = float(*scale);
        const float z = float(*packed.biases);
        const ushort2 words = *reinterpret_cast<const device ushort2*>(packed.src) ^
                              ushort2(0x8888);
        auto dst = reinterpret_cast<threadgroup bfloat4*>(packed.dst);
        for (short j = 0; j < 2; ++j) {
            const ushort p = words[j];
            const float4 q(p & 15, (p >> 4) & 15, (p >> 8) & 15, p >> 12);
            dst[j] = bfloat4((q + z) * s);
        }
    }

    void load_safe(short2 size) const thread {
        if (packed.bi < size.y) load_unsafe();
        else packed.load_safe(size);
    }

    void next() thread {
        packed.next();
        if (packed.group_step_cnt == 0) scale += et_torchao_channels;
    }
};

template <int BM>
kernel void packed_qmm(
        const device bfloat* x [[buffer(0)]], const device uint* codes [[buffer(1)]],
        const device half* scales [[buffer(2)]], const device half* offsets [[buffer(3)]],
        device bfloat* out [[buffer(4)]], constant int& k [[buffer(5)]],
        constant int& n [[buffer(6)]], constant int& m [[buffer(7)]],
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int BN = 32, BK = 32, LD = BK + 16 / sizeof(bfloat);
    threadgroup bfloat xs[BM * LD], ws[BN * LD];
    // Start at this channel tile so each metadata pointer advances in its own layout.
    const size_t first = tg.x * BN;
    tg.x = 0;
    qmm_t_impl<bfloat, 256, 4, true, bfloat, BM, BK, BN>(
        codes + first * (k / 8), (const device bfloat*)scales + first,
        (const device bfloat*)offsets + first * (k / 256), x, out + first, xs, ws,
        k, n, m, k, tg, tid, sg, lane);
}

#define INSTANTIATE_QMM(M) \
    template [[host_name("torchao_qmm_" #M)]] kernel void packed_qmm<M>( \
        const device bfloat*, const device uint*, const device half*, const device half*, \
        device bfloat*, constant int&, constant int&, constant int&, uint3, uint, uint, uint);
INSTANTIATE_QMM(16)
INSTANTIATE_QMM(128)
)metal";

class PackedInt4Qmm final : public mx::UnaryPrimitive {
 public:
  using UnaryPrimitive::UnaryPrimitive;
  const char* name() const override {
    return "PackedInt4Qmm";
  }
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error("PackedInt4Qmm requires Metal");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    int n = inputs[1].shape(0), k = inputs[0].shape(-1);
    int m = static_cast<int>(out.size() / n);
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (m == 0)
      return;
    auto& device = mx::metal::device(stream().device);
    auto library = device.get_library("executorch_torchao_qmm", [] {
      std::string source = mx::metal::utils();
      source += mx::metal::gemm();
      source += mx::metal::quantized_utils();
      source += mx::metal::quantized();
      return source + kSource;
    });
    const int tile_rows = m < 128 ? 16 : 128;
    std::string name = tile_rows == 16 ? "torchao_qmm_16" : "torchao_qmm_128";
    auto kernel = device.get_kernel(
        name,
        library,
        name + "_" + std::to_string(n),
        {{&n, MTL::DataTypeInt, 300}});
    auto& enc = mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(kernel);
    for (int i = 0; i < 4; ++i)
      enc.set_input_array(inputs[i], i);
    enc.set_output_array(out, 4);
    enc.set_bytes(k, 5);
    enc.set_bytes(n, 6);
    enc.set_bytes(m, 7);
    enc.dispatch_threadgroups(
        MTL::Size(n / 32, 1 + (m - 1) / tile_rows, 1), MTL::Size(128, 1, 1));
  }
};
} // namespace

mx::array packed_int4_qmm(
    const mx::array& x,
    const mx::array& codes,
    const mx::array& scales,
    const mx::array& offsets,
    mx::StreamOrDevice stream) {
  if (codes.ndim() != 2 || codes.dtype() != mx::uint8 || codes.shape(0) <= 0 ||
      codes.shape(0) % 64 || codes.shape(1) <= 0 || codes.shape(1) % 128 ||
      codes.size() >= (size_t{1} << 30)) {
    throw std::invalid_argument(
        "PackedInt4Qmm: invalid packed weight shape or dtype");
  }
  int n = codes.shape(0), k = codes.shape(1) * 2;
  if (x.ndim() < 1 || x.dtype() != mx::bfloat16 || x.shape(-1) != k ||
      x.size() / k > std::numeric_limits<int>::max() ||
      scales.dtype() != mx::float16 ||
      scales.shape() != mx::Shape{k / 256, n} ||
      offsets.dtype() != mx::float16 ||
      offsets.shape() != mx::Shape{n, k / 256}) {
    throw std::invalid_argument(
        "PackedInt4Qmm: incompatible activations or group metadata");
  }
  auto shape = x.shape();
  shape.back() = n;
  return mx::array(
      std::move(shape),
      mx::bfloat16,
      std::make_shared<PackedInt4Qmm>(mx::to_stream(stream)),
      {mx::contiguous(x, false, stream),
       mx::contiguous(codes, false, stream),
       mx::contiguous(scales, false, stream),
       mx::contiguous(offsets, false, stream)});
}
} // namespace executorch::backends::mlx

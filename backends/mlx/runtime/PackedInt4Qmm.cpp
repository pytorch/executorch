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

#include <mlx/ops.h>

namespace executorch::backends::mlx {
namespace mx = ::mlx::core;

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
  // The shared checkpoint layout uses signed nibbles for the NAX path.
  auto words =
      mx::view(mx::contiguous(codes, false, stream), mx::uint32, stream);
  auto weights =
      mx::bitwise_xor(words, mx::array(uint32_t{0x88888888}), stream);
  auto scale = mx::transpose(scales, {1, 0}, stream);
  auto bias = mx::astype(
      mx::multiply(
          mx::astype(scale, mx::float32, stream),
          mx::astype(offsets, mx::float32, stream),
          stream),
      mx::float16,
      stream);
  auto xf = mx::astype(x, mx::float32, stream);
  auto peak = mx::max(mx::abs(xf, stream), -1, true, stream);
  peak = mx::where(
      mx::equal(peak, mx::array(0.f), stream), mx::array(1.f), peak, stream);
  // Scaling by a power of two preserves the BF16 significand and keeps
  // very large and very small activation rows representable in FP16.
  auto row_scale = mx::power(
      mx::array(2.f), mx::floor(mx::log2(peak, stream), stream), stream);
  // Both native 128-wide groups use the checkpoint's coefficients.
  auto y = mx::quantized_matmul(
      mx::astype(mx::divide(xf, row_scale, stream), mx::float16, stream),
      weights,
      mx::repeat(scale, 2, 1, stream),
      mx::repeat(bias, 2, 1, stream),
      true,
      128,
      4,
      "affine",
      stream);
  return mx::astype(mx::multiply(y, row_scale, stream), mx::bfloat16, stream);
}
} // namespace executorch::backends::mlx

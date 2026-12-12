/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/kernel/thread_parallel_interface.h>
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <type_traits>

#if defined(__aarch64__) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

/**
 * For an input tensor, use the scale and zero_point arguments to quantize it.
 */
namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using Scalar = executorch::aten::Scalar;
using ScalarType = executorch::aten::ScalarType;
using KernelRuntimeContext = torch::executor::KernelRuntimeContext;

namespace {

/**
 * Asserts that the parameters are valid.
 */
void check_quantize_per_tensor_args(
    const Tensor& input,
    int64_t quant_min,
    int64_t quant_max,
    ScalarType dtype,
    Tensor& out) {
  // Ensure self and out has the same shape
  ET_CHECK_MSG(
      torch::executor::isFloatingType(input.scalar_type()),
      "input.scalar_type() %" PRId8 " is not floating type",
      static_cast<int8_t>(input.scalar_type()));

  int32_t quant_min_lower_bound = 0, quant_max_upper_bound = 0;
  ScalarType out_dtype = out.scalar_type();
  ET_CHECK_MSG(
      out_dtype == dtype,
      "out.scalar_type() %" PRId8 " is not matching dtype argument %" PRId8,
      static_cast<int8_t>(out_dtype),
      static_cast<int8_t>(dtype));
  if (out_dtype == ScalarType::Byte) {
    quant_min_lower_bound =
        static_cast<int32_t>(std::numeric_limits<uint8_t>::min());
    quant_max_upper_bound =
        static_cast<int32_t>(std::numeric_limits<uint8_t>::max());
  } else if (dtype == ScalarType::Char) {
    quant_min_lower_bound =
        static_cast<int32_t>(std::numeric_limits<int8_t>::min());
    quant_max_upper_bound =
        static_cast<int32_t>(std::numeric_limits<int8_t>::max());
  } else if (dtype == ScalarType::Bits16 || dtype == ScalarType::UInt16) {
    quant_min_lower_bound = std::numeric_limits<uint16_t>::min();
    quant_max_upper_bound = std::numeric_limits<uint16_t>::max();
  } else if (dtype == ScalarType::Short) {
    quant_min_lower_bound = std::numeric_limits<int16_t>::min();
    quant_max_upper_bound = std::numeric_limits<int16_t>::max();
  } else if (dtype == ScalarType::Int) {
    quant_min_lower_bound = std::numeric_limits<int32_t>::min();
    quant_max_upper_bound = std::numeric_limits<int32_t>::max();
  } else {
    ET_CHECK_MSG(
        false, "Unsupported dtype: %" PRId8, static_cast<int8_t>(out_dtype));
  }
  ET_CHECK_MSG(
      quant_min >= quant_min_lower_bound,
      "quant_min out of bound for dtype, expected quant_min_lower_bound: %" PRId32
      " actual quant_min: %" PRId64,
      quant_min_lower_bound,
      quant_min);

  ET_CHECK_MSG(
      quant_max <= quant_max_upper_bound,
      "quant_max out of bound for dtype, expected quant_max_upper_bound: %" PRId32
      " actual quant_max: %" PRId64,
      quant_max_upper_bound,
      quant_max);
}

#if defined(__aarch64__)
// Only the NEON paths need this.
bool is_contiguous(const Tensor& tensor) {
#ifdef USE_ATEN_LIB
  return tensor.is_contiguous();
#else
  // A tensor built without a dim order is contiguous.
  return tensor.dim_order().empty() ||
      executorch::runtime::is_contiguous_dim_order(
             tensor.dim_order().data(), tensor.dim());
#endif
}
#endif

/**
 * Distance in memory between consecutive elements along `dim`, for any dim
 * order. A portable tensor built without strides is contiguous, and an ATen
 * tensor can have a zero stride on a size-1 dimension.
 */
size_t stride_at(const Tensor& tensor, int64_t dim) {
  if (tensor.strides().empty()) {
    return getTrailingDims(tensor, dim);
  }
  return std::max<int64_t>(static_cast<int64_t>(tensor.strides()[dim]), 1);
}

/**
 * Offset in memory of the first element of `token`, the flat index over every
 * dimension but the last.
 */
size_t token_offset(const Tensor& tensor, size_t token) {
  size_t offset = 0;
  for (int64_t dim = tensor.dim() - 2; dim >= 0; --dim) {
    offset += (token % tensor.size(dim)) * stride_at(tensor, dim);
    token /= tensor.size(dim);
  }
  return offset;
}

} // namespace

/**
 * The product is taken in the type of `inv_scale`. The per-token op adds the
 * zero point before rounding, the per-tensor and per-channel ops after.
 */
template <typename T, typename K, typename S>
T quantize_val_with_inv_scale(
    S inv_scale,
    int64_t zero_point,
    K value,
    int64_t quant_min,
    int64_t quant_max,
    bool zero_point_before_rounding = false) {
  const S scaled_value = static_cast<S>(
      static_cast<double>(inv_scale) * static_cast<double>(value));
  // Map NaN to the zero point and clamp infinities before integer conversion.
  // Double precision keeps int32 bounds exactly representable while clamping.
  double qvalue = static_cast<double>(zero_point);
  if (!std::isnan(scaled_value)) {
    qvalue = zero_point_before_rounding
        ? std::nearbyint(static_cast<double>(scaled_value) + qvalue)
        : qvalue + static_cast<double>(std::nearbyint(scaled_value));
  }
  const double clamped_value = std::min(
      static_cast<double>(quant_max),
      std::max(static_cast<double>(quant_min), qvalue));
  return static_cast<T>(clamped_value);
}

template <typename T, typename K>
T quantize_val(
    double scale,
    int64_t zero_point,
    K value,
    int64_t quant_min,
    int64_t quant_max) {
  // Take 1.0 / scale in double and narrow it once, as the eager per-tensor op
  // does.
  return quantize_val_with_inv_scale<T>(
      static_cast<float>(1.0 / scale), zero_point, value, quant_min, quant_max);
}

#if defined(__aarch64__) || defined(__ARM_NEON__)

// Traits for type-specific NEON operations
template <typename T>
struct NeonQuantizeTraits;

template <>
struct NeonQuantizeTraits<uint8_t> {
  // Narrow int16x8 to uint8x8 with saturation (unsigned)
  static inline uint8x8_t narrow_and_saturate(int16x8_t v) {
    return vqmovun_s16(v);
  }

  // Store uint8x8 to memory
  static inline void store(uint8_t* ptr, uint8x8_t v) {
    vst1_u8(ptr, v);
  }

  // Scalar clamping for uint8
  static inline uint8_t clamp_scalar(int32_t val) {
    return static_cast<uint8_t>(std::min(255, std::max(0, val)));
  }
};

template <>
struct NeonQuantizeTraits<int8_t> {
  // Narrow int16x8 to int8x8 with saturation (signed)
  static inline int8x8_t narrow_and_saturate(int16x8_t v) {
    return vqmovn_s16(v);
  }

  // Store int8x8 to memory
  static inline void store(int8_t* ptr, int8x8_t v) {
    vst1_s8(ptr, v);
  }

  // Scalar clamping for int8
  static inline int8_t clamp_scalar(int32_t val) {
    return static_cast<int8_t>(std::min(127, std::max(-128, val)));
  }
};

// Unified ARM NEON optimized quantization for contiguous blocks
// Processes N elements with a single scale/zero_point pair
// Used for both per-tensor (entire tensor) and per-channel (one block per
// channel)
template <typename T>
void quantize_arm(
    const float* __restrict__ in,
    T* __restrict__ out,
    const int64_t N,
    const float inv_scale,
    const int32_t zero_point,
    const int32_t quant_min,
    const int32_t quant_max) {
  using Traits = NeonQuantizeTraits<T>;
  const float32x4_t vinv_scale = vdupq_n_f32(inv_scale);

#if defined(__aarch64__)
  // ARMv8: Use vcvtnq_s32_f32 for rounding
  const int16x8_t vzero_point = vdupq_n_s16(static_cast<int16_t>(zero_point));
  const int16x8_t vquant_min = vdupq_n_s16(static_cast<int16_t>(quant_min));
  const int16x8_t vquant_max = vdupq_n_s16(static_cast<int16_t>(quant_max));

  int64_t i = 0;
  // Process 8 elements at a time
  for (; i + 8 <= N; i += 8) {
    const float32x4_t vin0123 = vld1q_f32(in + i);
    const float32x4_t vin4567 = vld1q_f32(in + i + 4);

    // FCVTNS maps NaN to zero and saturates infinities before adding
    // zero_point.
    const int32x4_t v0123_rounded =
        vcvtnq_s32_f32(vmulq_f32(vin0123, vinv_scale));
    const int32x4_t v4567_rounded =
        vcvtnq_s32_f32(vmulq_f32(vin4567, vinv_scale));

    // Combine to int16 and add zero_point
    int16x8_t v01234567_packed = vqaddq_s16(
        vqmovn_high_s32(vqmovn_s32(v0123_rounded), v4567_rounded), vzero_point);

    // Clamp to quant_min/quant_max
    v01234567_packed = vmaxq_s16(v01234567_packed, vquant_min);
    v01234567_packed = vminq_s16(v01234567_packed, vquant_max);

    // Convert to T (int8/uint8) with saturation using type-specific operation
    const auto vout01234567 = Traits::narrow_and_saturate(v01234567_packed);
    Traits::store(out + i, vout01234567);
  }

  // Handle remaining elements with proper quant_min/quant_max clamping
  for (; i < N; ++i) {
    out[i] = quantize_val_with_inv_scale<T>(
        inv_scale, zero_point, in[i], quant_min, quant_max);
  }

#else
  // ARMv7: Use magic float rounding
  const int32x4_t voffset = vdupq_n_s32(zero_point - 0x4B400000);
  const float32x4_t vmagic_float = vdupq_n_f32(12582912.0f);
  const float32x4_t vmagic_float_maximum = vdupq_n_f32(4194304.0f);

  int64_t i = 0;
  // Process 8 elements at a time
  for (; i + 8 <= N; i += 8) {
    const float32x4_t vin0123 = vld1q_f32(in + i);
    const float32x4_t vin4567 = vld1q_f32(in + i + 4);

    const float32x4_t vscaled0123 = vmulq_f32(vin0123, vinv_scale);
    const float32x4_t vscaled4567 = vmulq_f32(vin4567, vinv_scale);
    const uint32x4_t valid = vandq_u32(
        vcleq_f32(vabsq_f32(vscaled0123), vmagic_float_maximum),
        vcleq_f32(vabsq_f32(vscaled4567), vmagic_float_maximum));
    const uint32x2_t valid_pairs =
        vand_u32(vget_low_u32(valid), vget_high_u32(valid));
    if (vget_lane_u32(vpmin_u32(valid_pairs, valid_pairs), 0) != UINT32_MAX) {
      for (int64_t j = 0; j < 8; ++j) {
        out[i + j] = quantize_val_with_inv_scale<T>(
            inv_scale, zero_point, in[i + j], quant_min, quant_max);
      }
      continue;
    }

    const int32x4_t vraw0123 = vaddq_s32(
        voffset, vreinterpretq_s32_f32(vaddq_f32(vmagic_float, vscaled0123)));
    const int32x4_t vraw4567 = vaddq_s32(
        voffset, vreinterpretq_s32_f32(vaddq_f32(vmagic_float, vscaled4567)));

    const int16x8_t vraw01234567 =
        vcombine_s16(vqmovn_s32(vraw0123), vqmovn_s32(vraw4567));

    // Convert to T (int8/uint8) with saturation using type-specific operation
    const auto vout01234567 = Traits::narrow_and_saturate(vraw01234567);
    Traits::store(out + i, vout01234567);
  }

  // Handle remaining elements with proper quant_min/quant_max clamping
  for (; i < N; ++i) {
    out[i] = quantize_val_with_inv_scale<T>(
        inv_scale, zero_point, in[i], quant_min, quant_max);
  }
#endif
}

#if defined(__aarch64__)

// The eager per-channel and per-token ops multiply by a float64 tensor, so this
// variant of quantize_arm takes the product in double. With
// zero_point_before_rounding it rounds x * inv_scale + zero_point, as the
// per-token op does.
template <typename T>
void quantize_arm_double(
    const float* __restrict__ in,
    T* __restrict__ out,
    const int64_t N,
    const double inv_scale,
    const int32_t zero_point,
    const int32_t quant_min,
    const int32_t quant_max,
    const bool zero_point_before_rounding = false) {
  using Traits = NeonQuantizeTraits<T>;
  const float64x2_t vinv_scale = vdupq_n_f64(inv_scale);
  // One of these two carries the zero point and the other is zero.
  const float64x2_t vzero_point_before = vdupq_n_f64(
      zero_point_before_rounding ? static_cast<double>(zero_point) : 0.0);
  const int16x8_t vzero_point_after = vdupq_n_s16(
      zero_point_before_rounding ? 0 : static_cast<int16_t>(zero_point));
  const int16x8_t vquant_min = vdupq_n_s16(static_cast<int16_t>(quant_min));
  const int16x8_t vquant_max = vdupq_n_s16(static_cast<int16_t>(quant_max));

  // FCVTNS saturates infinities. A NaN product is replaced by zero, so that
  // NaN maps to the zero point either way.
  const auto round_pair = [&](const float32x2_t vin) {
    const float64x2_t vscaled = vmulq_f64(vcvt_f64_f32(vin), vinv_scale);
    const float64x2_t vfinite =
        vbslq_f64(vceqq_f64(vscaled, vscaled), vscaled, vdupq_n_f64(0.0));
    return vqmovn_s64(vcvtnq_s64_f64(vaddq_f64(vfinite, vzero_point_before)));
  };

  int64_t i = 0;
  for (; i + 8 <= N; i += 8) {
    const float32x4_t vin0123 = vld1q_f32(in + i);
    const float32x4_t vin4567 = vld1q_f32(in + i + 4);
    const int32x4_t v0123_rounded = vcombine_s32(
        round_pair(vget_low_f32(vin0123)), round_pair(vget_high_f32(vin0123)));
    const int32x4_t v4567_rounded = vcombine_s32(
        round_pair(vget_low_f32(vin4567)), round_pair(vget_high_f32(vin4567)));

    int16x8_t v01234567_packed = vqaddq_s16(
        vqmovn_high_s32(vqmovn_s32(v0123_rounded), v4567_rounded),
        vzero_point_after);
    v01234567_packed = vmaxq_s16(v01234567_packed, vquant_min);
    v01234567_packed = vminq_s16(v01234567_packed, vquant_max);
    Traits::store(out + i, Traits::narrow_and_saturate(v01234567_packed));
  }

  for (; i < N; ++i) {
    out[i] = quantize_val_with_inv_scale<T>(
        inv_scale,
        zero_point,
        in[i],
        quant_min,
        quant_max,
        zero_point_before_rounding);
  }
}

#endif // defined(__aarch64__)

#endif // defined(__aarch64__) || defined(__ARM_NEON__)

Tensor& quantize_per_tensor_out(
    const Tensor& input,
    double scale,
    int64_t zero_point,
    int64_t quant_min,
    int64_t quant_max,
    ScalarType dtype,
    Tensor& out) {
  torch::executor::Error err = resize_tensor(out, input.sizes());
  ET_CHECK_MSG(
      err == torch::executor::Error::Ok,
      "Failed to resize out Tensor in quantize_per_tensor_out");

  check_quantize_per_tensor_args(input, quant_min, quant_max, dtype, out);

  // Try ARM NEON optimized path for float->int8/uint8 quantization
#if defined(__aarch64__) || defined(__ARM_NEON__)
  if (input.scalar_type() == ScalarType::Float) {
    if (dtype == ScalarType::Byte) {
      quantize_arm<uint8_t>(
          input.const_data_ptr<float>(),
          out.mutable_data_ptr<uint8_t>(),
          input.numel(),
          static_cast<float>(1.0 / scale),
          static_cast<int32_t>(zero_point),
          static_cast<int32_t>(quant_min),
          static_cast<int32_t>(quant_max));
      return out;
    } else if (dtype == ScalarType::Char) {
      quantize_arm<int8_t>(
          input.const_data_ptr<float>(),
          out.mutable_data_ptr<int8_t>(),
          input.numel(),
          static_cast<float>(1.0 / scale),
          static_cast<int32_t>(zero_point),
          static_cast<int32_t>(quant_min),
          static_cast<int32_t>(quant_max));
      return out;
    }
  }
#endif

  // Fallback scalar implementation for all other cases
#define QUANTIZE_IMPL(IN_CTYPE, OUT_CTYPE, out_dtype)              \
  case ScalarType::out_dtype: {                                    \
    auto* out_data_ptr = out.mutable_data_ptr<OUT_CTYPE>();        \
    const auto* input_data_ptr = input.const_data_ptr<IN_CTYPE>(); \
    const auto input_numel = input.numel();                        \
    for (decltype(input.numel()) i = 0; i < input_numel; i++) {    \
      IN_CTYPE value = input_data_ptr[i];                          \
      out_data_ptr[i] = quantize_val<OUT_CTYPE, IN_CTYPE>(         \
          scale, zero_point, value, quant_min, quant_max);         \
    }                                                              \
  } break;
#define CALCULATE_FLOAT_TYPE(IN_CTYPE, in_dtype)         \
  case ScalarType::in_dtype:                             \
    switch (out.scalar_type()) {                         \
      ET_FORALL_INT_TYPES_WITH(IN_CTYPE, QUANTIZE_IMPL); \
      QUANTIZE_IMPL(IN_CTYPE, uint16_t, Bits16)          \
      QUANTIZE_IMPL(IN_CTYPE, uint16_t, UInt16)          \
      default:                                           \
        ET_CHECK_MSG(                                    \
            false,                                       \
            "Unhandled output dtype %" PRId8,            \
            static_cast<int8_t>(out.scalar_type()));     \
    }                                                    \
    break;

  switch (input.scalar_type()) {
    ET_FORALL_FLOATHBF16_TYPES(CALCULATE_FLOAT_TYPE);
    default:
      ET_CHECK_MSG(
          false,
          "Unhandled input dtype %" PRId8,
          static_cast<int8_t>(input.scalar_type()));
  }
#undef CALCULATE_FLOAT_TYPE
#undef QUANTIZE_IMPL
  return out;
}

Tensor& quantize_per_tensor_tensor_args_out(
    KernelRuntimeContext& context,
    const Tensor& input,
    const Tensor& scale,
    const Tensor& zero_point,
    int64_t quant_min,
    int64_t quant_max,
    ScalarType dtype,
    Tensor& out) {
  // Temporary change to allow not fatal failure for now to unblock some
  // expected failure tests that are dying instead of failure. Will revisit
  // after ET_KERNEL_CHECK is fully implemented and properly allows non fatal
  // failures.
  if (scale.scalar_type() != ScalarType::Double) {
    context.fail(torch::executor::Error::InvalidArgument);
    return out;
  }
  ET_CHECK_MSG(
      scale.scalar_type() == ScalarType::Double,
      "Expected scale to be Double tensor received: %" PRId8,
      static_cast<int8_t>(scale.scalar_type()));
  ET_CHECK_MSG(
      zero_point.scalar_type() == ScalarType::Long,
      "Expected zero_point to be Long tensor received: %" PRId8,
      static_cast<int8_t>(zero_point.scalar_type()));
  ET_CHECK_MSG(
      scale.numel() == 1,
      "Exepcted scale to only have one element received: %zd",
      ssize_t(scale.numel()));
  ET_CHECK_MSG(
      zero_point.numel() == 1,
      "Exepcted zero_point to only have one element received: %zd",
      ssize_t(zero_point.numel()));

  quantize_per_tensor_out(
      input,
      scale.const_data_ptr<double>()[0],
      zero_point.const_data_ptr<int64_t>()[0],
      quant_min,
      quant_max,
      dtype,
      out);
  return out;
}

Tensor& quantize_per_tensor_tensor_args_out(
    const Tensor& input,
    const Tensor& scale,
    const Tensor& zero_point,
    int64_t quant_min,
    int64_t quant_max,
    ScalarType dtype,
    Tensor& out) {
  auto context = KernelRuntimeContext();
  auto& res = quantize_per_tensor_tensor_args_out(
      context, input, scale, zero_point, quant_min, quant_max, dtype, out);
  ET_CHECK(context.failure_state() == Error::Ok);
  return res;
}

Tensor& quantize_per_tensor_out(
    KernelRuntimeContext& context,
    const Tensor& input,
    double scale,
    int64_t zero_point,
    int64_t quant_min,
    int64_t quant_max,
    ScalarType dtype,
    Tensor& out) {
  // TODO(larryliu): Add a context arg to the real op function and remove this
  // wrapper
  (void)context;
  return quantize_per_tensor_out(
      input, scale, zero_point, quant_min, quant_max, dtype, out);
}

Tensor& quantize_per_channel_out(
    const Tensor& input,
    const Tensor& scale,
    const Tensor& zero_point,
    int64_t axis,
    int64_t quant_min,
    int64_t quant_max,
    ScalarType dtype,
    Tensor& out) {
  // normalize axis
  ET_CHECK_MSG(
      tensor_has_dim(input, axis),
      "axis %zd is not legal it should be -input.dim() <= axis < input.dim() %zd",
      ssize_t(axis),
      ssize_t(input.dim()));

  if (axis < 0) {
    axis += nonzero_dim(input);
  }

  ET_CHECK_MSG(
      scale.scalar_type() == ScalarType::Double,
      "scale.scalar_type() %" PRId8 " is not double type",
      static_cast<int8_t>(scale.scalar_type()));

  ET_CHECK_MSG(
      scale.numel() == input.size(axis),
      "scale.numel() %zd != input.size(axis) %zd",
      scale.numel(),
      input.size(axis));

  ET_CHECK_MSG(
      zero_point.scalar_type() == ScalarType::Long,
      "zero_point.scalar_type() %" PRId8 " is not integer type",
      static_cast<int8_t>(zero_point.scalar_type()));

  ET_CHECK_MSG(
      zero_point.numel() == input.size(axis),
      "zero_point.numel() %zd != input.size(axis) %zd",
      zero_point.numel(),
      input.size(axis));

  check_quantize_per_tensor_args(input, quant_min, quant_max, dtype, out);

  const double* scale_data = scale.const_data_ptr<double>();
  const int64_t* zero_point_data = zero_point.const_data_ptr<int64_t>();

  const int64_t axis_size = input.size(axis);
  const int64_t axis_stride = stride_at(input, axis);

  // Try ARM NEON optimized path for float->int8/uint8 quantization. It walks
  // contiguous blocks, so it needs a contiguous input, and it multiplies in
  // double, which needs AArch64.
#if defined(__aarch64__)
  // Calculate the block size for each channel
  int64_t axis_block_size = 1;
  for (int64_t i = axis + 1; i < input.dim(); i++) {
    axis_block_size *= input.size(i);
  }
  if (input.scalar_type() == ScalarType::Float && is_contiguous(input)) {
    const int64_t num_blocks = input.numel() / axis_block_size;
    const int64_t total_elements = input.numel();
    constexpr int64_t MIN_ELEMENTS_FOR_PARALLEL = 512;
    const bool use_parallel = (total_elements >= MIN_ELEMENTS_FOR_PARALLEL);

    if (dtype == ScalarType::Byte) {
      auto* out_data_ptr = out.mutable_data_ptr<uint8_t>();
      const auto* input_data_ptr = input.const_data_ptr<float>();

      if (use_parallel) {
        ::executorch::extension::parallel_for(
            0, num_blocks, 1, [&](const int64_t begin, const int64_t end) {
              for (int64_t block = begin; block < end; ++block) {
                int64_t channel_idx = block % axis_size;
                const double inv_scale = 1.0 / scale_data[channel_idx];
                int32_t zp = static_cast<int32_t>(zero_point_data[channel_idx]);

                const float* in_ptr = input_data_ptr + block * axis_block_size;
                uint8_t* out_ptr = out_data_ptr + block * axis_block_size;

                quantize_arm_double<uint8_t>(
                    in_ptr,
                    out_ptr,
                    axis_block_size,
                    inv_scale,
                    zp,
                    static_cast<int32_t>(quant_min),
                    static_cast<int32_t>(quant_max));
              }
            });
      } else {
        // Process each contiguous block (which shares the same
        // scale/zero_point)
        for (int64_t block = 0; block < num_blocks; ++block) {
          int64_t channel_idx = block % axis_size;
          const double inv_scale = 1.0 / scale_data[channel_idx];
          int32_t zp = static_cast<int32_t>(zero_point_data[channel_idx]);

          const float* in_ptr = input_data_ptr + block * axis_block_size;
          uint8_t* out_ptr = out_data_ptr + block * axis_block_size;

          quantize_arm_double<uint8_t>(
              in_ptr,
              out_ptr,
              axis_block_size,
              inv_scale,
              zp,
              static_cast<int32_t>(quant_min),
              static_cast<int32_t>(quant_max));
        }
      }
      return out;
    } else if (dtype == ScalarType::Char) {
      auto* out_data_ptr = out.mutable_data_ptr<int8_t>();
      const auto* input_data_ptr = input.const_data_ptr<float>();

      if (use_parallel) {
        ::executorch::extension::parallel_for(
            0, num_blocks, 1, [&](const int64_t begin, const int64_t end) {
              for (int64_t block = begin; block < end; ++block) {
                int64_t channel_idx = block % axis_size;
                const double inv_scale = 1.0 / scale_data[channel_idx];
                int32_t zp = static_cast<int32_t>(zero_point_data[channel_idx]);

                const float* in_ptr = input_data_ptr + block * axis_block_size;
                int8_t* out_ptr = out_data_ptr + block * axis_block_size;

                quantize_arm_double<int8_t>(
                    in_ptr,
                    out_ptr,
                    axis_block_size,
                    inv_scale,
                    zp,
                    static_cast<int32_t>(quant_min),
                    static_cast<int32_t>(quant_max));
              }
            });
      } else {
        // Process each contiguous block (which shares the same
        // scale/zero_point)
        for (int64_t block = 0; block < num_blocks; ++block) {
          int64_t channel_idx = block % axis_size;
          const double inv_scale = 1.0 / scale_data[channel_idx];
          int32_t zp = static_cast<int32_t>(zero_point_data[channel_idx]);

          const float* in_ptr = input_data_ptr + block * axis_block_size;
          int8_t* out_ptr = out_data_ptr + block * axis_block_size;

          quantize_arm_double<int8_t>(
              in_ptr,
              out_ptr,
              axis_block_size,
              inv_scale,
              zp,
              static_cast<int32_t>(quant_min),
              static_cast<int32_t>(quant_max));
        }
      }
      return out;
    }
  }
#endif

  // Fallback scalar implementation
#define QUANTIZE_IMPL(CTYPE_IN, CTYPE_OUT, out_dtype)                          \
  case ScalarType::out_dtype: {                                                \
    auto* out_data_ptr = out.mutable_data_ptr<CTYPE_OUT>();                    \
    const auto* input_data_ptr = input.const_data_ptr<CTYPE_IN>();             \
    const int64_t input_numel = input.numel();                                 \
    /* Single loop over all elements */                                        \
    for (int64_t i = 0; i < input_numel; i++) {                                \
      /* Calculate which channel this element belongs to */                    \
      int64_t channel_idx = (i / axis_stride) % axis_size;                     \
      /* Get quantization parameters for this channel */                       \
      double _scale = scale_data[channel_idx];                                 \
      int64_t _zero_point = zero_point_data[channel_idx];                      \
      /* The eager op multiplies by a float64 tensor: keep the */              \
      /* product in double */                                                  \
      out_data_ptr[i] = quantize_val_with_inv_scale<CTYPE_OUT>(                \
          1.0 / _scale, _zero_point, input_data_ptr[i], quant_min, quant_max); \
    }                                                                          \
  } break;

#define CALCULATE_FLOAT_TYPE(CTYPE_IN, in_dtype)         \
  case ScalarType::in_dtype:                             \
    switch (out.scalar_type()) {                         \
      ET_FORALL_INT_TYPES_WITH(CTYPE_IN, QUANTIZE_IMPL); \
      QUANTIZE_IMPL(CTYPE_IN, uint16_t, Bits16)          \
      QUANTIZE_IMPL(CTYPE_IN, uint16_t, UInt16)          \
      default:                                           \
        ET_CHECK_MSG(                                    \
            false,                                       \
            "Unhandled output dtype %" PRId8,            \
            static_cast<int8_t>(out.scalar_type()));     \
    }                                                    \
    break;

  switch (input.scalar_type()) {
    ET_FORALL_FLOATHBF16_TYPES(CALCULATE_FLOAT_TYPE);
    default:
      ET_CHECK_MSG(
          false,
          "Unhandled input dtype %" PRId8,
          static_cast<int8_t>(input.scalar_type()));
  }
#undef CALCULATE_FLOAT_TYPE
#undef QUANTIZE_IMPL

  return out;
}

Tensor& quantize_per_channel_out(
    KernelRuntimeContext& context,
    const Tensor& input,
    const Tensor& scale,
    const Tensor& zero_point,
    int64_t axis,
    int64_t quant_min,
    int64_t quant_max,
    ScalarType dtype,
    Tensor& out) {
  (void)context;
  torch::executor::Error err = resize_tensor(out, input.sizes());
  ET_CHECK_MSG(
      err == torch::executor::Error::Ok,
      "Failed to resize out Tensor in quantize_per_channel_out");

  return quantize_per_channel_out(
      input, scale, zero_point, axis, quant_min, quant_max, dtype, out);
}

Tensor& quantize_per_token_out(
    const Tensor& input,
    const Tensor& scale,
    const Tensor& zero_point,
    int64_t quant_min,
    int64_t quant_max,
    ScalarType dtype,
    Tensor& out) {
  ET_CHECK_MSG(input.dim() > 0, "input must have at least one dimension");
  // A token is the values along the last dimension.
  const size_t token_size = input.size(input.dim() - 1);
  const size_t num_tokens = getLeadingDims(input, input.dim() - 1);

#ifdef USE_ATEN_LIB
  // The strides of the input also index `out`.
  ET_CHECK_MSG(
      input.is_non_overlapping_and_dense(), "input must be a dense tensor");
#else
  torch::executor::Error err = resize_tensor(out, input.sizes());
  ET_CHECK_MSG(
      err == torch::executor::Error::Ok,
      "Failed to resize out Tensor in quantize_per_token_out");
#endif

  ET_CHECK_MSG(
      scale.scalar_type() == ScalarType::Double,
      "scale.scalar_type() %" PRId8 " is not double type",
      static_cast<int8_t>(scale.scalar_type()));
  ET_CHECK_MSG(
      static_cast<size_t>(scale.numel()) == num_tokens,
      "scale.numel() %zd != number of tokens %zu",
      ssize_t(scale.numel()),
      num_tokens);
  ET_CHECK_MSG(
      zero_point.scalar_type() == ScalarType::Long,
      "zero_point.scalar_type() %" PRId8 " is not integer type",
      static_cast<int8_t>(zero_point.scalar_type()));
  ET_CHECK_MSG(
      static_cast<size_t>(zero_point.numel()) == num_tokens,
      "zero_point.numel() %zd != number of tokens %zu",
      ssize_t(zero_point.numel()),
      num_tokens);

  check_quantize_per_tensor_args(input, quant_min, quant_max, dtype, out);

  const double* scale_data = scale.const_data_ptr<double>();
  const int64_t* zero_point_data = zero_point.const_data_ptr<int64_t>();

  // The eager op rounds input * (1.0 / scales) + zero_points, with the product
  // in double for a float64 scale tensor. The per-channel op differs: it rounds
  // before adding the zero point.
#if defined(__aarch64__)
  if (input.scalar_type() == ScalarType::Float && is_contiguous(input) &&
      (dtype == ScalarType::Byte || dtype == ScalarType::Char)) {
    const float* input_data_ptr = input.const_data_ptr<float>();
    constexpr size_t MIN_ELEMENTS_FOR_PARALLEL = 512;
    const auto quantize_tokens = [&](auto* out_data_ptr) {
      const auto quantize_range = [&](const int64_t begin, const int64_t end) {
        for (int64_t token = begin; token < end; ++token) {
          quantize_arm_double(
              input_data_ptr + token * token_size,
              out_data_ptr + token * token_size,
              token_size,
              1.0 / scale_data[token],
              static_cast<int32_t>(zero_point_data[token]),
              static_cast<int32_t>(quant_min),
              static_cast<int32_t>(quant_max),
              /*zero_point_before_rounding=*/true);
        }
      };
      if (static_cast<size_t>(input.numel()) >= MIN_ELEMENTS_FOR_PARALLEL) {
        ::executorch::extension::parallel_for(0, num_tokens, 1, quantize_range);
      } else {
        quantize_range(0, num_tokens);
      }
    };
    if (dtype == ScalarType::Byte) {
      quantize_tokens(out.mutable_data_ptr<uint8_t>());
    } else {
      quantize_tokens(out.mutable_data_ptr<int8_t>());
    }
    return out;
  }
#endif

  // The strides locate a token for any dim order.
  const size_t last_stride = stride_at(input, input.dim() - 1);

#define QUANTIZE_IMPL(CTYPE_IN, CTYPE_OUT, out_dtype)              \
  case ScalarType::out_dtype: {                                    \
    auto* out_data_ptr = out.mutable_data_ptr<CTYPE_OUT>();        \
    const auto* input_data_ptr = input.const_data_ptr<CTYPE_IN>(); \
    for (size_t token = 0; token < num_tokens; token++) {          \
      const double inv_scale = 1.0 / scale_data[token];            \
      const size_t token_start = token_offset(input, token);       \
      for (size_t i = 0; i < token_size; i++) {                    \
        const size_t ix = token_start + i * last_stride;           \
        out_data_ptr[ix] = quantize_val_with_inv_scale<CTYPE_OUT>( \
            inv_scale,                                             \
            zero_point_data[token],                                \
            input_data_ptr[ix],                                    \
            quant_min,                                             \
            quant_max,                                             \
            /*zero_point_before_rounding=*/true);                  \
      }                                                            \
    }                                                              \
  } break;

#define CALCULATE_FLOAT_TYPE(CTYPE_IN, in_dtype)         \
  case ScalarType::in_dtype:                             \
    switch (out.scalar_type()) {                         \
      ET_FORALL_INT_TYPES_WITH(CTYPE_IN, QUANTIZE_IMPL); \
      QUANTIZE_IMPL(CTYPE_IN, uint16_t, Bits16)          \
      QUANTIZE_IMPL(CTYPE_IN, uint16_t, UInt16)          \
      default:                                           \
        ET_CHECK_MSG(                                    \
            false,                                       \
            "Unhandled output dtype %" PRId8,            \
            static_cast<int8_t>(out.scalar_type()));     \
    }                                                    \
    break;

  switch (input.scalar_type()) {
    ET_FORALL_FLOATHBF16_TYPES(CALCULATE_FLOAT_TYPE);
    default:
      ET_CHECK_MSG(
          false,
          "Unhandled input dtype %" PRId8,
          static_cast<int8_t>(input.scalar_type()));
  }
#undef CALCULATE_FLOAT_TYPE
#undef QUANTIZE_IMPL

  return out;
}

Tensor& quantize_per_token_out(
    RuntimeContext& context,
    const Tensor& input,
    const Tensor& scale,
    const Tensor& zero_point,
    int64_t quant_min,
    int64_t quant_max,
    ScalarType dtype,
    Tensor& out) {
  (void)context;
  return quantize_per_token_out(
      input, scale, zero_point, quant_min, quant_max, dtype, out);
}
} // namespace native
} // namespace executor
} // namespace torch

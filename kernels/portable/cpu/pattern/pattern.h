/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/* Naming Convention
--------------------
Each pattern name should be all lowercase words separated by underscores.

It should start with unary/binary/ternary depending on the number of input
tensors.

It should then specify the type of function that it is. E.g: ufunc, reduce, etc
Ufunc is a concept used in NumPy and PyTorch (short for universal function)
See NumPy's definition here: https://numpy.org/doc/stable/reference/ufuncs.html

It should then specify the sets of dtypes accepted as inputs and output.
We currently support the following sets of dtypes:
 - bool   {Bool}
 - int    {Byte, Char, Short, Int, Long}
 - intb   {Byte, Char, Short, Int, Long, Bool}
 - float  {Float, Double}
 - floath {Half, Float, Double}
 - floatb {Float, Double, Bool}
 - real   {Byte, Char, Short, Int, Long, Float, Double}
 - realb  {Byte, Char, Short, Int, Long, Float, Double, Bool}
 - realh  {Byte, Char, Short, Int, Long, Half, Float, Double}
 - realhb {Byte, Char, Short, Int, Long, Half, Float, Double, Bool}

Input types are separated from output types by the "to" word.
Input types are separated by underscores. Output types as well, in the cases
when there are multiple outputs.
In the case of ops that only allow the same dtype (for example abs/neg where
the input and output dtype must be the same, only that dtype is specified.
E.g, there is a difference between:
 - unary_ufunc_real_to_real
     (output and input types must be real, but might be different)
 - unary_ufunc_real
     (output must be same type than input, which must be real)

A pattern named using this convention will be quite generic. If the pattern in
question is a bit more specific, then add a descriptive sufix. */

#pragma once

#include <executorch/kernels/portable/cpu/util/functional_util.h>
#include <executorch/runtime/kernel/dtype_dispatch.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace internal {

/// unary_ufunc_realhbf16_kept for every dtype.
Tensor& unary_ufunc_realhbf16(
    float (*fn_float)(float),
    double (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out);

/// unary_ufunc_realhbbf16_to_bool_kept for every dtype.
Tensor& unary_ufunc_realhbbf16_to_bool(
    bool (*fn_float)(float),
    bool (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out);

/// unary_ufunc_realhbbf16_to_floathbf16_kept for every dtype.
Tensor& unary_ufunc_realhbbf16_to_floathbf16(
    float (*fn_float)(float),
    double (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out);

// The *_kept templates below are not inlined, so that kernels whose
// selections keep the same dtypes share one instantiation. Owner is a type
// local to the one translation unit that instantiates a template for every
// dtype; it gives that instantiation and its loops internal linkage, which lets
// compilers inline the loops.

/**
 * Implements an op pattern for ops that take a single input tensor of any
 * realh dtye, no additional arguments, and outputs a tensor of the same size
 * and dtype. The function fn specifies the math operation which is applied to
 * the input tensor element-wise. Instantiates only the input dtypes in
 * InDtypes.
 */
template <::executorch::runtime::DtypeMask InDtypes, typename Owner = void>
ET_NOINLINE Tensor& unary_ufunc_realhbf16_kept(
    float (*fn_float)(float),
    double (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out) {
  // Resize for dynamic shape
  ET_KERNEL_CHECK_MSG(
      ctx,
      resize_tensor(out, in.sizes()) == Error::Ok,
      InvalidArgument,
      out,
      "Failed to resize output tensor.");

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_shape_and_dtype(in, out), InvalidArgument, out);

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  ::executorch::runtime::dispatch_dtype<
      ::executorch::runtime::kRealHBF16DtypeGroup.kMask,
      InDtypes>(in.scalar_type(), ctx, __func__, [&](auto in_dtype) {
    using CTYPE = typename decltype(in_dtype)::type;
    apply_unary_map_fn(
        [fn_double, fn_float](const CTYPE val_in) {
          if constexpr (std::is_same_v<CTYPE, double>) {
            (void)fn_float;
            double xi = static_cast<double>(val_in);
            return fn_double(xi);
          } else {
            (void)fn_double;
            float xi = static_cast<float>(val_in);
            return static_cast<CTYPE>(fn_float(xi));
          }
        },
        in.const_data_ptr<CTYPE>(),
        out.mutable_data_ptr<CTYPE>(),
        in.numel());
  });

  return out;
}

/**
 * Implements an op pattern for ops that take a single input tensor of any
 * realhbbf16 dtype (real/half/bool/bfloat16), no additional arguments, and
 * outputs a boolean tensor of the same size. The function fn specifies the math
 * operation which is applied to the input tensor element-wise. Instantiates
 * only the input dtypes in InDtypes.
 */
template <::executorch::runtime::DtypeMask InDtypes, typename Owner = void>
ET_NOINLINE Tensor& unary_ufunc_realhbbf16_to_bool_kept(
    bool (*fn_float)(float),
    bool (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out) {
  // Resize for dynamic shape
  ET_KERNEL_CHECK_MSG(
      ctx,
      resize_tensor(out, in.sizes()) == Error::Ok,
      InvalidArgument,
      out,
      "Failed to resize output tensor.");

  ET_KERNEL_CHECK_MSG(
      ctx,
      out.scalar_type() == executorch::aten::ScalarType::Bool,
      InvalidArgument,
      out,
      "Expected out tensor to have dtype Bool, but got %" PRId8 " instead.",
      static_cast<int8_t>(out.scalar_type()));

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  const auto in_type = in.scalar_type();

  ::executorch::runtime::dispatch_dtype<
      ::executorch::runtime::kRealHBBF16DtypeGroup.kMask,
      InDtypes>(in_type, ctx, __func__, [&](auto in_dtype) {
    using CTYPE_IN = typename decltype(in_dtype)::type;
    apply_unary_map_fn(
        [fn_double, fn_float](const CTYPE_IN val_in) {
          if constexpr (std::is_same_v<CTYPE_IN, double>) {
            (void)fn_float;
            double xi = static_cast<double>(val_in);
            return static_cast<bool>(fn_double(xi));
          } else {
            (void)fn_double;
            float xi = static_cast<float>(val_in);
            return static_cast<bool>(fn_float(xi));
          }
        },
        in.const_data_ptr<CTYPE_IN>(),
        out.mutable_data_ptr<bool>(),
        in.numel());
  });

  return out;
}

/**
 * Implements an op pattern for ops that take a single input tensor of any
 * realhbbf16 dtype (real/half/bool/bfloat16), no additional arguments, and
 * outputs a floating point tensor of the same size. The function fn specifies
 * the math operation which is applied to the input tensor element-wise.
 * Instantiates only the input dtypes in InDtypes and the output dtypes in
 * OutDtypes.
 */
template <
    ::executorch::runtime::DtypeMask InDtypes,
    ::executorch::runtime::DtypeMask OutDtypes,
    typename Owner = void>
ET_NOINLINE Tensor& unary_ufunc_realhbbf16_to_floathbf16_kept(
    float (*fn_float)(float),
    double (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out) {
  ET_KERNEL_CHECK(ctx, tensor_is_floating_type(out), InvalidArgument, out);

  // Resize for dynamic shape
  ET_KERNEL_CHECK_MSG(
      ctx,
      resize_tensor(out, in.sizes()) == Error::Ok,
      InvalidArgument,
      out,
      "Failed to resize output tensor.");

  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  const auto in_type = in.scalar_type();
  const auto out_type = out.scalar_type();

  ::executorch::runtime::dispatch_dtype<
      ::executorch::runtime::kRealHBBF16DtypeGroup.kMask,
      InDtypes>(in_type, ctx, __func__, [&](auto in_dtype) {
    using CTYPE_IN = typename decltype(in_dtype)::type;
    ::executorch::runtime::dispatch_dtype<
        ::executorch::runtime::kFloatHBF16DtypeGroup.kMask,
        OutDtypes>(out_type, ctx, __func__, [&](auto out_dtype) {
      using CTYPE_OUT = typename decltype(out_dtype)::type;
      apply_unary_map_fn(
          [fn_double, fn_float](const CTYPE_IN val_in) {
            if constexpr (std::is_same_v<CTYPE_IN, double>) {
              (void)fn_float;
              double xi = static_cast<double>(val_in);
              return static_cast<CTYPE_OUT>(fn_double(xi));
            } else {
              (void)fn_double;
              float xi = static_cast<float>(val_in);
              return static_cast<CTYPE_OUT>(fn_float(xi));
            }
          },
          in.const_data_ptr<CTYPE_IN>(),
          out.mutable_data_ptr<CTYPE_OUT>(),
          in.numel());
    });
  });

  return out;
}

/// unary_ufunc_realhbf16_kept for the dtypes the kernel's selection records
/// for in, parameter 1. With nothing pruned, kernels share
/// unary_ufunc_realhbf16.
template <typename Selection>
ET_INLINE Tensor& unary_ufunc_realhbf16(
    const Selection& /*selected_dtypes*/,
    float (*fn_float)(float),
    double (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out) {
  constexpr auto kInDtypes = Selection::template dtypes_for_arg<1>();
  if constexpr (kInDtypes == ::executorch::runtime::kAllDtypes) {
    return unary_ufunc_realhbf16(fn_float, fn_double, ctx, in, out);
  } else {
    return unary_ufunc_realhbf16_kept<kInDtypes>(
        fn_float, fn_double, ctx, in, out);
  }
}

#define DEFINE_UNARY_UFUNC_REALHBF16(op_name, fn)                             \
  Tensor& op_name(KernelRuntimeContext& ctx, const Tensor& in, Tensor& out) { \
    return internal::unary_ufunc_realhbf16(                                   \
        ::executorch::runtime::selected_dtypes<&op_name>(),                   \
        fn,                                                                   \
        fn,                                                                   \
        ctx,                                                                  \
        in,                                                                   \
        out);                                                                 \
  }

/// unary_ufunc_realhbbf16_to_bool_kept for the dtypes the kernel's selection
/// records for in, parameter 1. With nothing pruned, kernels share
/// unary_ufunc_realhbbf16_to_bool.
template <typename Selection>
ET_INLINE Tensor& unary_ufunc_realhbbf16_to_bool(
    const Selection& /*selected_dtypes*/,
    bool (*fn_float)(float),
    bool (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out) {
  constexpr auto kInDtypes = Selection::template dtypes_for_arg<1>();
  if constexpr (kInDtypes == ::executorch::runtime::kAllDtypes) {
    return unary_ufunc_realhbbf16_to_bool(fn_float, fn_double, ctx, in, out);
  } else {
    return unary_ufunc_realhbbf16_to_bool_kept<kInDtypes>(
        fn_float, fn_double, ctx, in, out);
  }
}

#define DEFINE_UNARY_UFUNC_REALHBBF16_TO_BOOL(op_name, fn)                    \
  Tensor& op_name(KernelRuntimeContext& ctx, const Tensor& in, Tensor& out) { \
    return internal::unary_ufunc_realhbbf16_to_bool(                          \
        ::executorch::runtime::selected_dtypes<&op_name>(),                   \
        fn,                                                                   \
        fn,                                                                   \
        ctx,                                                                  \
        in,                                                                   \
        out);                                                                 \
  }

/// unary_ufunc_realhbbf16_to_floathbf16_kept for the dtypes the kernel's
/// selection records for in and out, parameters 1 and 2. With nothing pruned,
/// kernels share unary_ufunc_realhbbf16_to_floathbf16.
template <typename Selection>
ET_INLINE Tensor& unary_ufunc_realhbbf16_to_floathbf16(
    const Selection& /*selected_dtypes*/,
    float (*fn_float)(float),
    double (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out) {
  constexpr auto kInDtypes = Selection::template dtypes_for_arg<1>();
  constexpr auto kOutDtypes = Selection::template dtypes_for_arg<2>();
  if constexpr (
      kInDtypes == ::executorch::runtime::kAllDtypes &&
      kOutDtypes == ::executorch::runtime::kAllDtypes) {
    return unary_ufunc_realhbbf16_to_floathbf16(
        fn_float, fn_double, ctx, in, out);
  } else {
    return unary_ufunc_realhbbf16_to_floathbf16_kept<kInDtypes, kOutDtypes>(
        fn_float, fn_double, ctx, in, out);
  }
}

#define DEFINE_UNARY_UFUNC_REALHBBF16_TO_FLOATHBF16(op_name, fn)              \
  Tensor& op_name(KernelRuntimeContext& ctx, const Tensor& in, Tensor& out) { \
    return internal::unary_ufunc_realhbbf16_to_floathbf16(                    \
        ::executorch::runtime::selected_dtypes<&op_name>(),                   \
        fn,                                                                   \
        fn,                                                                   \
        ctx,                                                                  \
        in,                                                                   \
        out);                                                                 \
  }

} // namespace internal
} // namespace native
} // namespace executor
} // namespace torch

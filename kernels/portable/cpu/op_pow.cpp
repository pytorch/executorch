/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cmath>

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace {

// Like ATen, integer pow multiplies in the integer type and wraps on overflow,
// instead of rounding through floating point.
template <typename T>
T integer_pow(T base, T exp) {
  if constexpr (std::is_signed_v<T>) {
    if (exp < 0) {
      if (base == 1) {
        return 1;
      }
      if (base == -1) {
        return exp % 2 == 0 ? 1 : -1;
      }
      return 0;
    }
  }
  // Unsigned math keeps the wraparound well defined.
  using U = std::make_unsigned_t<decltype(base * base)>;
  U result = 1;
  U factor = static_cast<U>(base);
  while (exp != 0) {
    if (exp & 1) {
      result *= factor;
    }
    exp /= 2;
    factor *= factor;
  }
  return static_cast<T>(result);
}

} // namespace

Tensor& pow_Tensor_Tensor_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Tensor& b,
    Tensor& out) {
  // Common Dtype
  ScalarType common_type = promoteTypes(a.scalar_type(), b.scalar_type());

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (canCast(common_type, out.scalar_type()) &&
       common_type != ScalarType::Bool),
      InvalidArgument,
      out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, b, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx,
      resize_to_broadcast_target_size(a, b, out) == Error::Ok,
      InvalidArgument,
      out);

  // Compute Dtype
  ScalarType compute_type = utils::get_compute_type(common_type);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "pow.Tensor_Tensor_out");

  if (isIntegralType(compute_type, /*includeBool=*/false)) {
    ET_SWITCH_INT_TYPES(compute_type, ctx, op_name, CTYPE_COMPUTE, [&]() {
      utils::apply_bitensor_elementwise_fn<
          CTYPE_COMPUTE,
          op_name,
          utils::SupportedTensorDtypes::REALHBF16>(
          [](const CTYPE_COMPUTE val_a, const CTYPE_COMPUTE val_b) {
            return integer_pow(val_a, val_b);
          },
          ctx,
          a,
          utils::SupportedTensorDtypes::REALHBBF16,
          b,
          utils::SupportedTensorDtypes::REALHBBF16,
          out);
    });
    return out;
  }

  ET_SWITCH_FLOAT_TYPES(compute_type, ctx, op_name, CTYPE_COMPUTE, [&]() {
    utils::apply_bitensor_elementwise_fn<
        CTYPE_COMPUTE,
        op_name,
        utils::SupportedTensorDtypes::REALHBF16>(
        [](const auto& val_a, const auto& val_b) {
          return executorch::math::pow(val_a, val_b);
        },
        ctx,
        a,
        utils::SupportedTensorDtypes::REALHBBF16,
        b,
        utils::SupportedTensorDtypes::REALHBBF16,
        out);
  });

  return out;
}

Tensor& pow_Tensor_Scalar_out(
    KernelRuntimeContext& ctx,
    const Tensor& a,
    const Scalar& b,
    Tensor& out) {
  // Common Dtype
  ScalarType common_type = utils::promote_type_with_scalar(a.scalar_type(), b);

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (canCast(common_type, out.scalar_type()) &&
       common_type != ScalarType::Bool),
      InvalidArgument,
      out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(a, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, a.sizes()) == Error::Ok, InvalidArgument, out);

  // Compute Dtype
  ScalarType compute_type = utils::get_compute_type(common_type);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "pow.Tensor_Scalar_out");

  if (isIntegralType(compute_type, /*includeBool=*/false)) {
    ET_SWITCH_INT_TYPES(compute_type, ctx, op_name, CTYPE_COMPUTE, [&]() {
      const auto opt_b =
          utils::internal::check_overflow_scalar_cast<CTYPE_COMPUTE>(b);
      ET_KERNEL_CHECK_MSG(
          ctx,
          opt_b.has_value() && utils::scalar_to<int64_t>(b) >= 0,
          InvalidArgument,
          ,
          "Integer pow needs a non-negative exponent that fits the dtype");
      const CTYPE_COMPUTE val_b = opt_b.value();
      utils::apply_unitensor_elementwise_fn<
          CTYPE_COMPUTE,
          op_name,
          utils::SupportedTensorDtypes::REALHBF16>(
          [val_b](const CTYPE_COMPUTE val_a) {
            return integer_pow(val_a, val_b);
          },
          ctx,
          a,
          utils::SupportedTensorDtypes::REALHBBF16,
          out);
    });
    return out;
  }

  ET_SWITCH_FLOAT_TYPES(compute_type, ctx, op_name, CTYPE_COMPUTE, [&]() {
    const CTYPE_COMPUTE val_b = utils::scalar_to<CTYPE_COMPUTE>(b);
    utils::apply_unitensor_elementwise_fn<
        CTYPE_COMPUTE,
        op_name,
        utils::SupportedTensorDtypes::REALHBF16>(
        // Casting val_b here supports vectorization; it does
        // nothing if we are not vectorizing (casts to
        // CTYPE_COMPUTE) and casts to a vectorized type
        // otherwise.
        [val_b](const auto val_a) {
          return executorch::math::pow(val_a, decltype(val_a)(val_b));
        },
        ctx,
        a,
        utils::SupportedTensorDtypes::REALHBBF16,
        out);
  });

  return out;
}

Tensor& pow_Scalar_out(
    KernelRuntimeContext& ctx,
    const Scalar& a,
    const Tensor& b,
    Tensor& out) {
  // Common Dtype
  ScalarType common_type = utils::promote_type_with_scalar(b.scalar_type(), a);

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx,
      (canCast(common_type, out.scalar_type()) &&
       common_type != ScalarType::Bool),
      InvalidArgument,
      out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(b, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, b.sizes()) == Error::Ok, InvalidArgument, out);

  // Compute Dtype
  ScalarType compute_type = utils::get_compute_type(common_type);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "pow.Scalar_out");

  if (isIntegralType(compute_type, /*includeBool=*/false)) {
    ET_SWITCH_INT_TYPES(compute_type, ctx, op_name, CTYPE_COMPUTE, [&]() {
      const CTYPE_COMPUTE val_a = utils::scalar_to<CTYPE_COMPUTE>(a);
      utils::apply_unitensor_elementwise_fn<
          CTYPE_COMPUTE,
          op_name,
          utils::SupportedTensorDtypes::REALHBF16>(
          [val_a](const CTYPE_COMPUTE val_b) {
            return integer_pow(val_a, val_b);
          },
          ctx,
          b,
          utils::SupportedTensorDtypes::REALHBBF16,
          out);
    });
    return out;
  }

  ET_SWITCH_FLOAT_TYPES(compute_type, ctx, op_name, CTYPE_COMPUTE, [&]() {
    const CTYPE_COMPUTE val_a = utils::scalar_to<CTYPE_COMPUTE>(a);
    utils::apply_unitensor_elementwise_fn<
        CTYPE_COMPUTE,
        op_name,
        utils::SupportedTensorDtypes::REALHBF16>(
        // Casting val_a here supports vectorization; it does
        // nothing if we are not vectorizing (casts to
        // CTYPE_COMPUTE) and casts to a vectorized type
        // otherwise.
        [val_a](const auto val_b) {
          return executorch::math::pow(decltype(val_b)(val_a), val_b);
        },
        ctx,
        b,
        utils::SupportedTensorDtypes::REALHBBF16,
        out);
  });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

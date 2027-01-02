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

// Like ATen, integer pow wraps around in the common dtype T.
template <typename T>
int64_t integer_pow(int64_t base, int64_t exp) {
  base = static_cast<T>(base);
  if (exp < 0) {
    if (base != 1 && base != -1) {
      return 0;
    }
    exp &= 1;
  }
  uint64_t result = 1;
  uint64_t factor = static_cast<uint64_t>(base);
  while (exp != 0) {
    if (exp & 1) {
      result *= factor;
    }
    exp >>= 1;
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

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "pow.Tensor_Tensor_out");

  if (isIntegralType(common_type, /*includeBool=*/false)) {
    // One int64 path for all integer dtypes keeps the code small.
    const auto compute = [&](int64_t (*pow_fn)(int64_t, int64_t)) {
      utils::apply_bitensor_elementwise_fn<
          int64_t,
          op_name,
          utils::SupportedTensorDtypes::REALHBF16>(
          pow_fn,
          ctx,
          a,
          utils::SupportedTensorDtypes::INTB,
          b,
          utils::SupportedTensorDtypes::INTB,
          out);
    };
    ET_SWITCH_INT_TYPES(common_type, ctx, op_name, CTYPE, [&]() {
      compute(integer_pow<CTYPE>);
    });
    return out;
  }

  // Compute Dtype
  ScalarType compute_type = utils::get_compute_type(common_type);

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

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "pow.Tensor_Scalar_out");

  if (isIntegralType(common_type, /*includeBool=*/false)) {
    const int64_t val_b = utils::scalar_to<int64_t>(b);
    const auto compute = [&](int64_t (*pow_fn)(int64_t, int64_t)) {
      utils::apply_unitensor_elementwise_fn<
          int64_t,
          op_name,
          utils::SupportedTensorDtypes::REALHBF16>(
          [pow_fn, val_b](const int64_t val_a) { return pow_fn(val_a, val_b); },
          ctx,
          a,
          utils::SupportedTensorDtypes::INTB,
          out);
    };
    ET_SWITCH_INT_TYPES(common_type, ctx, op_name, CTYPE, [&]() {
      compute(integer_pow<CTYPE>);
    });
    return out;
  }

  // Compute Dtype
  ScalarType compute_type = utils::get_compute_type(common_type);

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

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "pow.Scalar_out");

  if (isIntegralType(common_type, /*includeBool=*/false)) {
    const int64_t val_a = utils::scalar_to<int64_t>(a);
    const auto compute = [&](int64_t (*pow_fn)(int64_t, int64_t)) {
      utils::apply_unitensor_elementwise_fn<
          int64_t,
          op_name,
          utils::SupportedTensorDtypes::REALHBF16>(
          [pow_fn, val_a](const int64_t val_b) { return pow_fn(val_a, val_b); },
          ctx,
          b,
          utils::SupportedTensorDtypes::INTB,
          out);
    };
    ET_SWITCH_INT_TYPES(common_type, ctx, op_name, CTYPE, [&]() {
      compute(integer_pow<CTYPE>);
    });
    return out;
  }

  // Compute Dtype
  ScalarType compute_type = utils::get_compute_type(common_type);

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

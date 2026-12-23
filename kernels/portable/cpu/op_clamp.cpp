/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include <executorch/kernels/portable/cpu/scalar_utils.h>
#include <executorch/kernels/portable/cpu/util/elementwise_util.h>
#include <executorch/kernels/portable/cpu/util/math_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Scalar = executorch::aten::Scalar;
using ScalarType = executorch::aten::ScalarType;
using Tensor = executorch::aten::Tensor;

namespace {

using ::executorch::runtime::kFloatHBF16DtypeGroup;
using ::executorch::runtime::kIntDtypeGroup;
using ::executorch::runtime::kRealBDtypeGroup;

template <typename CTYPE_OUT, typename CTYPE_CAST>
/** Check if val, when cast to CTYPE_CAST, is not in the range of CTYPE_OUT */
bool is_out_of_bounds(CTYPE_CAST val_cast) {
  return val_cast <
      static_cast<CTYPE_CAST>(std::numeric_limits<CTYPE_OUT>::lowest()) ||
      val_cast > static_cast<CTYPE_CAST>(std::numeric_limits<CTYPE_OUT>::max());
}

template <typename OutDtypes>
ET_NODISCARD bool check_bounds(
    KernelRuntimeContext& ctx,
    const Scalar& val_scalar,
    const torch::executor::native::ScalarType& val_type,
    const OutDtypes& out_dtypes,
    const char* val_name) {
  const ScalarType out_type = out_dtypes.arg().scalar_type();
  auto is_valid = true;

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "clamp.out");

  if (isIntegralType(out_type, /*includeBool=*/false)) {
    const int64_t val_long = utils::scalar_to<int64_t>(val_scalar);
    dispatch(kIntDtypeGroup, out_dtypes, ctx, op_name, [&](auto out_dtype) {
      using CTYPE_OUT = typename decltype(out_dtype)::type;
      if (is_out_of_bounds<CTYPE_OUT, int64_t>(val_long)) {
        ET_LOG(Error, "%s value out of bounds", val_name);
        is_valid = false;
      }
    });
  } else if (isFloatingType(out_type)) {
    dispatch(
        kFloatHBF16DtypeGroup, out_dtypes, ctx, op_name, [&](auto out_dtype) {
          using CTYPE_OUT = typename decltype(out_dtype)::type;
          const double val_double = utils::scalar_to<double>(val_scalar);
          if (std::isfinite(val_double) &&
              is_out_of_bounds<CTYPE_OUT, double>(val_double)) {
            ET_LOG(Error, "%s value out of bounds", val_name);
            is_valid = false;
          }
        });
  }

  return is_valid;
}

// clamp_out requires out to have the common dtype, so out's dtype determines
// the compute dtype whatever the Scalars' dtypes.
constexpr ScalarType clamp_compute_dtype(ScalarType out) {
  return utils::get_compute_type(out);
}

// A None min or max is Undefined, and clamp_tensor_out leaves it out of the
// common dtype.
constexpr ScalarType
clamp_tensor_common_dtype(ScalarType in, ScalarType min, ScalarType max) {
  ScalarType common_type = in;
  if (min != ScalarType::Undefined) {
    common_type = promoteTypes(common_type, min);
  }
  if (max != ScalarType::Undefined) {
    common_type = promoteTypes(common_type, max);
  }
  return common_type;
}

} // namespace

Tensor& clamp_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    const std::optional<Scalar>& min_opt,
    const std::optional<Scalar>& max_opt,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&clamp_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&clamp_compute_dtype>(out_dtypes);

  bool has_min = min_opt.has_value();
  bool has_max = max_opt.has_value();

  ET_KERNEL_CHECK_MSG(
      ctx,
      has_min || has_max,
      InvalidArgument,
      out,
      "At least one of 'min' or 'max' must not be None");

  // Input Dtypes
  ScalarType in_type = in.scalar_type();
  ScalarType min_type =
      has_min ? utils::get_scalar_dtype(min_opt.value()) : in_type;
  ScalarType max_type =
      has_max ? utils::get_scalar_dtype(max_opt.value()) : in_type;
  ScalarType out_type = out.scalar_type();

  // Common Dtype
  ScalarType common_type = in_type;
  if (has_min) {
    common_type = utils::promote_type_with_scalar(common_type, min_opt.value());
  }
  if (has_max) {
    common_type = utils::promote_type_with_scalar(common_type, max_opt.value());
  }

  // Check Common Dtype
  ET_KERNEL_CHECK(ctx, common_type == out_type, InvalidArgument, out);

  // Check Scalar Bounds
  if (has_min) {
    ET_KERNEL_CHECK(
        ctx,
        check_bounds(ctx, min_opt.value(), min_type, out_dtypes, "minimum"),
        InvalidArgument,
        out);
  }
  if (has_max) {
    ET_KERNEL_CHECK(
        ctx,
        check_bounds(ctx, max_opt.value(), max_type, out_dtypes, "maximum"),
        InvalidArgument,
        out);
  }

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx, tensors_have_same_dim_order(in, out), InvalidArgument, out);

  // Resize
  ET_KERNEL_CHECK(
      ctx, resize_tensor(out, in.sizes()) == Error::Ok, InvalidArgument, out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "clamp.out");

  dispatch(
      kRealBDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        utils::apply_selected_elementwise_fn(
            [has_min, min_opt, has_max, max_opt](const auto& val_in) {
              auto val_out = val_in;
              if (has_min) {
                val_out = utils::max_override(
                    val_out, utils::scalar_to<CTYPE_COMPUTE>(min_opt.value()));
              }
              if (has_max) {
                val_out = utils::min_override(
                    val_out, utils::scalar_to<CTYPE_COMPUTE>(max_opt.value()));
              }
              return val_out;
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<
                utils::SupportedTensorDtypes::SAME_AS_COMMON>(out_dtypes),
            utils::tensor_from_dtypes<utils::SupportedTensorDtypes::REALHBBF16>(
                in_dtypes));
      });

  return out;
}

Tensor& clamp_tensor_out(
    KernelRuntimeContext& ctx,
    const Tensor& in,
    const std::optional<Tensor>& min_opt,
    const std::optional<Tensor>& max_opt,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&clamp_tensor_out>();
  const auto in_dtypes = kSelectedDtypes.arg_dtypes<1>(in);
  const auto min_dtypes = kSelectedDtypes.arg_dtypes<2>(min_opt);
  const auto max_dtypes = kSelectedDtypes.arg_dtypes<3>(max_opt);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<4>(out);
  const auto common_dtypes =
      kSelectedDtypes.compute_dtypes<&clamp_tensor_common_dtype>(
          in_dtypes, min_dtypes, max_dtypes);
  const auto compute_dtypes =
      kSelectedDtypes.compute_dtypes<&utils::compute_type_of>(common_dtypes);

  bool has_min = min_opt.has_value();
  bool has_max = max_opt.has_value();

  ET_KERNEL_CHECK_MSG(
      ctx,
      has_min || has_max,
      InvalidArgument,
      out,
      "At least one of 'min' or 'max' must not be None");

  const Tensor& min = has_min ? min_opt.value() : in;
  const Tensor& max = has_max ? max_opt.value() : in;

  // Common Dtype
  ScalarType common_type = common_dtypes.dtype();

  // Check Common Dtype
  ET_KERNEL_CHECK(
      ctx, canCast(common_type, out.scalar_type()), InvalidArgument, out);

  // Check Dim Order
  ET_KERNEL_CHECK(
      ctx,
      tensors_have_same_dim_order(in, min, max, out),
      InvalidArgument,
      out);

  // Resize
  ET_KERNEL_CHECK(
      ctx,
      resize_to_broadcast_target_size(in, min, max, out) == Error::Ok,
      InvalidArgument,
      out);

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  ET_DEFINE_OPERATOR_NAME(op_name, "clamp.Tensor_out");

  dispatch(
      kRealBDtypeGroup, compute_dtypes, ctx, op_name, [&](auto compute_dtype) {
        using CTYPE_COMPUTE = typename decltype(compute_dtype)::type;
        // A None min or max is in, so its recorded dtypes don't cover it.
        utils::apply_selected_elementwise_fn(
            [has_min, has_max](
                const CTYPE_COMPUTE val_in,
                const CTYPE_COMPUTE val_min,
                const CTYPE_COMPUTE val_max) {
              // TODO: rewrite this to be vectorization-capable.
              CTYPE_COMPUTE val_out = val_in;
              if (has_min) {
                val_out = utils::max_override(val_out, val_min);
              }
              if (has_max) {
                val_out = utils::min_override(val_out, val_max);
              }
              return val_out;
            },
            ctx,
            op_name,
            compute_dtype,
            utils::tensor_from_dtypes<utils::SupportedTensorDtypes::REALHBBF16>(
                out_dtypes),
            utils::tensor_from_dtypes<utils::SupportedTensorDtypes::REALHBBF16>(
                in_dtypes),
            utils::tensor_with_any_dtype<
                utils::SupportedTensorDtypes::REALHBBF16>(min),
            utils::tensor_with_any_dtype<
                utils::SupportedTensorDtypes::REALHBBF16>(max));
      });

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch

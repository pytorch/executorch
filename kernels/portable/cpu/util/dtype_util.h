/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/runtime/kernel/kernel_includes.h>

#include <executorch/runtime/core/exec_aten/util/dtype_selection.h>

#define ET_FORALL_INTERNAL_ELEMENTWISE_INTB_TYPES(_) \
  ET_FORALL_INT_TYPES_AND(Bool, _)
#define ET_FORALL_INTERNAL_ELEMENTWISE_BOOL_BYTE_TYPES(_) \
  _(bool, Bool)                                           \
  _(uint8_t, Byte)

#define ET_FORALL_INTERNAL_ELEMENTWISE_FLOAT_TYPES(_) \
  _(float, Float)                                     \
  _(::executorch::aten::Half, Half)                   \
  _(::executorch::aten::BFloat16, BFloat16)

namespace torch {
namespace executor {
namespace native {
namespace utils {
namespace internal {

template <typename To, typename From>
To load_and_convert(const void* fromPtr) {
  return static_cast<To>(*reinterpret_cast<const From*>(fromPtr));
}

template <typename To, typename From>
void convert_and_store(From f, void* dst) {
  *reinterpret_cast<To*>(dst) = static_cast<To>(f);
}

template <typename CTYPE_COMPUTE>
using load_to_compute_fn = CTYPE_COMPUTE (*)(const void*);

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_realhbbf16(
    KernelRuntimeContext& context,
    const Tensor& t) {
  CTYPE_COMPUTE (*result)(const void*) = nullptr;
  ET_SWITCH_REALHBBF16_TYPES(
      t.scalar_type(), context, op_name, TENSOR_CTYPE, [&]() -> void {
        result = internal::load_and_convert<CTYPE_COMPUTE, TENSOR_CTYPE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_realhbf16(
    KernelRuntimeContext& context,
    const Tensor& t) {
  CTYPE_COMPUTE (*result)(const void*) = nullptr;
  ET_SWITCH_REALHBF16_TYPES(
      t.scalar_type(), context, op_name, TENSOR_CTYPE, [&]() -> void {
        result = internal::load_and_convert<CTYPE_COMPUTE, TENSOR_CTYPE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_floathbf16(
    KernelRuntimeContext& context,
    const Tensor& t) {
  CTYPE_COMPUTE (*result)(const void*) = nullptr;
  ET_SWITCH_FLOATHBF16_TYPES(
      t.scalar_type(), context, op_name, TENSOR_CTYPE, [&]() -> void {
        result = internal::load_and_convert<CTYPE_COMPUTE, TENSOR_CTYPE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_intb(
    KernelRuntimeContext& context,
    const Tensor& t) {
  CTYPE_COMPUTE (*result)(const void*) = nullptr;
  ET_SWITCH_INT_TYPES_AND(
      Bool, t.scalar_type(), context, op_name, TENSOR_CTYPE, [&]() -> void {
        result = internal::load_and_convert<CTYPE_COMPUTE, TENSOR_CTYPE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_bool(
    KernelRuntimeContext& context,
    const Tensor& t) {
  CTYPE_COMPUTE (*result)(const void*) = nullptr;
  if (t.scalar_type() != ScalarType::Bool) {
    context.fail(torch::executor::Error::InvalidArgument);
    ET_LOG(
        Error,
        "Unhandled dtype %s for %s",
        ::executorch::runtime::toString(t.scalar_type()),
        static_cast<const char*>(op_name));
  } else {
    result = internal::load_and_convert<CTYPE_COMPUTE, bool>;
  }
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_bool_or_byte(
    KernelRuntimeContext& context,
    const Tensor& t) {
  CTYPE_COMPUTE (*result)(const void*) = nullptr;
  ET_SWITCH_TWO_TYPES(
      Bool,
      Byte,
      t.scalar_type(),
      context,
      op_name,
      TENSOR_CTYPE,
      [&]() -> void {
        result = internal::load_and_convert<CTYPE_COMPUTE, TENSOR_CTYPE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_same_as_compute(
    KernelRuntimeContext& context,
    const Tensor& t) {
  CTYPE_COMPUTE (*result)(const void*) = nullptr;
  constexpr auto common_scalar_type = CppTypeToScalarType<CTYPE_COMPUTE>::value;
  if (t.scalar_type() != common_scalar_type) {
    context.fail(torch::executor::Error::InvalidArgument);
    ET_LOG(
        Error,
        "Unhandled dtype %s for %s",
        ::executorch::runtime::toString(t.scalar_type()),
        static_cast<const char*>(op_name));
  } else {
    result = internal::load_and_convert<CTYPE_COMPUTE, CTYPE_COMPUTE>;
  }
  return result;
}

template <
    typename CTYPE_COMPUTE,
    ET_OPERATOR_NAME_TYPE op_name,
    std::enable_if_t<std::is_same_v<CTYPE_COMPUTE, float>, bool> = true>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_same_as_common(
    KernelRuntimeContext& context,
    const Tensor& t) {
  CTYPE_COMPUTE (*result)(const void*) = nullptr;
  ET_SWITCH_THREE_TYPES(
      Float,
      Half,
      BFloat16,
      t.scalar_type(),
      context,
      op_name,
      T,
      [&]() -> void { result = internal::load_and_convert<CTYPE_COMPUTE, T>; });
  return result;
}

template <
    typename CTYPE_COMPUTE,
    ET_OPERATOR_NAME_TYPE op_name,
    std::enable_if_t<!std::is_same_v<CTYPE_COMPUTE, float>, bool> = true>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_same_as_common(
    KernelRuntimeContext& context,
    const Tensor& t) {
  return get_load_to_compute_fn_same_as_compute<CTYPE_COMPUTE, op_name>(
      context, t);
}

template <typename CTYPE_COMPUTE>
using store_compute_to_tensor_fn = void (*)(CTYPE_COMPUTE, void*);

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
store_compute_to_tensor_fn<CTYPE_COMPUTE>
get_store_compute_to_tensor_fn_realhbbf16(
    KernelRuntimeContext& context,
    const Tensor& t) {
  void (*result)(CTYPE_COMPUTE, void*) = nullptr;
  ET_SWITCH_REALHBBF16_TYPES(
      t.scalar_type(), context, op_name, TENSOR_CTYPE, [&]() -> void {
        result = internal::convert_and_store<TENSOR_CTYPE, CTYPE_COMPUTE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
store_compute_to_tensor_fn<CTYPE_COMPUTE>
get_store_compute_to_tensor_fn_realhbf16(
    KernelRuntimeContext& context,
    const Tensor& t) {
  void (*result)(CTYPE_COMPUTE, void*) = nullptr;
  ET_SWITCH_REALHBF16_TYPES(
      t.scalar_type(), context, op_name, TENSOR_CTYPE, [&]() -> void {
        result = internal::convert_and_store<TENSOR_CTYPE, CTYPE_COMPUTE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
store_compute_to_tensor_fn<CTYPE_COMPUTE>
get_store_compute_to_tensor_fn_floathbf16(
    KernelRuntimeContext& context,
    const Tensor& t) {
  void (*result)(CTYPE_COMPUTE, void*) = nullptr;
  ET_SWITCH_FLOATHBF16_TYPES(
      t.scalar_type(), context, op_name, TENSOR_CTYPE, [&]() -> void {
        result = internal::convert_and_store<TENSOR_CTYPE, CTYPE_COMPUTE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
store_compute_to_tensor_fn<CTYPE_COMPUTE> get_store_compute_to_tensor_fn_intb(
    KernelRuntimeContext& context,
    const Tensor& t) {
  void (*result)(CTYPE_COMPUTE, void*) = nullptr;
  ET_SWITCH_INT_TYPES_AND(
      Bool, t.scalar_type(), context, op_name, TENSOR_CTYPE, [&]() -> void {
        result = internal::convert_and_store<TENSOR_CTYPE, CTYPE_COMPUTE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
store_compute_to_tensor_fn<CTYPE_COMPUTE> get_store_compute_to_tensor_fn_bool(
    KernelRuntimeContext& context,
    const Tensor& t) {
  void (*result)(CTYPE_COMPUTE, void*) = nullptr;
  if (t.scalar_type() != ScalarType::Bool) {
    context.fail(torch::executor::Error::InvalidArgument);
    ET_LOG(
        Error,
        "Unhandled dtype %s for %s",
        ::executorch::runtime::toString(t.scalar_type()),
        static_cast<const char*>(op_name));
  } else {
    result = internal::convert_and_store<bool, CTYPE_COMPUTE>;
  }
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
store_compute_to_tensor_fn<CTYPE_COMPUTE>
get_store_compute_to_tensor_fn_bool_or_byte(
    KernelRuntimeContext& context,
    const Tensor& t) {
  void (*result)(CTYPE_COMPUTE, void*) = nullptr;
  ET_SWITCH_TWO_TYPES(
      Bool,
      Byte,
      t.scalar_type(),
      context,
      op_name,
      TENSOR_CTYPE,
      [&]() -> void {
        result = internal::convert_and_store<TENSOR_CTYPE, CTYPE_COMPUTE>;
      });
  return result;
}

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
store_compute_to_tensor_fn<CTYPE_COMPUTE>
get_store_compute_to_tensor_fn_same_as_compute(
    KernelRuntimeContext& context,
    const Tensor& t) {
  void (*result)(CTYPE_COMPUTE, void*) = nullptr;
  constexpr auto common_scalar_type = CppTypeToScalarType<CTYPE_COMPUTE>::value;
  if (t.scalar_type() != common_scalar_type) {
    context.fail(torch::executor::Error::InvalidArgument);
    ET_LOG(
        Error,
        "Unhandled dtype %s for %s",
        ::executorch::runtime::toString(t.scalar_type()),
        static_cast<const char*>(op_name));
  } else {
    result = internal::convert_and_store<CTYPE_COMPUTE, CTYPE_COMPUTE>;
  }
  return result;
}

template <
    typename CTYPE_COMPUTE,
    ET_OPERATOR_NAME_TYPE op_name,
    std::enable_if_t<std::is_same_v<CTYPE_COMPUTE, float>, bool> = true>
store_compute_to_tensor_fn<CTYPE_COMPUTE>
get_store_compute_to_tensor_fn_same_as_common(
    KernelRuntimeContext& context,
    const Tensor& t) {
  void (*result)(CTYPE_COMPUTE, void*) = nullptr;
  ET_SWITCH_THREE_TYPES(
      Float,
      Half,
      BFloat16,
      t.scalar_type(),
      context,
      op_name,
      CTYPE,
      [&]() -> void {
        result = internal::convert_and_store<CTYPE, CTYPE_COMPUTE>;
      });
  return result;
}

template <
    typename CTYPE_COMPUTE,
    ET_OPERATOR_NAME_TYPE op_name,
    std::enable_if_t<!std::is_same_v<CTYPE_COMPUTE, float>, bool> = true>
store_compute_to_tensor_fn<CTYPE_COMPUTE>
get_store_compute_to_tensor_fn_same_as_common(
    KernelRuntimeContext& context,
    const Tensor& t) {
  return get_store_compute_to_tensor_fn_same_as_compute<CTYPE_COMPUTE, op_name>(
      context, t);
}

} // namespace internal

enum class SupportedTensorDtypes {
  REALHBBF16,
  REALHBF16,
  FLOATHBF16,
  INTB,
  BOOL,
  BOOL_OR_BYTE,
  // DEPRECATED: not likely to be correct; use SAME_AS_COMMON.
  SAME_AS_COMPUTE,
  SAME_AS_COMMON,
};

namespace internal {

template <typename Compute>
constexpr uint64_t supported_tensor_dtype_mask(SupportedTensorDtypes group) {
  using executorch::runtime::dtype_bit;
#define ET_INTERNAL_ELEMENTWISE_DTYPE_BIT(unused_cpp_type, scalar_type) \
  | dtype_bit(ScalarType::scalar_type)
  switch (group) {
    case SupportedTensorDtypes::REALHBBF16:
      return uint64_t{0} ET_FORALL_REALHBBF16_TYPES(
          ET_INTERNAL_ELEMENTWISE_DTYPE_BIT);
    case SupportedTensorDtypes::REALHBF16:
      return uint64_t{0} ET_FORALL_REALHBF16_TYPES(
          ET_INTERNAL_ELEMENTWISE_DTYPE_BIT);
    case SupportedTensorDtypes::FLOATHBF16:
      return uint64_t{0} ET_FORALL_FLOATHBF16_TYPES(
          ET_INTERNAL_ELEMENTWISE_DTYPE_BIT);
    case SupportedTensorDtypes::INTB:
      return uint64_t{0} ET_FORALL_INTERNAL_ELEMENTWISE_INTB_TYPES(
          ET_INTERNAL_ELEMENTWISE_DTYPE_BIT);
    case SupportedTensorDtypes::BOOL:
      return dtype_bit(ScalarType::Bool);
    case SupportedTensorDtypes::BOOL_OR_BYTE:
      return dtype_bit(ScalarType::Bool) | dtype_bit(ScalarType::Byte);
    case SupportedTensorDtypes::SAME_AS_COMMON:
      if constexpr (std::is_same_v<Compute, float>) {
        return dtype_bit(ScalarType::Float) | dtype_bit(ScalarType::Half) |
            dtype_bit(ScalarType::BFloat16);
      }
      [[fallthrough]];
    case SupportedTensorDtypes::SAME_AS_COMPUTE:
      return dtype_bit(CppTypeToScalarType<Compute>::value);
  }
#undef ET_INTERNAL_ELEMENTWISE_DTYPE_BIT
  return 0;
}

/**
 * Intersect a supported storage group with the calling operator's selection.
 * Keep the group so unsupported and pruned dtypes retain distinct failures.
 * Compute resolves SAME_AS_COMMON/SAME_AS_COMPUTE; it need not be selected.
 */
template <SupportedTensorDtypes group, uint64_t selected>
struct SelectedDtypes {
  static constexpr SupportedTensorDtypes supported = group;

  template <typename Compute>
  static constexpr uint64_t dtypes =
      selected & supported_tensor_dtype_mask<Compute>(group);

  explicit constexpr operator SupportedTensorDtypes() const {
    return group;
  }
};

template <uint64_t selected>
struct DtypeSelection {
  static constexpr uint64_t mask = selected;

  template <SupportedTensorDtypes group>
  using From = SelectedDtypes<group, selected>;
};

} // namespace internal

template <ET_OPERATOR_NAME_TYPE op_name>
using DtypeSelection =
    internal::DtypeSelection<::executorch::kernels::selected_tensor_dtypes(
        op_name)>;

namespace internal {

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn_impl(
    KernelRuntimeContext& context,
    const Tensor& t,
    SupportedTensorDtypes dtypes) {
  switch (dtypes) {
    case SupportedTensorDtypes::REALHBBF16:
      return get_load_to_compute_fn_realhbbf16<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::REALHBF16:
      return get_load_to_compute_fn_realhbf16<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::FLOATHBF16:
      return get_load_to_compute_fn_realhbf16<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::INTB:
      return get_load_to_compute_fn_intb<CTYPE_COMPUTE, op_name>(context, t);
    case SupportedTensorDtypes::BOOL:
      return get_load_to_compute_fn_bool<CTYPE_COMPUTE, op_name>(context, t);
    case SupportedTensorDtypes::BOOL_OR_BYTE:
      return get_load_to_compute_fn_bool_or_byte<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::SAME_AS_COMPUTE:
      return get_load_to_compute_fn_same_as_compute<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::SAME_AS_COMMON:
      return get_load_to_compute_fn_same_as_common<CTYPE_COMPUTE, op_name>(
          context, t);
  }
  ET_CHECK(false);
  return nullptr;
}

// NOTE: applying the #ifdef EXECUTORCH_SELECTIVE_BUILD_DTYPE
// technique used for get_load_to_compute_fn in this path was a size
// regression rather than an improvement. Haven't fully investigated
// why; just be aware when trying to improve size further.
template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
store_compute_to_tensor_fn<CTYPE_COMPUTE> get_store_compute_to_tensor_fn(
    KernelRuntimeContext& context,
    const Tensor& t,
    SupportedTensorDtypes dtypes) {
  switch (dtypes) {
    case SupportedTensorDtypes::REALHBBF16:
      return get_store_compute_to_tensor_fn_realhbbf16<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::REALHBF16:
      return get_store_compute_to_tensor_fn_realhbf16<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::FLOATHBF16:
      return get_store_compute_to_tensor_fn_floathbf16<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::INTB:
      return get_store_compute_to_tensor_fn_intb<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::BOOL:
      return get_store_compute_to_tensor_fn_bool<CTYPE_COMPUTE, op_name>(
          context, t);
    case SupportedTensorDtypes::BOOL_OR_BYTE:
      return get_store_compute_to_tensor_fn_bool_or_byte<
          CTYPE_COMPUTE,
          op_name>(context, t);
    case SupportedTensorDtypes::SAME_AS_COMPUTE:
      return get_store_compute_to_tensor_fn_same_as_compute<
          CTYPE_COMPUTE,
          op_name>(context, t);
    case SupportedTensorDtypes::SAME_AS_COMMON: {
      return get_store_compute_to_tensor_fn_same_as_common<
          CTYPE_COMPUTE,
          op_name>(context, t);
    }
  }
  ET_CHECK(false);
  return nullptr;
}

#ifndef EXECUTORCH_SELECTIVE_BUILD_DTYPE
#if ET_USE_STRUCTURAL_OPERATOR_NAME
inline constexpr auto kGenericElementwiseOpName =
    ::executorch::runtime::OperatorName{"generic_elementwise_op"};
#else
inline constexpr const char kGenericElementwiseOpName[] =
    "generic_elementwise_op";
#endif
#endif // EXECUTORCH_SELECTIVE_BUILD_DTYPE

template <typename CTYPE_COMPUTE, ET_OPERATOR_NAME_TYPE op_name>
load_to_compute_fn<CTYPE_COMPUTE> get_load_to_compute_fn(
    KernelRuntimeContext& context,
    const Tensor& t,
    SupportedTensorDtypes dtypes) {
  // NOTE: Selective build relies on the operator name being passed
  // here. When it's *not* active, using the same operator name
  // everywhere saves on size because we don't require a new template
  // instantiation for every operator.
  return get_load_to_compute_fn_impl<
      CTYPE_COMPUTE,
#ifdef EXECUTORCH_SELECTIVE_BUILD_DTYPE
      op_name
#else // EXECUTORCH_SELECTIVE_BUILD_DTYPE
      kGenericElementwiseOpName
#endif // EXECUTORCH_SELECTIVE_BUILD_DTYPE
      >(context, t, dtypes);
}

bool check_tensor_dtype(
    const Tensor t,
    SupportedTensorDtypes dtypes,
    const ScalarType compute_type);

template <
    typename Compute,
    bool store,
    SupportedTensorDtypes group,
    uint64_t mask>
auto get_selected_conversion_fn(
    KernelRuntimeContext& ctx,
    const Tensor& tensor,
    SelectedDtypes<group, mask>,
    const char* name)
    -> std::conditional_t<
        store,
        store_compute_to_tensor_fn<Compute>,
        load_to_compute_fn<Compute>> {
  constexpr auto dtypes = SelectedDtypes<group, mask>::template dtypes<Compute>;
  std::conditional_t<
      store,
      store_compute_to_tensor_fn<Compute>,
      load_to_compute_fn<Compute>>
      result = nullptr;
#define ET_INTERNAL_SELECTED_CONVERSION(GROUP)         \
  ET_SWITCH_TENSOR_DTYPE(                              \
      GROUP,                                           \
      DtypeSelection<dtypes>,                          \
      tensor.scalar_type(),                            \
      ctx,                                             \
      name,                                            \
      Stored,                                          \
      [&] {                                            \
        if constexpr (store) {                         \
          result = convert_and_store<Stored, Compute>; \
        } else {                                       \
          result = load_and_convert<Compute, Stored>;  \
        }                                              \
      })
  if constexpr (group == SupportedTensorDtypes::REALHBBF16) {
    ET_INTERNAL_SELECTED_CONVERSION(REALHBBF16);
  } else if constexpr (group == SupportedTensorDtypes::REALHBF16) {
    ET_INTERNAL_SELECTED_CONVERSION(REALHBF16);
  } else if constexpr (group == SupportedTensorDtypes::FLOATHBF16) {
    ET_INTERNAL_SELECTED_CONVERSION(FLOATHBF16);
  } else if constexpr (group == SupportedTensorDtypes::INTB) {
    ET_INTERNAL_SELECTED_CONVERSION(INTERNAL_ELEMENTWISE_INTB);
  } else if constexpr (group == SupportedTensorDtypes::BOOL_OR_BYTE) {
    ET_INTERNAL_SELECTED_CONVERSION(INTERNAL_ELEMENTWISE_BOOL_BYTE);
  } else if constexpr (
      group == SupportedTensorDtypes::SAME_AS_COMMON &&
      std::is_same_v<Compute, float>) {
    ET_INTERNAL_SELECTED_CONVERSION(INTERNAL_ELEMENTWISE_FLOAT);
  } else {
    static_assert(
        group == SupportedTensorDtypes::BOOL ||
        group == SupportedTensorDtypes::SAME_AS_COMPUTE ||
        group == SupportedTensorDtypes::SAME_AS_COMMON);
    using Stored =
        std::conditional_t<group == SupportedTensorDtypes::BOOL, bool, Compute>;
    constexpr auto fixed_type = CppTypeToScalarType<Stored>::value;
    if (tensor.scalar_type() != fixed_type) {
      ctx.fail(Error::InvalidArgument);
      ET_LOG(
          Error,
          "Unhandled dtype %s for %s",
          ::executorch::runtime::toString(tensor.scalar_type()),
          name);
    } else if constexpr (
        (dtypes & executorch::runtime::dtype_bit(fixed_type)) != 0) {
      if constexpr (store) {
        result = convert_and_store<Stored, Compute>;
      } else {
        result = load_and_convert<Compute, Stored>;
      }
    } else {
      ET_LOG(
          Error,
          "dtype '%" PRId8 "' not selected for operator %s",
          static_cast<int8_t>(fixed_type),
          name);
      runtime_abort();
    }
  }
#undef ET_INTERNAL_SELECTED_CONVERSION
  return result;
}

#undef ET_FORALL_INTERNAL_ELEMENTWISE_INTB_TYPES
#undef ET_FORALL_INTERNAL_ELEMENTWISE_BOOL_BYTE_TYPES
#undef ET_FORALL_INTERNAL_ELEMENTWISE_FLOAT_TYPES

/// Return the one output type we are willing to emit specialized code
/// to handle, given a compute type of CTYPE_COMPUTE and supported
/// output types of out_dtypes.
template <typename CTYPE_COMPUTE>
inline constexpr ScalarType specialized_output_scalar_type(
    SupportedTensorDtypes out_dtypes) {
  switch (out_dtypes) {
    case SupportedTensorDtypes::BOOL:
      return ScalarType::Bool;
    case SupportedTensorDtypes::BOOL_OR_BYTE:
      return ScalarType::Bool;
    case SupportedTensorDtypes::REALHBBF16:
    case SupportedTensorDtypes::REALHBF16:
    case SupportedTensorDtypes::FLOATHBF16:
    case SupportedTensorDtypes::INTB:
    case SupportedTensorDtypes::SAME_AS_COMPUTE:
    case SupportedTensorDtypes::SAME_AS_COMMON:
      return CppTypeToScalarType<CTYPE_COMPUTE>::value;
  }
}

template <
    typename Compute,
    ET_OPERATOR_NAME_TYPE name,
    SupportedTensorDtypes group,
    uint64_t mask>
inline load_to_compute_fn<Compute> get_load_to_compute_fn(
    KernelRuntimeContext& ctx,
    const Tensor& tensor,
    SelectedDtypes<group, mask> dtypes) {
  return get_selected_conversion_fn<Compute, false>(
      ctx, tensor, dtypes, static_cast<const char*>(name));
}

template <
    typename Compute,
    ET_OPERATOR_NAME_TYPE name,
    SupportedTensorDtypes group,
    uint64_t mask>
inline store_compute_to_tensor_fn<Compute> get_store_compute_to_tensor_fn(
    KernelRuntimeContext& ctx,
    const Tensor& tensor,
    SelectedDtypes<group, mask> dtypes) {
  return get_selected_conversion_fn<Compute, true>(
      ctx, tensor, dtypes, static_cast<const char*>(name));
}

} // namespace internal
} // namespace utils
} // namespace native
} // namespace executor
} // namespace torch

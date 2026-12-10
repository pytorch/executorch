/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cinttypes>
#include <cstdint>
#include <type_traits>

#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>

namespace executorch {
namespace runtime {

static_assert(
    static_cast<unsigned>(::executorch::aten::ScalarType::NumOptions) <= 64);

namespace internal {

constexpr uint64_t kAllDtypes = ~uint64_t{0};

constexpr uint64_t dtype_bit(::executorch::aten::ScalarType dtype) {
  const auto index = static_cast<unsigned>(dtype);
  return index < static_cast<unsigned>(
                     ::executorch::aten::ScalarType::NumOptions) &&
          dtype != ::executorch::aten::ScalarType::Undefined
      ? uint64_t{1} << index
      : uint64_t{0};
}

template <uint64_t mask, uint64_t group, typename...>
struct DtypePolicy {
  static constexpr uint64_t dtypes = mask;
  static constexpr uint64_t group_dtypes = group;
  template <::executorch::aten::ScalarType dtype>
  using type = typename ScalarTypeToCppType<dtype>::type;
};

template <typename Function>
ET_INLINE auto invoke_void(Function&& function) -> decltype(function()) {
  static_assert(
      std::is_same_v<decltype(function()), void>,
      "Dtype switch requires a body returning void");
  return function();
}

template <::executorch::aten::ScalarType dtype>
struct DtypeTag {
  using type = typename ScalarTypeToCppType<dtype>::type;
};

template <uint64_t dtypes, ::executorch::aten::ScalarType dtype, typename Body>
void dispatch_dtype([[maybe_unused]] const char* name, Body& body) {
  if constexpr ((dtypes & dtype_bit(dtype)) != 0) {
    static_assert(
        std::is_same_v<decltype(body(DtypeTag<dtype>{})), void>,
        "Dtype switch requires a body returning void");
    body(DtypeTag<dtype>{});
  } else {
    ET_LOG(
        Error,
        "dtype '%" PRId8 "' not selected for operator %s",
        static_cast<int8_t>(dtype),
        name);
    runtime_abort();
  }
}

} // namespace internal

/** Compile-time mask of tensor dtypes. */
using DtypeMask = uint64_t;

/** An unrestricted dtype mask. */
constexpr uint64_t kAllDtypes = internal::kAllDtypes;

/** Returns zero for Undefined and invalid scalar types. */
constexpr uint64_t dtype_bit(::executorch::aten::ScalarType dtype) {
  return internal::dtype_bit(dtype);
}

} // namespace runtime
} // namespace executorch

// Use the type inventory directly: legacy switch cases may apply an implicit
// selection hook before this explicit policy has a chance to run.
#define ET_INTERNAL_POLICY_SWITCH_CASE(unused_cpp_type, scalar_type) \
  case ::executorch::aten::ScalarType::scalar_type: {                \
    return ::executorch::runtime::internal::dispatch_dtype<          \
        et_dispatch_dtypes,                                          \
        ::executorch::aten::ScalarType::scalar_type>(                \
        et_switch_name, et_dispatch_body);                           \
  }

#define ET_INTERNAL_CUSTOM_SELECTIVE_SWITCH(                                \
    INVENTORY, unused_cases, DTYPES, TYPE, CONTEXT, NAME, CTYPE_ALIAS, ...) \
  ([&]() -> void {                                                          \
    [[maybe_unused]] constexpr ::executorch::runtime::DtypeMask             \
        et_dispatch_dtypes = DTYPES;                                        \
    [[maybe_unused]] auto et_dispatch_body =                                \
        [&](auto et_dispatch_tag) -> decltype(auto) {                       \
      using CTYPE_ALIAS [[maybe_unused]] =                                  \
          typename decltype(et_dispatch_tag)::type;                         \
      return __VA_ARGS__();                                                 \
    };                                                                      \
    ET_INTERNAL_SWITCH(                                                     \
        TYPE, CONTEXT, NAME, INVENTORY(ET_INTERNAL_POLICY_SWITCH_CASE));    \
  }())

// Reuse legacy case lists and ordering without changing public inventories.
#define ET_INTERNAL_DISPATCH_TYPES_INT(M, CTYPE_ALIAS, ...) \
  ET_INTERNAL_APPLY_INT_TYPES(M, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_FLOAT(M, CTYPE_ALIAS, ...) \
  ET_INTERNAL_APPLY_FLOAT_TYPES(M, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_COMPLEX(M, CTYPE_ALIAS, ...) \
  ET_INTERNAL_APPLY_COMPLEX_TYPES(M, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_QINT(M, CTYPE_ALIAS, ...) \
  ET_INTERNAL_APPLY_QINT_TYPES(M, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_REAL(M, CTYPE_ALIAS, ...) \
  ET_INTERNAL_APPLY_INT_TYPES(M, CTYPE_ALIAS, __VA_ARGS__)   \
  ET_INTERNAL_APPLY_FLOAT_TYPES(M, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_FLOATH(M, CTYPE_ALIAS, ...)  \
  ET_INTERNAL_DISPATCH_TYPES_FLOAT(M, CTYPE_ALIAS, __VA_ARGS__) \
  M(::executorch::aten::ScalarType::Half, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_FLOATHBF16(M, CTYPE_ALIAS, ...) \
  ET_INTERNAL_DISPATCH_TYPES_FLOATH(M, CTYPE_ALIAS, __VA_ARGS__)   \
  M(::executorch::aten::ScalarType::BFloat16, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_REALH(M, CTYPE_ALIAS, ...)  \
  ET_INTERNAL_DISPATCH_TYPES_REAL(M, CTYPE_ALIAS, __VA_ARGS__) \
  M(::executorch::aten::ScalarType::Half, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_REALB(M, CTYPE_ALIAS, ...)  \
  ET_INTERNAL_DISPATCH_TYPES_REAL(M, CTYPE_ALIAS, __VA_ARGS__) \
  M(::executorch::aten::ScalarType::Bool, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_REALHBF16(M, CTYPE_ALIAS, ...) \
  ET_INTERNAL_DISPATCH_TYPES_REALH(M, CTYPE_ALIAS, __VA_ARGS__)   \
  M(::executorch::aten::ScalarType::BFloat16, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_REALHBBF16(M, CTYPE_ALIAS, ...)  \
  ET_INTERNAL_DISPATCH_TYPES_REALH(M, CTYPE_ALIAS, __VA_ARGS__)     \
  M(::executorch::aten::ScalarType::Bool, CTYPE_ALIAS, __VA_ARGS__) \
  M(::executorch::aten::ScalarType::BFloat16, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_COMPLEXH(M, CTYPE_ALIAS, ...)  \
  ET_INTERNAL_DISPATCH_TYPES_COMPLEX(M, CTYPE_ALIAS, __VA_ARGS__) \
  M(::executorch::aten::ScalarType::ComplexHalf, CTYPE_ALIAS, __VA_ARGS__)
#define ET_INTERNAL_DISPATCH_TYPES_ALL(M, CTYPE_ALIAS, ...)         \
  ET_INTERNAL_DISPATCH_TYPES_REALHBF16(M, CTYPE_ALIAS, __VA_ARGS__) \
  M(::executorch::aten::ScalarType::Bool, CTYPE_ALIAS, __VA_ARGS__) \
  ET_INTERNAL_DISPATCH_TYPES_COMPLEXH(M, CTYPE_ALIAS, __VA_ARGS__)  \
  ET_INTERNAL_APPLY_QINT_TYPES(M, CTYPE_ALIAS, __VA_ARGS__)         \
  ET_INTERNAL_APPLY_BITS_TYPES(M, CTYPE_ALIAS, __VA_ARGS__)

#define ET_INTERNAL_SELECTIVE_CASE(ENUM_TYPE, CTYPE_ALIAS, ...)         \
  case ENUM_TYPE: {                                                     \
    if constexpr (                                                      \
        (et_dispatch_policy::dtypes &                                   \
         ::executorch::runtime::internal::dtype_bit(ENUM_TYPE)) != 0) { \
      using CTYPE_ALIAS [[maybe_unused]] =                              \
          typename et_dispatch_policy::template type<ENUM_TYPE>;        \
      return __VA_ARGS__();                                             \
    } else {                                                            \
      ET_LOG(                                                           \
          Error,                                                        \
          "dtype '%" PRId8 "' not selected for operator %s",            \
          static_cast<int8_t>(ENUM_TYPE),                               \
          et_switch_name);                                              \
      ::executorch::runtime::runtime_abort();                           \
    }                                                                   \
  }
#define ET_INTERNAL_INVENTORY_DTYPE_BIT(unused_cpp_type, SCALAR_TYPE) \
  |                                                                   \
      ::executorch::runtime::internal::dtype_bit(                     \
          ::executorch::aten::ScalarType::SCALAR_TYPE)
#define ET_INTERNAL_CASE_DTYPE_BIT(ENUM_TYPE, unused_alias, ...) \
  | ::executorch::runtime::internal::dtype_bit(ENUM_TYPE)

#define ET_INTERNAL_INVENTORY_SIZE(...) +1

// Deducing the return here preserves GCC instantiation and inlining order.
// invoke_void enforces the void contract without an explicit lambda return
// type.
#define ET_INTERNAL_STANDARD_SELECTIVE_SWITCH(                                \
    INVENTORY, CASES, DTYPES, TYPE, CONTEXT, NAME, CTYPE_ALIAS, ...)          \
  (::executorch::runtime::internal::invoke_void([&](auto... et_policy_args) { \
    using et_dispatch_policy = ::executorch::runtime::internal::DtypePolicy<  \
        (DTYPES),                                                             \
        (::std::uint64_t{0} INVENTORY(ET_INTERNAL_INVENTORY_DTYPE_BIT)),      \
        decltype(et_policy_args)...>;                                         \
    if constexpr (                                                            \
        et_dispatch_policy::group_dtypes ==                                   \
            (::std::uint64_t{0} CASES(                                        \
                ET_INTERNAL_CASE_DTYPE_BIT, unused, unused)) &&               \
        (0 INVENTORY(ET_INTERNAL_INVENTORY_SIZE)) ==                          \
            (0 CASES(ET_INTERNAL_INVENTORY_SIZE, unused, unused))) {          \
      const auto& _st = TYPE;                                                 \
      const char* et_switch_name = NAME;                                      \
      (void)et_switch_name;                                                   \
      C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wswitch-enum")             \
      switch (_st) {                                                          \
        CASES(ET_INTERNAL_SELECTIVE_CASE, CTYPE_ALIAS, __VA_ARGS__)           \
        default:                                                              \
          CONTEXT.fail(torch::executor::Error::InvalidArgument);              \
          ET_LOG(                                                             \
              Error,                                                          \
              "Unhandled dtype %s for %s",                                    \
              ::executorch::runtime::toString(_st),                           \
              et_switch_name);                                                \
      }                                                                       \
      C10_DIAGNOSTIC_POP()                                                    \
    } else {                                                                  \
      return ET_INTERNAL_CUSTOM_SELECTIVE_SWITCH(                             \
          INVENTORY,                                                          \
          CASES,                                                              \
          DTYPES,                                                             \
          TYPE,                                                               \
          CONTEXT,                                                            \
          NAME,                                                               \
          CTYPE_ALIAS,                                                        \
          __VA_ARGS__);                                                       \
    }                                                                         \
  }))

#define ET_INTERNAL_SELECTIVE_PICK_IMPL(unused, selected, ...) selected
#define ET_INTERNAL_SELECTIVE_PICK(...) \
  ET_INTERNAL_SELECTIVE_PICK_IMPL(      \
      __VA_ARGS__, ET_INTERNAL_CUSTOM_SELECTIVE_SWITCH, unused)
#define ET_INTERNAL_SELECTIVE_GROUP_INT \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_FLOAT \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_FLOATH \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_FLOATHBF16 \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_REAL \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_REALH \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_REALB \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_REALHBF16 \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_REALHBBF16 \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_QINT \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_COMPLEX \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_COMPLEXH \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH
#define ET_INTERNAL_SELECTIVE_GROUP_ALL \
  unused, ET_INTERNAL_STANDARD_SELECTIVE_SWITCH

#if defined(_MSVC_TRADITIONAL) && _MSVC_TRADITIONAL
// The traditional preprocessor does not unpack variadic group selection.
#define ET_INTERNAL_DTYPE_SWITCH(                         \
    GROUP, DTYPES, TYPE, CONTEXT, NAME, CTYPE_ALIAS, ...) \
  ET_INTERNAL_CUSTOM_SELECTIVE_SWITCH(                    \
      ET_FORALL_##GROUP##_TYPES,                          \
      unused,                                             \
      DTYPES,                                             \
      TYPE,                                               \
      CONTEXT,                                            \
      NAME,                                               \
      CTYPE_ALIAS,                                        \
      __VA_ARGS__)
#else
#define ET_INTERNAL_DTYPE_SWITCH(                                 \
    GROUP, DTYPES, TYPE, CONTEXT, NAME, CTYPE_ALIAS, ...)         \
  ET_INTERNAL_SELECTIVE_PICK(ET_INTERNAL_SELECTIVE_GROUP_##GROUP) \
  (ET_FORALL_##GROUP##_TYPES,                                     \
   ET_INTERNAL_DISPATCH_TYPES_##GROUP,                            \
   DTYPES,                                                        \
   TYPE,                                                          \
   CONTEXT,                                                       \
   NAME,                                                          \
   CTYPE_ALIAS,                                                   \
   __VA_ARGS__)
#endif

/**
 * Dispatch a void body for a selected tensor dtype.
 * Use when CTYPE_ALIAS accesses tensor elements, even if also used for math.
 * GROUP names an ET_FORALL_<GROUP>_TYPES inventory. NAME is diagnostic only.
 * DTYPES is a selection type with a constexpr mask member.
 * A dtype in GROUP but excluded by DTYPES aborts. One outside GROUP fails
 * CONTEXT with InvalidArgument. Tensor size does not affect selection.
 */
#define ET_SWITCH_TENSOR_DTYPE(                           \
    GROUP, DTYPES, TYPE, CONTEXT, NAME, CTYPE_ALIAS, ...) \
  ET_INTERNAL_DTYPE_SWITCH(                               \
      GROUP, DTYPES::mask, TYPE, CONTEXT, NAME, CTYPE_ALIAS, __VA_ARGS__)

/**
 * Dispatch a void body over all compute dtypes in GROUP.
 * Use for arithmetic or accumulator types. Enforce tensor dtype selection
 * separately through ET_SWITCH_TENSOR_DTYPE or selected conversion helpers.
 */
#define ET_SWITCH_COMPUTE_DTYPE(GROUP, TYPE, CONTEXT, NAME, CTYPE_ALIAS, ...) \
  ET_INTERNAL_DTYPE_SWITCH(                                                   \
      GROUP,                                                                  \
      ::executorch::runtime::kAllDtypes,                                      \
      TYPE,                                                                   \
      CONTEXT,                                                                \
      NAME,                                                                   \
      CTYPE_ALIAS,                                                            \
      __VA_ARGS__)

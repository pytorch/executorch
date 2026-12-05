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

template <::executorch::aten::ScalarType dtype>
struct DtypeTag {
  using type = typename ScalarTypeToCppType<dtype>::type;
};

template <uint64_t dtypes, ::executorch::aten::ScalarType dtype, typename Body>
void dispatch_dtype([[maybe_unused]] const char* name, Body& body) {
  if constexpr ((dtypes & dtype_bit(dtype)) != 0) {
    static_assert(
        std::is_same_v<decltype(body(DtypeTag<dtype>{})), void>,
        "ET_SELECTIVE_SWITCH requires a body returning void");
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

/** EXPERIMENTAL: Compile-time dtype policies for ET_SELECTIVE_SWITCH. */
using DtypeMask ET_EXPERIMENTAL = uint64_t;

/** EXPERIMENTAL: An unrestricted dtype policy. */
ET_EXPERIMENTAL constexpr uint64_t kAllDtypes = internal::kAllDtypes;

/** EXPERIMENTAL: Returns zero for Undefined and invalid scalar types. */
ET_EXPERIMENTAL constexpr uint64_t dtype_bit(
    ::executorch::aten::ScalarType dtype) {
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

/**
 * EXPERIMENTAL: Dispatch a void body using a constexpr dtype policy.
 * GROUP names an ET_FORALL_<GROUP>_TYPES inventory. NAME is diagnostic only.
 * The generic lambda defers the body until its selected type is instantiated.
 */
#define ET_SELECTIVE_SWITCH(                                                \
    GROUP, DTYPES, TYPE, CONTEXT, NAME, CTYPE_ALIAS, ...)                   \
  ([&]() -> void {                                                          \
    constexpr ::executorch::runtime::DtypeMask et_dispatch_dtypes = DTYPES; \
    auto et_dispatch_body = [&](auto et_dispatch_tag) -> decltype(auto) {   \
      using CTYPE_ALIAS [[maybe_unused]] =                                  \
          typename decltype(et_dispatch_tag)::type;                         \
      return __VA_ARGS__();                                                 \
    };                                                                      \
    ET_INTERNAL_SWITCH(                                                     \
        TYPE,                                                               \
        CONTEXT,                                                            \
        NAME,                                                               \
        ET_FORALL_##GROUP##_TYPES(ET_INTERNAL_POLICY_SWITCH_CASE));         \
  }())

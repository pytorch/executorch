/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/runtime/kernel/dtype_group.h>
#include <executorch/runtime/kernel/kernel_includes.h>

#include <cstddef>
#include <utility>

namespace executorch {
namespace runtime {

namespace internal {

inline void fail_dtype(
    ::executorch::aten::ScalarType t,
    KernelRuntimeContext& ctx,
    const char* name,
    Error error) {
  ctx.fail(error);
  if (error == Error::NotSupported) {
    ET_LOG(Error, "dtype %s not selected for operator %s", toString(t), name);
  } else {
    ET_LOG(Error, "Unhandled dtype %s for %s", toString(t), name);
  }
}

template <
    ::executorch::aten::ScalarType S,
    DtypeMask Kept,
    typename Source,
    typename Fn>
ET_INLINE bool dispatch_if_kept(
    ::executorch::aten::ScalarType t,
    const Fn& fn) {
  if constexpr ((Kept & dtype_bit(S)) != 0) {
    if (t == S) {
      ET_INLINE_CALL fn(DtypeTag<S, Source>{});
      return true;
    }
  }
  return false;
}

template <DtypeMask Kept, typename Source, typename Fn, size_t... I>
ET_INLINE bool dispatch_kept(
    ::executorch::aten::ScalarType t,
    const Fn& fn,
    std::index_sequence<I...>) {
  return (
      dispatch_if_kept<
          static_cast<::executorch::aten::ScalarType>(I),
          Kept,
          Source>(t, fn) ||
      ...);
}

// The unpruned switch is forced inline on GCC (and MSVC), which need that to
// inline it. Clang usually inlines it on its own, as it does ET_SWITCH, and
// forcing it there makes code larger: a forced call leaves the original copy
// of the kernel's lambda in place until late in the pipeline, and while it
// exists, the loops the lambda calls have two callers, so Clang does not
// inline them.
#if defined(__clang__)
#define ET_INTERNAL_DISPATCH_SWITCH_INLINE inline
#else
#define ET_INTERNAL_DISPATCH_SWITCH_INLINE ET_INLINE
#endif

template <
    ::executorch::aten::ScalarType S,
    DtypeMask Group,
    typename Source,
    typename Fn>
ET_INTERNAL_DISPATCH_SWITCH_INLINE bool dispatch_case(const Fn& fn) {
  if constexpr ((Group & dtype_bit(S)) != 0) {
    fn(DtypeTag<S, Source>{});
    return true;
  }
  return false;
}

template <DtypeMask Group, typename Source, typename Fn>
ET_INTERNAL_DISPATCH_SWITCH_INLINE bool dispatch_switch(
    ::executorch::aten::ScalarType t,
    const Fn& fn) {
  using ::executorch::aten::ScalarType;
  switch (t) {
    case ScalarType::Byte:
      if (dispatch_case<ScalarType::Byte, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::Char:
      if (dispatch_case<ScalarType::Char, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::Short:
      if (dispatch_case<ScalarType::Short, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::Int:
      if (dispatch_case<ScalarType::Int, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::Long:
      if (dispatch_case<ScalarType::Long, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::Half:
      if (dispatch_case<ScalarType::Half, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::Float:
      if (dispatch_case<ScalarType::Float, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::Double:
      if (dispatch_case<ScalarType::Double, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::ComplexHalf:
      if (dispatch_case<ScalarType::ComplexHalf, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::ComplexFloat:
      if (dispatch_case<ScalarType::ComplexFloat, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::ComplexDouble:
      if (dispatch_case<ScalarType::ComplexDouble, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::Bool:
      if (dispatch_case<ScalarType::Bool, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::BFloat16:
      if (dispatch_case<ScalarType::BFloat16, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::UInt16:
      if (dispatch_case<ScalarType::UInt16, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::UInt32:
      if (dispatch_case<ScalarType::UInt32, Group, Source>(fn)) {
        return true;
      }
      break;
    case ScalarType::UInt64:
      if (dispatch_case<ScalarType::UInt64, Group, Source>(fn)) {
        return true;
      }
      break;
    default:
      break;
  }
  return false;
}

#undef ET_INTERNAL_DISPATCH_SWITCH_INLINE

} // namespace internal

/// The dtypes dispatch_dtype has a case for.
constexpr DtypeMask kDispatchableDtypes = kRealHBBF16DtypeGroup.kMask |
    kComplexHDtypeGroup.kMask | kUIntDtypeGroup.kMask;

/// Calls fn(DtypeTag<t>{}) if t is in Kept, and returns whether it did. Unlike
/// dispatch_dtype it fails no context, for callers that report a missing dtype
/// themselves.
template <DtypeMask Kept, typename Fn>
ET_INLINE bool dispatch_dtype_if_kept(
    ::executorch::aten::ScalarType t,
    const Fn& fn) {
  return internal::dispatch_kept<Kept, void>(
      t,
      fn,
      std::make_index_sequence<static_cast<size_t>(
          ::executorch::aten::ScalarType::NumOptions)>{});
}

/**
 * Calls fn(DtypeTag<t, Source>{}), instantiating fn only for the dtypes in
 * Group & Selected. With nothing pruned it is a switch over Group, which Clang
 * inlines at its discretion and other compilers always; otherwise it is a
 * compare chain over the kept dtypes, always inlined. A dtype in Group
 * that dtype selective build pruned fails ctx with NotSupported; a dtype
 * outside Group fails ctx with InvalidArgument. fn is a generic lambda, so
 * types derived from the tag are dependent and may need typename or template.
 */
template <
    DtypeMask Group,
    DtypeMask Selected,
    typename Source = void,
    typename Fn>
ET_INLINE void dispatch_dtype(
    ::executorch::aten::ScalarType t,
    KernelRuntimeContext& ctx,
    const char* name,
    const Fn& fn) {
  using ::executorch::aten::ScalarType;
  static_assert(
      (Group & ~kDispatchableDtypes) == 0,
      "dispatch_dtype has no case for a dtype in Group");
  constexpr DtypeMask kKept = Group & Selected;
  if constexpr (kKept == Group) {
    if (internal::dispatch_switch<Group, Source>(t, fn)) {
      return;
    }
  } else {
    if (internal::dispatch_kept<kKept, Source>(
            t,
            fn,
            std::make_index_sequence<static_cast<size_t>(
                ScalarType::NumOptions)>{})) {
      return;
    }
    if ((dtype_bit(t) & Group) != 0) {
      internal::fail_dtype(t, ctx, name, Error::NotSupported);
      return;
    }
  }
  internal::fail_dtype(t, ctx, name, Error::InvalidArgument);
}

} // namespace runtime
} // namespace executorch

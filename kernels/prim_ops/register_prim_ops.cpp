/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/prim_ops/et_copy_index.h>
#include <executorch/kernels/prim_ops/et_view.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/kernel/operator_registry.h>
#include <executorch/runtime/platform/compiler.h>

/*
For internal builds using buck rules, the target that depends on
selective prim ops, will manage its own artifacts. It is in the
artifacts directory where the geneated selected_prim_ops.h resides
and thus compilation sources must be copied there including
selective_build_prim_ops.h. Hence it does not have fully qualified
name unlike the header files above.
*/
#ifdef ET_PRIM_OPS_SELECTIVE_BUILD
#include "selective_build_prim_ops.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace torch {
namespace executor {
namespace function {

namespace {

// Inline shared helpers outside size-optimized builds so -O2/-O3 can
// constant-fold op tags without inflating -Os/-Oz code size.
#if !defined(__OPTIMIZE_SIZE__)
#define ET_PRIM_INLINE_FOR_SPEED ET_INLINE
#else
#define ET_PRIM_INLINE_FOR_SPEED
#endif

#if defined(__GNUC__) || defined(__clang__)
#define ET_PRIM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define ET_PRIM_COLD __attribute__((cold))
#else
#define ET_PRIM_UNLIKELY(x) (x)
#define ET_PRIM_COLD
#endif

// Single-source 0/1 flags shared between prim_ops[] registration and shared
// helpers so selective builds never pull excluded ops or math helpers.
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ADD_SCALAR)
#define ET_PRIM_HAS_ADD_SCALAR 1
#else
#define ET_PRIM_HAS_ADD_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SUB_SCALAR)
#define ET_PRIM_HAS_SUB_SCALAR 1
#else
#define ET_PRIM_HAS_SUB_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MUL_SCALAR)
#define ET_PRIM_HAS_MUL_SCALAR 1
#else
#define ET_PRIM_HAS_MUL_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUEDIV_SCALAR)
#define ET_PRIM_HAS_TRUEDIV_SCALAR 1
#else
#define ET_PRIM_HAS_TRUEDIV_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_EQ_SCALAR)
#define ET_PRIM_HAS_EQ_SCALAR 1
#else
#define ET_PRIM_HAS_EQ_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_GT_SCALAR)
#define ET_PRIM_HAS_GT_SCALAR 1
#else
#define ET_PRIM_HAS_GT_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_LT_SCALAR)
#define ET_PRIM_HAS_LT_SCALAR 1
#else
#define ET_PRIM_HAS_LT_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_GE_SCALAR)
#define ET_PRIM_HAS_GE_SCALAR 1
#else
#define ET_PRIM_HAS_GE_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_LE_SCALAR)
#define ET_PRIM_HAS_LE_SCALAR 1
#else
#define ET_PRIM_HAS_LE_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_CEIL_SCALAR)
#define ET_PRIM_HAS_CEIL_SCALAR 1
#else
#define ET_PRIM_HAS_CEIL_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ROUND_SCALAR)
#define ET_PRIM_HAS_ROUND_SCALAR 1
#else
#define ET_PRIM_HAS_ROUND_SCALAR 0
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUNC_SCALAR)
#define ET_PRIM_HAS_TRUNC_SCALAR 1
#else
#define ET_PRIM_HAS_TRUNC_SCALAR 0
#endif

// Single-sink EValue writers using the public EValue API. Funneling writes
// through 3 helpers avoids duplicated EValue move-assignments and prevents
// stack-canary spill frames under GCC -Os.
[[maybe_unused]] ET_PRIM_INLINE_FOR_SPEED void set_int(
    EValue& out,
    int64_t val) {
  out = EValue(val);
}
[[maybe_unused]] ET_PRIM_INLINE_FOR_SPEED void set_double(
    EValue& out,
    double val) {
  out = EValue(val);
}
[[maybe_unused]] ET_PRIM_INLINE_FOR_SPEED void set_bool(EValue& out, bool val) {
  out = EValue(val);
}

// Separate cold error sinks keep logging/error paths out of hot frames.
[[maybe_unused]] ET_PRIM_COLD void fail_stack_size(
    KernelRuntimeContext& context,
    [[maybe_unused]] size_t expected,
    [[maybe_unused]] size_t actual) {
  ET_KERNEL_CHECK_MSG(
      context,
      false,
      InvalidProgram,
      /* void */,
      "Expected %" ET_PRIsize_t " args, got %" ET_PRIsize_t,
      expected,
      actual);
}

[[maybe_unused]] ET_PRIM_COLD void fail_invalid_binary_type(
    KernelRuntimeContext& context,
    [[maybe_unused]] const EValue& a,
    [[maybe_unused]] const EValue& b) {
  ET_KERNEL_CHECK_MSG(
      context,
      false,
      InvalidType,
      /* void */,
      "%" ET_PRIsize_t ", %" ET_PRIsize_t,
      static_cast<size_t>(a.tag),
      static_cast<size_t>(b.tag));
}

[[maybe_unused]] ET_PRIM_COLD void fail_invalid_unary_type(
    KernelRuntimeContext& context,
    [[maybe_unused]] const EValue& a) {
  ET_KERNEL_CHECK_MSG(
      context,
      false,
      InvalidType,
      /* void */,
      "Unsupported DType %" ET_PRIsize_t,
      static_cast<size_t>(a.tag));
}

[[maybe_unused]] ET_PRIM_COLD void fail_invalid_argument(
    KernelRuntimeContext& context,
    [[maybe_unused]] const char* msg) {
  ET_KERNEL_CHECK_MSG(context, false, InvalidArgument, /* void */, "%s", msg);
}

[[maybe_unused]] ET_PRIM_COLD void fail_unhandled_dtype(
    KernelRuntimeContext& context,
    [[maybe_unused]] int dtype) {
  ET_KERNEL_CHECK_MSG(
      context,
      false,
      InvalidArgument,
      /* void */,
      "Unhandled dtype %d for _local_scalar_dense",
      dtype);
}

[[maybe_unused]] ET_PRIM_COLD void fail_floor_out_of_range(
    KernelRuntimeContext& context,
    [[maybe_unused]] double d) {
  ET_KERNEL_CHECK_MSG(
      context,
      false,
      InvalidArgument,
      /* void */,
      "floor input %g is out of int64_t range",
      d);
}

[[maybe_unused]] ET_INLINE bool try_as_double(const EValue& v, double& out) {
  if (v.isInt()) {
    out = static_cast<double>(v.toInt());
    return true;
  }
  if (v.isDouble()) {
    out = v.toDouble();
    return true;
  }
  return false;
}

// Unified Python integer floor-division and modulo.
// Division/modulo by zero is an error; INT64_MIN // -1 wraps to INT64_MIN
// (matching portable floor_divide) and INT64_MIN % -1 is 0.
[[maybe_unused]] ET_PRIM_INLINE_FOR_SPEED void int_divmod(
    KernelRuntimeContext& context,
    int64_t a,
    int64_t b,
    EValue& out,
    bool is_mod) {
  if (ET_PRIM_UNLIKELY(b == 0)) {
    fail_invalid_argument(
        context,
        is_mod ? "Integer modulo by zero" : "Integer division by zero");
    return;
  }
  if (ET_PRIM_UNLIKELY(a == std::numeric_limits<int64_t>::min() && b == -1)) {
    set_int(out, is_mod ? int64_t{0} : a);
    return;
  }
  const int64_t quot = a / b;
  const int64_t rem = a % b;
  const bool adjust = rem != 0 && ((a < 0) != (b < 0));
  set_int(out, is_mod ? (adjust ? rem + b : rem) : (adjust ? quot - 1 : quot));
}

template <bool IsMod, bool CheckTypes = false>
void int_divmod_kernel(KernelRuntimeContext& context, Span<EValue*> stack) {
  if (ET_PRIM_UNLIKELY(stack.size() != 3)) {
    fail_stack_size(context, 3, stack.size());
    return;
  }
  const EValue& a = *stack[0];
  const EValue& b = *stack[1];
  if constexpr (CheckTypes) {
    if (ET_PRIM_UNLIKELY(!a.isInt() || !b.isInt())) {
      fail_invalid_binary_type(context, a, b);
      return;
    }
  }
  int_divmod(context, a.toInt(), b.toInt(), *stack[2], IsMod);
}

/**
 * Python's __floordiv__ operator is more complicated than just floor(a / b).
 * It aims to maintain the property: a == (a // b) * b + remainder(a, b) which
 * can otherwise fail due to rounding errors in the remainder. So, instead it is
 * calculated as: a // b = (a - remainder(a, b)) / b with additional fix-ups.
 */
[[maybe_unused]] void floor_div_double(double a, double b, EValue& out) {
  double res;
  if (ET_PRIM_UNLIKELY(b == 0)) {
    res = std::signbit(a) ? -std::numeric_limits<double>::infinity()
                          : std::numeric_limits<double>::infinity();
  } else {
    const auto mod = std::fmod(a, b);
    const auto div = (a - mod) / b;
    res = ((mod != 0) && std::signbit(b) != std::signbit(mod)) ? div - 1 : div;
  }
  set_double(out, res);
}

// Round half to even to match Python round(), avoiding fmod.
// Need an explicit implementation as not all platforms support fenv rounding
// modes. See
// https://codeyarns.com/tech/2018-08-17-how-to-round-half-to-even.html
[[maybe_unused]] ET_INLINE int64_t round_half_to_even(double val) {
  const double r = std::round(val);
  const double d = r - val;
  const int64_t ri = static_cast<int64_t>(r);
  const int64_t adj =
      static_cast<int64_t>(d == -0.5) - static_cast<int64_t>(d == 0.5);
  return ri + ((static_cast<uint64_t>(ri) & 1u) != 0 ? adj : 0);
}

enum class ArithOp : uint8_t { Add, Sub, Mul, Truediv };
enum class CmpOp : uint8_t { Eq, Gt, Lt, Ge, Le };
enum class UnaryDoubleToIntOp : uint8_t { Ceil, Round, Trunc };

template <typename T>
ET_INLINE T
apply_arith_op([[maybe_unused]] T a, [[maybe_unused]] T b, ArithOp op) {
  switch (op) {
    case ArithOp::Add:
#if ET_PRIM_HAS_ADD_SCALAR
      return a + b;
#else
      ET_UNREACHABLE();
#endif
    case ArithOp::Sub:
#if ET_PRIM_HAS_SUB_SCALAR
      return a - b;
#else
      ET_UNREACHABLE();
#endif
    case ArithOp::Mul:
#if ET_PRIM_HAS_MUL_SCALAR
      return a * b;
#else
      ET_UNREACHABLE();
#endif
    case ArithOp::Truediv:
#if ET_PRIM_HAS_TRUEDIV_SCALAR
      if constexpr (std::is_same_v<T, double>) {
        return a / b;
      } else {
        ET_UNREACHABLE();
      }
#else
      ET_UNREACHABLE();
#endif
  }
  ET_UNREACHABLE();
}

template <typename T>
ET_INLINE bool
apply_cmp_op([[maybe_unused]] T a, [[maybe_unused]] T b, CmpOp op) {
  switch (op) {
    case CmpOp::Eq:
#if ET_PRIM_HAS_EQ_SCALAR
      return a == b;
#else
      ET_UNREACHABLE();
#endif
    case CmpOp::Gt:
#if ET_PRIM_HAS_GT_SCALAR
      return a > b;
#else
      ET_UNREACHABLE();
#endif
    case CmpOp::Lt:
#if ET_PRIM_HAS_LT_SCALAR
      return a < b;
#else
      ET_UNREACHABLE();
#endif
    case CmpOp::Ge:
#if ET_PRIM_HAS_GE_SCALAR
      return a >= b;
#else
      ET_UNREACHABLE();
#endif
    case CmpOp::Le:
#if ET_PRIM_HAS_LE_SCALAR
      return a <= b;
#else
      ET_UNREACHABLE();
#endif
  }
  ET_UNREACHABLE();
}

#if ET_PRIM_HAS_ADD_SCALAR || ET_PRIM_HAS_SUB_SCALAR || \
    ET_PRIM_HAS_MUL_SCALAR || ET_PRIM_HAS_TRUEDIV_SCALAR
[[maybe_unused]] ET_PRIM_INLINE_FOR_SPEED void binary_arith_op(
    KernelRuntimeContext& context,
    Span<EValue*> stack,
    ArithOp op) {
  if (ET_PRIM_UNLIKELY(stack.size() != 3)) {
    fail_stack_size(context, 3, stack.size());
    return;
  }
  const EValue& a = *stack[0];
  const EValue& b = *stack[1];
  EValue& out = *stack[2];
#if ET_PRIM_HAS_ADD_SCALAR || ET_PRIM_HAS_SUB_SCALAR || ET_PRIM_HAS_MUL_SCALAR
  if (a.isInt() && b.isInt()
#if ET_PRIM_HAS_TRUEDIV_SCALAR
      && op != ArithOp::Truediv
#endif
  ) {
    set_int(out, apply_arith_op(a.toInt(), b.toInt(), op));
    return;
  }
#endif
  double da = 0.0;
  double db = 0.0;
  if (try_as_double(a, da) && try_as_double(b, db)) {
    set_double(out, apply_arith_op(da, db, op));
    return;
  }
  fail_invalid_binary_type(context, a, b);
}

template <ArithOp Op>
void arith_kernel(KernelRuntimeContext& context, Span<EValue*> stack) {
  binary_arith_op(context, stack, Op);
}
#endif

#if ET_PRIM_HAS_EQ_SCALAR || ET_PRIM_HAS_GT_SCALAR || ET_PRIM_HAS_LT_SCALAR || \
    ET_PRIM_HAS_GE_SCALAR || ET_PRIM_HAS_LE_SCALAR
[[maybe_unused]] ET_PRIM_INLINE_FOR_SPEED void
binary_cmp_op(KernelRuntimeContext& context, Span<EValue*> stack, CmpOp op) {
  if (ET_PRIM_UNLIKELY(stack.size() != 3)) {
    fail_stack_size(context, 3, stack.size());
    return;
  }
  const EValue& a = *stack[0];
  const EValue& b = *stack[1];
  bool res = false;
  if (a.isInt() && b.isInt()) {
    res = apply_cmp_op(a.toInt(), b.toInt(), op);
  } else {
    double da = 0.0;
    double db = 0.0;
    if (try_as_double(a, da) && try_as_double(b, db)) {
      res = apply_cmp_op(da, db, op);
    } else if (a.isBool() && b.isBool()) {
      res = apply_cmp_op(a.toBool(), b.toBool(), op);
    } else {
      fail_invalid_binary_type(context, a, b);
      return;
    }
  }
  set_bool(*stack[2], res);
}

template <CmpOp Op>
void cmp_kernel(KernelRuntimeContext& context, Span<EValue*> stack) {
  binary_cmp_op(context, stack, Op);
}
#endif

[[maybe_unused]] ET_PRIM_INLINE_FOR_SPEED void
sym_minmax_op(KernelRuntimeContext& context, Span<EValue*> stack, bool is_max) {
  if (ET_PRIM_UNLIKELY(stack.size() != 3)) {
    fail_stack_size(context, 3, stack.size());
    return;
  }
  const EValue& a = *stack[0];
  const EValue& b = *stack[1];
  if (a.isInt() && b.isInt()) {
    const int64_t ia = a.toInt();
    const int64_t ib = b.toInt();
    set_int(*stack[2], is_max ? std::max(ia, ib) : std::min(ia, ib));
    return;
  }
  fail_invalid_binary_type(context, a, b);
}

template <bool IsMax>
void sym_minmax_kernel(KernelRuntimeContext& context, Span<EValue*> stack) {
  sym_minmax_op(context, stack, IsMax);
}

#if ET_PRIM_HAS_CEIL_SCALAR || ET_PRIM_HAS_ROUND_SCALAR || \
    ET_PRIM_HAS_TRUNC_SCALAR
[[maybe_unused]] ET_PRIM_INLINE_FOR_SPEED void unary_double_to_int_op(
    KernelRuntimeContext& context,
    Span<EValue*> stack,
    UnaryDoubleToIntOp op) {
  if (ET_PRIM_UNLIKELY(stack.size() != 2)) {
    fail_stack_size(context, 2, stack.size());
    return;
  }
  const EValue& a = *stack[0];
  if (a.isDouble()) {
    const double d = a.toDouble();
    int64_t res = 0;
    switch (op) {
      case UnaryDoubleToIntOp::Ceil:
#if ET_PRIM_HAS_CEIL_SCALAR
        res = static_cast<int64_t>(std::ceil(d));
        break;
#else
        ET_UNREACHABLE();
#endif
      case UnaryDoubleToIntOp::Round:
#if ET_PRIM_HAS_ROUND_SCALAR
        res = round_half_to_even(d);
        break;
#else
        ET_UNREACHABLE();
#endif
      case UnaryDoubleToIntOp::Trunc:
#if ET_PRIM_HAS_TRUNC_SCALAR
        res = static_cast<int64_t>(d);
        break;
#else
        ET_UNREACHABLE();
#endif
    }
    set_int(*stack[1], res);
    return;
  }
  fail_invalid_unary_type(context, a);
}

template <UnaryDoubleToIntOp Op>
void unary_d2i_kernel(KernelRuntimeContext& context, Span<EValue*> stack) {
  unary_double_to_int_op(context, stack, Op);
}
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_POW_SCALAR)
bool checked_mul_int64(int64_t a, int64_t b, int64_t* out) {
  constexpr auto min = std::numeric_limits<int64_t>::min();
  constexpr auto max = std::numeric_limits<int64_t>::max();
  // Check before multiplying: some embedded toolchains lower checked
  // multiplication to a compiler runtime helper that is not available.
  if (b > 0) {
    if (a > max / b || a < min / b) {
      return false;
    }
  } else if (b < 0) {
    if ((a > 0 && b < min / a) || (a < 0 && a < max / b)) {
      return false;
    }
  }
  *out = a * b;
  return true;
}

bool pow_int64(int64_t base, int64_t exp, int64_t* out) {
  int64_t result = 1;
  int64_t cur = base;
  uint64_t e = static_cast<uint64_t>(exp);
  while (e > 0) {
    if ((e & 1) && !checked_mul_int64(result, cur, &result)) {
      return false;
    }
    e >>= 1;
    if (e > 0 && !checked_mul_int64(cur, cur, &cur)) {
      return false;
    }
  }
  *out = result;
  return true;
}
#endif

static Kernel prim_ops[] = {
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_ATEN_SYM_SIZE_INT)
    // aten::sym_size.int(Tensor self, int dim) -> SymInt
    Kernel(
        "aten::sym_size.int",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 3)) {
            fail_stack_size(context, 3, stack.size());
            return;
          }
          const executorch::aten::Tensor& self_tensor = stack[0]->toTensor();
          int64_t dim_val = stack[1]->toInt();
          set_int(*stack[2], static_cast<int64_t>(self_tensor.size(dim_val)));
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_ATEN_LOCAL_SCALAR_DENSE)
    // aten::_local_scalar_dense(Tensor self) -> Scalar
    Kernel(
        "aten::_local_scalar_dense",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 2)) {
            fail_stack_size(context, 2, stack.size());
            return;
          }
          const executorch::aten::Tensor& self_tensor = stack[0]->toTensor();
          if (ET_PRIM_UNLIKELY(self_tensor.numel() < 1)) {
            fail_invalid_argument(
                context, "Expected tensor with at least 1 element");
            return;
          }
          const void* data = self_tensor.const_data_ptr();
          const auto st = self_tensor.scalar_type();
          EValue& out = *stack[1];
          int64_t ival = 0;
          C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wswitch-enum")
          switch (st) {
            case executorch::aten::ScalarType::Byte:
              ival = static_cast<int64_t>(*static_cast<const uint8_t*>(data));
              break;
            case executorch::aten::ScalarType::Char:
              ival = static_cast<int64_t>(*static_cast<const int8_t*>(data));
              break;
            case executorch::aten::ScalarType::Short:
              ival = static_cast<int64_t>(*static_cast<const int16_t*>(data));
              break;
            case executorch::aten::ScalarType::Int:
              ival = static_cast<int64_t>(*static_cast<const int32_t*>(data));
              break;
            case executorch::aten::ScalarType::Long:
              ival = *static_cast<const int64_t*>(data);
              break;
            case executorch::aten::ScalarType::Float:
              set_double(
                  out, static_cast<double>(*static_cast<const float*>(data)));
              return;
            case executorch::aten::ScalarType::Double:
              set_double(out, *static_cast<const double*>(data));
              return;
            case executorch::aten::ScalarType::Bool:
              set_bool(out, *static_cast<const bool*>(data));
              return;
            default:
              fail_unhandled_dtype(context, static_cast<int>(st));
              return;
          }
          C10_DIAGNOSTIC_POP()
          set_int(out, ival);
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_ATEN_SYM_NUMEL)
    // aten::sym_numel(Tensor self) -> SymInt
    Kernel(
        "aten::sym_numel",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 2)) {
            fail_stack_size(context, 2, stack.size());
            return;
          }
          const executorch::aten::Tensor& self_tensor = stack[0]->toTensor();
          set_int(*stack[1], static_cast<int64_t>(self_tensor.numel()));
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MAX_SCALAR)
    // executorch_prim::sym_max.Scalar(SymInt a, SymInt b) -> SymInt
    Kernel("executorch_prim::sym_max.Scalar", sym_minmax_kernel<true>),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MIN_SCALAR)
    // executorch_prim::sym_min.Scalar(SymInt a, SymInt b) -> SymInt
    Kernel("executorch_prim::sym_min.Scalar", sym_minmax_kernel<false>),
#endif
#if ET_PRIM_HAS_ADD_SCALAR
    // executorch_prim::add.Scalar(Scalar, Scalar) -> Scalar
    Kernel("executorch_prim::add.Scalar", arith_kernel<ArithOp::Add>),
#endif
#if ET_PRIM_HAS_SUB_SCALAR
    // executorch_prim::sub.Scalar(Scalar, Scalar) -> Scalar
    Kernel("executorch_prim::sub.Scalar", arith_kernel<ArithOp::Sub>),
#endif
#if ET_PRIM_HAS_MUL_SCALAR
    // executorch_prim::mul.Scalar(Scalar, Scalar) -> Scalar
    Kernel("executorch_prim::mul.Scalar", arith_kernel<ArithOp::Mul>),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_POW_SCALAR)
    // executorch_prim::pow.Scalar(Scalar, Scalar) -> Scalar
    Kernel(
        "executorch_prim::pow.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 3)) {
            fail_stack_size(context, 3, stack.size());
            return;
          }
          const EValue& a = *stack[0];
          const EValue& b = *stack[1];
          EValue& out = *stack[2];

          if (a.isInt() && b.isInt() && b.toInt() >= 0) {
            int64_t result = 0;
            if (ET_PRIM_UNLIKELY(!pow_int64(a.toInt(), b.toInt(), &result))) {
              fail_invalid_argument(
                  context, "pow.Scalar result exceeds int64_t range");
              return;
            }
            set_int(out, result);
            return;
          }
          double base = 0.0;
          double exp = 0.0;
          if (try_as_double(a, base) && try_as_double(b, exp)) {
            if (ET_PRIM_UNLIKELY(base == 0.0 && exp < 0.0)) {
              fail_invalid_argument(
                  context, "Zero cannot be raised to a negative power");
              return;
            }
            const double result = std::pow(base, exp);
            if (ET_PRIM_UNLIKELY(!std::isfinite(result))) {
              fail_invalid_argument(context, "pow.Scalar result is not finite");
              return;
            }
            set_double(out, result);
            return;
          }
          fail_invalid_binary_type(context, a, b);
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_SCALAR)
    // executorch_prim::floordiv.Scalar(Scalar, Scalar) -> Scalar
    Kernel(
        "executorch_prim::floordiv.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 3)) {
            fail_stack_size(context, 3, stack.size());
            return;
          }
          const EValue& a = *stack[0];
          const EValue& b = *stack[1];
          if (a.isInt() && b.isInt()) {
            int_divmod(context, a.toInt(), b.toInt(), *stack[2], false);
            return;
          }
          double da = 0.0;
          double db = 0.0;
          if (try_as_double(a, da) && try_as_double(b, db)) {
            floor_div_double(da, db, *stack[2]);
            return;
          }
          fail_invalid_binary_type(context, a, b);
        }),
#endif
#if ET_PRIM_HAS_TRUEDIV_SCALAR
    // executorch_prim::truediv.Scalar(Scalar, Scalar) -> Scalar
    Kernel("executorch_prim::truediv.Scalar", arith_kernel<ArithOp::Truediv>),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_FLOAT_SCALAR)
    // executorch_prim::sym_float.Scalar(Scalar) -> Scalar
    Kernel(
        "executorch_prim::sym_float.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          // TODO: Now that we are reliably generating conversion operators,
          // we can remove the mixed type handling for other operators.
          if (ET_PRIM_UNLIKELY(stack.size() != 2)) {
            fail_stack_size(context, 2, stack.size());
            return;
          }
          const EValue& a = *stack[0];
          double res = 0.0;
          if (a.isInt()) {
            res = static_cast<double>(a.toInt());
          } else if (a.isDouble()) {
            // TODO: This should be impossible.
            res = a.toDouble();
          } else if (a.isBool()) {
            res = static_cast<double>(a.toBool());
          } else {
            fail_invalid_unary_type(context, a);
            return;
          }
          set_double(*stack[1], res);
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_INT_SCALAR)
    // executorch_prim::sym_int.Scalar(Scalar) -> Scalar
    Kernel(
        "executorch_prim::sym_int.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 2)) {
            fail_stack_size(context, 2, stack.size());
            return;
          }
          const EValue& a = *stack[0];
          int64_t res = 0;
          if (a.isInt()) {
            res = a.toInt();
          } else if (a.isDouble()) {
            res = static_cast<int64_t>(a.toDouble());
          } else if (a.isBool()) {
            res = static_cast<int64_t>(a.toBool());
          } else {
            fail_invalid_unary_type(context, a);
            return;
          }
          set_int(*stack[1], res);
        }),
#endif
#if ET_PRIM_HAS_EQ_SCALAR
    // executorch_prim::eq.Scalar(Scalar, Scalar) -> bool
    Kernel("executorch_prim::eq.Scalar", cmp_kernel<CmpOp::Eq>),
#endif
#if ET_PRIM_HAS_GT_SCALAR
    // executorch_prim::gt.Scalar(Scalar, Scalar) -> bool
    Kernel("executorch_prim::gt.Scalar", cmp_kernel<CmpOp::Gt>),
#endif
#if ET_PRIM_HAS_LT_SCALAR
    // executorch_prim::lt.Scalar(Scalar, Scalar) -> bool
    Kernel("executorch_prim::lt.Scalar", cmp_kernel<CmpOp::Lt>),
#endif
#if ET_PRIM_HAS_GE_SCALAR
    // executorch_prim::ge.Scalar(Scalar, Scalar) -> bool
    Kernel("executorch_prim::ge.Scalar", cmp_kernel<CmpOp::Ge>),
#endif
#if ET_PRIM_HAS_LE_SCALAR
    // executorch_prim::le.Scalar(Scalar, Scalar) -> bool
    Kernel("executorch_prim::le.Scalar", cmp_kernel<CmpOp::Le>),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_NEG_SCALAR)
    // executorch_prim::neg.Scalar(Scalar) -> Scalar
    Kernel(
        "executorch_prim::neg.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 2)) {
            fail_stack_size(context, 2, stack.size());
            return;
          }
          const EValue& a = *stack[0];
          if (a.isInt()) {
            set_int(*stack[1], -a.toInt());
          } else if (a.isDouble()) {
            set_double(*stack[1], -a.toDouble());
          } else {
            fail_invalid_unary_type(context, a);
          }
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_NOT_SCALAR)
    // executorch_prim::sym_not.Scalar(bool a) -> bool
    Kernel(
        "executorch_prim::sym_not.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 2)) {
            fail_stack_size(context, 2, stack.size());
            return;
          }
          const EValue& a = *stack[0];
          if (a.isBool()) {
            set_bool(*stack[1], !a.toBool());
          } else {
            fail_invalid_unary_type(context, a);
          }
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_ITE_SCALAR)
    // executorch_prim::sym_ite.Scalar(bool b, Scalar t, Scalar f) -> Scalar
    Kernel(
        "executorch_prim::sym_ite.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 4)) {
            fail_stack_size(context, 4, stack.size());
            return;
          }
          const EValue& b = *stack[0];
          if (ET_PRIM_UNLIKELY(!b.isBool())) {
            fail_invalid_unary_type(context, b);
            return;
          }
          const EValue& selected = b.toBool() ? *stack[1] : *stack[2];
          if (selected.isInt()) {
            set_int(*stack[3], selected.toInt());
          } else if (selected.isDouble()) {
            set_double(*stack[3], selected.toDouble());
          } else if (selected.isBool()) {
            set_bool(*stack[3], selected.toBool());
          } else {
            fail_invalid_unary_type(context, selected);
          }
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_INT)
    // executorch_prim::floordiv.int(int, int) -> int
    Kernel("executorch_prim::floordiv.int", int_divmod_kernel<false>),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_INT)
    // executorch_prim::mod.int(int, int) -> int
    Kernel("executorch_prim::mod.int", int_divmod_kernel<true>),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_SCALAR)
    // executorch_prim::mod.Scalar(Scalar, Scalar) -> Scalar
    Kernel("executorch_prim::mod.Scalar", int_divmod_kernel<true, true>),
#endif
#if ET_PRIM_HAS_CEIL_SCALAR
    // ceil.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::ceil.Scalar",
        unary_d2i_kernel<UnaryDoubleToIntOp::Ceil>),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOOR_SCALAR)
    // floor.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::floor.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (ET_PRIM_UNLIKELY(stack.size() != 2)) {
            fail_stack_size(context, 2, stack.size());
            return;
          }
          const EValue& a = *stack[0];
          if (a.isDouble()) {
            const double d = a.toDouble();
            const double val = std::floor(d);
            // Both -2^63 (INT64_MIN) and +2^63 are exact in IEEE 754 double;
            // the range check also rejects NaN and +/-inf.
            constexpr double kMinInt64 =
                static_cast<double>(std::numeric_limits<int64_t>::min());
            constexpr double kMaxInt64Exclusive = -kMinInt64;
            if (val >= kMinInt64 && val < kMaxInt64Exclusive) {
              set_int(*stack[1], static_cast<int64_t>(val));
              return;
            }
            fail_floor_out_of_range(context, d);
            return;
          }
          if (a.isInt()) {
            set_int(*stack[1], a.toInt());
          } else if (a.isBool()) {
            set_int(*stack[1], static_cast<int64_t>(a.toBool()));
          } else {
            fail_invalid_unary_type(context, a);
          }
        }),
#endif
#if ET_PRIM_HAS_ROUND_SCALAR
    // round.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::round.Scalar",
        unary_d2i_kernel<UnaryDoubleToIntOp::Round>),
#endif
#if ET_PRIM_HAS_TRUNC_SCALAR
    // trunc.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::trunc.Scalar",
        unary_d2i_kernel<UnaryDoubleToIntOp::Trunc>),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ET_COPY_INDEX_TENSOR)
    // executorch_prim::et_copy_index.tensor(tensor, tensor) -> tensor
    Kernel("executorch_prim::et_copy_index.tensor", et_copy_index),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ET_VIEW_DEFAULT)
    // executorch_prim::et_view.default(Tensor, int[]) -> Tensor
    Kernel("executorch_prim::et_view.default", et_view),
#endif
};

// Return value not used. Keep the static variable assignment to register
// operators in static initialization time.
auto success_with_kernel_reg =
    executorch::ET_RUNTIME_NAMESPACE::register_kernels(
        {prim_ops, sizeof(prim_ops) / sizeof(Kernel)});

} // namespace
} // namespace function
} // namespace executor
} // namespace torch

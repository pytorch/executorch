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

using torch::executor::function::et_copy_index;

namespace torch {
namespace executor {
namespace function {

namespace {

[[maybe_unused]] ET_NOINLINE bool check_stack_size(
    KernelRuntimeContext& context,
    Span<EValue*> stack,
    size_t expected) {
  ET_KERNEL_CHECK_MSG(
      context,
      stack.size() == expected,
      InvalidProgram,
      false,
      "Expected %zu args, got %zu",
      expected,
      stack.size());
  return true;
}

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_SCALAR) ||     \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_INT)
// For int/int operands, division by zero is an error. INT64_MIN // -1 has no
// int64 result; like the portable floor_divide kernel, it wraps to INT64_MIN.
bool floor_div_int(
    KernelRuntimeContext& context,
    int64_t a,
    int64_t b,
    int64_t& res) {
  ET_KERNEL_CHECK_MSG(
      context, b != 0, InvalidArgument, false, "Integer division by zero");
  if (a == std::numeric_limits<int64_t>::min() && b == -1) {
    res = a;
    return true;
  }
  const int64_t quot = a / b;
  if ((a < 0) == (b < 0)) {
    res = quot;
    return true;
  }
  const int64_t rem = a % b;
  res = rem ? quot - 1 : quot;
  return true;
}
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_SCALAR)
/**
 * Python's __floordiv__ operator is more complicated than just floor(a / b).
 * It aims to maintain the property: a == (a // b) * b + remainder(a, b) which
 * can otherwise fail due to rounding errors in the remainder. So, instead it
 * is calculated as: a // b = (a - remainder(a, b)) / b with fix-ups.
 */
double floor_div_double(double a, double b) {
  if (b == 0) {
    return std::signbit(a) ? -INFINITY : INFINITY;
  }
  const auto mod = std::fmod(a, b);
  auto div = (a - mod) / b;
  if ((mod != 0) && std::signbit(b) != std::signbit(mod)) {
    return div - 1;
  }
  return div;
}
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_INT) ||             \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_SCALAR)
// Python's % takes the sign of the divisor, C++'s % the sign of the dividend.
bool python_mod(
    KernelRuntimeContext& context,
    int64_t a,
    int64_t b,
    int64_t& res) {
  ET_KERNEL_CHECK_MSG(
      context, b != 0, InvalidArgument, false, "Integer modulo by zero");
  // Any value mod -1 is 0, and INT64_MIN % -1 overflows in C++.
  if (b == -1) {
    res = 0;
    return true;
  }
  const int64_t rem = a % b;
  res = (rem != 0 && (rem < 0) != (b < 0)) ? rem + b : rem;
  return true;
}
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ADD_SCALAR) ||          \
    defined(INCLUDE_EXECUTORCH_PRIM_SUB_SCALAR) ||          \
    defined(INCLUDE_EXECUTORCH_PRIM_MUL_SCALAR) ||          \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_SCALAR) ||     \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_INT) ||        \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MAX_SCALAR) ||      \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MIN_SCALAR) ||      \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_INT) ||             \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_SCALAR)
#define ET_PRIM_OPS_HAS_BINARY_INT_ARITH 1
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ADD_SCALAR) ||          \
    defined(INCLUDE_EXECUTORCH_PRIM_SUB_SCALAR) ||          \
    defined(INCLUDE_EXECUTORCH_PRIM_MUL_SCALAR) ||          \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUEDIV_SCALAR) ||      \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_SCALAR)
#define ET_PRIM_OPS_HAS_BINARY_DOUBLE_ARITH 1
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_EQ_SCALAR) ||           \
    defined(INCLUDE_EXECUTORCH_PRIM_GT_SCALAR) ||           \
    defined(INCLUDE_EXECUTORCH_PRIM_LT_SCALAR) ||           \
    defined(INCLUDE_EXECUTORCH_PRIM_GE_SCALAR) ||           \
    defined(INCLUDE_EXECUTORCH_PRIM_LE_SCALAR)
#define ET_PRIM_OPS_HAS_BINARY_CMP 1
#endif

#if defined(ET_PRIM_OPS_HAS_BINARY_INT_ARITH) ||    \
    defined(ET_PRIM_OPS_HAS_BINARY_DOUBLE_ARITH) || \
    defined(ET_PRIM_OPS_HAS_BINARY_CMP)
enum class BinaryScalarOp : uint8_t {
  Add,
  Sub,
  Mul,
  Floordiv,
  FloordivInt,
  Truediv,
  SymMax,
  SymMin,
  Mod,
  Eq,
  Gt,
  Lt,
  Ge,
  Le,
};

constexpr bool is_comparison_op(BinaryScalarOp op) {
  return op >= BinaryScalarOp::Eq;
}

[[maybe_unused]] constexpr bool is_int_only_op(BinaryScalarOp op) {
  return op == BinaryScalarOp::FloordivInt || op == BinaryScalarOp::SymMax ||
      op == BinaryScalarOp::SymMin || op == BinaryScalarOp::Mod;
}

ET_NOINLINE void binary_scalar_op(
    KernelRuntimeContext& context,
    Span<EValue*> stack,
    BinaryScalarOp op) {
  if (!check_stack_size(context, stack, 3)) {
    return;
  }
  const EValue& a = *stack[0];
  const EValue& b = *stack[1];
  EValue& out = *stack[2];

  const bool a_int = a.isInt();
  const bool b_int = b.isInt();
  const bool is_cmp = is_comparison_op(op);

#if defined(ET_PRIM_OPS_HAS_BINARY_INT_ARITH)
  if (a_int && b_int && op != BinaryScalarOp::Truediv && !is_cmp) {
    const int64_t ia = a.toInt();
    const int64_t ib = b.toInt();
    int64_t res = 0;
    switch (op) {
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ADD_SCALAR)
      case BinaryScalarOp::Add:
        res = ia + ib;
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SUB_SCALAR)
      case BinaryScalarOp::Sub:
        res = ia - ib;
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MUL_SCALAR)
      case BinaryScalarOp::Mul:
        res = ia * ib;
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_SCALAR) ||     \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_INT)
      case BinaryScalarOp::Floordiv:
      case BinaryScalarOp::FloordivInt:
        if (!floor_div_int(context, ia, ib, res)) {
          return;
        }
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MAX_SCALAR)
      case BinaryScalarOp::SymMax:
        res = std::max(ia, ib);
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MIN_SCALAR)
      case BinaryScalarOp::SymMin:
        res = std::min(ia, ib);
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_INT) ||             \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_SCALAR)
      case BinaryScalarOp::Mod:
        if (!python_mod(context, ia, ib, res)) {
          return;
        }
        break;
#endif
      default:
        break;
    }
    out = EValue(res);
    return;
  }
#endif

#if defined(ET_PRIM_OPS_HAS_BINARY_CMP)
  if (is_cmp && ((a_int && b_int) || (a.isBool() && b.isBool()))) {
    const int64_t ia = a_int ? a.toInt() : static_cast<int64_t>(a.toBool());
    const int64_t ib = b_int ? b.toInt() : static_cast<int64_t>(b.toBool());
    bool res = false;
    switch (op) {
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_EQ_SCALAR)
      case BinaryScalarOp::Eq:
        res = (ia == ib);
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_GT_SCALAR)
      case BinaryScalarOp::Gt:
        res = (ia > ib);
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_LT_SCALAR)
      case BinaryScalarOp::Lt:
        res = (ia < ib);
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_GE_SCALAR)
      case BinaryScalarOp::Ge:
        res = (ia >= ib);
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_LE_SCALAR)
      case BinaryScalarOp::Le:
        res = (ia <= ib);
        break;
#endif
      default:
        break;
    }
    out = EValue(res);
    return;
  }
#endif

#if defined(ET_PRIM_OPS_HAS_BINARY_DOUBLE_ARITH) || \
    defined(ET_PRIM_OPS_HAS_BINARY_CMP)
  if (!is_int_only_op(op) && (a_int || a.isDouble()) &&
      (b_int || b.isDouble())) {
    const double da = a_int ? static_cast<double>(a.toInt()) : a.toDouble();
    const double db = b_int ? static_cast<double>(b.toInt()) : b.toDouble();
#if defined(ET_PRIM_OPS_HAS_BINARY_CMP)
    if (is_cmp) {
      bool res = false;
      switch (op) {
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_EQ_SCALAR)
        case BinaryScalarOp::Eq:
          res = (da == db);
          break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_GT_SCALAR)
        case BinaryScalarOp::Gt:
          res = (da > db);
          break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_LT_SCALAR)
        case BinaryScalarOp::Lt:
          res = (da < db);
          break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_GE_SCALAR)
        case BinaryScalarOp::Ge:
          res = (da >= db);
          break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_LE_SCALAR)
        case BinaryScalarOp::Le:
          res = (da <= db);
          break;
#endif
        default:
          break;
      }
      out = EValue(res);
      return;
    }
#endif
#if defined(ET_PRIM_OPS_HAS_BINARY_DOUBLE_ARITH)
    double res = 0.0;
    switch (op) {
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ADD_SCALAR)
      case BinaryScalarOp::Add:
        res = da + db;
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SUB_SCALAR)
      case BinaryScalarOp::Sub:
        res = da - db;
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MUL_SCALAR)
      case BinaryScalarOp::Mul:
        res = da * db;
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUEDIV_SCALAR)
      case BinaryScalarOp::Truediv:
        res = da / db;
        break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_SCALAR)
      case BinaryScalarOp::Floordiv:
        res = floor_div_double(da, db);
        break;
#endif
      default:
        break;
    }
    out = EValue(res);
    return;
#endif
  }
#endif

  (void)a_int;
  (void)b_int;
  (void)is_cmp;
  (void)out;
  ET_KERNEL_CHECK_MSG(
      context,
      false,
      InvalidType,
      /* void */,
      "%zu, %zu",
      static_cast<size_t>(a.tag),
      static_cast<size_t>(b.tag));
}
#endif

#undef ET_PRIM_OPS_HAS_BINARY_INT_ARITH
#undef ET_PRIM_OPS_HAS_BINARY_DOUBLE_ARITH
#undef ET_PRIM_OPS_HAS_BINARY_CMP

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_FLOAT_SCALAR) ||    \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_INT_SCALAR) ||      \
    defined(INCLUDE_EXECUTORCH_PRIM_NEG_SCALAR) ||          \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_NOT_SCALAR) ||      \
    defined(INCLUDE_EXECUTORCH_PRIM_CEIL_SCALAR) ||         \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOOR_SCALAR) ||        \
    defined(INCLUDE_EXECUTORCH_PRIM_ROUND_SCALAR) ||        \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUNC_SCALAR)
enum class UnaryScalarOp : uint8_t {
  SymFloat,
  SymInt,
  Neg,
  SymNot,
  Ceil,
  Floor,
  Round,
  Trunc,
};

ET_NOINLINE void unary_scalar_op(
    KernelRuntimeContext& context,
    Span<EValue*> stack,
    UnaryScalarOp op) {
  if (!check_stack_size(context, stack, 2)) {
    return;
  }
  const EValue& a = *stack[0];
  EValue& out = *stack[1];

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_FLOAT_SCALAR) ||    \
    defined(INCLUDE_EXECUTORCH_PRIM_NEG_SCALAR)
  if (op == UnaryScalarOp::SymFloat ||
      (op == UnaryScalarOp::Neg && a.isDouble())) {
    double res;
    if (a.isDouble()) {
      res = op == UnaryScalarOp::Neg ? -a.toDouble() : a.toDouble();
    } else if (a.isInt()) {
      res = static_cast<double>(a.toInt());
    } else if (a.isBool()) {
      res = static_cast<double>(a.toBool());
    } else {
      goto invalid_type;
    }
    out = EValue(res);
    return;
  }
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_NOT_SCALAR)
  if (op == UnaryScalarOp::SymNot) {
    if (a.isBool()) {
      out = EValue(!a.toBool());
      return;
    }
    goto invalid_type;
  }
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_NEG_SCALAR) ||          \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_INT_SCALAR) ||      \
    defined(INCLUDE_EXECUTORCH_PRIM_CEIL_SCALAR) ||         \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOOR_SCALAR) ||        \
    defined(INCLUDE_EXECUTORCH_PRIM_ROUND_SCALAR) ||        \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUNC_SCALAR)
  {
    int64_t res;
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_NEG_SCALAR)
    if (op == UnaryScalarOp::Neg) {
      if (!a.isInt()) {
        goto invalid_type;
      }
      res = -a.toInt();
    } else
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_INT_SCALAR) ||      \
    defined(INCLUDE_EXECUTORCH_PRIM_CEIL_SCALAR) ||         \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOOR_SCALAR) ||        \
    defined(INCLUDE_EXECUTORCH_PRIM_ROUND_SCALAR) ||        \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUNC_SCALAR)
        if (a.isDouble()) {
      const double val = a.toDouble();
      switch (op) {
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_INT_SCALAR)
        case UnaryScalarOp::SymInt:
          res = static_cast<int64_t>(val);
          break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_CEIL_SCALAR)
        case UnaryScalarOp::Ceil:
          res = static_cast<int64_t>(std::ceil(val));
          break;
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOOR_SCALAR)
        case UnaryScalarOp::Floor: {
          // Compute floor via trunc so no separate libm floor symbol is
          // needed; exact for all IEEE 754 doubles (including -0.0 and
          // subnormals). Both -2^63 (INT64_MIN) and +2^63 are exact in
          // IEEE 754 double, and the range check rejects NaN and +/-inf.
          const double t = std::trunc(val);
          const double floored = t > val ? t - 1.0 : t;
          constexpr double kMinInt64 =
              static_cast<double>(std::numeric_limits<int64_t>::min());
          constexpr double kMaxInt64Exclusive = -kMinInt64;
          ET_KERNEL_CHECK_MSG(
              context,
              floored >= kMinInt64 && floored < kMaxInt64Exclusive,
              InvalidArgument,
              /* void */,
              "floor input %g is out of int64_t range",
              val);
          res = static_cast<int64_t>(floored);
          break;
        }
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ROUND_SCALAR)
        case UnaryScalarOp::Round: {
          // Round half to even to match Python round(). Need an explicit
          // implementation as not all platforms support fenv rounding modes.
          // See
          // https://codeyarns.com/tech/2018-08-17-how-to-round-half-to-even.html
          const auto r = std::round(val);
          const auto d = r - val;
          const double rounded =
              (std::abs(d) == 0.5 && std::fmod(r, 2.0) != 0.0) ? val - d : r;
          res = static_cast<int64_t>(rounded);
          break;
        }
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUNC_SCALAR)
        case UnaryScalarOp::Trunc:
          res = static_cast<int64_t>(std::trunc(val));
          break;
#endif
        default:
          goto invalid_type;
      }
    } else if (op == UnaryScalarOp::SymInt || op == UnaryScalarOp::Floor) {
      if (a.isInt()) {
        res = a.toInt();
      } else if (a.isBool()) {
        res = static_cast<int64_t>(a.toBool());
      } else {
        goto invalid_type;
      }
    } else {
      goto invalid_type;
    }
#else
    {
      goto invalid_type;
    }
#endif
    out = EValue(res);
    return;
  }
#endif

invalid_type:
  ET_KERNEL_CHECK_MSG(
      context,
      false,
      InvalidType,
      /* void */,
      "Unsupported DType %zu",
      static_cast<size_t>(a.tag));
}
#endif

static Kernel prim_ops[] = {
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_ATEN_SYM_SIZE_INT)
    // aten::sym_size.int(Tensor self, int dim) -> SymInt
    Kernel(
        "aten::sym_size.int",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (!check_stack_size(context, stack, 3)) {
            return;
          }
          EValue& self = *stack[0];
          EValue& dim = *stack[1];
          EValue& out = *stack[2];
          executorch::aten::Tensor self_tensor =
              self.to<executorch::aten::Tensor>();
          int64_t dim_val = dim.to<int64_t>();
          int64_t size = self_tensor.size(dim_val);
          out = EValue(size);
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_ATEN_LOCAL_SCALAR_DENSE)
    // aten::_local_scalar_dense(Tensor self) -> Scalar
    Kernel(
        "aten::_local_scalar_dense",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (!check_stack_size(context, stack, 2)) {
            return;
          }
          EValue& self = *stack[0];
          EValue& out = *stack[1];
          executorch::aten::Tensor self_tensor =
              self.to<executorch::aten::Tensor>();
          ET_KERNEL_CHECK_MSG(
              context,
              self_tensor.numel() >= 1,
              InvalidArgument,
              /* void */,
              "Expected tensor with at least 1 element");
          ET_SWITCH_REAL_TYPES_AND(
              Bool,
              self_tensor.scalar_type(),
              context,
              "_local_scalar_dense",
              CTYPE,
              [&]() {
                out = EValue(Scalar(self_tensor.const_data_ptr<CTYPE>()[0]));
              });
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_ATEN_SYM_NUMEL)
    // aten::sym_numel(Tensor self) -> SymInt
    Kernel(
        "aten::sym_numel",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (!check_stack_size(context, stack, 2)) {
            return;
          }
          EValue& self = *stack[0];
          EValue& out = *stack[1];
          executorch::aten::Tensor self_tensor =
              self.to<executorch::aten::Tensor>();
          int64_t numel = self_tensor.numel();
          out = EValue(numel);
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MAX_SCALAR)
    // executorch_prim::sym_max.Scalar(SymInt a, SymInt b) -> SymInt
    Kernel(
        "executorch_prim::sym_max.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::SymMax);
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MIN_SCALAR)
    // executorch_prim::sym_min.Scalar(SymInt a, SymInt b) -> SymInt
    Kernel(
        "executorch_prim::sym_min.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::SymMin);
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ADD_SCALAR)
    // executorch_prim::add.Scalar(Scalar, Scalar) -> Scalar
    Kernel(
        "executorch_prim::add.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Add);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SUB_SCALAR)
    // executorch_prim::sub.Scalar(Scalar, Scalar) -> Scalar
    Kernel(
        "executorch_prim::sub.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Sub);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MUL_SCALAR)
    // executorch_prim::mul.Scalar(Scalar, Scalar) -> Scalar
    Kernel(
        "executorch_prim::mul.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Mul);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_SCALAR)
    // executorch_prim::floordiv.Scalar(Scalar, Scalar) -> Scalar
    Kernel(
        "executorch_prim::floordiv.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Floordiv);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUEDIV_SCALAR)
    // executorch_prim::truediv.Scalar(Scalar, Scalar) -> Scalar
    Kernel(
        "executorch_prim::truediv.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Truediv);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_FLOAT_SCALAR)
    // executorch_prim::sym_float.Scalar(Scalar) -> Scalar
    Kernel(
        "executorch_prim::sym_float.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_scalar_op(context, stack, UnaryScalarOp::SymFloat);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_INT_SCALAR)
    // executorch_prim::sym_int.Scalar(Scalar) -> Scalar
    Kernel(
        "executorch_prim::sym_int.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_scalar_op(context, stack, UnaryScalarOp::SymInt);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_EQ_SCALAR)
    // executorch_prim::eq.Scalar(Scalar, Scalar) -> bool
    Kernel(
        "executorch_prim::eq.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Eq);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_GT_SCALAR)
    // executorch_prim::gt.Scalar(Scalar, Scalar) -> bool
    Kernel(
        "executorch_prim::gt.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Gt);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_LT_SCALAR)
    // executorch_prim::lt.Scalar(Scalar, Scalar) -> bool
    Kernel(
        "executorch_prim::lt.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Lt);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_GE_SCALAR)
    // executorch_prim::ge.Scalar(Scalar, Scalar) -> bool
    Kernel(
        "executorch_prim::ge.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Ge);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_LE_SCALAR)
    // executorch_prim::le.Scalar(Scalar, Scalar) -> bool
    Kernel(
        "executorch_prim::le.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Le);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_NEG_SCALAR)
    // executorch_prim::neg.Scalar(Scalar) -> Scalar
    Kernel(
        "executorch_prim::neg.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_scalar_op(context, stack, UnaryScalarOp::Neg);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_NOT_SCALAR)
    // executorch_prim::sym_not.Scalar(bool a) -> bool
    Kernel(
        "executorch_prim::sym_not.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_scalar_op(context, stack, UnaryScalarOp::SymNot);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_ITE_SCALAR)
    // executorch_prim::sym_ite.Scalar(bool b, Scalar t, Scalar f) -> Scalar
    Kernel(
        "executorch_prim::sym_ite.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (!check_stack_size(context, stack, 4)) {
            return;
          }
          EValue& b = *stack[0];
          EValue& out = *stack[3];
          ET_KERNEL_CHECK_MSG(
              context,
              b.isBool(),
              InvalidType,
              /* void */,
              "sym_ite condition must be bool, got %zu",
              (size_t)b.tag);
          EValue& selected = b.toBool() ? *stack[1] : *stack[2];
          if (selected.isInt() || selected.isDouble() || selected.isBool()) {
            out = selected;
          } else {
            ET_KERNEL_CHECK_MSG(
                context,
                false,
                InvalidType,
                /* void */,
                "sym_ite value must be int, double, or bool, got %zu",
                (size_t)selected.tag);
          }
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_INT)
    // executorch_prim::floordiv.int(int, int) -> int
    Kernel(
        "executorch_prim::floordiv.int",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::FloordivInt);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_INT)
    // executorch_prim::mod.int(int, int) -> int
    Kernel(
        "executorch_prim::mod.int",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Mod);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_SCALAR)
    // executorch_prim::mod.Scalar(Scalar, Scalar) -> Scalar
    Kernel(
        "executorch_prim::mod.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_scalar_op(context, stack, BinaryScalarOp::Mod);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_CEIL_SCALAR)
    // ceil.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::ceil.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_scalar_op(context, stack, UnaryScalarOp::Ceil);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOOR_SCALAR)
    // floor.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::floor.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_scalar_op(context, stack, UnaryScalarOp::Floor);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ROUND_SCALAR)
    // round.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::round.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_scalar_op(context, stack, UnaryScalarOp::Round);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUNC_SCALAR)
    // trunc.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::trunc.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_scalar_op(context, stack, UnaryScalarOp::Trunc);
        }),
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

executorch::runtime::Span<const executorch::ET_RUNTIME_NAMESPACE::Kernel>
    kernel_span(prim_ops, prim_ops + sizeof(prim_ops) / sizeof(Kernel));

// Return value not used. Keep the static variable assignment to register
// operators in static initialization time.
auto success_with_kernel_reg =
    executorch::ET_RUNTIME_NAMESPACE::register_kernels(kernel_span);

} // namespace
} // namespace function
} // namespace executor
} // namespace torch

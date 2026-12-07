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

using torch::executor::function::et_copy_index;

namespace torch {
namespace executor {
namespace function {

namespace {

[[maybe_unused]] bool check_stack_size(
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

[[maybe_unused]] void fail_invalid_binary_type(
    KernelRuntimeContext& context,
    [[maybe_unused]] const EValue& a,
    [[maybe_unused]] const EValue& b) {
  ET_KERNEL_CHECK_MSG(
      context,
      false,
      InvalidType,
      /* void */,
      "%zu, %zu",
      static_cast<size_t>(a.tag),
      static_cast<size_t>(b.tag));
}

// For int/int operands, division by zero is an error. INT64_MIN // -1 has no
// int64 result; like the portable floor_divide kernel, it wraps to INT64_MIN.
[[maybe_unused]] void floor_div_int(
    KernelRuntimeContext& context,
    int64_t a,
    int64_t b,
    EValue& out) {
  ET_KERNEL_CHECK_MSG(
      context, b != 0, InvalidArgument, /* void */, "Integer division by zero");
  int64_t res = a;
  if (!(a == std::numeric_limits<int64_t>::min() && b == -1)) {
    const int64_t quot = a / b;
    res = ((a < 0) != (b < 0) && (a % b != 0)) ? quot - 1 : quot;
  }
  out = EValue(res);
}

/**
 * Python's __floordiv__ operator is more complicated than just floor(a / b).
 * It aims to maintain the property: a == (a // b) * b + remainder(a, b) which
 * can otherwise fail due to rounding errors in the remainder. So, instead it is
 * calculated as: a // b = (a - remainder(a, b)) / b with additional fix-ups.
 */
[[maybe_unused]] void floor_div_double(double a, double b, EValue& out) {
  double res;
  if (b == 0) {
    res = std::signbit(a) ? -INFINITY : INFINITY;
  } else {
    const auto mod = std::fmod(a, b);
    const auto div = (a - mod) / b;
    res = ((mod != 0) && std::signbit(b) != std::signbit(mod)) ? div - 1 : div;
  }
  out = EValue(res);
}

// Python's % takes the sign of the divisor, C++'s % the sign of the dividend.
[[maybe_unused]] void
python_mod(KernelRuntimeContext& context, int64_t a, int64_t b, EValue& out) {
  ET_KERNEL_CHECK_MSG(
      context, b != 0, InvalidArgument, /* void */, "Integer modulo by zero");
  int64_t res = 0;
  // Any value mod -1 is 0, and INT64_MIN % -1 overflows in C++.
  if (b != -1) {
    const int64_t rem = a % b;
    res = (rem != 0 && (rem < 0) != (b < 0)) ? rem + b : rem;
  }
  out = EValue(res);
}

// Round half to even to match Python round(). Need an explicit implementation
// as not all platforms support fenv rounding modes.
// See https://codeyarns.com/tech/2018-08-17-how-to-round-half-to-even.html
[[maybe_unused]] double round_half_to_even(double val) {
  const auto r = std::round(val);
  const auto d = r - val;
  // When |r - val| == 0.5, |val| < 2^52 in IEEE 754 double, so r is an exact
  // integer within int64_t range and its parity can be tested without fmod.
  if (std::abs(d) != 0.5 || (static_cast<int64_t>(r) % 2) == 0) {
    return r;
  }
  return val - d;
}

[[maybe_unused]] bool try_as_double(const EValue& v, double& out) {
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

// Comparison ops are grouped at the end (>= Eq) so is_comparison_op() compiles
// to a single unsigned comparison.
enum class BinaryScalarOp : uint8_t {
  Add,
  Sub,
  Mul,
  Truediv,
  Eq,
  Gt,
  Lt,
  Ge,
  Le,
};

[[maybe_unused]] constexpr bool is_comparison_op(BinaryScalarOp op) {
  return static_cast<uint8_t>(op) >= static_cast<uint8_t>(BinaryScalarOp::Eq);
}

template <typename T>
inline bool apply_compare(T a, T b, BinaryScalarOp op) {
  switch (op) {
    case BinaryScalarOp::Eq:
      return a == b;
    case BinaryScalarOp::Gt:
      return a > b;
    case BinaryScalarOp::Lt:
      return a < b;
    case BinaryScalarOp::Ge:
      return a >= b;
    case BinaryScalarOp::Le:
      return a <= b;
    case BinaryScalarOp::Add:
    case BinaryScalarOp::Sub:
    case BinaryScalarOp::Mul:
    case BinaryScalarOp::Truediv:
      ET_UNREACHABLE();
  }
  ET_UNREACHABLE();
}

[[maybe_unused]] void binary_scalar_op(
    KernelRuntimeContext& context,
    Span<EValue*> stack,
    BinaryScalarOp op) {
  if (!check_stack_size(context, stack, 3)) {
    return;
  }
  const EValue& a = *stack[0];
  const EValue& b = *stack[1];
  EValue& out = *stack[2];

  if (a.isInt() && b.isInt()) {
    const int64_t ia = a.toInt();
    const int64_t ib = b.toInt();
    if (is_comparison_op(op)) {
      out = EValue(apply_compare<int64_t>(ia, ib, op));
      return;
    }
    int64_t res = 0;
    switch (op) {
      case BinaryScalarOp::Add:
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ADD_SCALAR)
        res = ia + ib;
        break;
#else
        ET_UNREACHABLE();
#endif
      case BinaryScalarOp::Sub:
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SUB_SCALAR)
        res = ia - ib;
        break;
#else
        ET_UNREACHABLE();
#endif
      case BinaryScalarOp::Mul:
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MUL_SCALAR)
        res = ia * ib;
        break;
#else
        ET_UNREACHABLE();
#endif
      case BinaryScalarOp::Truediv:
        // Guard arithmetic cases so selective builds omitting an op do not
        // pull unused soft-float helpers (e.g. __aeabi_ddiv/__aeabi_dmul).
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUEDIV_SCALAR)
        out = EValue(static_cast<double>(ia) / static_cast<double>(ib));
        return;
#else
        ET_UNREACHABLE();
#endif
      case BinaryScalarOp::Eq:
      case BinaryScalarOp::Gt:
      case BinaryScalarOp::Lt:
      case BinaryScalarOp::Ge:
      case BinaryScalarOp::Le:
        ET_UNREACHABLE();
    }
    out = EValue(res);
    return;
  }

  double da = 0.0;
  double db = 0.0;
  if (try_as_double(a, da) && try_as_double(b, db)) {
    if (is_comparison_op(op)) {
      out = EValue(apply_compare(da, db, op));
      return;
    }
    double res = 0.0;
    switch (op) {
      case BinaryScalarOp::Add:
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ADD_SCALAR)
        res = da + db;
        break;
#else
        ET_UNREACHABLE();
#endif
      case BinaryScalarOp::Sub:
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SUB_SCALAR)
        res = da - db;
        break;
#else
        ET_UNREACHABLE();
#endif
      case BinaryScalarOp::Mul:
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MUL_SCALAR)
        res = da * db;
        break;
#else
        ET_UNREACHABLE();
#endif
      case BinaryScalarOp::Truediv:
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUEDIV_SCALAR)
        res = da / db;
        break;
#else
        ET_UNREACHABLE();
#endif
      case BinaryScalarOp::Eq:
      case BinaryScalarOp::Gt:
      case BinaryScalarOp::Lt:
      case BinaryScalarOp::Ge:
      case BinaryScalarOp::Le:
        ET_UNREACHABLE();
    }
    out = EValue(res);
    return;
  }

  if (is_comparison_op(op) && a.isBool() && b.isBool()) {
    out = EValue(apply_compare<int64_t>(
        static_cast<int64_t>(a.toBool()),
        static_cast<int64_t>(b.toBool()),
        op));
    return;
  }

  fail_invalid_binary_type(context, a, b);
}

[[maybe_unused]] void
sym_minmax_op(KernelRuntimeContext& context, Span<EValue*> stack, bool is_max) {
  if (!check_stack_size(context, stack, 3)) {
    return;
  }
  const EValue& a = *stack[0];
  const EValue& b = *stack[1];
  if (a.isInt() && b.isInt()) {
    const int64_t ia = a.toInt();
    const int64_t ib = b.toInt();
    *stack[2] = EValue(is_max ? std::max(ia, ib) : std::min(ia, ib));
  } else {
    ET_KERNEL_CHECK_MSG(
        context,
        false,
        InvalidType,
        /* void */,
        "%s only supports int inputs, got %zu, %zu",
        is_max ? "sym_max" : "sym_min",
        static_cast<size_t>(a.tag),
        static_cast<size_t>(b.tag));
  }
}

using BinaryIntFn = void (*)(KernelRuntimeContext&, int64_t, int64_t, EValue&);

[[maybe_unused]] void binary_int_op(
    KernelRuntimeContext& context,
    Span<EValue*> stack,
    BinaryIntFn fn) {
  if (!check_stack_size(context, stack, 3)) {
    return;
  }
  fn(context, stack[0]->toInt(), stack[1]->toInt(), *stack[2]);
}

[[maybe_unused]] void unary_double_to_int_op(
    KernelRuntimeContext& context,
    Span<EValue*> stack,
    double (*op)(double)) {
  if (!check_stack_size(context, stack, 2)) {
    return;
  }
  const EValue& a = *stack[0];
  if (a.isDouble()) {
    *stack[1] = EValue(static_cast<int64_t>(op(a.toDouble())));
  } else {
    ET_KERNEL_CHECK_MSG(
        context,
        false,
        InvalidType,
        /* void */,
        "Unsupported DType %zu",
        static_cast<size_t>(a.tag));
  }
}

static const Kernel prim_ops[] = {
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_ATEN_SYM_SIZE_INT)
    // aten::sym_size.int(Tensor self, int dim) -> SymInt
    Kernel(
        "aten::sym_size.int",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (!check_stack_size(context, stack, 3)) {
            return;
          }
          const executorch::aten::Tensor& self_tensor = stack[0]->toTensor();
          int64_t dim_val = stack[1]->toInt();
          *stack[2] = EValue(static_cast<int64_t>(self_tensor.size(dim_val)));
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
          const executorch::aten::Tensor& self_tensor = stack[0]->toTensor();
          ET_KERNEL_CHECK_MSG(
              context,
              self_tensor.numel() >= 1,
              InvalidArgument,
              /* void */,
              "Expected tensor with at least 1 element");
          EValue& out = *stack[1];
          const void* data = self_tensor.const_data_ptr();
          ET_SWITCH_REAL_TYPES_AND(
              Bool,
              self_tensor.scalar_type(),
              context,
              "_local_scalar_dense",
              CTYPE,
              [&]() {
                const CTYPE val = *static_cast<const CTYPE*>(data);
                if constexpr (std::is_same_v<CTYPE, bool>) {
                  out = EValue(static_cast<bool>(val));
                } else if constexpr (std::is_floating_point_v<CTYPE>) {
                  out = EValue(static_cast<double>(val));
                } else {
                  out = EValue(static_cast<int64_t>(val));
                }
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
          const executorch::aten::Tensor& self_tensor = stack[0]->toTensor();
          *stack[1] = EValue(static_cast<int64_t>(self_tensor.numel()));
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MAX_SCALAR)
    // executorch_prim::sym_max.Scalar(SymInt a, SymInt b) -> SymInt
    Kernel(
        "executorch_prim::sym_max.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          sym_minmax_op(context, stack, /*is_max=*/true);
        }),
#endif
#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_MIN_SCALAR)
    // executorch_prim::sym_min.Scalar(SymInt a, SymInt b) -> SymInt
    Kernel(
        "executorch_prim::sym_min.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          sym_minmax_op(context, stack, /*is_max=*/false);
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
          if (!check_stack_size(context, stack, 3)) {
            return;
          }
          const EValue& a = *stack[0];
          const EValue& b = *stack[1];
          EValue& out = *stack[2];
          if (a.isInt() && b.isInt()) {
            floor_div_int(context, a.toInt(), b.toInt(), out);
          } else {
            double da = 0.0;
            double db = 0.0;
            if (try_as_double(a, da) && try_as_double(b, db)) {
              floor_div_double(da, db, out);
            } else {
              fail_invalid_binary_type(context, a, b);
            }
          }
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
          if (!check_stack_size(context, stack, 2)) {
            return;
          }
          const EValue& a = *stack[0];
          double res = 0.0;
          if (a.isInt()) {
            res = static_cast<double>(a.toInt());
          } else if (a.isDouble()) {
            res = a.toDouble();
          } else if (a.isBool()) {
            res = static_cast<double>(a.toBool());
          } else {
            ET_KERNEL_CHECK_MSG(
                context,
                false,
                InvalidType,
                /* void */,
                "%zu",
                static_cast<size_t>(a.tag));
          }
          *stack[1] = EValue(res);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_INT_SCALAR)
    // executorch_prim::sym_int.Scalar(Scalar) -> Scalar
    Kernel(
        "executorch_prim::sym_int.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (!check_stack_size(context, stack, 2)) {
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
            ET_KERNEL_CHECK_MSG(
                context,
                false,
                InvalidType,
                /* void */,
                "sym_int only supports int, double, or bool inputs, got %zu",
                static_cast<size_t>(a.tag));
          }
          *stack[1] = EValue(res);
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
          if (!check_stack_size(context, stack, 2)) {
            return;
          }
          const EValue& a = *stack[0];
          if (a.isInt()) {
            *stack[1] = EValue(-a.toInt());
          } else if (a.isDouble()) {
            *stack[1] = EValue(-a.toDouble());
          } else {
            ET_KERNEL_CHECK_MSG(
                context,
                false,
                InvalidType,
                /* void */,
                "%zu",
                static_cast<size_t>(a.tag));
          }
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_SYM_NOT_SCALAR)
    // executorch_prim::sym_not.Scalar(bool a) -> bool
    Kernel(
        "executorch_prim::sym_not.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (!check_stack_size(context, stack, 2)) {
            return;
          }
          const EValue& a = *stack[0];
          if (a.isBool()) {
            *stack[1] = EValue(!a.toBool());
          } else {
            ET_KERNEL_CHECK_MSG(
                context,
                false,
                InvalidType,
                /* void */,
                "sym_not only supports bool inputs, got %zu",
                static_cast<size_t>(a.tag));
          }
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
          const EValue& b = *stack[0];
          ET_KERNEL_CHECK_MSG(
              context,
              b.isBool(),
              InvalidType,
              /* void */,
              "sym_ite condition must be bool, got %zu",
              static_cast<size_t>(b.tag));
          const EValue& selected = b.toBool() ? *stack[1] : *stack[2];
          if (selected.isScalar()) {
            *stack[3] = selected;
          } else {
            ET_KERNEL_CHECK_MSG(
                context,
                false,
                InvalidType,
                /* void */,
                "sym_ite value must be int, double, or bool, got %zu",
                static_cast<size_t>(selected.tag));
          }
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOORDIV_INT)
    // executorch_prim::floordiv.int(int, int) -> int
    Kernel(
        "executorch_prim::floordiv.int",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_int_op(context, stack, floor_div_int);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_INT)
    // executorch_prim::mod.int(int, int) -> int
    Kernel(
        "executorch_prim::mod.int",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          binary_int_op(context, stack, python_mod);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_MOD_SCALAR)
    // executorch_prim::mod.Scalar(Scalar, Scalar) -> Scalar
    Kernel(
        "executorch_prim::mod.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (!check_stack_size(context, stack, 3)) {
            return;
          }
          const EValue& a = *stack[0];
          const EValue& b = *stack[1];
          if (a.isInt() && b.isInt()) {
            python_mod(context, a.toInt(), b.toInt(), *stack[2]);
          } else {
            fail_invalid_binary_type(context, a, b);
          }
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_CEIL_SCALAR)
    // ceil.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::ceil.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_double_to_int_op(
              context, stack, [](double v) { return std::ceil(v); });
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_FLOOR_SCALAR)
    // floor.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::floor.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          if (!check_stack_size(context, stack, 2)) {
            return;
          }
          const EValue& a = *stack[0];
          int64_t res = 0;
          if (a.isDouble()) {
            const double val = std::floor(a.toDouble());
            // Both -2^63 (INT64_MIN) and +2^63 are exact in IEEE 754 double;
            // the range check also rejects NaN and +/-inf.
            constexpr double kMinInt64 =
                static_cast<double>(std::numeric_limits<int64_t>::min());
            constexpr double kMaxInt64Exclusive = -kMinInt64;
            ET_KERNEL_CHECK_MSG(
                context,
                val >= kMinInt64 && val < kMaxInt64Exclusive,
                InvalidArgument,
                /* void */,
                "floor input %g is out of int64_t range",
                a.toDouble());
            res = static_cast<int64_t>(val);
          } else if (a.isInt()) {
            res = a.toInt();
          } else if (a.isBool()) {
            res = static_cast<int64_t>(a.toBool());
          } else {
            ET_KERNEL_CHECK_MSG(
                context,
                false,
                InvalidType,
                /* void */,
                "Unsupported DType %zu",
                static_cast<size_t>(a.tag));
          }
          *stack[1] = EValue(res);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_ROUND_SCALAR)
    // round.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::round.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_double_to_int_op(context, stack, round_half_to_even);
        }),
#endif

#if !defined(EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD) || \
    defined(INCLUDE_EXECUTORCH_PRIM_TRUNC_SCALAR)
    // trunc.Scalar(Scalar a) -> Scalar
    Kernel(
        "executorch_prim::trunc.Scalar",
        [](KernelRuntimeContext& context, Span<EValue*> stack) {
          unary_double_to_int_op(
              context, stack, [](double v) { return std::trunc(v); });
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

// Return value not used. Keep the static variable assignment to register
// operators in static initialization time.
auto success_with_kernel_reg =
    executorch::ET_RUNTIME_NAMESPACE::register_kernels(
        {prim_ops, sizeof(prim_ops) / sizeof(Kernel)});

} // namespace
} // namespace function
} // namespace executor
} // namespace torch

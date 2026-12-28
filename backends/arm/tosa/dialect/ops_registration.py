# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from typing import Callable, Iterable, ParamSpec, TypeVar

from executorch.backends.arm.tosa.dialect.lib import register_tosa_dialect_op
from executorch.backends.arm.tosa.dialect.real_impl import (
    make_tosa_reference_model_impl,
)

from executorch.backends.arm.tosa.op_metadata import (
    ConstantDtype,
    get_registered_tosa_ops as get_registered_tosa_ops,
    register_tosa_op_metadata,
)
from executorch.backends.arm.tosa.specification import TosaSpecification


P = ParamSpec("P")
R = TypeVar("R")

_registered_tosa_ops_by_func: dict[Callable, Callable] = {}

__all__ = ["get_registered_tosa_ops", "register_fake_tosa_op", "register_tosa_op"]


def register_fake_tosa_op(
    op_schema: str,
    tosa_specs: Iterable[TosaSpecification],
    *,
    constant_operands: dict[str, ConstantDtype] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator for registering a TOSA operation.

    Parameters:
      op_schema : A string that defines the operation schema.
      tosa_specs : Iterable of TOSA specification strings,
                    e.g. ("TOSA-1.0+INT", "TOSA-1.0+FP").

    The decorated function is registered with the given op_schema by calling
    register_tosa_dialect_op(op_schema, func) only once per function. The resulting
    callable is then inserted into _tosa_registered_ops for each spec.

    """

    return register_tosa_op(
        op_schema,
        tosa_specs,
        include_real_impl=False,
        constant_operands=constant_operands,
    )


def register_tosa_op(
    op_schema: str,
    tosa_specs: Iterable[TosaSpecification],
    include_real_impl: bool = True,
    *,
    constant_operands: dict[str, ConstantDtype] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Register a TOSA op with fake/meta and optional real eager execution."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        # Only call register_tosa_dialect_op if the function hasn't been registered yet.
        if func not in _registered_tosa_ops_by_func:
            real_impl = None
            if include_real_impl:
                real_impl = make_tosa_reference_model_impl(
                    fake_func=func,
                    op_schema=op_schema,
                )

            op_callable = register_tosa_dialect_op(
                op_schema,
                fake_func=func,
                real_func=real_impl,
                real_dispatch_key="CompositeExplicitAutograd",
            )
            _registered_tosa_ops_by_func[func] = op_callable
        else:
            op_callable = _registered_tosa_ops_by_func[func]

        register_tosa_op_metadata(op_callable, tosa_specs, constant_operands)

        # return the original function
        return func

    return decorator

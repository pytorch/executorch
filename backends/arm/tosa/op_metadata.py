# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Operand roles and capability checks shared by registration and emission."""

from functools import lru_cache
from typing import Callable, cast, Iterable, List

import torch
from executorch.backends.arm.tosa.dtypes import (
    TOSA_OUTPUT_DTYPES_META,
    TosaSpecialDtype,
)
from executorch.backends.arm.tosa.specification import (
    get_context_spec,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor
from torch._ops import OpOverload

_tosa_registered_ops: dict[TosaSpecification, list[Callable]] = {
    spec: [] for spec in TosaSpecification.all_versions_and_profiles()
}

ConstantDtype = torch.dtype | str | Callable[[dict[str, object]], torch.dtype]
_constant_operands: dict[Callable, dict[str, ConstantDtype]] = {}
_dtype_extensions = {
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "fp8e4m3",
    torch.float8_e5m2: "fp8e5m2",
    torch.float8_e8m0fnu: "mxfp",
    torch.float4_e2m1fn_x2: "mxfp",
    torch.int64: "int64",
    TosaSpecialDtype.INT4: "int4",
    TosaSpecialDtype.FP4E2M1: "mxfp",
    TosaSpecialDtype.FP6E2M3: "mxfp",
    TosaSpecialDtype.FP6E3M2: "mxfp",
}


def register_tosa_op_metadata(
    target: Callable,
    specs: Iterable[TosaSpecification],
    constant_operands: dict[str, ConstantDtype] | None,
) -> None:
    if constant_operands:
        names = {
            argument.name for argument in cast(OpOverload, target)._schema.arguments
        }
        if constant_operands.keys() - names:
            raise ValueError(f"Unknown constant operands for {target}")
        _constant_operands[target] = constant_operands
    for spec in specs:
        if spec not in _tosa_registered_ops:
            raise ValueError(f"TOSA spec {spec} not listed for registrations")
        if target not in _tosa_registered_ops[spec]:
            _tosa_registered_ops[spec].append(target)
    _supported_ops.cache_clear()


def get_registered_tosa_ops() -> List[Callable]:
    tosa_spec = get_context_spec()
    return list(_supported_ops(tosa_spec))


@lru_cache(None)
def _supported_ops(spec: TosaSpecification) -> frozenset[Callable]:
    return frozenset(
        target
        for registered_spec, targets in _tosa_registered_ops.items()
        if registered_spec.version == spec.version
        and (not registered_spec.support_integer() or spec.support_integer())
        and (not registered_spec.support_float() or spec.support_float())
        for target in targets
    )


def get_constant_operands(target: Callable) -> dict[str, ConstantDtype]:
    return _constant_operands.get(target, {})


def validate_tosa_registration(node: torch.fx.Node, spec: TosaSpecification) -> None:
    if node.target not in _supported_ops(spec):
        raise ValueError(f"{node.target} is not registered for {spec}")


def validate_tosa_node_types(node: torch.fx.Node, spec: TosaSpecification) -> None:
    for value_node in (node, *node.all_input_nodes):
        values = value_node.meta.get("val")
        values = values if isinstance(values, (tuple, list)) else (values,)
        special = value_node.meta.get(TosaSpecialDtype.meta_key())
        logical_types = value_node.meta.get(TOSA_OUTPUT_DTYPES_META)
        for index, value in enumerate(values):
            if isinstance(value, TosaMxTensor):
                value.mx_type.validate_spec(spec)
                continue
            dtype = logical_types[index] if logical_types is not None else special
            if dtype is None and isinstance(value, torch.Tensor):
                dtype = value.dtype
            if dtype in (torch.float16, torch.float32) and not spec.support_float():
                raise ValueError(f"{spec} does not support {dtype}")
            extension = _dtype_extensions.get(dtype)
            if extension is not None and not spec.support_extension(extension):
                if extension in (
                    "bf16",
                    "fp8e4m3",
                    "fp8e5m2",
                ) and spec.support_extension("mxfp"):
                    continue
                raise ValueError(f"{spec} does not support {dtype}")

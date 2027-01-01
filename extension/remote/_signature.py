# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Workstation-only checks from the same bytes used to identify a PTE."""

from dataclasses import dataclass

from ._protocol import SCALARS, TensorSpec


@dataclass(frozen=True)
class Slot:
    kind: str
    tensor: TensorSpec | None = None
    bounded: bool = False

    def check(self, value, *, input=False):
        if self.tensor is None:
            if input and self.kind == "double" and type(value) is int:
                value = float(value)
            if SCALARS.get(type(value)) != self.kind:
                raise TypeError(f"Expected {self.kind}, got {type(value).__name__}")
            if self.kind == "int" and not -(1 << 63) <= value < 1 << 63:
                raise OverflowError("Expected a signed 64-bit integer")
            return value
        if not isinstance(value, TensorSpec) or value.dtype != self.tensor.dtype:
            raise TypeError(f"Expected a {self.tensor.dtype} tensor")
        bounds = self.tensor.shape
        if self.bounded:
            valid = len(bounds) == len(value.shape) and all(
                n <= b for n, b in zip(value.shape, bounds)
            )
        else:
            valid = value.shape == bounds
        if not valid:
            raise ValueError(f"Shape {value.shape} incompatible with {bounds}")
        return value


def slot(value, caps):
    from executorch.exir import schema

    if isinstance(value, schema.Tensor):
        if (
            value.extra_tensor_info
            and value.extra_tensor_info.device_type != schema.DeviceType.CPU
        ):
            raise ValueError("Only CPU tensor slots are supported")
        dtype = {
            "BYTE": "uint8",
            "CHAR": "int8",
            "SHORT": "int16",
            "INT": "int32",
            "LONG": "int64",
            "HALF": "float16",
            "FLOAT": "float32",
            "DOUBLE": "float64",
            "BOOL": "bool",
        }.get(value.scalar_type.name)
        if dtype not in caps.dtypes or "tensor" not in caps.value_kinds:
            raise TypeError(f"Unsupported dtype {value.scalar_type.name}")
        if value.shape_dynamism == schema.TensorShapeDynamism.DYNAMIC_UNBOUND:
            raise ValueError("Unbounded dynamic shape")
        return Slot(
            "tensor",
            TensorSpec(value.sizes, dtype),
            value.shape_dynamism == schema.TensorShapeDynamism.DYNAMIC_BOUND,
        )
    kind = {
        schema.Bool: "bool",
        schema.Int: "int",
        schema.Double: "double",
        schema.Null: "none",
    }.get(type(value))
    if kind not in caps.value_kinds:
        raise TypeError(f"Unsupported slot {type(value).__name__}")
    return Slot(kind)


def signatures(pte):
    from executorch.exir._serialize._flatbuffer_program import (
        FlatbufferProgram,
        deserialize_program_method_io,
    )

    methods = deserialize_program_method_io(pte)
    # Read only delegate identifiers. A plan can contain large embedded engines.
    program = FlatbufferProgram.GetRootAs(pte)
    result = {}
    for i in range(program.ExecutionPlanLength()):
        plan = program.ExecutionPlan(i)
        name = plan.Name().decode()
        backends = tuple(
            sorted(
                {plan.Delegates(j).Id().decode() for j in range(plan.DelegatesLength())}
            )
        )
        result[name] = methods[name], backends
    return result

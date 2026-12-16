# Copyright 2023-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Provide PyTorch-to-TOSA mapping helpers.

Use these utilities to translate PyTorch dtypes and FX node metadata into the
TOSA serializer types and shapes used during initial compilation.

"""

import operator
from enum import Enum
from typing import Any, Sequence

import torch
import tosa_serializer as ts
from executorch.backends.arm.tosa.specification import TosaSpecification
from executorch.backends.arm.tosa.tosa_mx_tensor import (
    MXFPValueType,
    TosaMxTensor,
    TosaMxType,
)

MX_DTYPES = {
    TosaMxType(MXFPValueType.FP4E2M1FN): ts.ScaledDType.BS32_FP8UE8M0_FP4E2M1,
    TosaMxType(MXFPValueType.FP6E2M3FN): ts.ScaledDType.BS32_FP8UE8M0_FP6E2M3,
    TosaMxType(MXFPValueType.FP6E3M2FN): ts.ScaledDType.BS32_FP8UE8M0_FP6E3M2,
    TosaMxType(MXFPValueType.FP8E4M3FN): ts.ScaledDType.BS32_FP8UE8M0_FP8E4M3,
    TosaMxType(MXFPValueType.FP8E5M2): ts.ScaledDType.BS32_FP8UE8M0_FP8E5M2,
}

TOSA_CONTROL_FLOW_REGION_NAME_META = "tosa_control_flow_region_name"
TOSA_CONTROL_FLOW_SOURCE_NODE_META = "tosa_control_flow_source_node"
TOSA_TENSOR_NAME_META = "tosa_tensor_name"

UNSUPPORTED_DTYPES = (
    torch.float64,
    torch.double,
    torch.complex64,
    torch.cfloat,
    torch.complex128,
    torch.cdouble,
)


class TosaSpecialDtype(Enum):
    """Special TOSA dtypes not natively expressed in PyTorch."""

    FP4E2M1 = ts.DType.FP4E2M1
    FP6E2M3 = ts.DType.FP6E2M3
    FP6E3M2 = ts.DType.FP6E3M2
    INT48 = ts.DType.INT48
    INT4 = ts.DType.INT4
    SHAPE = ts.DType.SHAPE

    def get_tosa_dtype(self) -> ts.DType:
        """Return the underlying ``ts.DType`` enumerant.

        Returns:
            ts.DType: Serializer dtype associated with the enum entry.

        """
        return self.value

    @staticmethod
    def meta_key() -> str:
        """Return the FX ``meta`` key that stores special dtypes.

        Returns:
            str: Metadata key used to encode :class:`TosaSpecialDtype`.

        """
        return "tosa_special_dtype"

    def max(self):
        match self:
            case self.INT4:
                return 7
            case self.INT48:
                return 2**47 - 1
            case _:
                raise ValueError(f"Unrecognized TosaSpecialDtype {self}.")

    def min(self):
        match self:
            case self.INT4:
                return -7
            case self.INT48:
                return -(2**47)
            case _:
                raise ValueError(f"Unrecognized TosaSpecialDtype {self}.")


def map_dtype(data_type: torch.dtype | TosaMxType) -> Any:
    """Map a scalar or composite type to its serializer dtype.

    Args:
        data_type (torch.dtype | TosaMxType): Type to convert.

    Returns:
        ts.DType | ts.ScaledDType: Matching serializer dtype.

    Raises:
        ValueError: If the dtype is unsupported or unknown.

    """
    if isinstance(data_type, TosaMxType):
        return MX_DTYPES[data_type]
    if data_type in UNSUPPORTED_DTYPES:
        raise ValueError(f"Unsupported type: {data_type}")

    dtype_map = {
        torch.float32: ts.DType.FP32,
        torch.float: ts.DType.FP32,
        torch.float16: ts.DType.FP16,
        torch.half: ts.DType.FP16,
        torch.bfloat16: ts.DType.BF16,
        torch.float8_e4m3fn: ts.DType.FP8E4M3,
        torch.float8_e5m2: ts.DType.FP8E5M2,
        torch.float8_e8m0fnu: ts.DType.FP8UE8M0,
        torch.float4_e2m1fn_x2: ts.DType.FP4E2M1,
        torch.int8: ts.DType.INT8,
        # TOSA uses signless int8; unsigned semantics are expressed via RESCALE.
        torch.uint8: ts.DType.INT8,
        torch.int16: ts.DType.INT16,
        torch.short: ts.DType.INT16,
        torch.int32: ts.DType.INT32,
        torch.int: ts.DType.INT32,
        torch.int64: ts.DType.INT64,
        torch.bool: ts.DType.BOOL,
        torch.float8_e4m3fn: ts.DType.FP8E4M3,
        torch.float8_e5m2: ts.DType.FP8E5M2,
    }
    if data_type not in dtype_map:
        raise ValueError(f"Unknown type: {data_type}")
    return dtype_map[data_type]


# Returns the shape and type of a node
# TODO: other types, can be
# SymInt, FakeTensor, a List[Union[FakeTensor, SymInt]], or None
def extract_tensor_meta(meta):
    """Extract serializer dtype and logical shape from FX metadata.

    Args:
        meta (dict): FX metadata containing a fake or composite tensor.

    Returns:
        tuple[ts.DType | ts.ScaledDType, tuple[int, ...]]: Serializer dtype
        and logical tensor shape.

    Raises:
        ValueError: If the value is neither a fake nor a composite tensor.

    """
    special_dtype = meta.get(TosaSpecialDtype.meta_key())
    if special_dtype == TosaSpecialDtype.SHAPE:
        shape_len = len(meta["val"])
        return (ts.DType.SHAPE, (shape_len,))

    if meta.get("val") is None:
        raise ValueError("Expected node.meta['val'] to be set to a FakeTensor")
    val = meta["val"]
    if type(val) is tuple:
        # TODO: should use first concrete representation
        val = val[0]
    if isinstance(val, list):
        if not val:
            raise ValueError("Expected node.meta['val'] list to be non-empty")
        # Use first concrete representation for multi-output ops.
        val = val[0]

    if isinstance(val, TosaMxTensor):
        return map_dtype(val.mx_type), tuple(val.shape)

    if not isinstance(val, torch._subclasses.fake_tensor.FakeTensor):
        raise ValueError(
            f"Expected first value in node.meta['val'] to be FakeTensor, got {val.__class__}"
        )
    shape = tuple(val.size())
    if special_dtype == TosaSpecialDtype.FP4E2M1 and val.dtype == torch.uint8:
        shape = (*shape[:-1], shape[-1] * 2)
    dtype = map_dtype(val.dtype)

    return (dtype, shape)


class TosaArg:
    """Capture and normalize TOSA operator arguments.

    Use this to convert FX nodes, sequences, and numeric literals into a
    consistent structure suitable for TOSA serialization.

    Attributes:
        name (str): Node name when argument is a ``torch.fx.Node``; empty
            otherwise.
        dtype (ts.DType | ts.ScaledDType | None): Inferred serializer dtype.
        shape (tuple[int, ...] | None): Inferred shape when available.
        special (list | None): Captured list when the argument is a sequence.
        number (float | int | None): Captured numeric value when provided.
        multiple_output_name (list[str]): Output node names when node has multiple outputs; empty otherwise.

    """

    def __process_node(self, argument: torch.fx.Node):
        """Parse a ``torch.fx.Node`` and populate tensor attributes.

        Args:
            argument (torch.fx.Node): FX node to inspect.

        """
        suffix = argument.meta.get(TOSA_TENSOR_NAME_META, "")
        self.name = argument.name + suffix

        if "val" in argument.meta:
            output_dtype, self.shape = extract_tensor_meta(
                argument.meta
            )  # Handle special case of types not representable in torch (i.e. i48_t)
            if isinstance(output_dtype, ts.DType) and (
                special_type := argument.meta.get(TosaSpecialDtype.meta_key(), None)
            ):
                output_dtype = special_type.get_tosa_dtype()

            self.dtype = output_dtype

        # If all users of the node are getitems, node visitors should connect the output of this node directly to the getitem tensors.
        # Add a new attribute 'multiple_output_names' instead of making 'name' a list to avoid ambiguity regarding the type of 'name'.
        # Make name of the output is the first getitem since we in most cases only handle that output.
        users = list(argument.users)
        if len(users) > 0 and all(user.target == operator.getitem for user in users):
            self.multiple_output_names: list = [user.name + suffix for user in users]
            self.name = self.multiple_output_names[0]
        else:
            self.multiple_output_names = []

    def __process_list(self, argument):
        """Capture a sequence argument as ``special``.

        Args:
            argument (Sequence[Any]): Sequence to store.

        """
        self.special: list = list(argument)

    def __process_number(self, argument: float | int):
        """Capture a numeric argument as ``number``.

        Args:
            argument (float | int): Numeric value.

        """
        self.number: float | int = argument

    def __validate(self, tosa_spec: TosaSpecification) -> bool:
        dtype = getattr(self, "dtype", None)
        for mx_type, mx_dtype in MX_DTYPES.items():
            if dtype == mx_dtype:
                mx_type.validate_spec(tosa_spec)
                return True
        match dtype:
            case ts.DType.FP32:
                if not tosa_spec.support_float():
                    return False
            case ts.DType.INT4:
                if not tosa_spec.support_extension("int4"):
                    return False
            case ts.DType.BF16:
                if not tosa_spec.support_extension("bf16"):
                    return False
            case ts.DType.INT64:
                if not tosa_spec.support_extension("int64"):
                    return False
            case ts.DType.FP8E4M3:
                if not (
                    tosa_spec.support_extension("fp8e4m3")
                    or tosa_spec.support_extension("mxfp")
                ):
                    return False
            case ts.DType.FP8E5M2:
                if not (
                    tosa_spec.support_extension("fp8e5m2")
                    or tosa_spec.support_extension("mxfp")
                ):
                    return False
            case ts.DType.FP4E2M1:
                if not tosa_spec.support_extension("mxfp"):
                    return False
            case ts.DType.FP6E2M3:
                if not tosa_spec.support_extension("mxfp"):
                    return False
            case ts.DType.FP6E3M2:
                if not tosa_spec.support_extension("mxfp"):
                    return False

        return True

    def __init__(self, argument: Any, tosa_spec: TosaSpecification) -> None:
        """Initialize the argument wrapper and populate fields.

        Args:
            argument (Any): One of ``torch.fx.Node``, ``Sequence``, ``int``,
                ``float``, ``torch.dtype``, or ``None``.
            tosa_spec (Optional[TosaSpecification]): Active specification;
                required for metadata extraction.

        Raises:
            RuntimeError: If ``argument`` is of an unsupported type.

        """

        if isinstance(argument, torch.fx.Node):
            self.__process_node(argument)
            if not self.__validate(tosa_spec):
                raise ValueError(
                    f"{tosa_spec} doesn't support tensor {self.__repr__()}"
                )

            return
        if isinstance(argument, Sequence):
            self.__process_list(argument)
            return
        if isinstance(argument, (int, float)):
            self.__process_number(argument)
            return
        if isinstance(argument, torch.dtype):
            # Capture a dtype scalar argument
            self.dtype = map_dtype(argument)
            return

        if argument is None:
            self.name = ""
            self.dtype = None
            self.shape = None
            return

        raise RuntimeError(
            f"Unhandled node input argument: {argument}, of type {type(argument)}"
        )

    def __repr__(self):
        """Return a compact representation of populated attributes.

        Returns:
            str: Readable list of set attributes.

        """
        attrs = []
        if hasattr(self, "name"):
            if self.name is not None:
                attrs.append(f"name={self.name!r}")
            if self.dtype is not None:
                names = (
                    ts.ScaledDTypeNames
                    if isinstance(self.dtype, ts.ScaledDType)
                    else ts.DTypeNames
                )
                attrs.append(f"dtype={names[self.dtype]}")
            if self.shape is not None:
                attrs.append(f"shape={self.shape!r}")
        if hasattr(self, "special") and self.special is not None:
            attrs.append(f"special={self.special!r}")
        if hasattr(self, "number") and self.number is not None:
            attrs.append(f"number={self.number!r}")
        if hasattr(self, "multiple_output_names"):
            if len(self.multiple_output_names) > 0:
                attrs.append(f"names={self.multiple_output_names!r}")
        return f"{self.__class__.__name__}({', '.join(attrs)})"

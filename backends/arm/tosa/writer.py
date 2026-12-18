# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Format-independent declarations for writing a complete TOSA graph.

Operations are read from their native dialect schemas. Writers encode values;
they do not legalize operations or construct missing operands. TensorInfo is a
value declaration, not another operation representation.

"""

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from executorch.backends.arm.tosa.dtypes import (
    TOSA_OUTPUT_DTYPES_META,
    TOSA_TENSOR_NAME_META,
    TosaSpecialDtype,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype | TosaSpecialDtype | TosaMxType

    @property
    def scalar_dtype(self) -> torch.dtype | TosaSpecialDtype:
        """Block-scaled operands use FP32 for their scalar zero points."""
        return torch.float32 if isinstance(self.dtype, TosaMxType) else self.dtype


class TosaWriter(Protocol):
    def tensor(self, info: TensorInfo, data: object = None) -> None: ...
    def constant(self, info: TensorInfo, data: object) -> str: ...
    def input(self, info: TensorInfo) -> None: ...
    def output(self, name: str) -> None: ...
    def region(self, name: str) -> None: ...
    def operation(
        self,
        opcode: str,
        inputs: Sequence[str],
        outputs: Sequence[str],
        attributes: Mapping[str, object],
        *,
        node: torch.fx.Node | None = None,
    ) -> None: ...
    def variable(self, info: TensorInfo, initial: torch.Tensor | None) -> None: ...
    def variable_write(self, source: str, destination: str) -> None: ...
    def finish(self) -> bytes: ...


def tensor_info(node: torch.fx.Node, index: int | None = None) -> TensorInfo:
    if node.target == operator.getitem:
        producer, output_index = node.args
        if not isinstance(producer, torch.fx.Node) or not isinstance(output_index, int):
            raise ValueError(f"Invalid tuple projection: {node}")
        return tensor_info(producer, output_index)
    value = node.meta["val"]
    dtype = node.meta.get(TosaSpecialDtype.meta_key())
    suffix = node.meta.get(TOSA_TENSOR_NAME_META, "")
    name = node.name
    if index is not None:
        value = value[index]
        name += f"_{index}"
        dtypes = node.meta.get(TOSA_OUTPUT_DTYPES_META)
        dtype = dtypes[index] if dtypes is not None else None
    if dtype == TosaSpecialDtype.SHAPE:
        return TensorInfo(name + suffix, (len(value),), dtype)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"Missing tensor metadata for {node.name}")
    shape = tuple(
        -1 if isinstance(dimension, torch.SymInt) else int(dimension)
        for dimension in value.shape
    )
    if isinstance(value, TosaMxTensor):
        return TensorInfo(name + suffix, shape, value.mx_type)
    if dtype == TosaSpecialDtype.FP4E2M1 and value.dtype == torch.uint8:
        shape = (*shape[:-1], shape[-1] * 2)
    return TensorInfo(name + suffix, shape, dtype or value.dtype)


def output_infos(node: torch.fx.Node) -> list[TensorInfo]:
    if (
        isinstance(node.meta["val"], (tuple, list))
        and node.meta.get(TosaSpecialDtype.meta_key()) != TosaSpecialDtype.SHAPE
    ):
        return [tensor_info(node, index) for index in range(len(node.meta["val"]))]
    return [tensor_info(node)]

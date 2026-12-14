# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterable
from typing import cast

import torch

from executorch.backends.arm.constants import MAX_RANK
from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.dialect.ops_registration import register_fake_tosa_op
from executorch.backends.arm.tosa.specification import (
    get_context_spec,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor


def _supported_data_layout_dtypes(
    allow_int16_without_extension: bool,
) -> set[torch.dtype]:
    tosa_spec = get_context_spec()
    supported_dtypes = {torch.bool}

    if tosa_spec.support_integer():
        supported_dtypes.update({torch.int8, torch.int32})
        if allow_int16_without_extension or tosa_spec.support_extension("int16"):
            supported_dtypes.add(torch.int16)
    if tosa_spec.support_float():
        supported_dtypes.update({torch.float16, torch.float32})
    if tosa_spec.support_extension("int64"):
        supported_dtypes.add(torch.int64)
    if tosa_spec.support_extension("bf16"):
        supported_dtypes.add(torch.bfloat16)
    if tosa_spec.support_extension("fp8e4m3"):
        supported_dtypes.add(torch.float8_e4m3fn)
    if tosa_spec.support_extension("fp8e5m2"):
        supported_dtypes.add(torch.float8_e5m2)

    return supported_dtypes


def _validate_data_layout_dtype(
    dtype: torch.dtype, op: str, allow_int16_without_extension: bool = True
) -> None:
    supported_dtypes = _supported_data_layout_dtypes(allow_int16_without_extension)
    if dtype not in supported_dtypes:
        raise TosaValueError(
            f"Unsupported dtype {dtype} for {op}. Supported dtypes are {supported_dtypes}",
            op=op,
        )


def _validate_data_layout_tensor(
    x: torch.Tensor, op: str, allow_int16_without_extension: bool = True
) -> None:
    if isinstance(x, TosaMxTensor):
        if op not in ("RESHAPE", "TRANSPOSE", "SLICE", "CONCAT"):
            raise TosaValueError(f"MXFP {op} is not implemented", op=op)
        x.mx_type.validate_spec(get_context_spec())
        return
    _validate_data_layout_dtype(x.dtype, op, allow_int16_without_extension)


def _validate_concat_tensor(x: torch.Tensor) -> None:
    _validate_data_layout_tensor(x, "CONCAT", allow_int16_without_extension=False)


def _shape_product(shape: Iterable[int | torch.SymInt], op: str) -> int | torch.SymInt:
    result: int | torch.SymInt = 1
    for dim in shape:
        if dim < 0:
            raise TosaValueError(
                f"Negative dimension {dim} is not allowed in shape {shape}",
                op=op,
            )
        result = result * dim
    return result


@register_fake_tosa_op(
    "CONCAT(Tensor[] input1, *, int axis) -> Tensor",
    TosaSpecification.all_versions_and_profiles(),
)
def CONCAT(inputs: list[torch.Tensor], *, axis: int) -> torch.Tensor:
    if not inputs:
        raise TosaValueError("CONCAT requires at least one input tensor", op="CONCAT")

    reference = inputs[0]
    _validate_concat_tensor(reference)

    if axis < 0 or axis >= max(1, reference.dim()):
        raise TosaValueError(
            f"CONCAT axis {axis} is out of range for rank {reference.dim()}",
            op="CONCAT",
        )

    output_shape = list(reference.shape)
    axis_sum = 0
    for tensor in inputs:
        _validate_concat_tensor(tensor)
        if tensor.dtype != reference.dtype:
            raise TosaValueError(
                "CONCAT requires matching dtypes, got "
                f"{reference.dtype} and {tensor.dtype}",
                op="CONCAT",
            )
        if tensor.dim() < 1 or tensor.dim() > MAX_RANK:
            raise TosaValueError(
                f"CONCAT input tensors must have rank between 1 and {MAX_RANK}, got {tensor.dim()}",
                op="CONCAT",
            )
        if tensor.dim() != reference.dim():
            raise TosaValueError(
                "CONCAT requires matching ranks, got "
                f"{reference.dim()} and {tensor.dim()}",
                op="CONCAT",
            )
        for dim, (lhs, rhs) in enumerate(zip(reference.shape, tensor.shape)):
            if dim != axis and lhs != rhs:
                raise TosaValueError(
                    "CONCAT requires matching non-axis dimensions, "
                    f"got {tuple(reference.shape)} and {tuple(tensor.shape)}",
                    op="CONCAT",
                )
        axis_sum = axis_sum + tensor.shape[axis]

    output_shape[axis] = axis_sum
    if isinstance(reference, TosaMxTensor):
        if any(
            not isinstance(x, TosaMxTensor) or x.mx_type != reference.mx_type
            for x in inputs
        ):
            raise ValueError("Composite CONCAT requires matching complete types")
        mx_inputs = cast(list[TosaMxTensor], inputs)
        return TosaMxTensor(
            torch.cat([x.payload for x in mx_inputs], dim=axis).contiguous(),
            torch.cat([x.scales for x in mx_inputs], dim=axis).contiguous(),
            reference.mx_type,
        )
    if any(isinstance(x, TosaMxTensor) for x in inputs):
        raise ValueError("CONCAT cannot mix scalar and composite inputs")
    return torch.empty(size=output_shape, dtype=reference.dtype)


@register_fake_tosa_op(
    "PAD(Tensor input1, SymInt[] padding, Tensor value) -> Tensor",
    TosaSpecification.all_versions_and_profiles(),
)
def PAD(
    x: torch.Tensor, padding: list[int | torch.SymInt], value: torch.Tensor
) -> torch.Tensor:
    _validate_data_layout_dtype(x.dtype, "PAD")
    if value.dtype != x.dtype or value.numel() != 1:
        raise TosaValueError(
            "PAD value must be a scalar tensor with the input dtype", op="PAD"
        )

    if len(padding) != 2 * len(x.shape):
        raise TosaValueError(
            f"Padding length {len(padding)} is not compatible with input rank {len(x.shape)}",
            op="PAD",
        )

    output_shape: list[int | torch.SymInt] = []
    for i, dim in enumerate(x.shape):
        pad_before = padding[i * 2]
        pad_after = padding[i * 2 + 1]
        if pad_before < 0 or pad_after < 0:
            raise TosaValueError(
                f"Expected padding values to be non-negative, got {pad_before} and {pad_after}",
                op="PAD",
            )
        output_shape.append(pad_before + dim + pad_after)

    return torch.empty(size=output_shape, dtype=x.dtype)


@register_fake_tosa_op(
    "RESHAPE(Tensor input1, SymInt[] shape) -> Tensor",
    TosaSpecification.all_versions_and_profiles(),
)
def RESHAPE(x: torch.Tensor, shape: list[int | torch.SymInt]) -> torch.Tensor:
    _validate_data_layout_tensor(x, "RESHAPE")
    if _shape_product(x.shape, "RESHAPE") != _shape_product(shape, "RESHAPE"):
        raise TosaValueError(
            "RESHAPE requires the same number of elements, got "
            f"{tuple(x.shape)} -> {tuple(shape)}",
            op="RESHAPE",
        )
    if isinstance(x, TosaMxTensor):
        if not shape or shape[-1] <= 0 or shape[-1] % 32:
            raise ValueError("Composite RESHAPE requires complete final-axis blocks")
        packing = 2 if x.payload.shape[-1] * 2 == x.shape[-1] else 1
        return TosaMxTensor(
            x.payload.reshape(*shape[:-1], shape[-1] // packing).contiguous(),
            x.scales.reshape(*shape[:-1], shape[-1] // 32).contiguous(),
            x.mx_type,
        )
    return torch.empty(size=shape, dtype=x.dtype)


@register_fake_tosa_op(
    "REVERSE(Tensor input1, *, int axis) -> Tensor",
    TosaSpecification.all_versions_and_profiles(),
)
def REVERSE(x: torch.Tensor, *, axis: int) -> torch.Tensor:
    _validate_data_layout_tensor(x, "REVERSE")
    if x.dim() < 1:
        raise TosaValueError("REVERSE requires rank >= 1 input", op="REVERSE")
    if axis < 0 or axis >= x.dim():
        raise TosaValueError(
            f"REVERSE axis {axis} is out of range for rank {x.dim()}",
            op="REVERSE",
        )
    return torch.empty_like(x)


@register_fake_tosa_op(
    "SLICE(Tensor input1, SymInt[] start, SymInt[] size) -> Tensor",
    TosaSpecification.all_versions_and_profiles(),
)
def SLICE(
    x: torch.Tensor, start: list[int | torch.SymInt], size: list[int | torch.SymInt]
) -> torch.Tensor:
    input_rank = x.dim()
    if input_rank != len(start):
        raise TosaValueError(
            f"start list does not have the same rank {len(start)} as input {input_rank}",
            op="SLICE",
        )
    if len(start) != len(size):
        raise TosaValueError(
            f"size list does not have the same rank {len(size)} as start list {len(start)}",
            op="SLICE",
        )

    for i, dim_start in enumerate(start):
        if not isinstance(dim_start, int):
            continue
        if dim_start < 0 or (isinstance(dim_start, int) and dim_start > x.shape[i]):
            raise TosaValueError(
                f"Expected start values between [0, {x.shape[i]}] but got {dim_start}",
                op="SLICE",
            )
    for i, dim_size in enumerate(size):
        if not isinstance(dim_size, int):
            continue
        dim_start = start[i]
        if dim_size <= 0 or (
            isinstance(dim_start, int)
            and isinstance(x.shape[i], int)
            and dim_start + dim_size > x.shape[i]
        ):
            raise TosaValueError(
                f"Expected start + size values between [0, {x.shape[i]}] but got "
                f"{dim_start + dim_size}",
                op="SLICE",
            )

    _validate_data_layout_tensor(x, "SLICE")
    if isinstance(x, TosaMxTensor):
        if start[-1] % 32 or size[-1] % 32:
            raise ValueError("Composite SLICE requires block-aligned start and size")
        packing = 2 if x.payload.shape[-1] * 2 == x.shape[-1] else 1
        payload_slice = [slice(a, a + b) for a, b in zip(start, size)]
        scale_slice = list(payload_slice)
        payload_slice[-1] = slice(
            start[-1] // packing, (start[-1] + size[-1]) // packing
        )
        scale_slice[-1] = slice(start[-1] // 32, (start[-1] + size[-1]) // 32)
        return TosaMxTensor(
            x.payload[tuple(payload_slice)].contiguous(),
            x.scales[tuple(scale_slice)].contiguous(),
            x.mx_type,
        )

    return torch.empty(size=size, dtype=x.dtype)


@register_fake_tosa_op(
    "TILE(Tensor input1, SymInt[] multiples) -> Tensor",
    TosaSpecification.all_versions_and_profiles(),
)
def TILE(x: torch.Tensor, multiples: list[int | torch.SymInt]) -> torch.Tensor:
    _validate_data_layout_tensor(x, "TILE")
    if len(multiples) != x.dim():
        raise TosaValueError(
            f"TILE multiples length {len(multiples)} does not match rank {x.dim()}",
            op="TILE",
        )
    output_shape = []
    for dim, multiple in enumerate(multiples):
        if multiple <= 0:
            raise TosaValueError(
                f"TILE multiples must be positive, got {multiple} at dimension {dim}",
                op="TILE",
            )
        output_shape.append(x.shape[dim] * multiple)
    return torch.empty(size=output_shape, dtype=x.dtype)


@register_fake_tosa_op(
    "TRANSPOSE(Tensor input, int[] perms) -> Tensor",
    TosaSpecification.all_versions_and_profiles(),
)
def TRANSPOSE(x: torch.Tensor, perms: list[int]) -> torch.Tensor:
    _validate_data_layout_tensor(x, "TRANSPOSE")
    input_rank = x.dim()

    if input_rank < 1 or input_rank > MAX_RANK:
        raise TosaValueError(
            f"TRANSPOSE requires rank in [1, {MAX_RANK}], got {input_rank}",
            op="TRANSPOSE",
        )

    if len(perms) != input_rank:
        raise TosaValueError(
            f"Expected permutation rank {input_rank}, got {len(perms)}",
            op="TRANSPOSE",
        )

    seen_dims: set[int] = set()
    for dim in perms:
        if dim < 0 or dim >= input_rank or dim in seen_dims:
            raise TosaValueError(
                f"Invalid permutation {perms} for rank-{input_rank} input",
                op="TRANSPOSE",
            )
        seen_dims.add(dim)

    if isinstance(x, TosaMxTensor):
        if perms[-1] != input_rank - 1:
            raise ValueError("Composite TRANSPOSE must keep the final axis final")
        return TosaMxTensor(
            x.payload.permute(perms).contiguous(),
            x.scales.permute(perms).contiguous(),
            x.mx_type,
        )
    output_shape = [x.shape[dim] for dim in perms]
    return torch.empty(size=output_shape, dtype=x.dtype)


@TosaMxTensor.implements(torch.ops.tosa.RESHAPE.default)
def _mx_reshape_dispatch(func, types, args, kwargs):
    return RESHAPE(*args, **kwargs)


@TosaMxTensor.implements(torch.ops.tosa.TRANSPOSE.default)
def _mx_transpose_dispatch(func, types, args, kwargs):
    return TRANSPOSE(*args, **kwargs)


@TosaMxTensor.implements(torch.ops.tosa.SLICE.default)
def _mx_slice_dispatch(func, types, args, kwargs):
    return SLICE(*args, **kwargs)


@TosaMxTensor.implements(torch.ops.tosa.CONCAT.default)
def _mx_concat_dispatch(func, types, args, kwargs):
    return CONCAT(*args, **kwargs)

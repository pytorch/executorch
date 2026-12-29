# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import torch

from executorch.backends.arm.constants import MAX_RANK
from executorch.backends.arm.tosa.cast_support import supported_tosa_casts
from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.dialect.ops._common import validate_mx_operand
from executorch.backends.arm.tosa.dialect.ops_registration import register_tosa_op

from executorch.backends.arm.tosa.specification import (
    get_context_spec,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import (
    MXFPValueType,
    TosaMxTensor,
    TosaMxType,
)
from torch._subclasses.fake_tensor import FakeTensor

INT_SPECS = TosaSpecification.all_versions_for_profile("INT")
FP_SPECS = TosaSpecification.all_versions_for_profile("FP")
DUAL_PROFILE_SPECS = [*INT_SPECS, *FP_SPECS]


def _supported_casts() -> set[tuple[torch.dtype, torch.dtype]]:
    return supported_tosa_casts(get_context_spec())


@register_tosa_op(
    "CAST(Tensor input, ScalarType? dtype=None, *, str? mx_format=None) -> Tensor",
    DUAL_PROFILE_SPECS,
)
def CAST(
    input: torch.Tensor,
    dtype: torch.dtype | None = None,
    *,
    mx_format: str | None = None,
) -> torch.Tensor:
    """Describe a scalar or composite type conversion.

    Args:
        input (torch.Tensor): Scalar-typed or composite input tensor.
        dtype (torch.dtype | None): Destination scalar type.
        mx_format (str | None): Complete destination composite type identifier.

    Returns:
        torch.Tensor: Fake result retaining the logical input shape.

    """
    if (dtype is None) == (mx_format is None):
        raise TosaValueError(
            "CAST requires exactly one of dtype or mx_format", op="CAST"
        )
    if isinstance(input, TosaMxTensor):
        value = validate_mx_operand(input, "CAST")
        if mx_format is not None or dtype not in (torch.float32, torch.bfloat16):
            raise TosaValueError(
                "Composite CAST requires an FP32 or BF16 output", op="CAST"
            )
        if dtype == torch.bfloat16 and not get_context_spec().support_extension("bf16"):
            raise TosaValueError("BF16 CAST requires the +bf16 extension", op="CAST")
        return value.payload.new_empty(value.shape, dtype=dtype)
    if mx_format is not None:
        return _cast_mx(input, mx_format)
    if (input.dtype, dtype) not in _supported_casts():
        raise TosaValueError(
            f"Unsupported CAST from {input.dtype} to {dtype} for TOSA spec {get_context_spec()}",
            op="CAST",
        )
    return torch.empty_like(input, dtype=dtype)


def validate_rescale_zero_points(
    input_dtype: torch.dtype,
    output_dtype: torch.dtype,
    input_zp: int,
    output_zp: int,
    input_unsigned: bool,
    output_unsigned: bool,
) -> None:
    if input_unsigned and output_unsigned:
        raise TosaValueError(
            "RESCALE cannot have both input_unsigned and output_unsigned"
        )
    for name, dtype, zero_point, unsigned in (
        ("in", input_dtype, input_zp, input_unsigned),
        ("out", output_dtype, output_zp, output_unsigned),
    ):
        if unsigned:
            valid = (
                0 <= zero_point <= 255
                if dtype in (torch.int8, torch.uint8)
                else dtype == torch.int16 and zero_point in (0, 32768)
            )
            if not valid:
                raise TosaValueError(
                    f"{name}_zp={zero_point} outside valid range for unsigned {dtype}"
                )
        elif dtype == torch.int8 and not -128 <= zero_point <= 127:
            raise TosaValueError(
                f"{name}_zp={zero_point} outside valid range for {dtype}"
            )
        elif dtype in (torch.int16, torch.int32) and zero_point != 0:
            argument = "input" if name == "in" else "output"
            raise TosaValueError(f"TOSA requires {argument}_zp to be zero for {dtype}")


def _validate_rescale_unsigned(
    input_dtype: torch.dtype,
    output_dtype: torch.dtype,
    input_unsigned: bool,
    output_unsigned: bool,
) -> None:
    if input_unsigned and output_unsigned:
        raise TosaValueError(
            "RESCALE cannot have both unsigned flags set", op="RESCALE"
        )
    if input_unsigned and input_dtype not in (torch.int8, torch.uint8, torch.int16):
        raise TosaValueError(
            "Unsigned RESCALE input must be int8 or int16", op="RESCALE"
        )
    if output_unsigned and (
        output_dtype not in (torch.int8, torch.int16)
        or input_dtype not in (torch.int8, torch.uint8, torch.int16)
    ):
        raise TosaValueError(
            "Unsigned RESCALE output requires narrow input and output", op="RESCALE"
        )


@register_tosa_op(
    "RESCALE(Tensor input1, int[] multiplier, int[] shift, int input_zp, int output_zp, *, ScalarType dtype, bool scale32=True, str rounding_mode='SINGLE_ROUND', bool per_channel=False, bool input_unsigned=False, bool output_unsigned=False) -> Tensor",
    INT_SPECS,
    constant_operands={
        "multiplier": lambda args: torch.int32 if args["scale32"] else torch.int16,
        "shift": torch.int8,
        "input_zp": "input1",
        "output_zp": "dtype",
    },
)
def RESCALE(
    x: torch.Tensor,
    multiplier: list[int],
    shift: list[int],
    input_zp: int,
    output_zp: int,
    *,
    dtype: torch.dtype,
    scale32: bool = True,
    rounding_mode: str = "SINGLE_ROUND",
    per_channel: bool = False,
    input_unsigned: bool = False,
    output_unsigned: bool = False,
) -> torch.Tensor:
    if not get_context_spec().support_integer():
        raise TosaValueError("RESCALE requires integer support", op="RESCALE")
    if dtype not in (torch.int8, torch.int16, torch.int32):
        raise TosaValueError(f"Unsupported RESCALE output dtype {dtype}", op="RESCALE")
    if len(shift) != len(multiplier) or not multiplier:
        raise TosaValueError(
            "RESCALE shifts must match the multiplier count", op="RESCALE"
        )
    if not per_channel and len(multiplier) != 1:
        raise TosaValueError("Per-tensor RESCALE requires one multiplier", op="RESCALE")
    if per_channel and len(multiplier) != x.shape[-1]:
        raise TosaValueError(
            "Per-channel RESCALE must match the channel dimension", op="RESCALE"
        )
    width = 32 if scale32 else 16
    if any(not 0 <= value < 1 << (width - 1) for value in multiplier):
        raise TosaValueError("RESCALE multiplier exceeds scale width", op="RESCALE")
    if any(not 2 <= value <= 62 for value in shift):
        raise TosaValueError("RESCALE shift must be in [2, 62]", op="RESCALE")
    if rounding_mode not in ("SINGLE_ROUND", "DOUBLE_ROUND", "INEXACT_ROUND"):
        raise TosaValueError(
            f"Invalid RESCALE rounding mode {rounding_mode}", op="RESCALE"
        )
    validate_rescale_zero_points(
        x.dtype, dtype, input_zp, output_zp, input_unsigned, output_unsigned
    )
    _validate_rescale_unsigned(x.dtype, dtype, input_unsigned, output_unsigned)
    return torch.empty_like(x, dtype=dtype)


def _cast_mx(input: torch.Tensor, mx_format: str) -> TosaMxTensor:
    try:
        tensor_type = TosaMxType.from_id(mx_format)
        tensor_type.validate_spec(get_context_spec())
    except ValueError as error:
        raise TosaValueError(str(error), op="CAST") from error
    if input.dtype not in (torch.float32, torch.bfloat16):
        raise TosaValueError("MXFP CAST requires FP32 or BF16 input", op="CAST")
    if input.dtype == torch.bfloat16 and not get_context_spec().support_extension(
        "bf16"
    ):
        raise TosaValueError("BF16 CAST requires the +bf16 extension", op="CAST")
    if not 1 <= input.ndim <= MAX_RANK or input.shape[-1] == 0 or input.shape[-1] % 32:
        raise TosaValueError(
            "MXFP CAST requires rank 1 to MAX_RANK and a block-aligned final axis",
            op="CAST",
        )
    if not isinstance(input, FakeTensor):
        raise NotImplementedError("Composite CAST supports fake execution only")
    payload_shape = list(input.shape)
    if tensor_type.value_type is MXFPValueType.FP4E2M1FN:
        payload_shape[-1] //= 2
    payload = input.new_empty(payload_shape, dtype=tensor_type.payload_dtype)
    scales = input.new_empty(
        (*input.shape[:-1], input.shape[-1] // 32), dtype=torch.float8_e8m0fnu
    )
    return TosaMxTensor(payload, scales, tensor_type)


@TosaMxTensor.implements(torch.ops.tosa.CAST.default)
def _mx_cast_dispatch(func, types, args, kwargs):
    return CAST(*args, **kwargs)

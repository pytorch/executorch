# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional

import torch
from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.dialect.ops._common import validate_mx_operand
from executorch.backends.arm.tosa.dialect.ops_registration import register_tosa_op
from executorch.backends.arm.tosa.specification import (
    get_context_spec,
    Tosa_1_1,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor


def validate_conv2d_args_dtypes(  # noqa: C901
    tosa_spec: TosaSpecification,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    op: str = "CONV2D",
    *,
    acc_type: str = "FP32",
) -> torch.dtype:
    if isinstance(bias, TosaMxTensor):
        raise TosaValueError(f"{op} requires an ordinary bias tensor", op=op)
    if isinstance(x, TosaMxTensor) or isinstance(weight, TosaMxTensor):
        if op != "CONV2D":
            raise TosaValueError(
                f"Composite operands are not implemented for {op}", op=op
            )
        validate_mx_operand(x, op)
        validate_mx_operand(weight, op)
        if bias is not None and bias.dtype != torch.float32:
            raise TosaValueError("Composite CONV2D requires FP32 bias", op=op)
        if acc_type != "FP32":
            raise TosaValueError("Composite CONV2D requires FP32 accumulation", op=op)
        return torch.float32

    supported_int_types = (torch.int8, torch.int16)
    supported_float_types = [
        torch.float16,
        torch.float32,
    ]
    if tosa_spec.support_extension("bf16"):
        supported_float_types.append(torch.bfloat16)
    if tosa_spec.support_extension("fp8e4m3"):
        supported_float_types.append(torch.float8_e4m3fn)
    if tosa_spec.support_extension("fp8e5m2"):
        supported_float_types.append(torch.float8_e5m2)
    if x.dtype in supported_int_types:
        if not tosa_spec.support_integer():
            raise TosaValueError(
                f"TOSA spec {tosa_spec} doesn't support {x.dtype} but found input type {x.dtype}",
                op=op,
            )
        if weight.dtype not in (torch.int8,):
            raise TosaValueError(
                f"TOSA spec {tosa_spec} only supports {torch.int8} weights for {x.dtype} input but found {weight.dtype}",
                op=op,
            )
        if bias is not None and bias.dtype not in (torch.int32,):
            raise TosaValueError(
                f"TOSA spec {tosa_spec} only supports {torch.int32} bias for {x.dtype} input but found {bias.dtype}",
                op=op,
            )
        output_dtype = torch.int32

    elif x.dtype in supported_float_types:
        if not tosa_spec.support_float():
            raise TosaValueError(
                f"TOSA spec {tosa_spec} doesn't support {x.dtype} but found input type {x.dtype}",
                op=op,
            )
        if weight.dtype != x.dtype:
            raise TosaValueError(
                f"TOSA spec {tosa_spec} requires weights {weight.dtype} to be of the same type as input {x.dtype}",
                op=op,
            )
        if x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            allowed = {("FP16", torch.float16)}
            if isinstance(tosa_spec, Tosa_1_1):
                allowed.add(("FP32", torch.float32))
            output_dtype = torch.float16 if acc_type == "FP16" else torch.float32
        else:
            allowed = {("FP32", x.dtype)}
            if x.dtype == torch.float16:
                allowed.add(("FP16", torch.float16))
            if isinstance(tosa_spec, Tosa_1_1) and op != "DEPTHWISE_CONV2D":
                allowed.add(("FP32", torch.float32))
            output_dtype = x.dtype

        if bias is not None:
            output_dtype = bias.dtype
        if (acc_type, output_dtype) not in allowed:
            raise TosaValueError(
                f"{tosa_spec} does not support {x.dtype} input with "
                f"{acc_type} accumulation and {output_dtype} output",
                op=op,
            )
    else:
        supported_types = (
            *(supported_int_types if tosa_spec.support_integer() else ()),
            *(supported_float_types if tosa_spec.support_float() else ()),
        )
        raise TosaValueError(
            f"Unsupported input dtype {x.dtype}, supported types are {supported_types} ",
            op=op,
        )
    return output_dtype


def conv_output_dim(
    input_dim: int | torch.SymInt,
    kernel_dim: int,
    stride: int,
    pad_before: int | torch.SymInt,
    pad_after: int | torch.SymInt,
    dilation: int,
) -> int | torch.SymInt:
    receptive_field = dilation * (kernel_dim - 1) + 1
    total_pad = pad_before + pad_after

    if stride == 1:
        return input_dim + total_pad - receptive_field + 1

    return (input_dim + total_pad - receptive_field) // stride + 1


@register_tosa_op(
    "CONV2D(Tensor input, Tensor weight, Tensor? bias, SymInt[4] pad, int[2] stride, int[2] dilation, Scalar input_zp, Scalar weight_zp, *, bool local_bound=False, str acc_type) -> Tensor",
    TosaSpecification.all_versions_and_profiles(),
    constant_operands={"input_zp": "input", "weight_zp": "weight"},
)
def CONV2D(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    pad: list[int | torch.SymInt],
    stride: list[int],
    dilation: list[int],
    input_zp: int | float,
    weight_zp: int | float,
    *,
    local_bound: bool = False,
    acc_type: str,
) -> torch.Tensor:
    tosa_spec = get_context_spec()

    output_dtype = validate_conv2d_args_dtypes(
        tosa_spec,
        x,
        weight,
        bias,
        op="CONV2D",
        acc_type=acc_type,
    )

    if isinstance(x, TosaMxTensor):
        if x.ndim != 4 or weight.ndim != 4 or x.shape[-1] != weight.shape[-1]:
            raise TosaValueError(
                "CONV2D requires compatible NHWC/OHWI shapes", op="CONV2D"
            )
        if len(stride) != 2 or len(dilation) != 2 or len(pad) != 4:
            raise TosaValueError(
                "CONV2D requires stride/dilation pairs and four pads", op="CONV2D"
            )
        if any(v <= 0 for v in (*stride, *dilation, *weight.shape[1:3])) or any(
            isinstance(v, int) and v < 0 for v in pad
        ):
            raise TosaValueError("CONV2D has invalid spatial parameters", op="CONV2D")
        if bias is not None and (
            bias.ndim != 1 or bias.shape[0] not in (1, weight.shape[0])
        ):
            raise TosaValueError(
                "CONV2D requires bias with one value or one per output channel",
                op="CONV2D",
            )
    N = x.shape[0]
    H_in, W_in = x.shape[1:3]
    C_out = weight.shape[0]
    H_out = conv_output_dim(
        H_in, weight.shape[1], stride[0], pad[0], pad[1], dilation[0]
    )
    W_out = conv_output_dim(
        W_in, weight.shape[2], stride[1], pad[2], pad[3], dilation[1]
    )
    output_shape = [N, H_out, W_out, C_out]
    if isinstance(x, TosaMxTensor):
        return x.payload.new_empty(output_shape, dtype=output_dtype)
    return torch.empty(size=output_shape, dtype=output_dtype)


@TosaMxTensor.implements(torch.ops.tosa.CONV2D.default)
def _mx_conv2d_dispatch(func, types, args, kwargs):
    return CONV2D(*args, **kwargs)

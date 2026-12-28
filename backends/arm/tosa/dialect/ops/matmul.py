# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.arm.constants import MAX_RANK
from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.dialect.ops._common import validate_mx_operand
from executorch.backends.arm.tosa.dialect.ops_registration import (
    register_fake_tosa_op,
    register_tosa_op,
)

from executorch.backends.arm.tosa.specification import (
    get_context_spec,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor
from executorch.exir.dialects._ops import ops as exir_ops


@register_tosa_op(
    "MATMUL(Tensor input1, Tensor input2, Scalar input1_zp, Scalar input2_zp) -> Tensor",
    TosaSpecification.all_versions_and_profiles(),
    constant_operands={"input1_zp": "input1", "input2_zp": "input2"},
)
def MATMUL(
    x1: torch.Tensor, x2: torch.Tensor, input1_zp: int | float, input2_zp: int | float
) -> torch.Tensor:
    tosa_spec = get_context_spec()
    """Performs matrix multiplication on two input tensors.

    Additionally validates TOSA constraints of a MATMUL op.

    """
    if x1.dtype != x2.dtype:
        raise TosaValueError(
            f"Input tensors must have the same dtype, got {x1.dtype} and {x2.dtype}",
            op="MATMUL",
        )
    if x1.dtype in (torch.int8, torch.int16):
        if not tosa_spec.support_integer():
            raise TosaValueError(
                f"TOSA spec {tosa_spec} doesn't support integers", op="MATMUL"
            )
        else:
            dtype = torch.int32
    elif x1.dtype in (torch.float16, torch.float32):
        if not tosa_spec.support_float():
            raise TosaValueError(
                f"TOSA spec {tosa_spec} doesn't support float", op="MATMUL"
            )
        else:
            # float16 supports float16 accumulation as well
            dtype = torch.float32
    elif x1.dtype == torch.bfloat16:
        if not tosa_spec.support_extension("bf16"):
            raise TosaValueError(
                f"TOSA spec {tosa_spec} doesn't support bf16", op="MATMUL"
            )
        dtype = torch.float32
    elif x1.dtype == torch.float8_e4m3fn:
        if not tosa_spec.support_extension("fp8e4m3"):
            raise TosaValueError(
                f"TOSA spec {tosa_spec} doesn't support fp8e4m3", op="MATMUL"
            )
        dtype = torch.float16
    elif x1.dtype == torch.float8_e5m2:
        if not tosa_spec.support_extension("fp8e5m2"):
            raise TosaValueError(
                f"TOSA spec {tosa_spec} doesn't support fp8e5m2", op="MATMUL"
            )
        dtype = torch.float16
    else:
        raise TosaValueError(
            "Input tensors must be of type int8, float16, float32, bfloat16, "
            "float8_e4m3fn, or float8_e5m2, "
            f"got {x1.dtype}",
            op="MATMUL",
        )

    aten_fake_tensor = exir_ops.edge.aten.bmm.default(x1, x2)

    return torch.empty_like(aten_fake_tensor, dtype=dtype)


@register_fake_tosa_op(
    "MATMUL_T(Tensor A, Tensor B) -> Tensor",
    [TosaSpecification.create_from_string("TOSA-1.1+FP")],
)
def MATMUL_T(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Describe FP32 output from composite matmul with transposed B.

    This initial implementation requires two composite operands and returns
    FP32. TOSA also supports ordinary and mixed ordinary/composite operands;
    those combinations are not implemented here yet.

    Args:
        A (torch.Tensor): Composite tensor with shape [..., H, C].
        B (torch.Tensor): Composite tensor with shape [..., W, C].

    Returns:
        torch.Tensor: Fake FP32 result with broadcast batch dimensions.

    """
    a = validate_mx_operand(A, "MATMUL_T")
    b = validate_mx_operand(B, "MATMUL_T")
    if not get_context_spec().support_extension("matmul_t"):
        raise TosaValueError("MATMUL_T requires the +matmul_t extension", op="MATMUL_T")
    if (
        not (2 <= a.ndim <= MAX_RANK and 2 <= b.ndim <= MAX_RANK)
        or a.shape[-1] != b.shape[-1]
    ):
        raise TosaValueError("MATMUL_T has incompatible logical shapes", op="MATMUL_T")
    try:
        batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    except RuntimeError as error:
        raise TosaValueError(
            "MATMUL_T has incompatible batch dimensions", op="MATMUL_T"
        ) from error
    return a.payload.new_empty((*batch, a.shape[-2], b.shape[-2]), dtype=torch.float32)


@TosaMxTensor.implements(torch.ops.tosa.MATMUL_T.default)
def _mx_matmul_t_dispatch(func, types, args, kwargs):
    return MATMUL_T(*args, **kwargs)

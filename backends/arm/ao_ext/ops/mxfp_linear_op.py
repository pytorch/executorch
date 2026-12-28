# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""MXFP Linear and matmul sources for the Arm backend.

TorchAO extension for MXFP linear. It replaces ``nn.Linear`` with a wrapper
module that stores precomputed MXFP weights and emits a backend-internal custom
op during export.

"""

from typing import cast

import torch
import torch.nn.functional as F

from executorch.backends.arm.ao_ext.mxfp import (
    _cast_to_block_scaled_cpu_ref,
    _quantize_tosa_reference,
    mxfp_dtype_to_str,
    mxfp_str_to_dtype,
    MXFPDType,
    MXFPOpConfig,
)
from executorch.backends.arm.ao_ext.mxfp_tosa_lib import MXFP_TOSA_LIB
from executorch.backends.arm.constants import MAX_RANK
from executorch.exir._warnings import experimental
from torchao.prototype.mx_formats.config import ScaleCalculationMode
from torchao.prototype.mx_formats.mx_tensor import to_dtype, to_mx


# Define the custom TOSA operator. Note that weight_payload_dtype is needed as
# an extra argument because sub-byte dtypes (FP4 and FP6) are contained
# in uint8 tensors, meaning the weight tensor itself does not contain
# the dtype.
MXFP_TOSA_LIB.define(
    "linear(Tensor input, Tensor weight_qdata, Tensor weight_scale, "
    "Tensor? bias=None, SymInt block_size=32, str weight_payload_dtype='') -> Tensor"
)


_SUPPORTED_OUTPUT_DTYPES: set[torch.dtype] = {
    torch.float32,
    torch.bfloat16,
}


def _get_mx_elem_dtype(
    weight_qdata: torch.Tensor,
    weight_payload_dtype: str = "",
) -> MXFPDType:
    if weight_payload_dtype:
        return mxfp_str_to_dtype(weight_payload_dtype)
    if weight_qdata.dtype == torch.uint8:
        return torch.float4_e2m1fn_x2
    return weight_qdata.dtype


def _get_num_input_features(
    weight_qdata: torch.Tensor, weight_payload_dtype: str = ""
) -> int:
    num_input_features = weight_qdata.shape[-1]
    if weight_qdata.dtype == torch.uint8 and weight_payload_dtype == mxfp_dtype_to_str(
        torch.float4_e2m1fn_x2
    ):
        # FP4 elements are packed pairwise in each byte in a uint8 tensor.
        num_input_features *= 2
    return num_input_features


@torch.library.register_fake("tosa_mxfp::linear", lib=MXFP_TOSA_LIB)  # type: ignore[misc]
def _mxfp_linear_fake(
    input: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    block_size: int = 32,
    weight_payload_dtype: str = "",
) -> torch.Tensor:
    if weight_qdata.ndim != 3:
        raise ValueError(
            f"Expected weight_qdata to be rank 3 for linear, got {weight_qdata.ndim}"
        )
    if weight_qdata.shape[0] != 1:
        raise ValueError(
            f"Expected weight_qdata batch dim to be 1, got {weight_qdata.shape[0]}"
        )
    num_input_features = _get_num_input_features(weight_qdata, weight_payload_dtype)
    if input.shape[-1] != num_input_features:
        raise ValueError(
            f"Input last dim {input.shape[-1]} must match linear in_features "
            f"{num_input_features}"
        )
    expected_scale_shape = (
        1,
        weight_qdata.shape[1],
        num_input_features // block_size,
    )
    if tuple(weight_scale.shape) != expected_scale_shape:
        raise ValueError(
            f"Expected weight_scale shape {expected_scale_shape}, got "
            f"{tuple(weight_scale.shape)}"
        )
    output_shape = (*input.shape[:-1], weight_qdata.shape[1])
    return input.new_empty(output_shape, dtype=torch.float32)


@torch.library.impl("tosa_mxfp::linear", "cpu", lib=MXFP_TOSA_LIB)
def _mxfp_linear_cpu(
    input: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    block_size: int = 32,
    weight_payload_dtype: str = "",
) -> torch.Tensor:
    """CPU reference implementation of the MXFP linear op."""

    if weight_qdata.ndim != 3 or weight_scale.ndim != 3:
        raise ValueError("Expected rank-3 weight tensors for MXFP linear")

    elem_dtype = _get_mx_elem_dtype(weight_qdata, weight_payload_dtype)

    # Cast the input to block-scaled format and back again to match the
    # expected input format of the TOSA
    dequantized_input = _cast_to_block_scaled_cpu_ref(
        input,
        elem_dtype,
        block_size,
    )
    dequantized_weight = to_dtype(
        weight_qdata,
        weight_scale,
        elem_dtype,
        block_size,
        torch.float32,
    )
    dequantized_weight = dequantized_weight.squeeze(0)
    if bias is not None:
        bias = bias.to(torch.float32)
    # Keep the eager result in FP32 to match the fake kernel and TOSA lowering.
    with torch.autocast("cpu", enabled=False):
        return F.linear(dequantized_input, dequantized_weight, bias)


class MXFPLinearOp(torch.nn.Module):
    """Linear wrapper that stores MXFP weights and emits a custom op."""

    def __init__(
        self,
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        weight_dtype: MXFPDType,
        block_size: int,
        output_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.weight_dtype = mxfp_dtype_to_str(weight_dtype)
        self.block_size = block_size
        self.output_dtype = output_dtype

        self.register_buffer("weight_qdata", weight_qdata, persistent=True)
        self.register_buffer("weight_scale", weight_scale, persistent=True)

        self.bias: torch.nn.Parameter | None
        bias_param = (
            torch.nn.Parameter(bias.detach(), requires_grad=False)
            if bias is not None
            else None
        )
        self.register_parameter(
            "bias",
            bias_param,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = torch.ops.tosa_mxfp.linear.default(
            x,
            self.weight_qdata,
            self.weight_scale,
            self.bias,
            self.block_size,
            self.weight_dtype,
        )
        if self.output_dtype != torch.float32:
            output = output.to(self.output_dtype)
        return output

    def extra_repr(self) -> str:
        weight_qdata = cast(torch.Tensor, self.weight_qdata)
        weight_shape = weight_qdata.shape
        in_features = _get_num_input_features(weight_qdata, self.weight_dtype)
        repr_parts = [
            f"in_features={in_features}",
            f"out_features={weight_shape[1]}",
            f"bias={self.bias is not None}",
            f"weight_dtype={self.weight_dtype}",
            f"block_size={self.block_size}",
        ]
        return ", ".join(repr_parts)


def transform_linear_to_mxfp(
    module: torch.nn.Module,
    config: MXFPOpConfig,
) -> torch.nn.Module:
    assert isinstance(module, torch.nn.Linear)

    weight = module.weight.detach().contiguous()
    if weight.shape[-1] % config.block_size != 0:
        raise ValueError(
            f"Linear in_features={weight.shape[-1]} must be divisible by "
            f"block_size={config.block_size}"
        )

    weight_scale, weight_qdata = to_mx(
        weight,
        elem_dtype=config.weight_dtype,
        block_size=config.block_size,
        scaling_mode=config.weight_scaling_mode,
    )

    # The resulting TOSA MATMUL_T only works with tensors of
    # rank 3, therefore we prepend a batch dimension of 1 to the weight tensors
    # here.
    weight_qdata = weight_qdata.unsqueeze(0)
    weight_scale = weight_scale.unsqueeze(0)

    bias = module.bias.detach().to(torch.float32) if module.bias is not None else None
    output_dtype = weight.dtype
    if output_dtype not in _SUPPORTED_OUTPUT_DTYPES:
        raise ValueError(f"Unsupported output_dtype: {output_dtype}")
    return MXFPLinearOp(
        weight_qdata,
        weight_scale,
        bias,
        config.weight_dtype,
        config.block_size,
        output_dtype,
    )


MXFP_TOSA_LIB.define(
    "matmul(Tensor lhs, Tensor rhs, *, str lhs_format, str rhs_format, "
    "Tensor? lhs_scale=None, Tensor? rhs_scale=None, int block_size=32, "
    "str activation_scaling_policy='tosa_reference') -> Tensor"
)


def _matmul_operand_shape(tensor, scales, format_name, block_size):
    if block_size != 32:
        raise ValueError("MXFP matmul requires blocks of 32")
    dtype = mxfp_str_to_dtype(format_name)
    if not 2 <= tensor.ndim <= MAX_RANK or any(
        type(d) is not int or d <= 0 for d in tensor.shape
    ):
        raise ValueError("MXFP matmul requires static operands of rank >= 2")
    shape = list(tensor.shape)
    if scales is None:
        if tensor.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Runtime MXFP matmul operands must be FP32 or BF16")
    else:
        if dtype == torch.float4_e2m1fn_x2:
            shape[-1] *= 2
        storage_dtype = (
            dtype
            if isinstance(dtype, torch.dtype) and dtype != torch.float4_e2m1fn_x2
            else torch.uint8
        )
        if tensor.dtype != storage_dtype or scales.dtype != torch.float8_e8m0fnu:
            raise ValueError("MXFP matmul constant storage disagrees with its format")
        if tuple(scales.shape) != (*shape[:-1], shape[-1] // 32):
            raise ValueError("MXFP matmul constant scales disagree with block geometry")
    return shape


@torch.library.register_fake("tosa_mxfp::matmul", lib=MXFP_TOSA_LIB)
def _mxfp_matmul_fake(
    lhs,
    rhs,
    *,
    lhs_format,
    rhs_format,
    lhs_scale=None,
    rhs_scale=None,
    block_size=32,
    activation_scaling_policy="tosa_reference",
):
    if activation_scaling_policy != "tosa_reference":
        raise ValueError("MXFP matmul requires TOSA-reference activation scaling")
    a = _matmul_operand_shape(lhs, lhs_scale, lhs_format, block_size)
    b = _matmul_operand_shape(rhs, rhs_scale, rhs_format, block_size)
    if rhs_scale is not None:
        b[-2:] = reversed(b[-2:])
    if a[-1] <= 0 or a[-1] % 32 or a[-1] != b[-2]:
        raise ValueError(
            "MXFP matmul requires matching block-aligned reduction dimensions"
        )
    batch = torch.broadcast_shapes(a[:-2], b[:-2])
    return lhs.new_empty((*batch, a[-2], b[-1]), dtype=torch.float32)


@torch.library.impl("tosa_mxfp::matmul", "cpu", lib=MXFP_TOSA_LIB)
def _mxfp_matmul_cpu(
    lhs,
    rhs,
    *,
    lhs_format,
    rhs_format,
    lhs_scale=None,
    rhs_scale=None,
    block_size=32,
    activation_scaling_policy="tosa_reference",
):
    _mxfp_matmul_fake(
        lhs,
        rhs,
        lhs_format=lhs_format,
        rhs_format=rhs_format,
        lhs_scale=lhs_scale,
        rhs_scale=rhs_scale,
        block_size=block_size,
        activation_scaling_policy=activation_scaling_policy,
    )
    values = []
    for tensor, scales, format_name, transpose in (
        (lhs, lhs_scale, lhs_format, False),
        (rhs, rhs_scale, rhs_format, True),
    ):
        dtype = mxfp_str_to_dtype(format_name)
        if scales is None:
            if transpose:
                tensor = tensor.transpose(-2, -1)
            payload, scales = _quantize_tosa_reference(tensor, dtype, block_size)
            value = to_dtype(payload, scales, dtype, block_size, torch.float32)
        else:
            value = to_dtype(tensor, scales, dtype, block_size, torch.float32)
        values.append(value.transpose(-2, -1) if transpose else value)
    with torch.autocast("cpu", enabled=False):
        return torch.matmul(*values)


class MXFPMatmulOp(torch.nn.Module):
    """Store MXFP matmul operands and emit a backend-internal custom op.

    Supports CPU eager execution and export. TOSA delegation is not yet
    supported for this source operator.

    Args:
        lhs_dtype (MXFPDType): Payload format of the left operand.
        rhs_dtype (MXFPDType): Payload format of the right operand.
        lhs_weight (torch.Tensor | None): Optional floating-point left constant.
        rhs_weight (torch.Tensor | None): Optional floating-point right constant.
        weight_scaling_mode (ScaleCalculationMode): Offline weight scale policy.
        activation_scaling_policy (str): Runtime activation scale policy.
        output_dtype (torch.dtype | None): Defaults to FP32. With ``None``,
            use the dtype of the runtime operand. If both operands are
            supplied at runtime, use the left operand's dtype. If both are
            stored, use the left weight's dtype before quantization.

    """

    lhs_payload: torch.Tensor | None
    rhs_payload: torch.Tensor | None
    lhs_scale: torch.Tensor | None
    rhs_scale: torch.Tensor | None

    def __init__(
        self,
        lhs_dtype: MXFPDType = torch.float8_e4m3fn,
        rhs_dtype: MXFPDType = torch.float8_e4m3fn,
        *,
        lhs_weight: torch.Tensor | None = None,
        rhs_weight: torch.Tensor | None = None,
        weight_scaling_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
        activation_scaling_policy: str = "tosa_reference",
        output_dtype: torch.dtype | None = torch.float32,
    ) -> None:
        super().__init__()
        self.lhs_format = mxfp_dtype_to_str(lhs_dtype)
        self.rhs_format = mxfp_dtype_to_str(rhs_dtype)
        if activation_scaling_policy != "tosa_reference":
            raise ValueError("MXFP matmul requires TOSA-reference activation scaling")
        self.activation_scaling_policy = activation_scaling_policy
        if output_dtype is not None and output_dtype not in _SUPPORTED_OUTPUT_DTYPES:
            raise ValueError(f"Unsupported output_dtype: {output_dtype}")
        self.output_dtype = (
            lhs_weight.dtype
            if output_dtype is None
            and lhs_weight is not None
            and rhs_weight is not None
            else output_dtype
        )
        mode = weight_scaling_mode
        if not isinstance(mode, ScaleCalculationMode):
            raise ValueError("Invalid MXFP matmul weight scaling mode")

        def prepare(weight, dtype, transpose):
            if weight is None:
                return None, None
            if weight.ndim < 2 or weight.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(
                    "MXFP matmul weights must have rank >= 2 and FP32/BF16 dtype"
                )
            weight = weight.detach()
            if transpose:
                weight = weight.transpose(-2, -1)
            if weight.shape[-1] % 32:
                raise ValueError(
                    "MXFP matmul constant reduction dimension must be block aligned"
                )
            scales, payload = to_mx(
                weight.contiguous(), elem_dtype=dtype, block_size=32, scaling_mode=mode
            )
            return payload, scales

        lhs_payload, lhs_scale = prepare(lhs_weight, lhs_dtype, False)
        rhs_payload, rhs_scale = prepare(rhs_weight, rhs_dtype, True)
        self.register_buffer("lhs_payload", lhs_payload)
        self.register_buffer("lhs_scale", lhs_scale)
        self.register_buffer("rhs_payload", rhs_payload)
        self.register_buffer("rhs_scale", rhs_scale)

    def forward(
        self, lhs: torch.Tensor | None = None, rhs: torch.Tensor | None = None
    ) -> torch.Tensor:
        output_dtype = self.output_dtype
        if output_dtype is None:
            if lhs is not None:
                output_dtype = lhs.dtype
            elif rhs is not None:
                output_dtype = rhs.dtype
        if self.lhs_payload is not None:
            if lhs is not None:
                raise ValueError("Left operand is already stored as a constant")
            lhs = self.lhs_payload
        if self.rhs_payload is not None:
            if rhs is not None:
                raise ValueError("Right operand is already stored as a constant")
            rhs = self.rhs_payload
        if lhs is None or rhs is None:
            raise ValueError("MXFP matmul requires both operands")
        output = torch.ops.tosa_mxfp.matmul.default(
            lhs,
            rhs,
            lhs_format=self.lhs_format,
            rhs_format=self.rhs_format,
            lhs_scale=self.lhs_scale,
            rhs_scale=self.rhs_scale,
            activation_scaling_policy=self.activation_scaling_policy,
        )
        return output.to(dtype=output_dtype)


@experimental(
    "Matmul for MXFP quantization is experimental and may change without notice."
)
class Matmul(torch.nn.Module):
    """Apply floating-point matmul with optional stored operands.

    MXFP quantization of ``Matmul`` is experimental. The quantized module
    supports CPU eager execution and export. TOSA delegation is not yet
    supported.

    Unlike ``nn.Linear`` and ``nn.Conv2d``, ``torch.matmul`` is a function.
    Module-based quantization cannot select individual calls to it.
    Replace ``x @ y`` with a call to a ``Matmul`` submodule for each product
    you want to quantize. Other uses of ``@`` or ``torch.matmul`` stay unchanged.

    ``to_mxfp`` selects these submodules by default. When calling TorchAO's
    ``quantize_`` directly, select them with ``filter_fn``.

    Args:
        lhs_weight (torch.Tensor | None): Optional stored left operand.
        rhs_weight (torch.Tensor | None): Optional stored right operand.

    Example:
        >>> import torch
        >>> from executorch.backends.arm.ao_ext import Matmul, MXFPOpConfig, to_mxfp
        >>> class Product(torch.nn.Module):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.matmul = Matmul()
        ...
        ...     def forward(self, x, y):
        ...         return self.matmul(x, y)
        >>> model = Product()
        >>> to_mxfp(model, MXFPOpConfig())
        >>> model(torch.randn(2, 32), torch.randn(32, 8)).shape
        torch.Size([2, 8])

    """

    lhs_weight: torch.nn.Parameter | None
    rhs_weight: torch.nn.Parameter | None

    def __init__(
        self,
        *,
        lhs_weight: torch.Tensor | None = None,
        rhs_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        for name, weight in (("lhs_weight", lhs_weight), ("rhs_weight", rhs_weight)):
            if weight is not None and not isinstance(weight, torch.nn.Parameter):
                weight = torch.nn.Parameter(weight, requires_grad=weight.requires_grad)
            self.register_parameter(name, weight)

    def forward(
        self, lhs: torch.Tensor | None = None, rhs: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.lhs_weight is not None:
            if lhs is not None:
                raise ValueError("Left operand is already stored by this module")
            lhs = self.lhs_weight
        if self.rhs_weight is not None:
            if rhs is not None:
                raise ValueError("Right operand is already stored by this module")
            rhs = self.rhs_weight
        if lhs is None or rhs is None:
            raise ValueError("Matmul requires both operands")
        return torch.matmul(lhs, rhs)


def transform_matmul_to_mxfp(
    module: Matmul,
    config: MXFPOpConfig,
) -> MXFPMatmulOp:
    """Convert a floating-point matmul module to its MXFP source wrapper.

    Args:
        module (Matmul): Module with runtime or stored floating-point operands.
        config (MXFPOpConfig): Operand formats and scaling policies.

    Returns:
        MXFPMatmulOp: Wrapper with offline quantization of stored operands.

    """
    return MXFPMatmulOp(
        lhs_dtype=config.lhs_dtype or config.weight_dtype,
        rhs_dtype=config.rhs_dtype or config.weight_dtype,
        lhs_weight=module.lhs_weight,
        rhs_weight=module.rhs_weight,
        weight_scaling_mode=config.weight_scaling_mode,
        output_dtype=None,
    )

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from pathlib import Path
from typing import Callable, Optional, Protocol, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from executorch.backends.cadence.aot.utils import is_depthwise_conv
from executorch.backends.cadence.aot.weight_packing import unpack_rows
from executorch.exir.scalar_type import ScalarType
from torch.library import impl, Library

m = Library("cadence", "IMPL", "CompositeExplicitAutograd")
# Ops registered here decompose into their constituents when they are not
# preserved from decomposition.
m_decomposable = Library("cadence", "IMPL", "CompositeImplicitAutograd")

try:
    torch.ops.load_library("//executorch/kernels/quantized:custom_ops_generated_lib")
except (OSError, RuntimeError):

    custom_libs: list[Path] = list(
        Path(__file__)
        .parent.parent.parent.resolve()
        .glob("**/kernels/quantized/**/*custom_ops_generated_lib.*")
    )
    if custom_libs:
        torch.ops.load_library(str(custom_libs[0]))

# Registry to track all ops with reference implementations
_REGISTERED_REF_IMPLEMENTATIONS: set[str] = set()

T = TypeVar("T", bound=Callable[..., torch.Tensor | tuple[torch.Tensor, ...]])


class MyDecorator(Protocol):
    def __call__(self, __f: T) -> T: ...


# Custom impl wrapper that tracks registrations
def impl_tracked(lib: Library, op_name: str) -> MyDecorator:
    """Wrapper around impl that tracks registered ops."""
    _REGISTERED_REF_IMPLEMENTATIONS.add(op_name)
    return impl(lib, op_name)


def get_registered_ref_implementations() -> set[str]:
    """Get all ops that have reference implementations."""
    return _REGISTERED_REF_IMPLEMENTATIONS.copy()


qdtype_map: dict[ScalarType, torch.dtype] = {
    ScalarType.QINT8: torch.qint8,
    ScalarType.QUINT8: torch.quint8,
    ScalarType.QINT32: torch.qint32,
}


def quantize_per_tensor_common(
    input_tensor: torch.Tensor,
    scale: float,
    zero_point: int,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Quantizes a floating-point tensor to an integral tensor.

    Args:
        - input_tensor (Tensor): input tensor
        - scale (float): Quantization scale. Derived from the ratio
            between the min/max of the floating-point tensor and the
            min/max of the quantized range, and then inverted.
        - zero_point (int): The point which represents 0 in the quantized
            range. For example, consider the floating point range [-1., 2.] and
            quantized integer range [-7, 7]. In this case, 0 is 1/3 of way from
            -1. to 2. So, the point that represents 0 in the quantized range should
            be 1/3 of the way from [-7, 7]. This ends up being -2 in the integer space.
        - quant_min (int): The smallest value in the quantized domain. Unused since scale
            is already provided.
        - quant_max (int): The largest value in the quantized domain. Unused since scale
            is already provided.
        - dtype (torch.dtype): The type of the output tensor
    """
    supported_quant_types = [
        torch.int8,
        torch.int16,
        torch.int32,
        torch.uint8,
        torch.uint16,
    ]
    if dtype not in supported_quant_types:
        raise ValueError(
            f"Unsupported dtype to quantize to {dtype}. Supported dtypes must be one of {supported_quant_types}"
        )

    return torch.ops.quantized_decomposed.quantize_per_tensor(
        input_tensor,
        scale,
        zero_point,
        quant_min,
        quant_max,
        dtype,
    )


def quantize_per_tensor_variant(
    dtype: torch.dtype | None = None,
) -> Callable[[Callable[..., torch.Tensor]], Callable[..., torch.Tensor]]:
    """Create a quantize_per_tensor variant with type checking."""

    def decorator(_: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        def variant(
            input_tensor: torch.Tensor,
            scale: float,
            zero_point: int,
            quant_min: int,
            quant_max: int,
            out_dtype: torch.dtype,
        ) -> torch.Tensor:
            if dtype and out_dtype != dtype:
                raise ValueError(f"dtype must be {dtype}. Got {out_dtype}")

            return quantize_per_tensor_common(
                input_tensor,
                scale,
                zero_point,
                quant_min,
                quant_max,
                out_dtype,
            )

        return variant

    return decorator


@impl_tracked(m, "quantize_per_tensor")
@quantize_per_tensor_variant()
def quantize_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantize_per_tensor_asym8u")
@quantize_per_tensor_variant(torch.uint8)
def quantize_per_tensor_asym8u() -> torch.Tensor: ...


@impl_tracked(m, "quantize_per_tensor_asym8s")
@quantize_per_tensor_variant(torch.int8)
def quantize_per_tensor_asym8s() -> torch.Tensor: ...


@impl_tracked(m, "quantize_per_tensor_asym16u")
@quantize_per_tensor_variant(torch.uint16)
def quantize_per_tensor_asym16u() -> torch.Tensor: ...


@impl_tracked(m, "quantize_per_tensor_asym16s")
@quantize_per_tensor_variant(torch.int16)
def quantize_per_tensor_asym16s() -> torch.Tensor: ...


@impl_tracked(m, "quantize_per_tensor_asym32s")
@quantize_per_tensor_variant(torch.int32)
def quantize_per_tensor_asym32s() -> torch.Tensor: ...


def dequantize_per_tensor_common(
    input_tensor: torch.Tensor,
    scale: float,
    zero_point: int,
    quant_min: int,
    quant_max: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Dequantizes an integral tensor to a floating-point tensor.

    Args:
        - input (Tensor): input tensor
        - scale (float): Quantization scale. Derived from the ratio
            between the min/max of the floating-point tensor and the
            min/max of the quantized range.
        - zero_point (int): The point which represents 0 in the quantized
            range. For example, consider the floating point range [-1., 2.] and
            quantized integer range [-7, 7]. In this case, 0 is 1/3 of way from
            -1. to 2. So, the point that represents 0 in the quantized range should
            be 1/3 of the way from [-7, 7]. This ends up being -2 in the integer space.
        - quant_min (int): The smallest value in the quantized domain. Unused since scale
            is already provided.
        - quant_max (int): The largest value in the quantized domain. Unused since scale
            is already provided.
        - dtype (torch.dtype): The type of the input tensor.
    """
    supported_quant_types = [
        torch.int8,
        torch.int16,
        torch.int32,
        torch.uint8,
        torch.uint16,
    ]
    if input_tensor.dtype not in supported_quant_types:
        raise ValueError(f"Input dtype must be one of {supported_quant_types}")
    if input_tensor.dtype != dtype:
        raise ValueError("Input dtype must match dtype")

    return torch.ops.quantized_decomposed.dequantize_per_tensor(
        input_tensor, scale, zero_point, quant_min, quant_max, dtype
    )


def dequantize_per_tensor_variant(
    dtype: torch.dtype | None = None,
) -> Callable[[Callable[..., torch.Tensor]], Callable[..., torch.Tensor]]:
    """Create a dequantize_per_tensor variant with type checking."""

    def decorator(_: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        def variant(
            input_tensor: torch.Tensor,
            scale: float,
            zero_point: int,
            quant_min: int,
            quant_max: int,
            in_dtype: torch.dtype,
        ) -> torch.Tensor:
            if dtype and in_dtype != dtype:
                raise ValueError(f"dtype must be {dtype}. Got {in_dtype}")

            return dequantize_per_tensor_common(
                input_tensor,
                scale,
                zero_point,
                quant_min,
                quant_max,
                in_dtype,
            )

        return variant

    return decorator


@impl_tracked(m, "dequantize_per_tensor")
@dequantize_per_tensor_variant()
def dequantize_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "dequantize_per_tensor_asym8u")
@dequantize_per_tensor_variant(torch.uint8)
def dequantize_per_tensor_asym8u() -> torch.Tensor: ...


@impl_tracked(m, "dequantize_per_tensor_asym32s")
@dequantize_per_tensor_variant(torch.int32)
def dequantize_per_tensor_asym32s() -> torch.Tensor: ...


@impl_tracked(m, "dequantize_per_tensor_asym16u")
@dequantize_per_tensor_variant(torch.uint16)
def dequantize_per_tensor_asym16u() -> torch.Tensor: ...


@impl_tracked(m, "dequantize_per_tensor_asym8s")
@dequantize_per_tensor_variant(torch.int8)
def dequantize_per_tensor_asym8s() -> torch.Tensor: ...


@impl_tracked(m, "dequantize_per_tensor_asym16s")
@dequantize_per_tensor_variant(torch.int16)
def dequantize_per_tensor_asym16s() -> torch.Tensor: ...


@impl_tracked(m, "quantized_add.per_tensor")
def quantized_add_per_tensor(
    X: torch.Tensor,
    X_scale: float,
    X_zero_point: int,
    Y: torch.Tensor,
    Y_scale: float,
    Y_zero_point: int,
    out_scale: float,
    out_zero_point: int,
) -> torch.Tensor:
    """
    Sums up two quantized tensors and returns another quantized tensor. The intuition
    is that we want dequant(out) ~= dequant(X) + dequant(Y)

    If we do that math, we get
    out_scale(out - out_zero_point) = X_scale(X - X_zero_point) + Y_scale(Y - Y_zero_point)

    Rearranging, we get
    out = (X_scale(X - X_zero_point) + Y_scale(Y - Y_zero_point)) / out_scale + out_zero_point

    Args:
        - X: The first operand
        - X_scale: The ratio between the sizes of X's floating point and quantized
            ranges
        - X_zero_point: The quantized mapping of zero for X
        - Y: The second operand
        - Y_scale: The ratio between the sizes of Y's floating point and quantized
            ranges
        - Y_zero_point: The quantized mapping of zero for Y
        - out_scale: The ratio between the sizes of the output's floating point and
            quantized ranges
        - out_zero_point: The quantized mapping of zero for the output
    """
    supported_dtypes = [torch.int8, torch.int16, torch.uint8]
    if X.dtype != Y.dtype:
        raise ValueError("X and Y dtypes need to match")

    dtype = X.dtype
    if dtype not in supported_dtypes:
        raise ValueError(
            f"X and Y dtypes need to be in {supported_dtypes}. Got {dtype}"
        )

    qmin = torch.iinfo(dtype).min
    qmax = torch.iinfo(dtype).max

    dequant_X = dequantize_per_tensor(X, X_scale, X_zero_point, qmin, qmax, dtype)
    dequant_Y = dequantize_per_tensor(Y, Y_scale, Y_zero_point, qmin, qmax, dtype)

    # q_min/q_max are unused args
    return quantize_per_tensor(
        dequant_X + dequant_Y,
        out_scale,
        out_zero_point,
        qmin,
        qmax,
        dtype,
    )


@impl_tracked(m, "quantized_add")
def quantized_add(
    X: torch.Tensor,
    X_scale: torch.Tensor,
    X_zero_point: torch.Tensor,
    Y: torch.Tensor,
    Y_scale: torch.Tensor,
    Y_zero_point: torch.Tensor,
    out_scale: float,
    out_zero_point: int,
) -> torch.Tensor:
    return quantized_add_per_tensor(
        X,
        float(X_scale.item()),
        int(X_zero_point.item()),
        Y,
        float(Y_scale.item()),
        int(Y_zero_point.item()),
        out_scale,
        out_zero_point,
    )


@impl_tracked(m, "quantized_add_asym8sxasym8s_asym8s.per_tensor")
def quantized_add_asym8sxasym8s_asym8s_per_tensor(
    X: torch.Tensor,
    X_scale: float,
    X_zero_point: int,
    Y: torch.Tensor,
    Y_scale: float,
    Y_zero_point: int,
    out_scale: float,
    out_zero_point: int,
) -> torch.Tensor:
    if X.dtype != torch.int8:
        raise ValueError("X dtype must be torch.int8")
    if Y.dtype != torch.int8:
        raise ValueError("Y dtype must be torch.int8")

    return quantized_add_per_tensor(
        X, X_scale, X_zero_point, Y, Y_scale, Y_zero_point, out_scale, out_zero_point
    )


@impl_tracked(m, "quantized_add_asym8uxasym8u_asym8u.per_tensor")
def quantized_add_asym8uxasym8u_asym8u_per_tensor(
    X: torch.Tensor,
    X_scale: float,
    X_zero_point: int,
    Y: torch.Tensor,
    Y_scale: float,
    Y_zero_point: int,
    out_scale: float,
    out_zero_point: int,
) -> torch.Tensor:
    if X.dtype != torch.uint8:
        raise ValueError("X dtype must be torch.uint8")
    if Y.dtype != torch.uint8:
        raise ValueError("Y dtype must be torch.uint8")

    return quantized_add_per_tensor(
        X, X_scale, X_zero_point, Y, Y_scale, Y_zero_point, out_scale, out_zero_point
    )


@impl_tracked(m, "quantized_mul.per_tensor")
def quantized_mul_per_tensor(
    X: torch.Tensor,
    X_scale: float,
    X_zero_point: int,
    Y: torch.Tensor,
    Y_scale: float,
    Y_zero_point: int,
    out_scale: float,
    out_zero_point: int,
) -> torch.Tensor:
    """
    Multiplies two quantized tensors and returns another quantized tensor. The intuition
    is that we want dequant(out) ~= dequant(X) * dequant(Y)

    If we do that math, we get
    out_scale(out - out_zero_point) = X_scale(X - X_zero_point) * Y_scale(Y - Y_zero_point)

    Rearranging, we get
    out = (X_scale(X - X_zero_point) * Y_scale(Y - Y_zero_point)) / out_scale + out_zero_point

    Args:
        - X: The first operand
        - X_scale: The ratio between the sizes of X's floating point and quantized
            ranges
        - X_zero_point: The quantized mapping of zero for X
        - Y: The second operand
        - Y_scale: The ratio between the sizes of Y's floating point and quantized
            ranges
        - Y_zero_point: The quantized mapping of zero for Y
        - out_scale: The ratio between the sizes of the output's floating point and
            quantized ranges
        - out_zero_point: The quantized mapping of zero for the output
    """
    supported_dtypes = [torch.int8, torch.int16, torch.uint8]
    if X.dtype != Y.dtype:
        raise ValueError("X and Y dtypes need to match")

    dtype = X.dtype
    if dtype not in supported_dtypes:
        raise ValueError(
            f"X and Y dtypes need to be in {supported_dtypes}. Got {dtype}"
        )

    qmin = torch.iinfo(dtype).min
    qmax = torch.iinfo(dtype).max

    dequant_X = dequantize_per_tensor(X, X_scale, X_zero_point, qmin, qmax, dtype)
    dequant_Y = dequantize_per_tensor(Y, Y_scale, Y_zero_point, qmin, qmax, dtype)

    return quantize_per_tensor(
        dequant_X * dequant_Y,
        out_scale,
        out_zero_point,
        qmin,
        qmax,
        dtype,
    )


def quantized_linear_common(
    src: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    in_zero_point: int,
    weight_zero_point: torch.Tensor | int | None,
    out_multiplier: int | torch.Tensor,
    out_shift: int | torch.Tensor,
    out_zero_point: int,
) -> torch.Tensor:
    """
    Quantized linear (transposed matmul) operation.

    Args:
        - src (Tensor): The activations tensor
        - weight (Tensor): The weight tensor
        - bias (Tensor): The bias tensor
        - in_zero_point (int): The quantized mapping of zero for the input
        - weight_zero_point (Tensor): The quantized mapping of zero for the weight
        - out_multiplier (int | Tensor): The multiplier used to scale the output.
            A 1-D tensor of length out_dim selects per-channel requantization.
        - out_shift (int | Tensor): The shift used to scale the output
        - out_zero_point (int): The quantized mapping of zero for the output
        - offset (Tensor): Unused
    """
    N, K = weight.shape

    leading_dims = src.shape[:-1]
    src = src.view(-1, K)

    dtype = src.dtype
    supported_dtypes = [torch.int8, torch.uint8, torch.int16, torch.int32]
    if dtype not in supported_dtypes:
        raise ValueError(
            f"Unsupported dtype to quantize to {dtype}. Supported dtypes must be one of {supported_dtypes}"
        )

    per_channel = isinstance(out_multiplier, torch.Tensor) and (
        out_multiplier.numel() > 1
    )

    # Absent means a symmetric weight, whose zero point is zero by definition;
    # the AoT side omits the argument rather than emitting a constant of zeros.
    if weight_zero_point is None:
        weight_zero_point = 0

    if (
        per_channel
        and isinstance(weight_zero_point, torch.Tensor)
        and weight_zero_point.numel() == N
    ):
        # per-channel zero point indexes output channels, i.e. weight rows.
        # Only reshape under per-channel requant: elsewhere a multi-element
        # zero point is expected to broadcast along the input axis.
        weight_zero_point = weight_zero_point.reshape(N, 1)

    out = torch.nn.functional.linear(
        src.float() - in_zero_point,
        weight.float() - weight_zero_point,
        bias.float(),
    )

    if not per_channel:
        _multiplier = (
            int(out_multiplier.flatten()[0].item())
            if isinstance(out_multiplier, torch.Tensor)
            else out_multiplier
        )
        _shift = (
            int(out_shift.flatten()[0].item())
            if isinstance(out_shift, torch.Tensor)
            else out_shift
        )
        out_scale = 1.0 / (_multiplier * (1 / (1 << 31)) * (2**_shift))
        return quantize_per_tensor(
            out,
            out_scale,
            out_zero_point,
            torch.iinfo(dtype).min,
            torch.iinfo(dtype).max,
            dtype,
        ).reshape(*leading_dims, N)

    # Per-channel: one requant scale per output channel. Mirrors the generic
    # kernel, which reconstructs a float scale from (multiplier, shift) per
    # channel rather than doing integer fixed-point requantization.
    assert isinstance(out_shift, torch.Tensor)
    if out_multiplier.numel() != N or out_shift.numel() != N:
        raise ValueError(
            f"per-channel out_multiplier/out_shift must have {N} elements, got "
            f"{out_multiplier.numel()}/{out_shift.numel()}"
        )
    requant_scale = (
        out_multiplier.to(torch.float64).flatten()
        * (1 / (1 << 31))
        * torch.pow(2.0, out_shift.to(torch.float64).flatten())
    )
    quantized = torch.round(out.to(torch.float64) * requant_scale) + out_zero_point
    return (
        quantized.clamp(torch.iinfo(dtype).min, torch.iinfo(dtype).max)
        .to(dtype)
        .reshape(*leading_dims, N)
    )


def quantized_linear_variant(
    per_tensor: bool,
    fully_connected: bool,
    src_dtype: torch.dtype | None = None,
    weight_dtype: torch.dtype | None = None,
) -> Callable[[Callable[..., torch.Tensor]], Callable[..., torch.Tensor]]:

    def decorator(_: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        def variant(
            src: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor,
            in_zero_point: int,
            weight_zero_point: torch.Tensor | int | None,
            out_multiplier: torch.Tensor | int,
            out_shift: torch.Tensor | int,
            out_zero_point: int,
            offset: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if fully_connected and src.shape[0] != 1:
                raise ValueError(
                    "Fully connected quantized linear only supports batch size of 1"
                )
            if src_dtype and src.dtype != src_dtype:
                raise ValueError(
                    f"src dtype must be {src_dtype}. Got {src.dtype} instead"
                )
            if weight_dtype and weight.dtype != weight_dtype:
                raise ValueError(
                    f"weight dtype must be {weight_dtype}. Got {weight.dtype} instead"
                )
            if bias.dtype != torch.int32:
                raise ValueError(
                    f"bias dtype must be torch.int32. Got {bias.dtype} instead"
                )

            if per_tensor:
                assert isinstance(weight_zero_point, int)
                assert isinstance(out_multiplier, int)
                assert isinstance(out_shift, int)
                _out_shift = out_shift
                _out_multiplier = out_multiplier
            else:
                assert isinstance(out_shift, torch.Tensor)
                assert isinstance(out_multiplier, torch.Tensor)
                if out_shift.dtype != torch.int32:
                    raise ValueError(
                        f"out_shift must be an int32. Got {out_shift.dtype} instead"
                    )
                if out_shift.numel() != out_multiplier.numel():
                    raise ValueError(
                        "out_shift and out_multiplier must have the same length, got "
                        f"{out_shift.numel()} and {out_multiplier.numel()}"
                    )
                if out_multiplier.numel() == 1:
                    _out_shift = int(out_shift.item())
                    _out_multiplier = int(out_multiplier[0].item())
                else:
                    # per-channel: pass the vectors through
                    _out_shift = out_shift
                    _out_multiplier = out_multiplier

            return quantized_linear_common(
                src,
                weight,
                bias,
                in_zero_point,
                weight_zero_point,
                _out_multiplier,
                _out_shift,
                out_zero_point,
            )

        return variant

    return decorator


@impl_tracked(m, "quantized_linear")
@quantized_linear_variant(False, False)
def quantized_linear() -> torch.Tensor: ...


@impl_tracked(m, "quantized_linear.per_tensor")
@quantized_linear_variant(True, False)
def quantized_linear_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_linear_asym8sxasym8s_asym8s.per_tensor")
@quantized_linear_variant(True, False, torch.int8, torch.int8)
def quantized_linear_asym8sxasym8s_asym8s_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_linear_asym8uxasym8u_asym8u.per_tensor")
@quantized_linear_variant(True, False, torch.uint8, torch.uint8)
def quantized_linear_asym8uxasym8u_asym8u_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_fully_connected")
@quantized_linear_variant(False, True)
def quantized_fully_connected() -> torch.Tensor: ...


@impl_tracked(m, "quantized_fully_connected.per_tensor")
@quantized_linear_variant(True, True)
def quantized_fully_connected_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_fully_connected_asym8sxasym8s_asym8s.per_tensor")
@quantized_linear_variant(True, True, torch.int8, torch.int8)
def quantized_fully_connected_asym8sxasym8s_asym8s_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_fully_connected_asym8uxasym8u_asym8u.per_tensor")
@quantized_linear_variant(True, True, torch.uint8, torch.uint8)
def quantized_fully_connected_asym8uxasym8u_asym8u_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_fully_connected_packed")
def quantized_fully_connected_packed(
    src: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    in_dim: int,
    weight_bits: int,
    in_zero_point: int,
    weight_zero_point: Optional[torch.Tensor],
    out_multiplier: torch.Tensor,
    out_shift: torch.Tensor,
    out_zero_point: int,
    offset: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sub-byte weights: unpack, then reuse the ordinary quantized path.

    Keeping the arithmetic in `quantized_linear_common` means packing cannot
    drift from the unpacked operator, which is exactly what the tests assert.
    """
    return quantized_linear_common(
        src,
        unpack_rows(weight, in_dim, weight_bits),
        bias,
        in_zero_point,
        weight_zero_point,
        out_multiplier,
        out_shift,
        out_zero_point,
    )


@impl_tracked(m, "fully_connected")
def fully_connected(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return F.linear(input_tensor, weight, bias)


@impl_tracked(m, "quantized_matmul")
def quantized_matmul(
    X: torch.Tensor,
    X_zero_point: int,
    Y: torch.Tensor,
    Y_zero_point: int,
    bias: torch.Tensor | None,
    out_multiplier: int,
    out_shift: int,
    out_zero_point: int,
    transposed: bool = False,
) -> torch.Tensor:
    """
    Quantized matmul operation.

    Args:
        - X (Tensor): The activations tensor
        - X_zero_point (int): The quantized mapping of zero for the input
        - Y (Tensor): The weight tensor
        - Y_zero_point (int): The quantized mapping of zero for the weight
        - bias (Tensor): The bias tensor
        - out_multiplier (int): The multiplier used to scale the output
        - out_shift (int): The shift used to scale the output
        - out_zero_point (int): The quantized mapping of zero for the output
        - transposed (bool): Whether Y is transposed.
    """
    if bias is not None and not torch.all(bias == 0):
        raise ValueError("bias must be None or all zeros since unused in out variant")

    if transposed:
        Y = Y.transpose(-1, -2)

    out_scale = 1.0 / (out_multiplier * (1 / (1 << 31)) * (2**out_shift))

    out = torch.matmul(
        X.float() - X_zero_point,
        Y.float() - Y_zero_point,
    )
    return quantize_per_tensor(
        out,
        out_scale,
        out_zero_point,
        torch.iinfo(X.dtype).min,
        torch.iinfo(X.dtype).max,
        X.dtype,
    )


@impl_tracked(m, "quantized_matmul_asym8sxasym8s_asym8s")
def quantized_matmul_asym8sxasym8s_asym8s(
    X: torch.Tensor,
    X_zero_point: int,
    Y: torch.Tensor,
    Y_zero_point: int,
    bias: torch.Tensor | None,
    out_multiplier: int,
    out_shift: int,
    out_zero_point: int,
    transposed: bool = False,
) -> torch.Tensor:
    if X.dtype != torch.int8:
        raise ValueError("X dtype must be torch.int8")
    if Y.dtype != torch.int8:
        raise ValueError("Y dtype must be torch.int8")

    return quantized_matmul(
        X,
        X_zero_point,
        Y,
        Y_zero_point,
        bias,
        out_multiplier,
        out_shift,
        out_zero_point,
        transposed,
    )


@impl_tracked(m, "quantized_matmul_asym8uxasym8u_asym8u")
def quantized_matmul_asym8uxasym8u_asym8u(
    X: torch.Tensor,
    X_zero_point: int,
    Y: torch.Tensor,
    Y_zero_point: int,
    bias: torch.Tensor | None,
    out_multiplier: int,
    out_shift: int,
    out_zero_point: int,
    transposed: bool = False,
) -> torch.Tensor:
    if X.dtype != torch.uint8:
        raise ValueError("X dtype must be torch.uint8")
    if Y.dtype != torch.uint8:
        raise ValueError("Y dtype must be torch.uint8")

    return quantized_matmul(
        X,
        X_zero_point,
        Y,
        Y_zero_point,
        bias,
        out_multiplier,
        out_shift,
        out_zero_point,
        transposed,
    )


@impl_tracked(m, "quantized_layer_norm.per_tensor")
def quantized_layer_norm_per_tensor(
    input_tensor: torch.Tensor,
    X_scale: float,
    X_zero_point: int,
    normalized_shape: list[int],
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    output_scale: float,
    output_zero_point: int,
) -> torch.Tensor:
    """
    Quantized layer norm operation.

    Args:
        - input_tensor (Tensor): The activations tensor
        - X_scale (float): The scale of the input
        - X_zero_point (int): The zero point of the input
        - normalized_shape (int): The shape of the input
        - weight (Tensor): The weight tensor
        - bias (Tensor): The bias tensor
        - eps (float): The epsilon value
        - output_scale (float): The scale of the output
        - output_zero_point (int): The zero point of the output
    """
    supported_dtypes = [torch.int8, torch.uint8, torch.int16]
    if input_tensor.dtype not in supported_dtypes:
        raise ValueError(
            f"Input dtype must be one of {supported_dtypes}. Got {input_tensor.dtype}"
        )

    quant_min = torch.iinfo(input_tensor.dtype).min
    quant_max = torch.iinfo(input_tensor.dtype).max
    float_input_tensor = dequantize_per_tensor(
        input_tensor,
        X_scale,
        X_zero_point,
        quant_min,
        quant_max,
        input_tensor.dtype,
    )
    assert isinstance(float_input_tensor, torch.Tensor)
    out = torch.nn.functional.layer_norm(
        float_input_tensor, normalized_shape, weight, bias, eps=eps
    )

    return quantize_per_tensor(
        out,
        output_scale,
        output_zero_point,
        quant_min,
        quant_max,
        input_tensor.dtype,
    )


@impl_tracked(m, "quantized_layer_norm")
def quantized_layer_norm(
    input_tensor: torch.Tensor,
    X_scale: torch.Tensor,
    X_zero_point: torch.Tensor,
    normalized_shape: list[int],
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    output_scale: float,
    output_zero_point: int,
) -> torch.Tensor:
    return quantized_layer_norm_per_tensor(
        input_tensor,
        float(X_scale.item()),
        int(X_zero_point.item()),
        normalized_shape,
        weight,
        bias,
        eps,
        output_scale,
        output_zero_point,
    )


def _broadcast_over_channels(
    value: float | int | torch.Tensor,
    ndim: int,
    channel_dim: int,
    out_channels: int,
) -> float | int | torch.Tensor:
    """Shape a scalar or per-output-channel qparam for broadcasting."""
    if not isinstance(value, torch.Tensor):
        return value
    if value.numel() == 1:
        return value.reshape(())
    if value.numel() != out_channels:
        raise ValueError(
            f"per-channel qparam has {value.numel()} entries, "
            f"expected 1 or {out_channels}"
        )
    shape = [1] * ndim
    shape[channel_dim] = -1
    return value.reshape(shape)


def quantized_conv_common(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int, ...],
    padding: tuple[int, ...],
    dilation: tuple[int, ...],
    groups: int,
    in_zero_point: int,
    weight_zero_point: int | torch.Tensor | None,
    bias_scale: float | torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: int | torch.Tensor,
    out_shift: int | torch.Tensor,
) -> torch.Tensor:
    """
    Quantized convolution operation.

    Args:
        - input_tensor (Tensor): The activations tensor
        - weight (Tensor): The weight tensor
        - bias (Tensor): The bias tensor
        - stride (Tuple[int]): The stride of the convolution
        - padding (Tuple[int]): The padding of the convolution
        - dilation (Tuple[int]): The dilation of the convolution
        - groups (int): The number of groups
        - in_zero_point (int): The quantized mapping of zero for the input
        - weight_zero_point (int | Tensor): The quantized mapping of zero for the
          weight, either a scalar or one entry per output channel
        - bias_scale (float | Tensor): The quantized bias scale, either a scalar
          or one entry per output channel
        - output_scale (float): The scale of the output
        - output_zero_point (int): The zero point of the output
        - out_multiplier (int | Tensor): Unused
        - out_shift (int | Tensor): Unused
    """
    out_channels = weight.shape[0]
    # Absent means a symmetric weight, whose zero point is zero by definition;
    # the AoT side omits the argument rather than emitting a constant of zeros.
    wzp = _broadcast_over_channels(
        0 if weight_zero_point is None else weight_zero_point,
        weight.dim(),
        0,
        out_channels,
    )

    if len(input_tensor.shape) == 3:
        acc = torch.nn.functional.conv1d(
            input_tensor.float() - in_zero_point,
            weight.float() - wzp,
            bias.float(),
            stride[-1],
            padding[-1],
            dilation[-1],
            groups,
        )

    elif len(input_tensor.shape) == 4:
        acc = torch.nn.functional.conv2d(
            input_tensor.float() - in_zero_point,
            weight.float() - wzp,
            bias.float(),
            stride,
            padding,
            dilation,
            groups,
        )
    else:
        raise ValueError("Input tensor must be 3D or 4D")

    # conv accumulates in the integer domain (scale = in_scale * weight_scale =
    # bias_scale) with the integer bias added pre-scale; dequantize the whole
    # accumulation by bias_scale to get the floating-point result.
    float_out = acc * _broadcast_over_channels(bias_scale, acc.dim(), 1, out_channels)

    return quantize_per_tensor(
        float_out,
        output_scale,
        output_zero_point,
        torch.iinfo(input_tensor.dtype).min,
        torch.iinfo(input_tensor.dtype).max,
        input_tensor.dtype,
    )


@impl_tracked(m, "quantized_conv2d_nchw.per_tensor")
def quantized_conv2d_nchw_per_tensor(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: int | torch.Tensor | None,
    bias_scale: float | torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: int | torch.Tensor,
    out_shift: int | torch.Tensor,
) -> torch.Tensor:
    """
    Quantized convolution operation.

    Args:
        - input_tensor (Tensor): The activations tensor
        - weight (Tensor): The weight tensor
        - bias (Tensor): The bias tensor
        - stride (Tuple[int]): The stride of the convolution
        - padding (Tuple[int]): The padding of the convolution
        - dilation (Tuple[int]): The dilation of the convolution
        - groups (int): The number of groups
        - in_zero_point (int): The quantized mapping of zero for the input
        - weight_zero_point (int): The quantized mapping of zero for the weight
        - bias_scale (float): The quantized bias scale
        - output_scale (float): The scale of the output
        - output_zero_point (int): The zero point of the output
        - out_multiplier (int): Unused
        - out_shift (int): Unused
    """
    if not input_tensor.is_contiguous(memory_format=torch.contiguous_format):
        raise ValueError("Input tensor must be in NCHW format")
    return quantized_conv_common(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


@impl_tracked(m, "quantized_conv1d_ncl.per_tensor")
def quantized_conv1d_ncl_per_tensor(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int],
    padding: tuple[int],
    dilation: tuple[int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: int | torch.Tensor | None,
    bias_scale: float | torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: int | torch.Tensor,
    out_shift: int | torch.Tensor,
) -> torch.Tensor:
    """
    Quantized 1D convolution operation in NCL (channels-first) format.

    Args:
        - input_tensor (Tensor): The activations tensor in [N, C, L] format
        - weight (Tensor): The weight tensor in [OC, IC/groups, K] format
        - bias (Tensor): The bias tensor
        - stride (Tuple[int]): The stride of the convolution
        - padding (Tuple[int]): The padding of the convolution
        - dilation (Tuple[int]): The dilation of the convolution
        - groups (int): The number of groups
        - in_zero_point (int): The quantized mapping of zero for the input
        - weight_zero_point (int): The quantized mapping of zero for the weight
        - bias_scale (float): The quantized bias scale
        - output_scale (float): The scale of the output
        - output_zero_point (int): The zero point of the output
        - out_multiplier (int): Unused
        - out_shift (int): Unused
    """
    if not input_tensor.is_contiguous(memory_format=torch.contiguous_format):
        raise ValueError("Input tensor must be in NCL format")
    return quantized_conv_common(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


@impl_tracked(m, "quantized_conv1d_ncl")
def quantized_conv1d_ncl(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int],
    padding: tuple[int],
    dilation: tuple[int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: torch.Tensor,
    bias_scale: torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: torch.Tensor,
    out_shift: torch.Tensor,
) -> torch.Tensor:
    return quantized_conv1d_ncl_per_tensor(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


@impl_tracked(m, "quantized_conv1d_nlc.per_tensor")
def quantized_conv1d_nlc_per_tensor(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int],
    padding: tuple[int],
    dilation: tuple[int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: int | torch.Tensor | None,
    bias_scale: float | torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: int | torch.Tensor,
    out_shift: int | torch.Tensor,
) -> torch.Tensor:
    """
    Quantized 1D convolution operation in NLC (channels-last) format.

    Args:
        - input_tensor (Tensor): The activations tensor in [N, L, C] format
        - weight (Tensor): The weight tensor in [OC, K, IC/groups] format
        - bias (Tensor): The bias tensor
        - stride (Tuple[int]): The stride of the convolution
        - padding (Tuple[int]): The padding of the convolution
        - dilation (Tuple[int]): The dilation of the convolution
        - groups (int): The number of groups
        - in_zero_point (int): The quantized mapping of zero for the input
        - weight_zero_point (int): The quantized mapping of zero for the weight
        - bias_scale (float): The quantized bias scale
        - output_scale (float): The scale of the output
        - output_zero_point (int): The zero point of the output
        - out_multiplier (int): Unused
        - out_shift (int): Unused
    """
    # Convert NLC to NCL for processing
    input_ncl = input_tensor.permute(0, 2, 1).contiguous()
    # Convert weight from [OC, K, IC/groups] to [OC, IC/groups, K]
    weight_ncl = weight.permute(0, 2, 1).contiguous()

    result_ncl = quantized_conv_common(
        input_ncl,
        weight_ncl,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )

    # Convert result back to NLC format
    return result_ncl.permute(0, 2, 1).contiguous()


@impl_tracked(m, "quantized_conv1d_nlc")
def quantized_conv1d_nlc(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int],
    padding: tuple[int],
    dilation: tuple[int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: torch.Tensor,
    bias_scale: torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: torch.Tensor,
    out_shift: torch.Tensor,
) -> torch.Tensor:
    return quantized_conv1d_nlc_per_tensor(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


@impl_tracked(m, "quantized_depthwise_conv1d_ncl.per_tensor")
def quantized_depthwise_conv1d_ncl_per_tensor(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int],
    padding: tuple[int],
    dilation: tuple[int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: int | torch.Tensor | None,
    bias_scale: float | torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: int | torch.Tensor,
    out_shift: int | torch.Tensor,
) -> torch.Tensor:
    """
    Quantized depthwise 1D convolution in NCL (channels-first) format.

    This op only handles depthwise convolutions (groups == in_channels, groups > 1).
    Regular convolutions must use quantized_conv1d_ncl instead.

    Args:
        - input_tensor (Tensor): [N, C, L] format
        - weight (Tensor): [OC, 1, K] format (IC/groups == 1 for depthwise)
        - bias (Tensor): [OC]
        - stride, padding, dilation, groups: convolution parameters
        - in_zero_point, weight_zero_point, bias_scale: quantization params
        - output_scale, output_zero_point: output quantization params
        - out_multiplier, out_shift: unused
    """
    assert is_depthwise_conv(
        groups, input_tensor.shape[1]
    ), f"quantized_depthwise_conv1d_ncl requires depthwise conv (groups == in_channels), got groups={groups}, in_channels={input_tensor.shape[1]}"

    return quantized_conv_common(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


@impl_tracked(m, "quantized_depthwise_conv1d_nlc.per_tensor")
def quantized_depthwise_conv1d_nlc_per_tensor(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int],
    padding: tuple[int],
    dilation: tuple[int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: int | torch.Tensor | None,
    bias_scale: float | torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: int | torch.Tensor,
    out_shift: int | torch.Tensor,
) -> torch.Tensor:
    """
    Quantized depthwise 1D convolution in NLC (channels-last) format.

    This op only handles depthwise convolutions (groups == in_channels, groups > 1).
    Regular convolutions must use quantized_conv1d_nlc instead.

    Args:
        - input_tensor (Tensor): [N, L, C] format
        - weight (Tensor): [OC, K, 1] format (IC/groups == 1 for depthwise)
        - bias (Tensor): [OC]
        - stride, padding, dilation, groups: convolution parameters
        - in_zero_point, weight_zero_point, bias_scale: quantization params
        - output_scale, output_zero_point: output quantization params
        - out_multiplier, out_shift: unused
    """
    assert is_depthwise_conv(
        groups, input_tensor.shape[-1]
    ), f"quantized_depthwise_conv1d_nlc requires depthwise conv (groups == in_channels), got groups={groups}, in_channels={input_tensor.shape[-1]}"

    # Convert NLC to NCL for processing
    input_ncl = input_tensor.permute(0, 2, 1).contiguous()
    # Convert weight from [OC, K, IC/groups] to [OC, IC/groups, K]
    weight_ncl = weight.permute(0, 2, 1).contiguous()

    result_ncl = quantized_conv_common(
        input_ncl,
        weight_ncl,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )

    # Convert result back to NLC format
    return result_ncl.permute(0, 2, 1).contiguous()


@impl_tracked(m, "quantized_depthwise_conv1d_ncl")
def quantized_depthwise_conv1d_ncl(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int],
    padding: tuple[int],
    dilation: tuple[int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: torch.Tensor,
    bias_scale: torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: torch.Tensor,
    out_shift: torch.Tensor,
) -> torch.Tensor:
    return quantized_depthwise_conv1d_ncl_per_tensor(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


@impl_tracked(m, "quantized_depthwise_conv1d_nlc")
def quantized_depthwise_conv1d_nlc(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int],
    padding: tuple[int],
    dilation: tuple[int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: torch.Tensor,
    bias_scale: torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: torch.Tensor,
    out_shift: torch.Tensor,
) -> torch.Tensor:
    return quantized_depthwise_conv1d_nlc_per_tensor(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


@impl_tracked(m, "quantized_conv2d_nchw")
def quantized_conv2d_nchw(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: torch.Tensor,
    bias_scale: torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: torch.Tensor,
    out_shift: torch.Tensor,
) -> torch.Tensor:
    return quantized_conv2d_nchw_per_tensor(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


@impl_tracked(m, "quantized_w8a32_conv")
def quantized_w8a32_conv(
    src: torch.Tensor,
    weight: torch.Tensor,
    w_scale: float,
    bias: torch.Tensor,
    b_scale: float,
) -> torch.Tensor:

    if len(weight.shape) != 3:
        raise ValueError("Weight tensor must be 3D")

    kernel_size, out_channels, in_channels = weight.shape
    if kernel_size != 3:
        raise ValueError("Kernel size must be 3")
    if (out_channels % 4) != 0:
        raise ValueError("Out channels must be a multiple of 4")
    if (in_channels % 4) != 0:
        raise ValueError("In channels must be a multiple of 4")

    assert weight.dtype == torch.int8
    assert bias.dtype == torch.int8

    # To make compliant with torch (LCN -> NCL format)
    weight = weight.permute(1, 2, 0).contiguous()

    # channels last to channels first
    src = src.permute(0, 2, 1).contiguous()

    dequant_weight = weight.float() * w_scale

    # Dequantize bias using scale
    dequant_bias = bias.float() * b_scale

    # Perform 1D convolution
    # src: [batch, in_channel, in_length]
    # weight: [out_ch, in_ch, kernel_dim]
    # bias: [out_ch]
    output = torch.nn.functional.conv1d(
        src.float(),
        dequant_weight,
        dequant_bias,
    )

    return output


@impl_tracked(m, "quantized_w8a32_conv2d")
def quantized_w8a32_conv2d(
    src: torch.Tensor,
    weight: torch.Tensor,
    w_scale: float,
    bias: torch.Tensor,
    b_scale: float,
    stride_w: int,
) -> torch.Tensor:
    assert weight.dtype == torch.int8
    assert bias.dtype == torch.int8
    assert src.dtype == torch.float32
    # src: [N, H=1, W, C] (NHWC format)
    # weight: [OC, H=1, K, IC] (OHWI format)
    assert len(src.shape) == 4
    assert len(weight.shape) == 4
    out_channels = weight.shape[0]
    in_channels = weight.shape[3]
    assert (out_channels % 4) == 0, "out_channels must be multiple of 4 for SIMD"
    assert (in_channels % 4) == 0, "in_channels must be multiple of 4 for SIMD"
    dequant_weight = weight.float() * w_scale
    dequant_bias = bias.float() * b_scale
    # Squeeze H dim: [N, 1, W, C] -> [N, W, C], then permute to NCL: [N, C, W]
    src_ncl = src.squeeze(1).permute(0, 2, 1)
    # Squeeze H dim: [OC, 1, K, IC] -> [OC, K, IC], then permute to OIK: [OC, IC, K]
    weight_oik = dequant_weight.squeeze(1).permute(0, 2, 1)
    output = F.conv1d(
        src_ncl,
        weight_oik,
        bias=dequant_bias,
        stride=stride_w,
        padding=0,
        dilation=1,
        groups=1,
    )
    # output is [N, OC, out_W] in NCL format
    # Permute to NWC: [N, out_W, OC], then unsqueeze H dim: [N, 1, out_W, OC]
    return output.permute(0, 2, 1).unsqueeze(1)


@impl_tracked(m, "quantized_w8a32_linear")
def quantized_w8a32_linear(
    src: torch.Tensor,
    weight: torch.Tensor,
    w_scale: float,
    bias: torch.Tensor,
    b_scale: float,
) -> torch.Tensor:
    # src comes in shape [leading_dims, in_dim]
    # weight comes in shape [in_dim, out_dim]
    # output comes in empty with shape [leading_dims, out_dim]
    assert weight.dtype == torch.int8
    assert bias.dtype == torch.int8
    if len(src.shape) >= 2:
        assert src.shape[-2] == 1, "Only supporting vector-matrix multiplication"

    # need to transpose to make compliant with torch linear (in, out -> out, in)
    weight = weight.transpose(1, 0).contiguous()
    dequant_weight = weight.float() * w_scale
    dequant_bias = bias.float() * b_scale

    output = torch.nn.functional.linear(
        src.float(),
        dequant_weight,
        dequant_bias,
    )

    return output


@impl_tracked(m, "quantized_w8a32_gru")
def quantized_w8a32_gru(
    inputs: torch.Tensor,
    hidden: torch.Tensor,
    weights_inputs: torch.Tensor,
    w_i_scale: float,
    weights_hidden: torch.Tensor,
    w_h_scale: float,
    bias_inputs: torch.Tensor,
    b_scale: float,
    bias_hidden: torch.Tensor,
) -> torch.Tensor:
    assert weights_inputs.dtype == torch.int8
    assert weights_hidden.dtype == torch.int8
    assert bias_inputs.dtype == torch.int8
    assert bias_hidden.dtype == torch.int8
    assert inputs.dtype == torch.float32
    assert hidden.dtype == torch.float32

    # Hidden state can be 1D, 2D (1, hidden_dim), or 3D (1, 1, hidden_dim).
    # All leading dimensions must be 1.
    for d in range(len(hidden.shape) - 1):
        if hidden.shape[d] != 1:
            raise ValueError(
                f"Leading dimension {d} of hidden state must be 1, got {hidden.shape[d]}"
            )

    original_hidden_shape = hidden.shape
    hidden = hidden.view(-1)

    hidden_dim = hidden.shape[0]
    if (hidden_dim % 4) != 0:
        raise ValueError(
            "Hidden dimension must be a multiple of 4 for HiFi SIMD operations"
        )

    dequant_weights_inputs = weights_inputs.float() * w_i_scale
    dequant_weights_hidden = weights_hidden.float() * w_h_scale

    dequant_bias_inputs = bias_inputs.float() * b_scale
    dequant_bias_hidden = bias_hidden.float() * b_scale

    gi = F.linear(inputs, dequant_weights_inputs, dequant_bias_inputs)
    gh = F.linear(hidden, dequant_weights_hidden, dequant_bias_hidden)

    i_r, i_z, i_n = gi.chunk(3, -1)
    h_r, h_z, h_n = gh.chunk(3, -1)

    reset_gate = torch.sigmoid(i_r + h_r)
    update_gate = torch.sigmoid(i_z + h_z)
    new_gate = torch.tanh(i_n + reset_gate * h_n)

    new_hidden = (1 - update_gate) * new_gate + update_gate * hidden

    if new_hidden.shape[0] != 1:
        raise ValueError("Leading dimension of hidden state must be 1")

    assert new_hidden.shape == original_hidden_shape

    batch_size = inputs.shape[0]
    hidden_dim = hidden.shape[-1]
    if inputs.dim() == 3:
        # [batch, seq_len, input] with one step: [2, batch, 1, hidden], as the
        # fake kernel and the HiFi kernel produce. Batch > 1 is rejected
        # above (the hidden state has one row).
        step = new_hidden.reshape(batch_size, 1, hidden_dim)
        return torch.stack([step, step], dim=0)

    input_dim = inputs.shape[1]
    new_hidden_expanded = new_hidden.unsqueeze(1).expand(
        batch_size, input_dim, hidden_dim
    )
    return torch.stack([new_hidden_expanded, new_hidden_expanded], dim=0)


@impl_tracked(m, "quantized_w8a32_transpose_conv2d")
def quantized_w8a32_transpose_conv2d(
    input: torch.Tensor,
    weight: torch.Tensor,
    w_scale: float,
    bias: torch.Tensor,
    b_scale: float,
    stride_w: int,
) -> torch.Tensor:
    # input: [N, H=1, W, IC] (NHWC format)
    # weight: [OC, kH=1, kW, IC] (OHWI format)
    # output: [N, H=1, W_out, OC] (NHWC format)
    assert weight.dtype == torch.int8
    assert bias.dtype == torch.int8
    assert input.dtype == torch.float32
    assert len(input.shape) == 4
    assert len(weight.shape) == 4

    in_channels = input.shape[3]
    assert (in_channels % 4) == 0, "in_channels must be multiple of 4 for SIMD"

    dequant_weight = weight.float() * w_scale
    dequant_bias = bias.float() * b_scale

    # Squeeze H dim: [N, 1, W, IC] -> [N, W, IC], then permute to NCL: [N, IC, W]
    src_ncl = input.squeeze(1).permute(0, 2, 1)
    # Squeeze H dim: [OC, 1, kW, IC] -> [OC, kW, IC], then permute to IOK: [IC, OC, kW]
    weight_iok = dequant_weight.squeeze(1).permute(2, 0, 1)

    output = F.conv_transpose1d(
        src_ncl,
        weight_iok,
        bias=dequant_bias,
        stride=stride_w,
        padding=0,
        output_padding=0,
        groups=1,
        dilation=1,
    )

    # output is [N, OC, W_out] in NCL format
    # Permute to NWC: [N, W_out, OC], then unsqueeze H dim: [N, 1, W_out, OC]
    return output.permute(0, 2, 1).unsqueeze(1)


@impl_tracked(m, "quantized_w8a32_layernorm")
def quantized_w8a32_layernorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    w_scale: float,
    bias: torch.Tensor,
    b_scale: float,
) -> torch.Tensor:
    assert weight.dtype == torch.int8
    assert bias.dtype == torch.int8
    assert input.dtype == torch.float32
    assert len(weight.shape) == 1
    assert len(bias.shape) == 1

    channels = input.shape[-1]
    assert weight.shape[0] == channels
    assert bias.shape[0] == channels

    dequant_weight = weight.float() * w_scale
    dequant_bias = bias.float() * b_scale
    return F.layer_norm(input, [channels], weight=dequant_weight, bias=dequant_bias)


@impl_tracked(m, "quantized_w8a32_split_gru")
def quantized_w8a32_split_gru(
    inputs: torch.Tensor,
    hidden: torch.Tensor,
    w_i_0: torch.Tensor,
    w_i_0_scale: float,
    w_h_0: torch.Tensor,
    w_h_0_scale: float,
    b_i_0: torch.Tensor,
    b_i_0_scale: float,
    b_h_0: torch.Tensor,
    b_h_0_scale: float,
    w_i_1: torch.Tensor,
    w_i_1_scale: float,
    w_h_1: torch.Tensor,
    w_h_1_scale: float,
    b_i_1: torch.Tensor,
    b_i_1_scale: float,
    b_h_1: torch.Tensor,
    b_h_1_scale: float,
    num_splits: int,
) -> torch.Tensor:
    assert num_splits == 2
    return split_gru(
        inputs,
        hidden,
        w_i_0.float() * w_i_0_scale,
        w_h_0.float() * w_h_0_scale,
        b_i_0.float() * b_i_0_scale,
        b_h_0.float() * b_h_0_scale,
        w_i_1.float() * w_i_1_scale,
        w_h_1.float() * w_h_1_scale,
        b_i_1.float() * b_i_1_scale,
        b_h_1.float() * b_h_1_scale,
    )


# Decomposable, so a split_gru that the quantizer does not fuse lowers to two
# aten.gru calls.
@impl_tracked(m_decomposable, "split_gru")
def split_gru(
    inputs: torch.Tensor,
    hidden: torch.Tensor,
    w_i_0: torch.Tensor,
    w_h_0: torch.Tensor,
    b_i_0: torch.Tensor,
    b_h_0: torch.Tensor,
    w_i_1: torch.Tensor,
    w_h_1: torch.Tensor,
    b_i_1: torch.Tensor,
    b_h_1: torch.Tensor,
) -> torch.Tensor:
    # Split i is a GRU over inputs[..., i::2] and the i-th half of hidden. The
    # new hidden state is returned broadcast to (B, S, H).
    num_splits = 2
    h_chunks = torch.chunk(hidden, num_splits, dim=-1)
    weights = [(w_i_0, w_h_0, b_i_0, b_h_0), (w_i_1, w_h_1, b_i_1, b_h_1)]

    new_hiddens: list[torch.Tensor] = []
    for i, params in enumerate(weights):
        _, h = torch.ops.aten.gru.input(
            inputs[..., i::num_splits],
            h_chunks[i].contiguous(),
            list(params),
            has_biases=True,
            num_layers=1,
            dropout=0.0,
            train=False,
            bidirectional=False,
            batch_first=True,
        )
        new_hiddens.append(h)

    new_hidden = torch.cat(new_hiddens, dim=-1)[0]  # (B, H)
    batch, seq = inputs.shape[0], inputs.shape[1]
    return new_hidden.unsqueeze(1).expand(batch, seq, -1).contiguous()


@impl_tracked(m, "quantized_conv2d_nhwc.per_tensor")
def quantized_conv2d_nhwc_per_tensor(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: int | torch.Tensor | None,
    bias_scale: float | torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: int | torch.Tensor,
    out_shift: int | torch.Tensor,
    offset: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Quantized convolution operation.

    Args:
        - input_tensor (Tensor): The activations tensor
        - weight (Tensor): The weight tensor
        - bias (Tensor): The bias tensor
        - stride (Tuple[int]): The stride of the convolution
        - padding (Tuple[int]): The padding of the convolution
        - dilation (Tuple[int]): The dilation of the convolution
        - groups (int): The number of groups
        - in_zero_point (int): The quantized mapping of zero for the input
        - weight_zero_point (int): The quantized mapping of zero for the weight
        - bias_scale (float): The quantized bias scale
        - output_scale (float): The scale of the output
        - output_zero_point (int): The zero point of the output
        - out_multiplier (int): Unused
        - out_shift (int): Unused
    """

    # Convert to NCHW format to reuse the existing implementation
    in_channels = input_tensor.shape[-1]
    depthwise = is_depthwise_conv(groups, in_channels)

    if len(input_tensor.shape) == 3:
        # 1D conv: input is [N, L, C] -> [N, C, L]
        input_tensor = input_tensor.movedim(-1, 1).contiguous()
        if len(weight.shape) == 2:
            assert depthwise, "1D depthwise conv requires 2D weight tensor"
            # 1D depthwise: weight is [K, OC] -> [OC, 1, K]
            weight = weight.permute(1, 0).unsqueeze(1).contiguous()
        else:
            # 1D regular: weight is [OC, K, IC] -> [OC, IC, K]
            weight = weight.movedim(-1, 1).contiguous()
        conv_is_1d = True
    else:
        # 2D conv: input is [N, H, W, C] -> [N, C, H, W]
        input_tensor = input_tensor.movedim(-1, -3)
        if len(weight.shape) == 3:
            assert depthwise, "2D depthwise conv requires 3D weight tensor"
            # 2D depthwise: weight is [KH, KW, OC] -> [OC, 1, KH, KW]
            weight = weight.permute(2, 0, 1).unsqueeze(1).contiguous()
        else:
            # 2D regular: weight is [OC, KH, KW, IC] -> [OC, IC, KH, KW]
            weight = torch.permute(weight, (0, -1, 1, 2)).contiguous()
        conv_is_1d = False

    nchw_out = quantized_conv_common(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )

    if conv_is_1d:
        return nchw_out.movedim(1, -1).contiguous()
    else:
        return nchw_out.movedim(-3, -1).contiguous()


@impl_tracked(m, "quantized_conv2d_nhwc")
def quantized_conv2d_nhwc(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: torch.Tensor,
    bias_scale: torch.Tensor,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: torch.Tensor,
    out_shift: torch.Tensor,
) -> torch.Tensor:
    return quantized_conv2d_nhwc_per_tensor(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


@impl_tracked(m, "quantized_conv2d_depthwise_nhwc")
def quantized_conv2d_depthwise_nhwc(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    in_zero_point: int,
    weight_zero_point: int,
    bias_scale: float,
    output_scale: float,
    output_zero_point: int,
    out_multiplier: int,
    out_shift: int,
) -> torch.Tensor:
    return quantized_conv2d_nhwc_per_tensor(
        input_tensor,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        in_zero_point,
        weight_zero_point,
        bias_scale,
        output_scale,
        output_zero_point,
        out_multiplier,
        out_shift,
    )


def quantized_conv_variant(
    layout: str,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    is_1d: bool = False,
) -> Callable[[Callable[..., torch.Tensor]], Callable[..., torch.Tensor]]:
    """Create a quantized conv variant with type checking."""

    def decorator(_: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        def variant(
            input_tensor: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor,
            stride: tuple[int, int],
            padding: tuple[int, int],
            dilation: tuple[int, int],
            groups: int,
            in_zero_point: int,
            weight_zero_point: int,
            bias_scale: float,
            output_scale: float,
            output_zero_point: int,
            out_multiplier: int,
            out_shift: int,
        ) -> torch.Tensor:
            assert (
                input_tensor.dtype == input_dtype
            ), f"Expected input dtype {input_dtype}, got {input_tensor.dtype}"
            assert (
                weight.dtype == weight_dtype
            ), f"Expected weight dtype {weight_dtype}, got {weight.dtype}"

            assert (
                bias.dtype == torch.int32
            ), f"Expected bias dtype int32, got {bias.dtype}"

            if is_1d:
                assert (
                    len(input_tensor.shape) == 3
                ), f"1D convolution requires 3D input tensor, got {len(input_tensor.shape)}D"
                assert (
                    len(weight.shape) == 3
                ), f"1D convolution requires 3D weight tensor, got {len(weight.shape)}D"

            # Call the appropriate base function
            match layout:
                case "nchw":
                    return quantized_conv2d_nchw_per_tensor(
                        input_tensor,
                        weight,
                        bias,
                        stride,
                        padding,
                        dilation,
                        groups,
                        in_zero_point,
                        weight_zero_point,
                        bias_scale,
                        output_scale,
                        output_zero_point,
                        out_multiplier,
                        out_shift,
                    )
                case "nhwc":
                    return quantized_conv2d_nhwc_per_tensor(
                        input_tensor,
                        weight,
                        bias,
                        stride,
                        padding,
                        dilation,
                        groups,
                        in_zero_point,
                        weight_zero_point,
                        bias_scale,
                        output_scale,
                        output_zero_point,
                        out_multiplier,
                        out_shift,
                    )
                case _:
                    raise ValueError(f"Unknown layout {layout}")

        return variant

    return decorator


@impl_tracked(m, "quantized_conv2d_nchw_asym8sxsym8s_asym8s.per_tensor")
@quantized_conv_variant("nchw", torch.int8, torch.int8)
def quantized_conv2d_nchw_asym8sxsym8s_asym8s_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_conv2d_nchw_asym8uxsym8u_asym8u.per_tensor")
@quantized_conv_variant("nchw", torch.uint8, torch.uint8)
def quantized_conv2d_nchw_asym8uxsym8u_asym8u_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_conv2d_nhwc_asym8sxsym8s_asym8s.per_tensor")
@quantized_conv_variant("nhwc", torch.int8, torch.int8)
def quantized_conv2d_nhwc_asym8sxsym8s_asym8s_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_conv2d_nhwc_asym8uxsym8u_asym8u.per_tensor")
@quantized_conv_variant("nhwc", torch.uint8, torch.uint8)
def quantized_conv2d_nhwc_asym8uxsym8u_asym8u_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_conv2d_nchw_dilated_asym8sxsym8s_asym8s.per_tensor")
@quantized_conv_variant("nchw", torch.int8, torch.int8)
def quantized_conv2d_nchw_dilated_asym8sxsym8s_asym8s_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_conv2d_nchw_dilated_asym8uxsym8u_asym8u.per_tensor")
@quantized_conv_variant("nchw", torch.uint8, torch.uint8)
def quantized_conv2d_nchw_dilated_asym8uxsym8u_asym8u_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_conv2d_nhwc_dilated_asym8sxsym8s_asym8s.per_tensor")
@quantized_conv_variant("nhwc", torch.int8, torch.int8)
def quantized_conv2d_nhwc_dilated_asym8sxsym8s_asym8s_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_conv2d_nhwc_dilated_asym8uxsym8u_asym8u.per_tensor")
@quantized_conv_variant("nhwc", torch.uint8, torch.uint8)
def quantized_conv2d_nhwc_dilated_asym8uxsym8u_asym8u_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_conv2d_nchw_depthwise_asym8sxsym8s_asym8s.per_tensor")
@quantized_conv_variant("nchw", torch.int8, torch.int8)
def quantized_conv2d_nchw_depthwise_asym8sxsym8s_asym8s_per_tensor() -> (
    torch.Tensor
): ...


@impl_tracked(m, "quantized_conv2d_nchw_depthwise_asym8uxsym8u_asym8u.per_tensor")
@quantized_conv_variant("nchw", torch.uint8, torch.uint8)
def quantized_conv2d_nchw_depthwise_asym8uxsym8u_asym8u_per_tensor() -> (
    torch.Tensor
): ...


@impl_tracked(m, "quantized_conv2d_nhwc_depthwise_asym8sxsym8s_asym8s.per_tensor")
@quantized_conv_variant("nhwc", torch.int8, torch.int8)
def quantized_conv2d_nhwc_depthwise_asym8sxsym8s_asym8s_per_tensor() -> (
    torch.Tensor
): ...


@impl_tracked(m, "quantized_conv2d_nhwc_depthwise_asym8uxsym8u_asym8u.per_tensor")
@quantized_conv_variant("nhwc", torch.uint8, torch.uint8)
def quantized_conv2d_nhwc_depthwise_asym8uxsym8u_asym8u_per_tensor() -> (
    torch.Tensor
): ...


@impl_tracked(m, "conv1d")
def conv1d(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int],
    padding: tuple[int],
    dilation: tuple[int],
    groups: int,
) -> torch.Tensor:
    conv_out = torch.nn.functional.conv1d(
        input_tensor, weight, bias, stride[0], padding[0], dilation[0], groups
    )

    return conv_out


@impl_tracked(m, "conv2d")
def conv2d(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
) -> torch.Tensor:
    conv_out = torch.nn.functional.conv2d(
        input_tensor, weight, bias, stride, padding, dilation, groups
    )

    return conv_out


@impl_tracked(m, "conv3d")
def conv3d(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    dilation: tuple[int, int, int],
    groups: int,
) -> torch.Tensor:
    conv_out = torch.nn.functional.conv3d(
        input_tensor, weight, bias, stride, padding, dilation, groups
    )

    return conv_out


@impl_tracked(m, "transposed_convolution")
def transposed_convolution(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    output_padding: tuple[int, int],
    groups: int,
    channel_last: bool = False,
) -> torch.Tensor:

    # Cadence transposed conv receives weights that have been transformed by the pass:
    # 1. Transposed (dims 0 and 1 swapped): [out_channels, in_channels, *kernel]
    # 2. Flipped (spatial dimensions reversed)
    # We need to reverse both transformations to call PyTorch's conv_transpose

    conv_is_1d = len(input_tensor.shape) == 3

    # Determine flip dimensions based on weight dimensionality
    weight_dim = len(weight.shape)
    flip_dims = [-1] if weight_dim == 3 else [-1, -2]

    # Reverse transformation step 1: Unflip the spatial dimensions
    weight = torch.flip(weight, dims=flip_dims)

    # Reverse transformation step 2: Transpose back to PyTorch format [in, out, *kernel]
    weight = weight.transpose(0, 1).contiguous()
    if channel_last:
        if conv_is_1d:
            input_tensor = input_tensor.movedim(-1, 1).contiguous()
            if len(weight.shape) != 3:
                raise ValueError("Weight tensor must be 3D if input is 3D")
            weight = weight.movedim(-1, 1).contiguous()
        else:
            input_tensor = input_tensor.movedim(-1, -3)
            if len(weight.shape) != 4:
                raise ValueError("Weight tensor must be 4D if input is nd > 3")
            weight = torch.permute(weight, (0, -1, 1, 2)).contiguous()

    _stride: tuple[int, int] | int = stride
    _padding: tuple[int, int] | int = padding
    _dilation: tuple[int, int] | int = dilation
    _output_padding: tuple[int, int] | int = output_padding
    if conv_is_1d:
        conv = torch.nn.functional.conv_transpose1d
        _stride = stride[0]
        _padding = padding[0]
        _dilation = dilation[0]
        _output_padding = output_padding[0]
    else:
        conv = torch.nn.functional.conv_transpose2d

    conv_out = conv(
        input_tensor,
        weight,
        bias,
        _stride,
        _padding,
        _output_padding,
        groups,
        _dilation,
    )
    if channel_last:
        if conv_is_1d:
            conv_out = conv_out.movedim(1, -1).contiguous()
        else:
            conv_out = conv_out.movedim(-3, -1).contiguous()

    return conv_out


@impl_tracked(m, "avg_pool2d")
def avg_pool2d(
    input_tensor: torch.Tensor,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    ceil_mode: bool = False,
    count_include_pad: bool = False,
    divisor_override: int | None = None,
    in_zero_point: torch.Tensor | None = None,
    channel_last: bool = False,
) -> torch.Tensor:
    if channel_last:
        raise NotImplementedError("Channel last is not yet supported for avg_pool2d")

    in_dtype = input_tensor.dtype
    pad_h, pad_w = padding
    if in_zero_point is not None:
        # Avg pool2d does not allow non-0 padding,
        # so we manually pad the input
        pad_value = in_zero_point.item()
        if not count_include_pad:
            # To simulate this, just pad with 0s
            pad_value = 0

        input_tensor = torch.nn.functional.pad(
            input_tensor,
            (pad_w, pad_w, pad_h, pad_h),
            mode="constant",
            value=pad_value,
        ).float()

        padding = (0, 0)

    out = torch.nn.functional.avg_pool2d(
        input_tensor,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )

    if in_zero_point is not None:
        min_val = torch.iinfo(in_dtype).min
        max_val = torch.iinfo(in_dtype).max
        out = torch.clamp(torch.round(out), min_val, max_val)

    return out.to(in_dtype)


def quantized_relu_common(
    X: torch.Tensor,
    X_zero_point: torch.Tensor | int,
    out_zero_point: int,
    out_multiplier: int,
    out_shift: int,
) -> torch.Tensor:
    """
    Quantized ReLU operation followed by requantization.

    Args:
        - X (Tensor): The input tensor
        - X_zero_point (Tensor): The quantized mapping of zero for the input
        - out_zero_point (int): The quantized mapping of zero for the output
        - out_multiplier (Tensor): The multiplier used to scale the output
        - out_shift (Tensor): The shift used to scale the output
    """
    supported_dtypes = [torch.int8, torch.int16, torch.uint8, torch.uint16]
    if X.dtype not in supported_dtypes:
        raise ValueError(f"X dtype must be one of {supported_dtypes}. Got {X.dtype}")

    out_scale = 1.0 / (out_multiplier * (1 / (1 << 31)) * (2**out_shift))
    dequantized_X = torch.where(
        X > X_zero_point, X.float() - X_zero_point, torch.zeros_like(X)
    )
    out = quantize_per_tensor(
        dequantized_X,
        out_scale,
        out_zero_point,
        torch.iinfo(X.dtype).min,
        torch.iinfo(X.dtype).max,
        X.dtype,
    )
    assert isinstance(out, torch.Tensor)
    return out


def quantized_relu_variant(
    dtype: torch.dtype | None = None,
) -> Callable[[Callable[..., torch.Tensor]], Callable[..., torch.Tensor]]:
    """Create a quantized relu variant with type checking."""

    def decorator(_: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        def variant(
            X: torch.Tensor,
            X_zero_point: int,
            out_zero_point: int,
            out_multiplier: int,
            out_shift: int,
        ) -> torch.Tensor:
            if dtype and X.dtype != dtype:
                raise ValueError(f"X dtype must be {dtype}. Got {X.dtype}")

            return quantized_relu_common(
                X,
                X_zero_point,
                out_zero_point,
                out_multiplier,
                out_shift,
            )

        return variant

    return decorator


@impl_tracked(m, "quantized_relu.per_tensor")
@quantized_relu_variant()
def quantized_relu_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_relu_asym8s_asym8s.per_tensor")
@quantized_relu_variant(torch.int8)
def quantized_relu_asym8s_asym8s_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_relu_asym8u_asym8u.per_tensor")
@quantized_relu_variant(torch.uint8)
def quantized_relu_asym8u_asym8u_per_tensor() -> torch.Tensor: ...


@impl_tracked(m, "quantized_relu")
def quantized_relu(
    X: torch.Tensor,
    X_zero_point: torch.Tensor,
    out_zero_point: int,
    out_multiplier: torch.Tensor,
    out_shift: torch.Tensor,
) -> torch.Tensor:
    return quantized_relu_per_tensor(
        X, X_zero_point.item(), out_zero_point, out_multiplier.item(), out_shift.item()
    )


@impl_tracked(m, "requantize.per_tensor")
def requantize_per_tensor(
    input: torch.Tensor,
    in_scale: float,
    in_zero_point: int,
    out_scale: float,
    out_zero_point: int,
    dtype: ScalarType,
) -> torch.Tensor:
    if dtype in qdtype_map:
        # Old quantization mechanism
        return torch.quantize_per_tensor(
            torch.dequantize(input), out_scale, out_zero_point, qdtype_map[dtype]
        )

    quant_min = torch.iinfo(input.dtype).min
    quant_max = torch.iinfo(input.dtype).max
    # pyre-fixme[6]: This dtype is actually the right one.
    out_quant_min = torch.iinfo(dtype).min
    # pyre-fixme[6]: This dtype is actually the right one.
    out_quant_max = torch.iinfo(dtype).max
    return torch.ops.quantized_decomposed.quantize_per_tensor(
        torch.ops.quantized_decomposed.dequantize_per_tensor(
            input,
            in_scale,
            in_zero_point,
            quant_min,
            quant_max,
            input.dtype,
        ),
        out_scale,
        out_zero_point,
        out_quant_min,
        out_quant_max,
        dtype,
    )


@impl_tracked(m, "requantize")
def requantize(
    input_tensor: torch.Tensor,
    in_scale: torch.Tensor,
    in_zero_point: torch.Tensor,
    out_scale: torch.Tensor,
    out_zero_point: torch.Tensor,
    dtype: ScalarType,
) -> torch.Tensor:
    return requantize_per_tensor(
        input_tensor,
        float(in_scale.item()),
        int(in_zero_point.item()),
        float(out_scale.item()),
        int(out_zero_point.item()),
        dtype,
    )


@impl_tracked(m, "rms_norm")
def rms_norm(
    X: torch.Tensor,
    normalized_shape: tuple[int],
    W: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return W * nn.RMSNorm(list(normalized_shape), eps=eps, dtype=X.dtype)(X)


@impl_tracked(m, "quantized_max_pool2d_nchw")
def quantized_max_pool2d_nchw(
    input: torch.Tensor,
    kernel_size: list[int],
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    ceil_mode: bool,
) -> torch.Tensor:
    """
    Quantized max pooling operation.

    Max pooling is order-preserving, so max(a, b) in the quantized domain gives
    the same result as quantizing max(dequant(a), dequant(b)) when using the same
    scale/zero_point. This means we can perform max pooling directly on quantized
    integer values without dequantization/requantization.
    """
    # Directly apply max_pool2d on quantized values
    # Since max is order-preserving, the result is correct without any dequant/requant
    return F.max_pool2d(
        input,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )


@impl_tracked(m, "quantized_max_pool2d_nhwc")
def quantized_max_pool2d_nhwc(
    input: torch.Tensor,
    kernel_size: list[int],
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    ceil_mode: bool,
) -> torch.Tensor:
    """
    Quantized max pooling in NHWC layout.

    Converts NHWC→NCHW, performs max pooling, then converts back NCHW→NHWC.
    """
    # Convert NHWC [N, H, W, C] to NCHW [N, C, H, W]
    input_nchw = input.permute(0, 3, 1, 2).contiguous()

    # Call the NCHW version
    output_nchw = quantized_max_pool2d_nchw(
        input_nchw,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )

    # Convert NCHW [N, C, H_out, W_out] back to NHWC [N, H_out, W_out, C]
    return output_nchw.permute(0, 2, 3, 1).contiguous()


@impl_tracked(m, "where_Scalar")
def where_Scalar(
    condition: torch.Tensor,
    if_true: float,
    if_false: float,
) -> torch.Tensor:
    if condition.dtype != torch.bool:
        raise ValueError("condition must be a bool tensor")

    return torch.where(condition, if_true, if_false)


@impl_tracked(m, "rope")
def rope(
    input_tensor: torch.Tensor,
    sin_tensor: torch.Tensor,
    cos_tensor: torch.Tensor,
    pos: torch.Tensor | None,
) -> torch.Tensor:
    original_shape = input_tensor.shape

    if len(original_shape) not in [4, 5]:
        raise ValueError(
            f"Input tensor must be 4D or 5D. Got {len(original_shape)}D tensor"
        )
    if original_shape[0] != 1:
        raise ValueError("Input tensor must have batch size 1")
    if len(original_shape) == 5:
        input_tensor = input_tensor.view(
            input_tensor.shape[0], input_tensor.shape[1], input_tensor.shape[2], -1
        )

    _, seq, _, hd = input_tensor.shape

    if hd % 2:
        raise ValueError("Hidden dimension must be divisible by 2")

    if (
        sin_tensor.size(-1) * 2 != hd
        or cos_tensor.size(-1) * 2 != hd
        or sin_tensor.size(0) < seq
        or cos_tensor.size(0) < seq
    ):
        raise ValueError(
            f"sin_tensor and cos_tensor must have shape <kvseq (> {seq}) x {hd // 2}>. Got {sin_tensor.shape} and {cos_tensor.shape}"
        )

    if pos is not None:
        if pos.shape != (seq,):
            raise ValueError(
                f"pos must have shape {input_tensor.shape[1]}. Got {pos.shape}"
            )
        sin_tensor = sin_tensor[pos]
        cos_tensor = cos_tensor[pos]

    # seq x 1 x hd
    sin_tensor = sin_tensor.unsqueeze(1)
    cos_tensor = cos_tensor.unsqueeze(1)

    # batch x seq x num_heads x head_dim_by_two
    x0, x1 = input_tensor[..., ::2], input_tensor[..., 1::2]
    o0 = x0 * cos_tensor - x1 * sin_tensor
    o1 = x0 * sin_tensor + x1 * cos_tensor
    rotated = torch.cat([o0.view(-1, 1), o1.view(-1, 1)], dim=-1)
    return rotated.view(original_shape)


@impl_tracked(m, "rope_rotate_stacked_halves")
def rope_rotate_stacked_halves(
    input_tensor: torch.Tensor,
    sin_tensor: torch.Tensor,
    cos_tensor: torch.Tensor,
    pos: torch.Tensor | None,
) -> torch.Tensor:
    original_shape = input_tensor.shape

    if len(original_shape) not in [4, 5]:
        raise ValueError(
            f"Input tensor must be 4D or 5D. Got {len(original_shape)}D tensor"
        )
    if original_shape[0] != 1:
        raise ValueError("Input tensor must have batch size 1")
    if len(original_shape) == 5:
        input_tensor = input_tensor.view(
            input_tensor.shape[0], input_tensor.shape[1], input_tensor.shape[2], -1
        )

    _, seq, _, hd = input_tensor.shape

    if hd % 2:
        raise ValueError("Hidden dimension must be divisible by 2")

    if (
        sin_tensor.size(-1) * 2 != hd
        or cos_tensor.size(-1) * 2 != hd
        or sin_tensor.size(0) < seq
        or cos_tensor.size(0) < seq
    ):
        raise ValueError(
            f"sin_tensor and cos_tensor must have shape <kvseq (> {seq}) x {hd // 2}>. Got {sin_tensor.shape} and {cos_tensor.shape}"
        )

    if pos is not None:
        if pos.shape != (seq,):
            raise ValueError(
                f"pos must have shape {input_tensor.shape[1]}. Got {pos.shape}"
            )
        sin_tensor = sin_tensor[pos]
        cos_tensor = cos_tensor[pos]

    # seq x 1 x hd
    sin_tensor = sin_tensor.unsqueeze(1)
    cos_tensor = cos_tensor.unsqueeze(1)

    # batch x seq x num_heads x hd -> batch x seq x num_heads x 2 x head_dim_by_two
    x0, x1 = input_tensor[..., 0 : hd // 2], input_tensor[..., hd // 2 :]
    o0 = x0 * cos_tensor - x1 * sin_tensor
    o1 = x1 * cos_tensor + x0 * sin_tensor
    rotated = torch.cat([o0.view(-1, 1), o1.view(-1, 1)], dim=-2)
    return rotated.view(original_shape)


@impl_tracked(m, "quantized_rope_rotate_stacked_halves")
def quantized_rope_rotate_stacked_halves(
    input_tensor: torch.Tensor,
    sin_tensor: torch.Tensor,
    cos_tensor: torch.Tensor,
    pos: torch.Tensor | None,
    in_scale: float,
    in_zero_point: int,
    out_scale: float,
    out_zero_point: int,
) -> torch.Tensor:
    dtype = input_tensor.dtype
    dtype_limits = torch.iinfo(dtype)
    dequantized = dequantize_per_tensor_common(
        input_tensor,
        in_scale,
        in_zero_point,
        dtype_limits.min,
        dtype_limits.max,
        dtype,
    )
    rotated = rope_rotate_stacked_halves(dequantized, sin_tensor, cos_tensor, pos)
    return quantize_per_tensor_common(
        rotated,
        out_scale,
        out_zero_point,
        dtype_limits.min,
        dtype_limits.max,
        dtype,
    )


@impl_tracked(m, "im2row")
def im2row(
    input_tensor: torch.Tensor,
    kernel_size: tuple[int, int],
    dilation: tuple[int, int],
    padding: tuple[int, int],
    stride: tuple[int, int],
    in_zero_point: torch.Tensor,
    channel_last: bool = False,
) -> torch.Tensor:
    """
    Converts an input tensor into a 2D matrix where each row is a flattened sliding window (patch)
    from the input, suitable for use in convolution as a matrix multiplication (im2row).

    Args:
        - input_tensor: Input tensor of shape (N, C, H, W) or (N, H, W, C) if channel_last.
        - kernel_size: Size of the convolution kernel.
        - dilation: Dilation of the convolution kernel.
        - padding: Padding to apply to the input.
        - stride: Stride of the convolution.
        - in_zero_point : Zero point for input quantization (broadcastable to input).
        - channel_last: If True, input is in NHWC format, else NCHW.

    Returns:
        - Tensor of shape (N, num_patches, patch_size)
    """
    if len(input_tensor.shape) == 3:
        height_dim = 1 if channel_last else 2
        input_tensor = input_tensor.unsqueeze(height_dim)

    if in_zero_point is not None:
        if in_zero_point.numel() != 1 and in_zero_point.shape != (
            input_tensor.shape[0],
        ):
            raise ValueError(
                f"Input zero point must be a scalar or broadcastable to input shape {input_tensor.shape}"
            )
        if in_zero_point.dtype != torch.int32:
            raise ValueError("Input zero point must be an int32 tensor")

    if channel_last:
        input_tensor = input_tensor.movedim(-1, -3).contiguous()  # NHWC -> NCHW

    N, C, H, W = input_tensor.shape
    kH, kW = kernel_size
    dH, dW = dilation
    pH, pW = padding
    sH, sW = stride

    # Handle padding with zero point values
    if in_zero_point is not None and (pH > 0 or pW > 0):
        # Expand zero point to (N, 1, 1, 1) for broadcasting
        in_zero_point = in_zero_point.expand(N)

        # Pad input with the per-batch zero point values
        input_tensor = torch.stack(
            [
                torch.nn.functional.pad(
                    input_tensor[i],
                    (pW, pW, pH, pH),
                    mode="constant",
                    value=in_zero_point[i].item(),
                )
                for i in range(len(input_tensor))
            ]
        )

        padding = (0, 0)  # Already padded manually

    # Use unfold to extract sliding local blocks
    # Unfold: (N, C, H, W) -> (N, C, L, kH, kW), where L = number of sliding windows
    # torch.nn.functional.unfold returns (N, C*kH*kW, L)
    patches = torch.nn.functional.unfold(
        input_tensor.float(),  # unfold not implemented for int
        kernel_size=(kH, kW),
        dilation=(dH, dW),
        padding=padding,
        stride=(sH, sW),
    ).to(
        input_tensor.dtype
    )  # (N, C*kH*kW, L)

    # Transpose to (N, L, C*kH*kW)
    patches = patches.transpose(1, 2).contiguous()

    # Reshape to (N*L, C*kH*kW)
    patches = patches.view(N, -1, C * kH * kW)

    # If channel_last, output should be in NHWC patch order (but im2row is always row-major)
    return patches


@impl_tracked(m, "im2row.per_tensor")
def im2row_per_tensor(
    input_tensor: torch.Tensor,
    kernel_size: tuple[int, int],
    dilation: tuple[int, int],
    padding: tuple[int, int],
    stride: tuple[int, int],
    in_zero_point: int,
    channel_last: bool = False,
) -> torch.Tensor:
    out = im2row(
        input_tensor,
        kernel_size,
        dilation,
        padding,
        stride,
        torch.tensor(in_zero_point, dtype=torch.int32),
        channel_last,
    )
    assert isinstance(out, torch.Tensor)
    return out


@impl_tracked(m, "transposed_im2row")
def transposed_im2row(
    input_tensor: torch.Tensor,
    kernel_size: tuple[int, int],
    dilation: tuple[int, int],
    padding: tuple[int, int],
    stride: tuple[int, int],
    output_padding: tuple[int, int],
    in_zero_point: torch.Tensor,
    channel_last: bool = False,
) -> torch.Tensor:
    """
    Converts input tensor into im2row format for transposed convolutions.
    For each output position, extracts the kernel-sized patch of input values that
    contribute to that position in a transposed convolution.

    Args:
        - input_tensor: Input spatial tensor, NCHW or NHWC format (3D or 4D).
        - kernel_size: Size of the convolution kernel (kernel_h, kernel_w).
        - dilation: Dilation of the convolution kernel.
        - padding: Padding to apply to the input.
        - stride: Stride of the convolution.
        - output_padding: Additional output padding for transposed convolution.
        - in_zero_point: Zero point for input quantization (broadcastable to input).
        - channel_last: If True, input is in NHWC format, else NCHW.

    Returns:
        - 3D tensor of shape (N, output_h * output_w, kernel_h * kernel_w * in_c)
    """
    # Handle 1D convolution case by adding height dimension
    if len(input_tensor.shape) == 3:
        height_dim = 1 if channel_last else 2
        input_tensor = input_tensor.unsqueeze(height_dim)

    if in_zero_point is not None:
        if in_zero_point.dtype != torch.int32:
            raise ValueError("Input zero point must be an int32 tensor")

    # Move to NCHW for processing if needed
    if channel_last:
        input_tensor = input_tensor.movedim(-1, -3).contiguous()  # NHWC -> NCHW

    N, C, H_in, W_in = input_tensor.shape
    K_h, K_w = kernel_size
    device = input_tensor.device

    # Calculate output spatial size
    H_out = (
        (H_in - 1) * stride[0]
        - 2 * padding[0]
        + dilation[0] * (K_h - 1)
        + output_padding[0]
        + 1
    )
    W_out = (
        (W_in - 1) * stride[1]
        - 2 * padding[1]
        + dilation[1] * (K_w - 1)
        + output_padding[1]
        + 1
    )

    # Create meshgrids for all output positions and kernel positions
    h_out_grid = torch.arange(H_out, device=device).view(
        -1, 1, 1, 1
    )  # [H_out, 1, 1, 1]
    w_out_grid = torch.arange(W_out, device=device).view(
        1, -1, 1, 1
    )  # [1, W_out, 1, 1]
    kh_grid = torch.arange(K_h, device=device).view(1, 1, -1, 1)  # [1, 1, K_h, 1]
    kw_grid = torch.arange(K_w, device=device).view(1, 1, 1, -1)  # [1, 1, 1, K_w]

    # Compute input positions for all (h_out, w_out, kh, kw) combinations
    # From C++ reference: h_im = _h - ((kernel_h - 1) * dilation_h) + _kh * dilation_h + pad_h
    h_im = h_out_grid - (K_h - 1) * dilation[0] + kh_grid * dilation[0] + padding[0]
    w_im = w_out_grid - (K_w - 1) * dilation[1] + kw_grid * dilation[1] + padding[1]

    # Check which positions are valid (divisible by stride and within bounds)
    # From C++ reference: if (h_im < 0 || h_im >= stride_h * height || h_im % stride_h != 0)
    h_valid = (h_im % stride[0] == 0) & (h_im >= 0) & (h_im < stride[0] * H_in)
    w_valid = (w_im % stride[1] == 0) & (w_im >= 0) & (w_im < stride[1] * W_in)
    valid = h_valid & w_valid  # [H_out, W_out, K_h, K_w]

    # Actual input indices (h_im / stride_h from C++ reference)
    h_in = h_im // stride[0]
    w_in = w_im // stride[1]

    # Clamp indices to valid range (will be masked out anyway)
    h_in_safe = h_in.clamp(0, H_in - 1)
    w_in_safe = w_in.clamp(0, W_in - 1)

    # Initialize output patches with zero points (vectorized across batches)
    # Layout depends on channel_last: NHWC uses [K_h, K_w, C], NCHW uses [C, K_h, K_w]
    if channel_last:
        # NHWC: patches layout [N, H_out, W_out, K_h, K_w, C]
        patches = torch.zeros(
            (N, H_out, W_out, K_h, K_w, C),
            dtype=input_tensor.dtype,
            device=device,
        )
    else:
        # NCHW: patches layout [N, H_out, W_out, C, K_h, K_w]
        patches = torch.zeros(
            (N, H_out, W_out, C, K_h, K_w),
            dtype=input_tensor.dtype,
            device=device,
        )

    # Initialize patches with zero points (vectorized)
    if in_zero_point is not None:
        if in_zero_point.numel() == 1:
            # Scalar zero point - fill all patches
            patches.fill_(in_zero_point.item())
        else:
            # Per-batch zero points - expand and fill
            # in_zero_point: [N] -> [N, 1, 1, 1, 1, 1] or [N, 1, 1, 1, 1, 1]
            zp_shape = [N] + [1] * (patches.ndim - 1)
            patches = patches + in_zero_point.view(*zp_shape)

    # Flatten the spatial and kernel dimensions for efficient gathering
    # h_in_safe, w_in_safe: [H_out, W_out, K_h, K_w] (broadcast shape)
    h_flat = h_in_safe.expand(H_out, W_out, K_h, K_w).contiguous().view(-1)
    w_flat = w_in_safe.expand(H_out, W_out, K_h, K_w).contiguous().view(-1)

    # Vectorized gathering across all batches and channels using advanced indexing
    # Create index tensors with appropriate broadcasting shapes
    num_positions = h_flat.shape[0]

    # batch_indices: [N, 1, 1] -> broadcasts to [N, C, num_positions]
    batch_indices = torch.arange(N, device=device).view(N, 1, 1)

    # channel_indices: [1, C, 1] -> broadcasts to [N, C, num_positions]
    channel_indices = torch.arange(C, device=device).view(1, C, 1)

    # h_flat, w_flat: [1, 1, num_positions] -> broadcasts to [N, C, num_positions]
    h_indices = h_flat.view(1, 1, num_positions)
    w_indices = w_flat.view(1, 1, num_positions)

    # Advanced indexing gathers all values at once: [N, C, num_positions]
    gathered = input_tensor[batch_indices, channel_indices, h_indices, w_indices]

    # Reshape based on channel_last flag
    if channel_last:
        # NHWC: Reshape to [N, H_out, W_out, K_h, K_w, C]
        # gathered: [N, C, H_out*W_out*K_h*K_w] -> [N, H_out*W_out*K_h*K_w, C] -> [N, H_out, W_out, K_h, K_w, C]
        gathered = gathered.transpose(1, 2).contiguous()  # [N, num_positions, C]
        gathered = gathered.view(N, H_out, W_out, K_h, K_w, C)
    else:
        # NCHW: Reshape to [N, H_out, W_out, C, K_h, K_w]
        # gathered: [N, C, H_out*W_out*K_h*K_w] -> [N, C, H_out, W_out, K_h, K_w] -> [N, H_out, W_out, C, K_h, K_w]
        gathered = gathered.view(N, C, H_out, W_out, K_h, K_w)
        gathered = gathered.permute(0, 2, 3, 1, 4, 5).contiguous()

    # Apply validity mask (vectorized across batches)
    # valid: [H_out, W_out, K_h, K_w] -> expand to match gathered shape
    if channel_last:
        # gathered: [N, H_out, W_out, K_h, K_w, C]
        valid_exp = valid.unsqueeze(0).unsqueeze(-1)  # [1, H_out, W_out, K_h, K_w, 1]
    else:
        # gathered: [N, H_out, W_out, C, K_h, K_w]
        valid_exp = valid.unsqueeze(0).unsqueeze(3)  # [1, H_out, W_out, 1, K_h, K_w]

    patches = torch.where(valid_exp, gathered, patches)

    # Reshape to final output format: [N, H_out * W_out, K_h * K_w * C]
    # The reshaping will preserve the correct dimension ordering
    if channel_last:
        # patches: [N, H_out, W_out, K_h, K_w, C] -> [N, H_out*W_out, K_h*K_w*C]
        patches = patches.view(N, H_out * W_out, K_h * K_w * C)
    else:
        # patches: [N, H_out, W_out, C, K_h, K_w] -> [N, H_out*W_out, C*K_h*K_w]
        patches = patches.view(N, H_out * W_out, C * K_h * K_w)

    return patches


@impl_tracked(m, "quantized_embedding_byte")
def quantized_embedding_byte(
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    weight_zero_points: torch.Tensor | None,
    indices: torch.Tensor,
    pruned_weights: bool = False,
) -> torch.Tensor:
    if pruned_weights:
        raise NotImplementedError("Pruned weights not supported")

    # Cannot use torch.ops.quantized_decomposed.embedding_byte.dtype because
    # it doesn't support num_groups == 1
    num_groups = 1
    if len(weight_scales.shape) == 2:
        num_groups = weight_scales.shape[1]

    group_size = weight.shape[1] // num_groups
    weight = torch.ops.torchao.dequantize_affine.default(
        input=weight,
        block_size=(1, group_size),
        scale=weight_scales,
        zero_point=weight_zero_points,
        input_dtype=weight.dtype,
        quant_min=torch.iinfo(weight.dtype).min,
        quant_max=torch.iinfo(weight.dtype).max,
    )

    return weight[indices]


@impl_tracked(m, "linalg_svd")
def linalg_svd(
    A: torch.Tensor,
    full_matrices: bool = False,
    compute_uv: bool = True,
    driver: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert compute_uv
    U, S, Vh = torch.linalg.svd(A, full_matrices=full_matrices, driver=driver)
    return U.contiguous(), S.contiguous(), Vh.contiguous()


@impl_tracked(m, "_softmax_f32_f32")
def softmax_f32_f32(
    input_tensor: torch.Tensor,
    dim: int,
    half_to_float: bool | None = None,
) -> torch.Tensor:
    assert input_tensor.dtype == torch.float32, "input_tensor must be float32"
    assert not half_to_float, "half_to_float is not supported"
    return torch.nn.functional.softmax(input_tensor, dim=dim, dtype=torch.float32)


def quantized_softmax_per_tensor_common(
    input_tensor: torch.Tensor,
    mask: torch.Tensor | None,
    dim: int,
    mask_type: int,
    pos: torch.Tensor,
    in_scale: float,
    in_zero_point: int,
    out_scale: float,
    out_zero_point: int,
) -> torch.Tensor:
    """
    Quantized softmax operation.

    Args:
        - input_tensor (Tensor): The quantized input tensor
        - mask (Tensor): Mask tensor
        - dim (int): The dimension along which softmax is computed
        - mask_type (int): Masking strategy (0=none, 1=position-based causal)
        - pos (Tensor): Position tensor for causal masking
        - in_scale (float): The scale of the input quantization
        - in_zero_point (int): The zero point of the input quantization
        - out_scale (float): The scale of the output quantization
        - out_zero_point (int): The zero point of the output quantization
    """
    # TODO: T228751479 - Add support for mask parameter in softmax
    assert mask is None
    assert (
        mask_type == 0
    ), f"Only mask_type=0 (no masking) is supported, got {mask_type}"
    supported_dtypes = [torch.int8, torch.uint8, torch.int16]
    if input_tensor.dtype not in supported_dtypes:
        raise ValueError(
            f"Input dtype must be one of {supported_dtypes}. Got {input_tensor.dtype}"
        )

    float_input_tensor = dequantize_per_tensor(
        input_tensor,
        in_scale,
        in_zero_point,
        torch.iinfo(input_tensor.dtype).min,
        torch.iinfo(input_tensor.dtype).max,
        input_tensor.dtype,
    )

    softmax_output = torch.nn.functional.softmax(float_input_tensor, dim=dim)

    return quantize_per_tensor(
        softmax_output,
        out_scale,
        out_zero_point,
        torch.iinfo(input_tensor.dtype).min,
        torch.iinfo(input_tensor.dtype).max,
        input_tensor.dtype,
    )


@impl_tracked(m, "quantized_softmax.per_tensor")
def quantized_softmax_per_tensor(
    input_tensor: torch.Tensor,
    mask: torch.Tensor | None,
    dim: int,
    mask_type: int,
    pos: torch.Tensor,
    in_scale: float,
    in_zero_point: int,
    out_scale: float,
    out_zero_point: int,
) -> torch.Tensor:
    return quantized_softmax_per_tensor_common(
        input_tensor,
        mask,
        dim,
        mask_type,
        pos,
        in_scale,
        in_zero_point,
        out_scale,
        out_zero_point,
    )


@impl_tracked(m, "quantized_softmax")
def quantized_softmax(
    input_tensor: torch.Tensor,
    mask: torch.Tensor | None,
    dim: int,
    mask_type: int,
    pos: torch.Tensor,
    in_scale: torch.Tensor,
    in_zero_point: torch.Tensor,
    out_scale: float,
    out_zero_point: int,
) -> torch.Tensor:
    return quantized_softmax_per_tensor_common(
        input_tensor,
        mask,
        dim,
        mask_type,
        pos,
        float(in_scale.item()),
        int(in_zero_point.item()),
        out_scale,
        out_zero_point,
    )


@impl_tracked(m, "sdpa_bitwise_mask_gen")
def sdpa_bitwise_mask_gen(mask: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    Generate a bit-packed mask tensor for SDPA.

    Notes:
    - The semantic of "mask" here is inverted relative to PyTorch's typical boolean masks.
      In PyTorch, a boolean mask generally uses True to indicate positions to keep/attend,
      and False to indicate positions to mask out. In this function, the convention is
      reversed: a value of 1 in the packed byte indicates a masked (disallowed) position,
      while 0 indicates an unmasked (allowed) position.
      Concretely:
        * For a bool mask input:
            True  -> unmasked/allowed  -> stored as bit 0 (we invert with ~)
            False -> masked/disallowed -> stored as bit 1
        * For a float mask input with threshold:
            value < threshold -> masked/disallowed (bit 1)
            value >= threshold -> unmasked/allowed (bit 0)

    Behavior:
    - Input mask can be torch.bool or torch.float.
    - The last dimension must be a multiple of 8 so that each group of 8 elements
      packs into one byte (little-endian within the byte: the first element maps
      to the least significant bit).
    - For bool masks, bits are computed as the inverse of the boolean value to align
      with the "1 means masked" convention.
    - For float masks, a comparison against `threshold` is used to determine masked
      positions (value < threshold -> masked -> bit = 1).
    """

    assert len(mask.shape) >= 1, "Mask must be at least 1D"
    assert mask.dtype in [torch.bool, torch.float], "Mask must be bool or float"
    assert mask.shape[-1] % 8 == 0, "Mask last dim must be a multiple of 8"
    if mask.dtype == torch.bool:
        # Pack every 8 boolean elements into a single byte in the output tensor.
        # Flatten to 1D for straightforward packing
        original_shape = mask.shape
        flat = mask.contiguous().view(-1)
        # Convert boolean to uint8 and group into chunks of 8
        bits = flat.to(torch.uint8).view(-1, 8)

        # Pack 8 bits into one byte (little-endian within a byte: first element -> LSB)
        packed = (
            (~bits[:, 0] & 1) << 0
            | (~bits[:, 1] & 1) << 1
            | (~bits[:, 2] & 1) << 2
            | (~bits[:, 3] & 1) << 3
            | (~bits[:, 4] & 1) << 4
            | (~bits[:, 5] & 1) << 5
            | (~bits[:, 6] & 1) << 6
            | (~bits[:, 7] & 1) << 7
        ).to(torch.uint8)

        # Compute packed last dim size
        last_dim = original_shape[-1]
        packed_last = last_dim // 8
        # Reshape packed to match mask shape, with last dim packed to bytes
        return packed.view(*original_shape[:-1], packed_last)
    else:
        assert mask.dtype == torch.float, "Mask must be bool or float"
        # Pack every 8 boolean elements into a single byte in the output tensor.
        # Flatten to 1D for straightforward packing
        original_shape = mask.shape
        flat = mask.contiguous().view(-1, 8)
        packed = (
            (flat[:, 0] < threshold) << 0
            | (flat[:, 1] < threshold) << 1
            | (flat[:, 2] < threshold) << 2
            | (flat[:, 3] < threshold) << 3
            | (flat[:, 4] < threshold) << 4
            | (flat[:, 5] < threshold) << 5
            | (flat[:, 6] < threshold) << 6
            | (flat[:, 7] < threshold) << 7
        ).to(torch.uint8)

        # Compute packed last dim size
        last_dim = original_shape[-1]
        packed_last = last_dim // 8
        # Reshape packed to match mask shape, with last dim packed to bytes
        return packed.view(*original_shape[:-1], packed_last)


@impl_tracked(m, "sdpa_bitwise_causal_mask_gen")
def sdpa_bitwise_causal_mask_gen(
    positions: torch.Tensor, key_length: int
) -> torch.Tensor:
    """Generate an LSB-first packed causal mask directly from token positions."""
    assert positions.dtype in (
        torch.int32,
        torch.int64,
    ), "Positions must use int32 or int64"
    assert positions.dim() == 1, "Positions must be one-dimensional"
    assert (
        key_length > 0 and key_length % 8 == 0
    ), "Key length must be positive and divisible by 8"
    assert bool(torch.all(positions >= 0)), "Positions must be nonnegative"

    visible_lengths = (
        torch.clamp(positions.to(torch.int64), max=key_length - 1).unsqueeze(1) + 1
    )
    byte_starts = torch.arange(
        0,
        key_length,
        8,
        dtype=torch.int64,
        device=positions.device,
    ).unsqueeze(0)
    visible_bits = torch.clamp(visible_lengths - byte_starts, min=0, max=8)
    return torch.bitwise_and(
        torch.bitwise_left_shift(torch.full_like(visible_bits, 0xFF), visible_bits),
        0xFF,
    ).to(torch.uint8)


@impl_tracked(m, "sdpa_bitwise_causal_mask_gen_bounded")
def sdpa_bitwise_causal_mask_gen_bounded(
    positions: torch.Tensor, key_length: int, block: int
) -> torch.Tensor:
    """The full causal mask of sdpa_bitwise_causal_mask_gen. The runtime kernel
    writes only the keys 0 through the largest position, rounded up to whole
    blocks, and leaves the rest unwritten. The reference consumers read whole
    rows, so the keys past the bound keep their masked bits here."""
    assert block > 0 and block % 8 == 0, "Block must be a positive multiple of 8"
    return sdpa_bitwise_causal_mask_gen(positions, key_length)


@impl_tracked(m, "sdpa_bitwise_ring_mask_gen")
def sdpa_bitwise_ring_mask_gen(
    positions: torch.Tensor, sliding_window: int, cache_length: int
) -> torch.Tensor:
    """Generate an LSB-first ring mask; set bits represent masked cache slots."""
    assert positions.dtype in (torch.int32, torch.int64)
    assert positions.dim() == 1
    assert cache_length > 0 and cache_length % 8 == 0
    assert 0 < sliding_window <= cache_length
    assert bool(torch.all(positions >= 0))
    absolute = positions.to(torch.int64).unsqueeze(1)
    slots = torch.arange(
        0, cache_length, 8, dtype=torch.int64, device=positions.device
    ).unsqueeze(0)
    packed = positions.new_zeros(
        (positions.numel(), cache_length // 8), dtype=torch.uint8
    )
    for bit in range(8):
        distance = (absolute - (slots + bit)) % cache_length
        masked = (distance >= sliding_window) | (distance > absolute)
        packed |= masked.to(torch.uint8) << bit
    return packed


@impl_tracked(m, "slice_scatter_")
def slice_scatter_impl(
    self: torch.Tensor,
    src: torch.Tensor,
    dim: int = 0,
    start: Optional[int] = None,
    end: Optional[int] = None,
    step: int = 1,
) -> torch.Tensor:
    self[:] = torch.ops.aten.slice_scatter.default(self, src, dim, start, end, step)
    return self

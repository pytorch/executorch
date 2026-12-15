# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch
from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.dialect.ops.conv2d import validate_conv2d_args_dtypes
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import (
    MXFPValueType,
    TosaMxTensor,
    TosaMxType,
)
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv


def test_conv2d_block_scaled_tosa_fp_mxfp() -> None:
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP+mxfp")
    ), FakeTensorMode() as mode:
        output = exir_ops.backend.tosa.CONV2D_BLOCK_SCALED.default(
            mode.from_tensor(torch.randn(1, 8, 8, 32, dtype=torch.float8_e4m3fn)),
            mode.from_tensor(torch.randn(1, 8, 8, 1, dtype=torch.float8_e8m0fnu)),
            mode.from_tensor(torch.randn(4, 3, 3, 32, dtype=torch.float8_e4m3fn)),
            mode.from_tensor(torch.randn(4, 3, 3, 1, dtype=torch.float8_e8m0fnu)),
            mode.from_tensor(torch.randn(4, dtype=torch.float32)),
            [1, 1, 1, 1],
            [1, 1],
            [1, 1],
            32,
        )

    assert output.dtype == torch.float32
    assert tuple(output.shape) == (1, 8, 8, 4)


def test_conv2d_block_scaled_tosa_fp_mxfp4() -> None:
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP+mxfp")
    ), FakeTensorMode() as mode:
        output = exir_ops.backend.tosa.CONV2D_BLOCK_SCALED.default(
            mode.from_tensor(torch.zeros(1, 8, 8, 16, dtype=torch.uint8)),
            mode.from_tensor(torch.randn(1, 8, 8, 1, dtype=torch.float8_e8m0fnu)),
            mode.from_tensor(torch.zeros(4, 3, 3, 16, dtype=torch.uint8)),
            mode.from_tensor(torch.randn(4, 3, 3, 1, dtype=torch.float8_e8m0fnu)),
            mode.from_tensor(torch.randn(4, dtype=torch.float32)),
            [1, 1, 1, 1],
            [1, 1],
            [1, 1],
            32,
        )

    assert output.dtype == torch.float32
    assert tuple(output.shape) == (1, 8, 8, 4)


def test_conv2d_block_scaled_invalid_scale_shape() -> None:
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP+mxfp")
    ), FakeTensorMode() as mode:
        with pytest.raises(TosaValueError, match="weight_scale shape"):
            exir_ops.backend.tosa.CONV2D_BLOCK_SCALED.default(
                mode.from_tensor(torch.randn(1, 8, 8, 32, dtype=torch.float8_e4m3fn)),
                mode.from_tensor(torch.randn(1, 8, 8, 1, dtype=torch.float8_e8m0fnu)),
                mode.from_tensor(torch.randn(4, 3, 3, 32, dtype=torch.float8_e4m3fn)),
                mode.from_tensor(torch.randn(4, 3, 3, 2, dtype=torch.float8_e8m0fnu)),
                mode.from_tensor(torch.randn(4, dtype=torch.float32)),
                [1, 1, 1, 1],
                [1, 1],
                [1, 1],
                32,
            )


def test_conv2d_block_scaled_invalid_block_size() -> None:
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP+mxfp")
    ), FakeTensorMode() as mode:
        with pytest.raises(TosaValueError, match="Unsupported block_size 16"):
            exir_ops.backend.tosa.CONV2D_BLOCK_SCALED.default(
                mode.from_tensor(torch.randn(1, 8, 8, 32, dtype=torch.float8_e4m3fn)),
                mode.from_tensor(torch.randn(1, 8, 8, 2, dtype=torch.float8_e8m0fnu)),
                mode.from_tensor(torch.randn(4, 3, 3, 32, dtype=torch.float8_e4m3fn)),
                mode.from_tensor(torch.randn(4, 3, 3, 2, dtype=torch.float8_e8m0fnu)),
                mode.from_tensor(torch.randn(4, dtype=torch.float32)),
                [1, 1, 1, 1],
                [1, 1],
                [1, 1],
                16,
            )


_MX_SPEC = TosaSpecification.create_from_string(
    "TOSA-1.1+FP+mx_common+mx_fp4e2m1fn+mx_fp6e2m3fn+mx_fp6e3m2fn+mx_fp8e4m3fn+mx_fp8e5m2"
)


def _mx_operand(shape, value_type=MXFPValueType.FP4E2M1FN):
    return exir_ops.backend.tosa.CAST.default(
        torch.empty(shape), mx_format=TosaMxType(value_type).type_id
    )


@pytest.mark.parametrize("input_type", list(MXFPValueType))
@pytest.mark.parametrize("weight_type", list(MXFPValueType))
@pytest.mark.parametrize("bias_channels", [None, 1, 4])
def test_mx_conv2d_formats(input_type, weight_type, bias_channels):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        output = exir_ops.backend.tosa.CONV2D.default(
            _mx_operand((1, 8, 8, 32), input_type),
            _mx_operand((4, 3, 3, 32), weight_type),
            torch.empty(bias_channels) if bias_channels is not None else None,
            [1, 1, 1, 1],
            [1, 1],
            [1, 1],
            0,
            0,
            acc_type="FP32",
        )
    assert isinstance(output, FakeTensor)
    assert not isinstance(output, TosaMxTensor)
    assert output.dtype == torch.float32
    assert output.shape == (1, 8, 8, 4)


@pytest.mark.parametrize(
    "stride,pad,dilation,expected",
    [
        ([2, 2], [0, 1, 0, 1], [1, 1], (1, 4, 4, 4)),
        ([2, 2], [0, 0, 0, 0], [1, 1], (1, 3, 3, 4)),
        ([1, 1], [2, 2, 2, 2], [2, 2], (1, 8, 8, 4)),
    ],
)
def test_mx_conv2d_spatial_parameters(stride, pad, dilation, expected):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        output = exir_ops.backend.tosa.CONV2D.default(
            _mx_operand((1, 8, 8, 32)),
            _mx_operand((4, 3, 3, 32)),
            torch.empty(4),
            pad,
            stride,
            dilation,
            0,
            0,
            acc_type="FP32",
        )
    assert output.shape == expected


def test_mx_conv2d_symbolic_padding():
    shape_env = ShapeEnv()
    pad = shape_env.create_unbacked_symint()
    shape_env.constrain_symbol_range(pad.node.expr, compiler_min=-1, compiler_max=3)
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode(shape_env=shape_env):
        output = exir_ops.backend.tosa.CONV2D.default(
            _mx_operand((1, 8, 8, 32)),
            _mx_operand((4, 3, 3, 32)),
            torch.empty(4),
            [pad, 0, 0, 0],
            [1, 1],
            [1, 1],
            0,
            0,
            acc_type="FP32",
        )
    assert output.shape[1].node.expr == pad.node.expr + 6
    assert output.shape[0] == 1
    assert output.shape[2:] == (6, 4)


@pytest.mark.parametrize(
    "input_shape,weight_shape",
    [
        ((1, 8, 32), (4, 3, 3, 32)),
        ((1, 8, 8, 32), (4, 3, 32)),
        ((1, 8, 8, 32), (4, 3, 3, 64)),
    ],
)
def test_mx_conv2d_rejects_shapes(input_shape, weight_shape):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        with pytest.raises(TosaValueError, match="NHWC/OHWI"):
            exir_ops.backend.tosa.CONV2D.default(
                _mx_operand(input_shape),
                _mx_operand(weight_shape),
                torch.empty(4),
                [0, 0, 0, 0],
                [1, 1],
                [1, 1],
                0,
                0,
                acc_type="FP32",
            )


@pytest.mark.parametrize(
    "bias_shape,bias_dtype",
    [((2,), torch.float32), ((4,), torch.bfloat16), ((1, 4), torch.float32)],
)
def test_mx_conv2d_rejects_bias(bias_shape, bias_dtype):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        with pytest.raises(TosaValueError, match="bias"):
            exir_ops.backend.tosa.CONV2D.default(
                _mx_operand((1, 8, 8, 32)),
                _mx_operand((4, 3, 3, 32)),
                torch.empty(bias_shape, dtype=bias_dtype),
                [1, 1, 1, 1],
                [1, 1],
                [1, 1],
                0,
                0,
                acc_type="FP32",
            )


@pytest.mark.parametrize("composite_inputs", [False, True])
def test_conv2d_rejects_composite_bias(composite_inputs):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        if composite_inputs:
            x = _mx_operand((1, 3, 3, 32))
            weight = _mx_operand((32, 1, 1, 32))
        else:
            x = torch.empty(1, 3, 3, 32)
            weight = torch.empty(32, 1, 1, 32)
        bias = _mx_operand((32,))
        with pytest.raises(TosaValueError, match="ordinary bias tensor"):
            exir_ops.backend.tosa.CONV2D.default(
                x, weight, bias, [0, 0, 0, 0], [1, 1], [1, 1], 0, 0, acc_type="FP32"
            )


@pytest.mark.parametrize(
    "stride,pad,dilation,error",
    [
        ([0, 1], [0, 0, 0, 0], [1, 1], "spatial parameters"),
        ([1, 1], [-1, 0, 0, 0], [1, 1], "spatial parameters"),
        ([1, 1], [0, 0, 0, 0], [0, 1], "spatial parameters"),
    ],
)
def test_mx_conv2d_rejects_spatial_parameters(stride, pad, dilation, error):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        with pytest.raises(TosaValueError, match=error):
            exir_ops.backend.tosa.CONV2D.default(
                _mx_operand((1, 8, 8, 32)),
                _mx_operand((4, 3, 3, 32)),
                torch.empty(4),
                pad,
                stride,
                dilation,
                0,
                0,
                acc_type="FP32",
            )


@pytest.mark.parametrize("plain_input", [False, True])
def test_mx_conv2d_requires_two_mx_operands(plain_input):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        x = torch.empty(1, 8, 8, 32) if plain_input else _mx_operand((1, 8, 8, 32))
        w = _mx_operand((4, 3, 3, 32)) if plain_input else torch.empty(4, 3, 3, 32)
        with pytest.raises(TosaValueError, match="TosaMxTensor operand"):
            exir_ops.backend.tosa.CONV2D.default(
                x,
                w,
                torch.empty(4),
                [1, 1, 1, 1],
                [1, 1],
                [1, 1],
                0,
                0,
                acc_type="FP32",
            )


@pytest.mark.parametrize(
    "spec_string", ["TOSA-1.0+FP", "TOSA-1.1+FP+mx_common+mx_fp4e2m1fn"]
)
def test_mx_conv2d_requires_extensions(spec_string):
    with FakeTensorMode():
        with TosaLoweringContext(_MX_SPEC):
            x = _mx_operand((1, 8, 8, 32))
            w = _mx_operand((4, 3, 3, 32), MXFPValueType.FP8E5M2)
        with TosaLoweringContext(TosaSpecification.create_from_string(spec_string)):
            with pytest.raises(TosaValueError, match="does not support"):
                exir_ops.backend.tosa.CONV2D.default(
                    x,
                    w,
                    torch.empty(4),
                    [1, 1, 1, 1],
                    [1, 1],
                    [1, 1],
                    0,
                    0,
                    acc_type="FP32",
                )


@pytest.mark.parametrize("op", ["CONV3D", "DEPTHWISE_CONV2D", "TRANSPOSE_CONV2D"])
def test_mx_conv2d_validation_does_not_enable_other_convolutions(op):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        x = _mx_operand((1, 8, 8, 32))
        weight = _mx_operand((4, 3, 3, 32))
        with pytest.raises(TosaValueError, match=f"not implemented for {op}"):
            validate_conv2d_args_dtypes(_MX_SPEC, x, weight, torch.empty(4), op=op)

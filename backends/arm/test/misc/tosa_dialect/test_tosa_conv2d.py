# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch
from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode


def test_conv2d_tosa_INT():
    sample_inputs = [
        (
            (
                torch.randint(-128, 127, (1, 8, 20, 20), dtype=torch.int8),
                torch.randint(-127, 127, (8, 2, 5, 5), dtype=torch.int8),
                torch.randint(-(2**31), 2**31, (8,), dtype=torch.int32),
                [1, 1],
                [2, 2, 2, 2],
                [1, 1],
            ),
            (1, 11, 20, 8),
            torch.int32,
        ),
        (
            (
                torch.randint(-128, 127, (1, 8, 20, 20), dtype=torch.int8),
                torch.randint(-127, 127, (4, 2, 5, 5), dtype=torch.int8),
                None,
                [2, 2],
                [2, 2, 2, 2],
                [1, 1],
            ),
            (1, 6, 10, 4),
            torch.int32,
        ),
    ]

    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT")
    ), FakeTensorMode() as mode:
        for sample_input, expected_output_shape, expected_output_type in sample_inputs:
            output = exir_ops.backend.tosa.CONV2D.default(
                *tuple(
                    [
                        mode.from_tensor(i) if isinstance(i, torch.Tensor) else i
                        for i in (
                            *sample_input[:3],
                            sample_input[4],
                            sample_input[3],
                            *sample_input[5:],
                        )
                    ]
                ),
                input_zp=0,
                weight_zp=0,
                acc_type="FP32" if sample_input[0].dtype.is_floating_point else "INT32",
            )
            assert (
                output.dtype == expected_output_type
            ), f"Expected output dtype {expected_output_type} but got {output.dtype}"
            assert (
                tuple(output.shape) == expected_output_shape
            ), f"Expected output shape {expected_output_shape} but got {tuple(output.shape)}"


def test_conv2d_invalid_tosa_INT():
    tosa_spec = TosaSpecification.create_from_string("TOSA-1.0+INT")
    sample_inputs = [
        (
            (
                torch.randn((1, 8, 20, 20), dtype=torch.float32),
                torch.randn((8, 2, 5, 5), dtype=torch.float32),
                torch.randn((8,), dtype=torch.float32),
                [1, 1],
                [2, 2, 2, 2],
                [1, 1],
            ),
            TosaValueError,
            f"doesn't support {torch.float32} but found input type {torch.float32}",
        ),
        (
            (
                torch.randint(-128, 127, (1, 8, 20, 20), dtype=torch.int8),
                torch.randn((8, 2, 5, 5), dtype=torch.float32),
                torch.randn((8,), dtype=torch.float32),
                [1, 1],
                [2, 2, 2, 2],
                [1, 1],
            ),
            TosaValueError,
            f"only supports {torch.int8} weights for {torch.int8} input but found {torch.float32}",
        ),
        (
            (
                torch.randint(-128, 127, (1, 8, 20, 20), dtype=torch.int8),
                torch.randint(-127, 127, (8, 2, 5, 5), dtype=torch.int8),
                torch.randn((8,), dtype=torch.float32),
                [1, 1],
                [2, 2, 2, 2],
                [1, 1],
            ),
            TosaValueError,
            f"only supports {torch.int32} bias for {torch.int8} input but found {torch.float32}",
        ),
    ]

    with TosaLoweringContext(tosa_spec), FakeTensorMode() as mode:
        for sample_input, expected_error, expected_error_str in sample_inputs:
            with pytest.raises(expected_error, match=expected_error_str):
                exir_ops.backend.tosa.CONV2D.default(
                    *tuple(
                        [
                            mode.from_tensor(i) if isinstance(i, torch.Tensor) else i
                            for i in (
                                *sample_input[:3],
                                sample_input[4],
                                sample_input[3],
                                *sample_input[5:],
                            )
                        ]
                    ),
                    input_zp=0,
                    weight_zp=0,
                    acc_type=(
                        "FP32" if sample_input[0].dtype.is_floating_point else "INT32"
                    ),
                )


def test_conv2d_tosa_FP():
    sample_inputs = [
        (
            (
                torch.randn((1, 8, 20, 20), dtype=torch.float32),
                torch.randn((8, 2, 5, 5), dtype=torch.float32),
                torch.randn((8,), dtype=torch.float32),
                [1, 1],
                [2, 2, 2, 2],
                [1, 1],
            ),
            (1, 11, 20, 8),
            torch.float32,
        ),
        (
            (
                torch.randn((1, 8, 20, 20), dtype=torch.float32),
                torch.randn((4, 2, 5, 5), dtype=torch.float32),
                None,
                [2, 2],
                [2, 2, 2, 2],
                [1, 1],
            ),
            (1, 6, 10, 4),
            torch.float32,
        ),
    ]

    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+FP")
    ), FakeTensorMode() as mode:
        for sample_input, expected_output_shape, expected_output_type in sample_inputs:
            output = exir_ops.backend.tosa.CONV2D.default(
                *tuple(
                    [
                        mode.from_tensor(i) if isinstance(i, torch.Tensor) else i
                        for i in (
                            *sample_input[:3],
                            sample_input[4],
                            sample_input[3],
                            *sample_input[5:],
                        )
                    ]
                ),
                input_zp=0,
                weight_zp=0,
                acc_type="FP32" if sample_input[0].dtype.is_floating_point else "INT32",
            )
            assert (
                output.dtype == expected_output_type
            ), f"Expected output dtype {expected_output_type} but got {output.dtype}"
            assert (
                tuple(output.shape) == expected_output_shape
            ), f"Expected output shape {expected_output_shape} but got {tuple(output.shape)}"


@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
def test_conv2d_fp16_output_follows_bias(bias_dtype):
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP")
    with TosaLoweringContext(spec), FakeTensorMode():
        x = torch.empty(1, 2, 2, 2, dtype=torch.float16)
        weight = torch.empty(2, 1, 1, 2, dtype=x.dtype)
        bias = torch.empty(2, dtype=bias_dtype)
        output = exir_ops.backend.tosa.CONV2D.default(
            x, weight, bias, [0] * 4, [1, 1], [1, 1], 0, 0, acc_type="FP32"
        )
        assert output.dtype == bias_dtype


def test_conv2d_fp8_output_dtype():
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+fp8e4m3")
    with TosaLoweringContext(spec), FakeTensorMode():
        x = torch.empty(1, 2, 2, 2, dtype=torch.float8_e4m3fn)
        weight = torch.empty(2, 1, 1, 2, dtype=x.dtype)
        args = (x, weight, None, [0] * 4, [1, 1], [1, 1], 0, 0)
        conv = exir_ops.backend.tosa.CONV2D.default
        assert conv(*args, acc_type="FP16").dtype == torch.float16
        bias = torch.empty(2, dtype=torch.float32)
        with pytest.raises(TosaValueError, match="FP16 accumulation"):
            conv(x, weight, bias, *args[3:], acc_type="FP16")

    spec = TosaSpecification.create_from_string("TOSA-1.0+FP+fp8e4m3")
    with TosaLoweringContext(spec), pytest.raises(
        TosaValueError, match="FP32 accumulation"
    ):
        conv(*args, acc_type="FP32")


def test_conv2d_invalid_tosa_FP():
    tosa_spec = TosaSpecification.create_from_string("TOSA-1.0+FP")
    sample_inputs = [
        (
            (
                torch.randint(-127, 127, (1, 8, 20, 20), dtype=torch.int8),
                torch.randn((8, 2, 5, 5), dtype=torch.float32),
                torch.randn((8,), dtype=torch.float32),
                [1, 1],
                [2, 2, 2, 2],
                [1, 1],
            ),
            TosaValueError,
            f"doesn't support {torch.int8} but found input type {torch.int8}",
        ),
        (
            (
                torch.randn((1, 8, 20, 20), dtype=torch.float32),
                torch.randn((8, 2, 5, 5), dtype=torch.float16),
                torch.randn((8,), dtype=torch.float32),
                [1, 1],
                [2, 2, 2, 2],
                [1, 1],
            ),
            TosaValueError,
            f"requires weights {torch.float16} to be of the same type as input {torch.float32}",
        ),
        (
            (
                torch.randn((1, 8, 20, 20), dtype=torch.float32),
                torch.randn((8, 2, 5, 5), dtype=torch.float32),
                torch.randn((8,), dtype=torch.float16),
                [1, 1],
                [2, 2, 2, 2],
                [1, 1],
            ),
            TosaValueError,
            "FP32 accumulation and torch.float16 output",
        ),
    ]

    with TosaLoweringContext(tosa_spec), FakeTensorMode() as mode:
        for sample_input, expected_error, expected_error_str in sample_inputs:
            with pytest.raises(expected_error, match=expected_error_str):
                exir_ops.backend.tosa.CONV2D.default(
                    *tuple(
                        [
                            mode.from_tensor(i) if isinstance(i, torch.Tensor) else i
                            for i in (
                                *sample_input[:3],
                                sample_input[4],
                                sample_input[3],
                                *sample_input[5:],
                            )
                        ]
                    ),
                    input_zp=0,
                    weight_zp=0,
                    acc_type=(
                        "FP32" if sample_input[0].dtype.is_floating_point else "INT32"
                    ),
                )

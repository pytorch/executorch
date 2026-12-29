# Copyright 2026 Arm Limited and/or its affiliates.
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
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.utils._pytree import tree_map_only


def _fake_tensor(dtype: torch.dtype, mode: FakeTensorMode) -> torch.Tensor:
    return mode.from_tensor(torch.empty((2, 3), dtype=dtype))


_DATA_LAYOUT_OPS = [
    pytest.param(
        lambda x: exir_ops.backend.tosa.CONCAT.default([x, x], axis=0),
        (4, 3),
        id="concat",
    ),
    pytest.param(
        lambda x: exir_ops.backend.tosa.PAD.default(
            x, [1, 2, 3, 4], value=x.new_zeros((1,))
        ),
        (5, 10),
        id="pad",
    ),
    pytest.param(
        lambda x: exir_ops.backend.tosa.RESHAPE.default(x, [3, 2]),
        (3, 2),
        id="reshape",
    ),
    pytest.param(
        lambda x: exir_ops.backend.tosa.REVERSE.default(x, axis=0),
        (2, 3),
        id="reverse",
    ),
    pytest.param(
        lambda x: exir_ops.backend.tosa.SLICE.default(x, [0, 1], [2, 2]),
        (2, 2),
        id="slice",
    ),
    pytest.param(
        lambda x: exir_ops.backend.tosa.TILE.default(x, [1, 2]),
        (2, 6),
        id="tile",
    ),
    pytest.param(
        lambda x: exir_ops.backend.tosa.TRANSPOSE.default(x, [1, 0]),
        (3, 2),
        id="transpose",
    ),
]

_POSITIVE_DTYPES = [
    pytest.param("TOSA-1.1+FP", torch.float32, id="fp32"),
    pytest.param("TOSA-1.1+INT", torch.int32, id="int32"),
    pytest.param("TOSA-1.1+FP", torch.bool, id="bool"),
    pytest.param("TOSA-1.1+INT+int64", torch.int64, id="int64"),
    pytest.param("TOSA-1.1+FP+bf16", torch.bfloat16, id="bf16"),
    pytest.param("TOSA-1.1+FP+fp8e4m3", torch.float8_e4m3fn, id="fp8e4m3"),
    pytest.param("TOSA-1.1+FP+fp8e5m2", torch.float8_e5m2, id="fp8e5m2"),
]


@pytest.mark.parametrize("spec,dtype", _POSITIVE_DTYPES)
@pytest.mark.parametrize("op,expected_shape", _DATA_LAYOUT_OPS)
def test_data_layout_ops_positive(op, expected_shape, spec, dtype) -> None:
    with TosaLoweringContext(
        TosaSpecification.create_from_string(spec)
    ), FakeTensorMode() as mode:
        output = op(_fake_tensor(dtype, mode))

    assert output.dtype == dtype
    assert tuple(output.shape) == expected_shape


@pytest.mark.parametrize(
    "op,error_match",
    [
        pytest.param(
            lambda x: exir_ops.backend.tosa.CONCAT.default([x, x], axis=2),
            "out of range",
            id="concat",
        ),
        pytest.param(
            lambda x: exir_ops.backend.tosa.PAD.default(
                x, [0, -1, 0, 0], value=x.new_zeros((1,))
            ),
            "non-negative",
            id="pad",
        ),
        pytest.param(
            lambda x: exir_ops.backend.tosa.RESHAPE.default(x, [-2, -3]),
            "Negative dimension",
            id="reshape",
        ),
        pytest.param(
            lambda x: exir_ops.backend.tosa.REVERSE.default(x, axis=2),
            "out of range",
            id="reverse",
        ),
        pytest.param(
            lambda x: exir_ops.backend.tosa.SLICE.default(x, [0, 0], [2, 0]),
            r"Expected start \+ size",
            id="slice",
        ),
        pytest.param(
            lambda x: exir_ops.backend.tosa.TILE.default(x, [0, 1]),
            "TILE multiples must be positive",
            id="tile",
        ),
        pytest.param(
            lambda x: exir_ops.backend.tosa.TRANSPOSE.default(x, [0, 0]),
            "Invalid permutation",
            id="transpose",
        ),
    ],
)
def test_data_layout_ops_reject_invalid_arguments(op, error_match) -> None:
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP")
    ), FakeTensorMode() as mode:
        with pytest.raises(TosaValueError, match=error_match):
            op(_fake_tensor(torch.float32, mode))


@pytest.mark.parametrize("op,expected_shape", _DATA_LAYOUT_OPS)
def test_data_layout_ops_reject_int64_without_extension(op, expected_shape) -> None:
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP")
    ), FakeTensorMode() as mode:
        with pytest.raises(TosaValueError, match="Unsupported dtype"):
            op(_fake_tensor(torch.int64, mode))


def test_int16_data_layout_dtype_support_follows_tosa_spec() -> None:
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT")
    ), FakeTensorMode() as mode:
        x = _fake_tensor(torch.int16, mode)

        assert exir_ops.backend.tosa.RESHAPE.default(x, [3, 2]).dtype == torch.int16
        assert exir_ops.backend.tosa.REVERSE.default(x, axis=0).dtype == torch.int16
        assert exir_ops.backend.tosa.TILE.default(x, [1, 1]).dtype == torch.int16

        with pytest.raises(TosaValueError, match="Unsupported dtype"):
            exir_ops.backend.tosa.CONCAT.default([x, x], axis=0)

    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16")
    ), FakeTensorMode() as mode:
        x = _fake_tensor(torch.int16, mode)
        assert exir_ops.backend.tosa.CONCAT.default([x, x], axis=0).dtype == torch.int16


def test_pad_rejects_wrong_padding_length() -> None:
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+FP")
    ), FakeTensorMode() as mode:
        with pytest.raises(TosaValueError, match="Padding length"):
            exir_ops.backend.tosa.PAD.default(
                mode.from_tensor(torch.randn((2, 3), dtype=torch.float32)),
                [1, 2],
                value=torch.zeros(1),
            )


def test_reshape_rejects_size_change():
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP")
    ), FakeTensorMode() as mode:
        with pytest.raises(TosaValueError, match="same number of elements"):
            exir_ops.backend.tosa.RESHAPE.default(
                mode.from_tensor(torch.randn((2, 3), dtype=torch.float32)),
                [5],
            )


@pytest.mark.parametrize(
    "format_name", ["f4e2m1", "fp6e2m3", "fp6e3m2", "f8e4m3", "f8e5m2"]
)
@pytest.mark.parametrize(
    "operation", ["reshape", "transpose", "slice", "concat-final", "concat-outer"]
)
def test_composite_layout_preserves_codes_and_scales(format_name, operation):
    from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType

    tensor_type = TosaMxType.from_payload_format(format_name)
    packing = 2 if format_name == "f4e2m1" else 1
    payload = (
        torch.arange(2 * 3 * 128 // packing)
        .to(torch.uint8)
        .reshape(2, 3, 128 // packing)
    )
    scales = torch.arange(24).to(torch.uint8).reshape(2, 3, 4)
    x = TosaMxTensor(
        payload.view(tensor_type.payload_dtype),
        scales.view(torch.float8_e8m0fnu),
        tensor_type,
    )
    spec = TosaSpecification.create_from_string(
        f"TOSA-1.1+FP+mx_common+{tensor_type.format_extension}"
    )
    tosa = exir_ops.backend.tosa
    kwargs: dict[str, int] = {}
    with TosaLoweringContext(spec):
        if operation == "reshape":
            target, args = tosa.RESHAPE.default, (x, [12, 64])
            expected_payload, expected_scales = payload.reshape(
                12, 64 // packing
            ), scales.reshape(12, 2)
        elif operation == "transpose":
            target, args = tosa.TRANSPOSE.default, (x, [1, 0, 2])
            expected_payload, expected_scales = payload.permute(
                1, 0, 2
            ), scales.permute(1, 0, 2)
        elif operation == "slice":
            target, args = tosa.SLICE.default, (x, [0, 1, 32], [2, 2, 64])
            expected_payload, expected_scales = (
                payload[:, 1:, 32 // packing : 96 // packing],
                scales[:, 1:, 1:3],
            )
        else:
            axis = 2 if operation == "concat-final" else 0
            other_scales = scales + 1
            other = TosaMxTensor(
                x.payload, other_scales.view(x.scales.dtype), tensor_type
            )
            target, args = tosa.CONCAT.default, ([x, other],)
            kwargs = {"axis": axis}
            expected_payload, expected_scales = torch.cat(
                [payload, payload], dim=axis
            ), torch.cat([scales, other_scales], dim=axis)
        actual = target(*args, **kwargs)
    torch.testing.assert_close(
        actual.payload.view(torch.uint8), expected_payload, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual.scales.view(torch.uint8), expected_scales, rtol=0, atol=0
    )
    with FakeTensorMode() as mode, TosaLoweringContext(spec):
        fake_args = tree_map_only(TosaMxTensor, mode.from_tensor, args)
        fake_output = target(*fake_args, **kwargs)
        assert isinstance(fake_output, TosaMxTensor)
        assert isinstance(fake_output.payload, FakeTensor)
        assert isinstance(fake_output.scales, FakeTensor)
        assert fake_output.shape == actual.shape
        assert fake_output.mx_type == actual.mx_type
        assert fake_output.payload.shape == actual.payload.shape
        assert fake_output.scales.shape == actual.scales.shape


@pytest.mark.parametrize(
    "operation",
    [
        lambda op, x: op.RESHAPE.default(x, [24, 16]),
        lambda op, x: op.TRANSPOSE.default(x, [0, 2, 1]),
        lambda op, x: op.SLICE.default(x, [0, 0, 16], [2, 3, 32]),
        lambda op, x: op.SLICE.default(x, [0, 0, 0], [2, 3, 16]),
    ],
)
def test_composite_layout_rejects_split_blocks(operation):
    from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType

    tensor_type = TosaMxType.from_payload_format("f4e2m1")
    x = TosaMxTensor(
        torch.empty(2, 3, 32, dtype=torch.uint8),
        torch.empty(2, 3, 2, dtype=torch.float8_e8m0fnu),
        tensor_type,
    )
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+mx_common+mx_fp4e2m1fn")
    with TosaLoweringContext(spec), pytest.raises(ValueError):
        operation(exir_ops.backend.tosa, x)


@pytest.mark.parametrize(
    "format_name", ["f4e2m1", "fp6e2m3", "fp6e3m2", "f8e4m3", "f8e5m2"]
)
@pytest.mark.parametrize("operation", ["reshape", "transpose", "slice", "concat"])
def test_conversion_commutes_with_whole_block_layout(format_name, operation):
    from executorch.backends.arm.ao_ext.mxfp import (
        _quantize_tosa_reference,
        mxfp_str_to_dtype,
    )
    from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType

    torch.manual_seed(3)
    x = torch.randn(2, 3, 128)
    x[0, 0, :32] = 0
    x[1, 0, :32] *= 128
    tensor_type = TosaMxType.from_payload_format(format_name)
    dtype = mxfp_str_to_dtype(format_name)
    qx = TosaMxTensor(*_quantize_tosa_reference(x, dtype, 32), tensor_type)
    spec = TosaSpecification.create_from_string(
        f"TOSA-1.1+FP+mx_common+{tensor_type.format_extension}"
    )
    op = exir_ops.backend.tosa
    with TosaLoweringContext(spec):
        if operation == "reshape":
            floating = x.reshape(12, 64)
            actual = op.RESHAPE.default(qx, [12, 64])
        elif operation == "transpose":
            floating = x.permute(1, 0, 2)
            actual = op.TRANSPOSE.default(qx, [1, 0, 2])
        elif operation == "slice":
            floating = x[:, 1:, 32:96]
            actual = op.SLICE.default(qx, [0, 1, 32], [2, 2, 64])
        else:
            other = x * 256
            qother = TosaMxTensor(
                *_quantize_tosa_reference(other, dtype, 32), tensor_type
            )
            floating = torch.cat([x, other], dim=-1)
            actual = op.CONCAT.default([qx, qother], axis=2)
    payload, scales = _quantize_tosa_reference(floating, dtype, 32)
    torch.testing.assert_close(
        actual.payload.view(torch.uint8), payload.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual.scales.view(torch.uint8), scales.view(torch.uint8), rtol=0, atol=0
    )


def test_composite_concat_rejects_incompatible_types():
    from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType

    values = [
        TosaMxTensor(
            torch.empty(2, 64, dtype=torch.uint8),
            torch.empty(2, 2, dtype=torch.float8_e8m0fnu),
            TosaMxType.from_payload_format(fmt),
        )
        for fmt in ("fp6e2m3", "fp6e3m2")
    ]
    spec = TosaSpecification.create_from_string(
        "TOSA-1.1+FP+mx_common+mx_fp6e2m3fn+mx_fp6e3m2fn"
    )
    with TosaLoweringContext(spec), pytest.raises(
        ValueError, match="matching complete types"
    ):
        exir_ops.backend.tosa.CONCAT.default(values, axis=1)

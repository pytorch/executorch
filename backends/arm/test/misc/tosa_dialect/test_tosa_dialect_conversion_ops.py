# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch
from executorch.backends.arm.constants import MAX_RANK
from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.dialect.ops import conversion_ops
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


def test_cast_tosa_int() -> None:
    tosa_spec = TosaSpecification.create_from_string("TOSA-1.0+INT")

    with TosaLoweringContext(tosa_spec), FakeTensorMode() as mode:
        input_tensor = mode.from_tensor(torch.ones((2, 3), dtype=torch.int8))
        output = exir_ops.backend.tosa.CAST.default(input_tensor, torch.int32)

    assert output.dtype == torch.int32
    assert tuple(output.shape) == (2, 3)


def test_cast_rejects_unsupported_profile_dtype_pair() -> None:
    tosa_spec = TosaSpecification.create_from_string("TOSA-1.0+INT")

    with TosaLoweringContext(tosa_spec), FakeTensorMode() as mode:
        input_tensor = mode.from_tensor(torch.ones((2, 3), dtype=torch.int8))
        with pytest.raises(TosaValueError, match="Unsupported CAST"):
            exir_ops.backend.tosa.CAST.default(input_tensor, torch.float32)


@pytest.mark.parametrize("profile", ("TOSA-1.0+FP", "TOSA-1.1+FP+bf16"))
@pytest.mark.parametrize(
    "input_dtype,output_dtype", ((torch.int16, torch.int32), (torch.bool, torch.int8))
)
def test_cast_rejects_integer_helpers_in_float_profile(
    profile, input_dtype, output_dtype
):
    tosa_spec = TosaSpecification.create_from_string(profile)

    with TosaLoweringContext(tosa_spec), FakeTensorMode():
        with pytest.raises(TosaValueError, match="Unsupported CAST"):
            exir_ops.backend.tosa.CAST.default(
                torch.empty((2, 3), dtype=input_dtype), output_dtype
            )


@pytest.mark.parametrize("value_type", list(MXFPValueType))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cast_to_mx(value_type, dtype):
    tensor_type = TosaMxType(value_type)
    spec = TosaSpecification.create_from_string(
        f"TOSA-1.1+FP+mx_common+{tensor_type.format_extension}+bf16"
    )
    with TosaLoweringContext(spec), FakeTensorMode():
        value = exir_ops.backend.tosa.CAST.default(
            torch.empty(2, 64, dtype=dtype), mx_format=tensor_type.type_id
        )
    assert isinstance(value, TosaMxTensor)
    assert isinstance(value.payload, FakeTensor)
    assert isinstance(value.scales, FakeTensor)
    assert value.mx_type == tensor_type
    assert value.shape == (2, 64)
    assert value.dtype == torch.float32
    assert value.payload.shape == (
        2,
        32 if value_type is MXFPValueType.FP4E2M1FN else 64,
    )
    assert value.payload.dtype == tensor_type.payload_dtype
    assert value.scales.shape == (2, 2)
    assert value.scales.dtype == torch.float8_e8m0fnu


@pytest.mark.parametrize("value_type", list(MXFPValueType))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cast_from_mx(value_type, dtype):
    tensor_type = TosaMxType(value_type)
    spec = TosaSpecification.create_from_string(
        f"TOSA-1.1+FP+mx_common+{tensor_type.format_extension}+bf16"
    )
    with TosaLoweringContext(spec), FakeTensorMode():
        value = exir_ops.backend.tosa.CAST.default(
            torch.empty(2, 64), mx_format=tensor_type.type_id
        )
        output = exir_ops.backend.tosa.CAST.default(value, dtype)
    assert isinstance(output, FakeTensor)
    assert not isinstance(output, TosaMxTensor)
    assert output.shape == (2, 64)
    assert output.dtype == dtype


@pytest.mark.parametrize("shape", [(), (2, 0), (2, 33), (1,) * MAX_RANK + (32,)])
def test_mx_cast_rejects_invalid_shapes(shape):
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+mx_common+mx_fp4e2m1fn")
    with TosaLoweringContext(spec), FakeTensorMode():
        with pytest.raises(TosaValueError, match="block-aligned final axis"):
            exir_ops.backend.tosa.CAST.default(
                torch.empty(shape), mx_format="bs32_fp8ue8m0_fp4e2m1fn_t"
            )


@pytest.mark.parametrize("dtype", [torch.float16, torch.int8])
def test_mx_cast_rejects_unsupported_input_dtype(dtype):
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+mx_common+mx_fp4e2m1fn")
    with TosaLoweringContext(spec), FakeTensorMode():
        with pytest.raises(TosaValueError, match="FP32 or BF16 input"):
            exir_ops.backend.tosa.CAST.default(
                torch.empty(2, 32, dtype=dtype), mx_format="bs32_fp8ue8m0_fp4e2m1fn_t"
            )


@pytest.mark.parametrize(
    "spec_string",
    [
        "TOSA-1.0+FP",
        "TOSA-1.1+INT",
        "TOSA-1.1+FP+mxfp",
        "TOSA-1.1+FP+mx_common+mx_fp8e5m2",
    ],
)
def test_mx_cast_requires_extensions(spec_string):
    with TosaLoweringContext(
        TosaSpecification.create_from_string(spec_string)
    ), FakeTensorMode():
        with pytest.raises(TosaValueError, match="does not support"):
            exir_ops.backend.tosa.CAST.default(
                torch.empty(2, 32), mx_format="bs32_fp8ue8m0_fp4e2m1fn_t"
            )


def test_mx_cast_bf16_requires_extension():
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+mx_common+mx_fp4e2m1fn")
    with TosaLoweringContext(spec), FakeTensorMode():
        with pytest.raises(TosaValueError, match=r"\+bf16"):
            exir_ops.backend.tosa.CAST.default(
                torch.empty(2, 32, dtype=torch.bfloat16),
                mx_format="bs32_fp8ue8m0_fp4e2m1fn_t",
            )
        value = exir_ops.backend.tosa.CAST.default(
            torch.empty(2, 32), mx_format="bs32_fp8ue8m0_fp4e2m1fn_t"
        )
        with pytest.raises(TosaValueError, match=r"\+bf16"):
            exir_ops.backend.tosa.CAST.default(value, torch.bfloat16)


@pytest.mark.parametrize(
    "kwargs", [{}, {"dtype": torch.float32, "mx_format": "bs32_fp8ue8m0_fp4e2m1fn_t"}]
)
def test_cast_requires_one_destination_type(kwargs):
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP")
    ), FakeTensorMode():
        with pytest.raises(TosaValueError, match="exactly one"):
            exir_ops.backend.tosa.CAST.default(torch.empty(2, 32), **kwargs)


def test_mx_cast_rejects_unknown_type():
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP")
    ), FakeTensorMode():
        with pytest.raises(ValueError, match="Unsupported TOSA MX type identifier"):
            exir_ops.backend.tosa.CAST.default(torch.empty(2, 32), mx_format="fp4")


def test_mx_cast_rejects_real_execution():
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+mx_common+mx_fp4e2m1fn")
    with TosaLoweringContext(spec):
        with pytest.raises(NotImplementedError, match="fake execution only"):
            conversion_ops.CAST(
                torch.empty(2, 32), mx_format="bs32_fp8ue8m0_fp4e2m1fn_t"
            )

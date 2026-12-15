# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode


@pytest.mark.parametrize(
    "dtype",
    [
        torch.bool,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ],
)
@pytest.mark.parametrize("shape", [[], [1], [2, 2]])
def test_const_eager_values(dtype, shape):
    values = (
        [False, True, True, False]
        if dtype == torch.bool
        else [-1.5, 0.25, 3.125, 0.0] if dtype.is_floating_point else [-2, 1, 3, 0]
    )
    if not shape or shape == [1]:
        values = values[:1]
    spec = TosaSpecification.create_from_string("TOSA-1.0+INT+FP+int16+bf16")
    with TosaLoweringContext(spec):
        result = exir_ops.backend.tosa.CONST.default(values, shape, dtype)
    expected = torch.tensor(values, dtype=dtype).reshape(shape)
    torch.testing.assert_close(result, expected)


def test_const_fake_values():
    with FakeTensorMode():
        result = exir_ops.backend.tosa.CONST.default([1, 2], [2], torch.int32)
    assert isinstance(result, FakeTensor)
    assert result.shape == (2,)
    assert result.dtype == torch.int32


@pytest.mark.parametrize("fake", [False, True])
def test_const_rejects_mismatched_values(fake):
    with FakeTensorMode() if fake else torch.no_grad():
        with pytest.raises(ValueError, match="CONST values must match its shape"):
            exir_ops.backend.tosa.CONST.default([1], [2], torch.int32)

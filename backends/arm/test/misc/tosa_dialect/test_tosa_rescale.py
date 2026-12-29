# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch

from executorch.backends.arm._passes.tosa_lowering_utils import rescale_tensor
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"input_unsigned": False, "output_unsigned": False},
    ],
)
def test_rescale_real_impl_with_and_without_kwargs(kwargs):
    input_tensor = torch.tensor(
        [[1, -2, 3], [4, 0, -5]],
        dtype=torch.int32,
    )

    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT")
    ), FakeTensorMode() as mode:
        fake_output = rescale_tensor(
            mode.from_tensor(input_tensor),
            torch.int32,
            [1.0],
            0,
            0,
            **kwargs,
        )

    assert isinstance(fake_output, FakeTensor)
    assert fake_output.dtype == torch.int32
    assert tuple(fake_output.shape) == tuple(input_tensor.shape)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        output = rescale_tensor(
            input_tensor,
            torch.int32,
            [1.0],
            0,
            0,
            **kwargs,
        )

    assert not isinstance(output, FakeTensor)
    assert output.dtype == torch.int32
    assert tuple(output.shape) == tuple(input_tensor.shape)
    assert torch.equal(output, input_tensor)


def test_scale16_identity_rescale_saturates_full_int32_domain():
    """Scale16 avoids the scale32 input-range limit while narrowing INT32."""
    values = torch.tensor(
        [-(2**31), -32769, -32768, -1, 0, 32767, 32768, 2**31 - 1],
        dtype=torch.int32,
    )
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        actual = exir_ops.backend.tosa.RESCALE.default(
            values, [1 << 14], [14], 0, 0, dtype=torch.int16, scale32=False
        )
    assert torch.equal(actual, values.clamp(-32768, 32767).to(torch.int16))

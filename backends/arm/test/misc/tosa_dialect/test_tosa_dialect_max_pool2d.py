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


@pytest.mark.parametrize("nan_mode", [None, "PROPAGATE", "IGNORE"])
def test_max_pool2d_nan_mode(nan_mode):
    value = torch.tensor([[[[float("nan")], [1.0]], [[2.0], [3.0]]]])
    kwargs = {} if nan_mode is None else {"nan_mode": nan_mode}
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+FP")):
        result = exir_ops.backend.tosa.MAX_POOL2D.default(
            value, [2, 2], [2, 2], [0] * 4, **kwargs
        )
    if nan_mode == "IGNORE":
        assert result.item() == 3.0
    else:
        assert result.isnan().item()

# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm._passes.tosa_lowering_utils import get_zero_points
from executorch.backends.arm.tosa.mapping import TosaSpecialDtype
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode


@pytest.mark.parametrize("per_channel", [False, True])
def test_int4_zero_point_is_scalar_and_preserves_logical_dtype(per_channel):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    weight = graph.placeholder("weight")
    with FakeTensorMode():
        source.meta["val"] = torch.empty((2, 3), dtype=torch.int8)
        weight.meta["val"] = torch.empty((3, 4), dtype=torch.int8)
    weight.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT4
    node = graph.call_function(exir_ops.edge.aten.mm.default, (source, weight))
    node.meta["input_qparams"] = {
        0: QuantArgs(0.5, 0, -128, 127, torch.int8),
        1: QuantArgs(
            [0.5] * 3 if per_channel else 0.5,
            [0] * 3 if per_channel else 0,
            -8,
            7,
            torch.int8,
            per_channel=per_channel,
        ),
    }
    activation_zp, weight_zp = get_zero_points(node, (source, weight))
    assert activation_zp == weight_zp == 0
    assert not graph.find_nodes(
        op="call_function", target=exir_ops.backend.tosa.CONST.default
    )

# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import pytest
import torch
from executorch.backends.arm.test.common import parametrize, xfail_type
from executorch.backends.cortex_m.passes.aten_to_cortex_m_pass import AtenToCortexMPass
from executorch.backends.cortex_m.test.tester import (
    CortexMTester,
    McuTestCase,
    ramp_tensor,
)

from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode


class CortexMSelfMinimum(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_minimum_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 2,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_minimum_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def forward(self, x):
        return torch.minimum(x, x)


class CortexMTensorMinimum(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_minimum_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 3,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 3,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_minimum_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def forward(self, x, y):
        return torch.minimum(x, y)


test_cases = {
    "self_rank_1": McuTestCase(
        CortexMSelfMinimum(),
        (ramp_tensor(-5, 5, (10,)),),
    ),
    "self_rank_3": McuTestCase(
        CortexMSelfMinimum(),
        (ramp_tensor(-10, 10, (2, 3, 4)),),
    ),
    "tensor_small": McuTestCase(
        CortexMTensorMinimum(),
        (
            torch.tensor([[1.0, -2.0], [3.5, -4.5]]),
            torch.tensor([[0.5, -3.0], [3.0, -4.0]]),
        ),
    ),
    "tensor_rand": McuTestCase(
        CortexMTensorMinimum(),
        (
            torch.rand(2, 2, 2) * 4 - 2,
            torch.rand(2, 2, 2) * 4 - 2,
        ),
    ),
    "broadcast": McuTestCase(
        CortexMTensorMinimum(),
        (
            ramp_tensor(-2, 2, (2, 1, 2)),
            ramp_tensor(-3, 3, (1, 2, 1)),
        ),
    ),
    "scalar_lhs_channels_last": McuTestCase(
        CortexMTensorMinimum(),
        (
            torch.tensor(0.0),
            ramp_tensor(-4, 4, (1, 3, 2, 4)).contiguous(
                memory_format=torch.channels_last
            ),
        ),
    ),
    "broadcast_rank4": McuTestCase(
        CortexMTensorMinimum(),
        (
            ramp_tensor(-4, 4, (1, 2, 3, 1)),
            ramp_tensor(-6, 6, (4, 1, 1, 3)),
        ),
    ),
    "broadcast_height_channels_last": McuTestCase(
        CortexMTensorMinimum(),
        (
            torch.full((1, 2, 2, 2), 15.0).contiguous(
                memory_format=torch.channels_last
            ),
            torch.tensor([[[[1.0, 2.0]], [[11.0, 12.0]]]]).contiguous(
                memory_format=torch.channels_last
            ),
        ),
    ),
}


xfails: dict[str, xfail_type] = {}


@parametrize("test_case", test_cases, xfails=xfails)
def test_dialect_minimum(test_case, cortex_m_target):
    tester = CortexMTester(
        test_case.model, test_case.example_inputs, target_config=cortex_m_target
    )
    tester.test_dialect(
        test_case.model.ops_before_transforms, test_case.model.ops_after_transforms
    )


@parametrize("test_case", test_cases, xfails=xfails)
def test_implementation_minimum(test_case, cortex_m_target):
    tester = CortexMTester(
        test_case.model, test_case.example_inputs, target_config=cortex_m_target
    )
    tester.test_implementation()


@pytest.mark.parametrize("op_name", ["minimum", "maximum"])
@pytest.mark.parametrize(
    "rhs_shape, supported",
    [
        pytest.param((2, 1, 1, 1, 2), False, id="rank-five"),
        pytest.param((1, 2, 2, 3), False, id="mixed-order"),
        pytest.param((2, 2, 3), False, id="incompatible-lower-rank"),
        pytest.param((1, 2, 1, 1), True, id="channel-bias"),
        pytest.param((3,), True, id="width-vector"),
    ],
)
def test_minmax_broadcast_lowering(op_name, rhs_shape, supported, cortex_m_target):
    if len(rhs_shape) == 5:
        lhs = torch.empty(rhs_shape, dtype=torch.int8)
    else:
        lhs = torch.empty(
            (1, 2, 2, 3), dtype=torch.int8, memory_format=torch.channels_last
        )
    rhs = torch.empty(rhs_shape, dtype=torch.int8)
    aten_op = getattr(torch, op_name)
    cortex_m_op = getattr(torch.ops.cortex_m, op_name).default

    class Binary(torch.nn.Module):
        def forward(self, x, y):
            return aten_op(x, y)

    with FakeTensorMode() as mode:
        fake_lhs, fake_rhs = mode.from_tensor(lhs), mode.from_tensor(rhs)
        if supported:
            out = cortex_m_op(fake_lhs, fake_rhs)
            assert out.shape == lhs.shape
            assert out.dim_order() == lhs.dim_order()
        else:
            with pytest.raises(AssertionError, match="requires rank <=4"):
                cortex_m_op(fake_lhs, fake_rhs)

    program = to_edge(torch.export.export(Binary(), (lhs, rhs))).exported_program()
    result = AtenToCortexMPass(program, cortex_m_target)(program.graph_module)
    dialect = exir_ops.edge.cortex_m if supported else exir_ops.edge.aten
    target = getattr(dialect, op_name).default
    assert any(node.target == target for node in result.graph_module.graph.nodes)

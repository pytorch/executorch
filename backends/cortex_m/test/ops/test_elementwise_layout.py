# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.cortex_m.test.tester import CortexMQuantize, CortexMTester
from executorch.backends.cortex_m.utils import is_channel_broadcast
from executorch.exir.dialects._ops import ops as exir_ops


class BinaryOp(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x, y):
        return self.op(x, y)


class ChannelBroadcast(BinaryOp):
    def forward(self, x, y):
        return self.op(x, y).contiguous()


def _assert_quantized_op(tester, op):
    name = "add" if op is torch.sub else op.__name__
    target = getattr(exir_ops.edge.cortex_m, f"quantized_{name}").default
    graph = tester.get_artifact().exported_program().graph
    assert sum(node.target == target for node in graph.nodes) == 1


def _check_implementation(model, inputs, op, target):
    tester = CortexMTester(model, inputs, target)
    tester.quantize().export().to_edge().run_passes()
    _assert_quantized_op(tester, op)
    tester.to_executorch().serialize()
    tester.run_method_and_compare_outputs(inputs=inputs, qtol=1, atol=1e-3)


def _check_lowering_rejection(model, inputs, op, target):
    tester = CortexMTester(model, inputs, target)
    tester.quantize().export().to_edge()
    name = "add" if op is torch.sub else op.__name__
    with pytest.raises(Exception, match="_CortexMLoweringPass") as raised:
        tester.run_passes()
    cause = raised.value
    while cause.__cause__ is not None:
        cause = cause.__cause__
    assert isinstance(cause, AssertionError), cause
    assert f"Cortex-M quantized_{name}: unsupported input storage" in str(cause)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
def test_implementation_elementwise_layout(op, cortex_m_target):
    values = torch.arange(1, 25, dtype=torch.float32).reshape(1, 3, 2, 4)
    x = (values - 12).contiguous(memory_format=torch.channels_last)
    y = values.flip([2]).contiguous(memory_format=torch.channels_last)
    _check_implementation(BinaryOp(op), (x, y), op, cortex_m_target)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
@pytest.mark.parametrize(
    "lhs_format,rhs_format",
    [
        pytest.param(torch.contiguous_format, torch.channels_last, id="mixed_layout"),
        pytest.param(
            torch.channels_last, torch.contiguous_format, id="mixed_layout_reversed"
        ),
    ],
)
def test_dialect_rejects_mixed_elementwise_layout(
    op, lhs_format, rhs_format, cortex_m_target
):
    values = torch.arange(1, 25, dtype=torch.float32).reshape(1, 3, 2, 4)
    x = (values - 12).contiguous(memory_format=lhs_format)
    y = values.flip([2]).contiguous(memory_format=rhs_format)
    _check_lowering_rejection(BinaryOp(op), (x, y), op, cortex_m_target)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
def test_implementation_channel_broadcast_layout(op, cortex_m_target):
    x = torch.full((1, 3, 2, 4), 4.0).contiguous(memory_format=torch.channels_last)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    _check_implementation(ChannelBroadcast(op), (x, bias), op, cortex_m_target)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
def test_dialect_rejects_channel_broadcast_with_noninnermost_channels(
    op, cortex_m_target
):
    x = torch.full((1, 2, 3, 4), 4.0).transpose(1, 2)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    _check_lowering_rejection(ChannelBroadcast(op), (x, bias), op, cortex_m_target)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
def test_dialect_channel_broadcast_empty_batch(op, cortex_m_target):
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
    x = x.contiguous(memory_format=torch.channels_last)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    inputs = (x[:0], bias)
    tester = CortexMTester(BinaryOp(op), inputs, cortex_m_target)
    tester.quantize(CortexMQuantize(calibration_samples=[(x, bias)]))
    tester.export().to_edge().run_passes()
    _assert_quantized_op(tester, op)
    graph = tester.get_artifact().exported_program().graph
    (output,) = graph.output_node().args[0]
    assert output.meta["val"].shape == op(*inputs).shape


@pytest.mark.parametrize(
    "op,broadcast",
    [
        ("quantized_add", False),
        ("quantized_mul", False),
        ("quantized_div", False),
        ("quantized_add", True),
        ("quantized_mul", True),
    ],
)
def test_meta_rejects_unsupported_arithmetic_layout(op, broadcast):
    lhs = torch.empty((1, 2, 3, 4), dtype=torch.int8, device="meta")
    if broadcast:
        lhs = lhs.transpose(1, 2)
        rhs = lhs.new_empty((1, 3, 1, 1))
    else:
        rhs = lhs.contiguous(memory_format=torch.channels_last)
    args = {
        "quantized_add": (lhs, 0, 1, 0, rhs, 0, 1, 0, 0, 1, 0, -128, 127),
        "quantized_mul": (lhs, 0, rhs, 0, 0, 1, 0),
        "quantized_div": (lhs, 0, rhs, 0, 0, 1.0),
    }
    with pytest.raises(AssertionError, match="unsupported input storage orders"):
        getattr(torch.ops.cortex_m, op)(*args[op])


def test_zero_channels_do_not_hide_incompatible_batches():
    assert not is_channel_broadcast(torch.empty(2, 0, 1, 1), torch.empty(3, 0, 1, 1))


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
@pytest.mark.parametrize("channels", [0, 3])
def test_dialect_unsupported_broadcast_stays_in_aten(op, channels, cortex_m_target):
    x = torch.rand(2, channels, 2, 4)
    y = torch.rand(2, channels, 1, 1)
    tester = CortexMTester(BinaryOp(op), (x, y), cortex_m_target)
    tester.quantize().export()
    expected = tester.get_artifact().module()(x, y)
    tester.to_edge().run_passes()
    program = tester.get_artifact().exported_program()
    target = getattr(exir_ops.edge.aten, op.__name__).Tensor
    assert any(node.target == target for node in program.graph.nodes)
    torch.testing.assert_close(program.module()(x, y), expected)
    tester.to_executorch().serialize()

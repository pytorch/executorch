# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.cortex_m.test.tester import (
    CortexMQuantize,
    CortexMRunPasses,
    CortexMTester,
)
from executorch.exir.dialects._ops import ops as exir_ops


class BinaryOp(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x, y):
        return self.op(x, y)


class ContiguousOutput(BinaryOp):
    def forward(self, x, y):
        return self.op(x, y).contiguous()


def _assert_quantized_op(tester, op):
    target = {
        torch.add: exir_ops.edge.cortex_m.quantized_add.default,
        torch.sub: exir_ops.edge.cortex_m.quantized_add.default,
        torch.mul: exir_ops.edge.cortex_m.quantized_mul.default,
        torch.div: exir_ops.edge.cortex_m.quantized_div.default,
    }[op]
    graph = tester.get_artifact().exported_program().graph
    kernels = [node for node in graph.nodes if node.target == target]
    assert len(kernels) == 1, f"Expected one {target}, found {len(kernels)}"
    return kernels[0]


def _check_implementation(model, inputs, op, target):
    tester = CortexMTester(model, inputs, target)
    tester.quantize().export().to_edge().run_passes()
    _assert_quantized_op(tester, op)
    tester.to_executorch().serialize()
    tester.run_method_and_compare_outputs(inputs=inputs, qtol=1, atol=1e-3)


def _check_layout_copy(model, inputs, op, target, *, expect_copy=True, explicit=False):
    tester = CortexMTester(model, inputs, target)
    tester.quantize(CortexMQuantize(use_explicit_layout=explicit)).export()
    expected = tester.get_artifact().module()(*inputs)
    tester.to_edge().run_passes(CortexMRunPasses(target, use_explicit_layout=explicit))
    kernel = _assert_quantized_op(tester, op)
    program = tester.get_artifact().exported_program()
    nodes = list(program.graph.nodes)
    eager_order = model(*inputs).dim_order()
    assert kernel.meta["val"].dim_order() == eager_order
    if len(inputs) == 1 and not expect_copy:
        assert all(n.target != exir_ops.edge.aten.full.default for n in nodes)
    assert sum(
        n.target == exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        for n in kernel.all_input_nodes
    ) == int(expect_copy)
    scale = next(
        n.args[1]
        for n in nodes
        if n.target == exir_ops.edge.cortex_m.dequantize_per_tensor.default
    )
    actual = program.module()(*inputs)
    assert actual.dim_order() == eager_order
    torch.testing.assert_close(actual, expected, atol=scale + 1e-5, rtol=0)
    tester.to_executorch().serialize()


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
def test_dialect_aligns_mixed_elementwise_layout(
    op, lhs_format, rhs_format, cortex_m_target
):
    values = torch.arange(1, 25, dtype=torch.float32).reshape(1, 3, 2, 4)
    x = (values - 12).contiguous(memory_format=lhs_format)
    y = values.flip([2]).contiguous(memory_format=rhs_format)
    _check_layout_copy(BinaryOp(op), (x, y), op, cortex_m_target)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
def test_implementation_channel_broadcast_layout(op, cortex_m_target):
    x = torch.full((1, 3, 2, 4), 4.0).contiguous(memory_format=torch.channels_last)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    _check_implementation(ContiguousOutput(op), (x, bias), op, cortex_m_target)
    if op is torch.sub:
        _check_implementation(ContiguousOutput(op), (bias, x), op, cortex_m_target)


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
    assert output.meta["val"].dim_order() == inputs[0].dim_order()


@pytest.mark.parametrize(
    "op,broadcast",
    [
        ("quantized_add", False),
        ("quantized_mul", False),
        ("quantized_div", False),
        ("quantized_add", True),
        ("quantized_mul", True),
        ("quantized_div", True),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_rejects_unsupported_arithmetic_layout(op, broadcast, device):
    lhs = torch.empty((1, 2, 3, 4), dtype=torch.int8, device=device)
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
    kernels = {
        "quantized_add": torch.ops.cortex_m.quantized_add,
        "quantized_mul": torch.ops.cortex_m.quantized_mul,
        "quantized_div": torch.ops.cortex_m.quantized_div,
    }
    with pytest.raises(AssertionError, match="unsupported input storage orders"):
        kernels[op](*args[op])


@pytest.mark.parametrize("batch", [0, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_meta_zero_channels(batch, reverse):
    full = torch.empty((batch, 0, 1, 1), dtype=torch.int8, device="meta")
    bias = full.new_empty((1, 0, 1, 1))
    x, y = (bias, full) if reverse else (full, bias)
    out = torch.ops.cortex_m.quantized_add(x, 0, 1, 0, y, 0, 1, 0, 0, 1, 0, -128, 127)
    assert out.shape == full.shape


@pytest.mark.parametrize("shape", [(1, 3, 1, 1), (1, 1, 2, 4)])
def test_meta_singleton_layout(shape):
    x = torch.empty(shape, dtype=torch.int8, device="meta")
    y = x.to(memory_format=torch.channels_last)
    out = torch.ops.cortex_m.quantized_mul(x, 0, y, 0, 0, 1, 0)
    assert out.shape == shape
    assert out.dim_order() == y.dim_order()


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
@pytest.mark.parametrize("channels", [0, 3])
@pytest.mark.parametrize("explicit", [False, True])
def test_dialect_unsupported_broadcast_stays_in_aten(
    op, channels, explicit, cortex_m_target
):
    x = torch.rand(2, channels, 2, 4).to(memory_format=torch.channels_last)
    y = torch.rand(1 if explicit else 2, channels, 1, 1)
    tester = CortexMTester(BinaryOp(op), (x, y), cortex_m_target)
    tester.quantize(CortexMQuantize(use_explicit_layout=explicit)).export()
    expected = tester.get_artifact().module()(x, y)
    tester.to_edge().run_passes(
        CortexMRunPasses(cortex_m_target, use_explicit_layout=explicit)
    )
    program = tester.get_artifact().exported_program()
    _assert_aten_arithmetic(program, op)
    torch.testing.assert_close(program.module()(x, y), expected)
    tester.to_executorch().serialize()


def _assert_aten_arithmetic(program, op):
    target = {
        torch.add: exir_ops.edge.aten.add.Tensor,
        torch.sub: exir_ops.edge.aten.sub.Tensor,
        torch.mul: exir_ops.edge.aten.mul.Tensor,
        torch.div: exir_ops.edge.aten.div.Tensor,
    }[op]
    assert any(node.target == target for node in program.graph.nodes)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_dialect_channels_last_full_like(op, reverse, explicit, cortex_m_target):
    class Fill(torch.nn.Module):
        def forward(self, x):
            fill = torch.full_like(x, 2.0)
            return op(fill, x) if reverse else op(x, fill)

    x = (1 + torch.rand(1, 3, 2, 4)).contiguous(memory_format=torch.channels_last)
    _check_layout_copy(
        Fill(), (x,), op, cortex_m_target, expect_copy=False, explicit=explicit
    )


def test_dialect_vector_minus_channels_last(cortex_m_target):
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
    x = x.contiguous(memory_format=torch.channels_last)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    _check_layout_copy(
        BinaryOp(torch.sub),
        (bias, x),
        torch.sub,
        cortex_m_target,
        expect_copy=False,
    )


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
def test_implementation_mixed_layout(op, cortex_m_target):
    x = torch.arange(1, 25, dtype=torch.float32).reshape(1, 3, 2, 4)
    y = x.flip([2]).contiguous(memory_format=torch.channels_last)
    _check_implementation(BinaryOp(op), (x, y), op, cortex_m_target)


def test_implementation_fill_before_conv(cortex_m_target):
    class FillConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 1)

        def forward(self, x):
            return self.conv(torch.full_like(x, 2.0) - x)

    x = torch.rand(1, 3, 2, 4).contiguous(memory_format=torch.channels_last)
    model = FillConv().eval().to(memory_format=torch.channels_last)
    _check_implementation(model, (x,), torch.sub, cortex_m_target)


@pytest.mark.parametrize(
    "implementation", [False, True], ids=["dialect", "implementation"]
)
def test_full_like_channel_broadcast(implementation, cortex_m_target):
    class FillBias(torch.nn.Module):
        def forward(self, x, bias):
            return torch.full_like(x, 2.0) + bias

    x = torch.rand(1, 3, 2, 4).contiguous(memory_format=torch.channels_last)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    if implementation:
        _check_implementation(FillBias(), (x, bias), torch.add, cortex_m_target)
    else:
        _check_layout_copy(
            FillBias(), (x, bias), torch.add, cortex_m_target, expect_copy=False
        )


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("transposed", [False, True], ids=["nchw", "nhcw"])
def test_dialect_channel_broadcast_fallback(op, reverse, transposed, cortex_m_target):
    if transposed:
        x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4).transpose(1, 2)
    else:
        x = torch.arange(48, dtype=torch.float32).reshape(2, 3, 2, 4)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    inputs = (bias, x) if reverse else (x, bias)
    tester = CortexMTester(BinaryOp(op), inputs, cortex_m_target)
    tester.quantize().export()
    expected = tester.get_artifact().module()(*inputs)
    tester.to_edge().run_passes()
    program = tester.get_artifact().exported_program()
    _assert_aten_arithmetic(program, op)
    actual = program.module()(*inputs)
    assert actual.dim_order() == op(*inputs).dim_order()
    torch.testing.assert_close(actual, expected)
    assert all(
        node.target != exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        for node in program.graph.nodes
    )
    tester.to_executorch().serialize()


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
def test_implementation_contiguous_channel_broadcast(op, cortex_m_target):
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    tester = CortexMTester(BinaryOp(op), (x, bias), cortex_m_target)
    tester.test_implementation()


def test_dialect_shared_layout_copy(cortex_m_target):
    class SharedInput(torch.nn.Module):
        def forward(self, x, y, z):
            return x + y, z * y

    x = torch.rand(1, 3, 2, 4).contiguous(memory_format=torch.channels_last)
    inputs = (x, torch.rand(x.shape), torch.rand_like(x))
    tester = CortexMTester(SharedInput(), inputs, cortex_m_target)
    tester.quantize().export()
    expected = tester.get_artifact().module()(*inputs)
    tester.to_edge().run_passes()
    program = tester.get_artifact().exported_program()
    copies = [
        n
        for n in program.graph.nodes
        if n.target == exir_ops.edge.dim_order_ops._to_dim_order_copy.default
    ]
    assert len(copies) == 1
    assert set(copies[0].users) == {
        _assert_quantized_op(tester, op) for op in (torch.add, torch.mul)
    }
    actual = program.module()(*inputs)
    for output, reference in zip(actual, expected, strict=True):
        assert output.dim_order() == reference.dim_order()
        torch.testing.assert_close(output, reference, atol=0.01, rtol=0)
    tester.to_executorch().serialize()


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
@pytest.mark.parametrize("rank", [4, 5])
def test_dialect_unsupported_output_order_stays_in_aten(op, rank, cortex_m_target):
    if rank == 4:
        x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4).transpose(1, 2)
    else:
        x = torch.rand(1, 3, 2, 4, 5).contiguous(memory_format=torch.channels_last_3d)
    y = torch.ones(x.shape)
    tester = CortexMTester(BinaryOp(op), (x, y), cortex_m_target)
    tester.quantize().export()
    expected = tester.get_artifact().module()(x, y)
    tester.to_edge().run_passes()
    program = tester.get_artifact().exported_program()
    _assert_aten_arithmetic(program, op)
    actual = program.module()(x, y)
    assert actual.dim_order() == op(x, y).dim_order()
    torch.testing.assert_close(actual, expected)
    tester.to_executorch().serialize()


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(
    "activation_fn", [None, torch.relu, torch.nn.functional.hardtanh]
)
def test_dialect_permuted_broadcast_fallback(
    op, reverse, transpose, activation_fn, cortex_m_target
):
    class Permuted(torch.nn.Module):
        def forward(self, x, bias):
            activation = x.transpose(1, 3) if transpose else x.permute(0, 3, 1, 2)
            if activation_fn is not None:
                activation = activation_fn(activation)
            return op(bias, activation) if reverse else op(activation, bias)

    inputs = (torch.rand(1, 2, 4, 3), torch.rand(1, 3, 1, 1))
    tester = CortexMTester(Permuted(), inputs, cortex_m_target)
    tester.quantize().export()
    expected = tester.get_artifact().module()(*inputs)
    tester.to_edge().run_passes()
    program = tester.get_artifact().exported_program()
    _assert_aten_arithmetic(program, op)
    torch.testing.assert_close(program.module()(*inputs), expected)
    tester.to_executorch().serialize()


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
def test_dialect_contiguous_fill_first(op, cortex_m_target):
    class FillFirst(torch.nn.Module):
        def forward(self, x):
            return op(torch.full((1, 3, 2, 4), 2.0), x)

    x = (1 + torch.rand(1, 3, 2, 4)).contiguous(memory_format=torch.channels_last)
    _check_layout_copy(FillFirst(), (x,), op, cortex_m_target)


@pytest.mark.parametrize("split", [torch.chunk, torch.split])
def test_dialect_split_channel_broadcast(split, cortex_m_target):
    class SplitBias(torch.nn.Module):
        def forward(self, x, bias):
            return split(x, 2, dim=1)[0] + bias

    x = torch.rand(1, 4, 2, 4).contiguous(memory_format=torch.channels_last)
    bias = torch.rand(1, 2, 1, 1)
    tester = CortexMTester(SplitBias(), (x, bias), cortex_m_target)
    tester.quantize().export()
    expected = tester.get_artifact().module()(x, bias)
    tester.to_edge().run_passes()
    program = tester.get_artifact().exported_program()
    _assert_aten_arithmetic(program, torch.add)
    torch.testing.assert_close(program.module()(x, bias), expected)
    tester.to_executorch().serialize()


def test_dialect_indirect_fill_broadcast(cortex_m_target):
    class CatBias(torch.nn.Module):
        def forward(self, x, bias):
            return torch.cat([x, torch.zeros_like(x)], 1) + bias

    x = torch.rand(1, 3, 2, 4).contiguous(memory_format=torch.channels_last)
    bias = torch.rand(1, 6, 1, 1)
    _check_layout_copy(
        CatBias(), (x, bias), torch.add, cortex_m_target, expect_copy=False
    )


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
def test_dialect_full_like_mixed_layout(op, cortex_m_target):
    class FillFirst(torch.nn.Module):
        def forward(self, x, y):
            return op(torch.full_like(x, 2.0), y)

    x = torch.rand(1, 3, 2, 4).contiguous(memory_format=torch.channels_last)
    y = 1 + torch.rand(x.shape)
    _check_layout_copy(FillFirst(), (x, y), op, cortex_m_target)


def test_dialect_channel_broadcast_after_conv(cortex_m_target):
    class ConvBias(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, x, bias):
            return self.conv(x.permute(0, 3, 1, 2)) + bias

    model = ConvBias().eval().to(memory_format=torch.channels_last)
    inputs = (torch.rand(1, 5, 5, 3), torch.rand(1, 4, 1, 1))
    tester = CortexMTester(model, inputs, cortex_m_target)
    tester.quantize().export().to_edge().run_passes()
    _assert_quantized_op(tester, torch.add)
    tester.to_executorch().serialize()


def test_dialect_shared_channels_last_fill(cortex_m_target):
    class SharedFill(torch.nn.Module):
        def forward(self, x, a, b):
            fill = torch.full_like(x, 2.0)
            return fill + a, fill * b

    x = torch.rand(1, 3, 2, 4).contiguous(memory_format=torch.channels_last)
    inputs = (x, torch.rand(1, 3, 1, 1), torch.rand(1, 3, 1, 1))
    tester = CortexMTester(SharedFill(), inputs, cortex_m_target)
    tester.quantize().export().to_edge().run_passes()
    graph = tester.get_artifact().exported_program().graph
    fills = [n for n in graph.nodes if n.target == exir_ops.edge.aten.fill.Scalar]
    assert len(fills) == 1
    assert set(fills[0].users) == {
        _assert_quantized_op(tester, op) for op in (torch.add, torch.mul)
    }
    tester.to_executorch().serialize()

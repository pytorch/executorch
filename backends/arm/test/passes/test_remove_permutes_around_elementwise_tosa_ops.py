# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace
from typing import cast

import torch
from executorch.backends.arm._passes.remove_permutes_around_elementwise_tosa_ops import (
    RemovePermutesAroundElementwiseTosaOps,
)
from executorch.backends.arm._passes.tosa_lowering_utils import create_rescale_node
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.backends.transforms.remove_permutes_around_elementwise_ops import (
    RemovePermutesAroundElementwiseOps,
)
from executorch.exir import ExportedProgram
from executorch.exir.dialects._ops import ops as exir_ops

TOSA_INT_SPEC = TosaSpecification.create_from_string("TOSA-1.0+INT")
TOSA_FP_SPEC = TosaSpecification.create_from_string("TOSA-1.0+FP")
PERMUTE_TARGET = exir_ops.edge.aten.permute_copy.default
RESCALE_TARGET = exir_ops.backend.tosa.RESCALE.default
MUL_TARGET = exir_ops.edge.aten.mul.Tensor
ADD_TARGET = exir_ops.edge.aten.add.Tensor
SUB_TARGET = exir_ops.edge.aten.sub.Tensor
VIEW_TARGET = exir_ops.edge.aten.view_copy.default
ERF_TARGET = exir_ops.edge.aten.erf.default


def _fake_exported_program(*constant_input_names: str) -> ExportedProgram:
    return cast(
        ExportedProgram,
        SimpleNamespace(
            graph_signature=SimpleNamespace(
                inputs_to_buffers={},
                inputs_to_lifted_tensor_constants={},
                inputs_to_parameters={name: name for name in constant_input_names},
            )
        ),
    )


def _count_nodes(graph_module: torch.fx.GraphModule, target) -> int:
    return sum(
        1
        for node in graph_module.graph.nodes
        if node.op == "call_function" and node.target == target
    )


def test_constant_input_cache_refreshes_for_reused_pass() -> None:
    first_graph = torch.fx.Graph()
    first_constant = first_graph.placeholder("first_constant")
    first_constant.meta["val"] = torch.randn(1)
    first_graph.output(first_constant)

    second_graph = torch.fx.Graph()
    second_constant = second_graph.placeholder("second_constant")
    second_constant.meta["val"] = torch.randn(1)
    second_graph.output(second_constant)

    remove_permutes = RemovePermutesAroundElementwiseTosaOps(
        _fake_exported_program("first_constant")
    )
    remove_permutes.call(torch.fx.GraphModule({}, first_graph))
    assert remove_permutes._is_constant(first_constant)

    remove_permutes.exported_program = _fake_exported_program("second_constant")
    remove_permutes.call(torch.fx.GraphModule({}, second_graph))
    assert remove_permutes._is_constant(second_constant)
    assert not remove_permutes._is_constant(first_constant)


def test_extra_permutable_ops_makes_op_permutable() -> None:
    """Ops in extra_permutable_ops are permutable in the base pass."""

    def build() -> torch.fx.GraphModule:
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.zeros(1, 3, 4, 5, dtype=torch.int32)
        permute_in = graph.create_node(
            "call_function",
            PERMUTE_TARGET,
            args=(x, [0, 2, 3, 1]),
        )
        permute_in.meta["val"] = torch.zeros(1, 4, 5, 3, dtype=torch.int32)
        rescale = create_rescale_node(
            graph,
            args=(permute_in, torch.int8, [1.0], 0, 0),
        )
        permute_out = graph.create_node(
            "call_function",
            PERMUTE_TARGET,
            args=(rescale, [0, 3, 1, 2]),
        )
        permute_out.meta["val"] = torch.zeros(1, 3, 4, 5, dtype=torch.int8)
        graph.output(permute_out)
        return torch.fx.GraphModule({}, graph)

    # RESCALE is not permutable by default, so the boundary permutes stay.
    baseline = RemovePermutesAroundElementwiseOps().call(build())
    assert not baseline.modified
    assert _count_nodes(baseline.graph_module, PERMUTE_TARGET) == 2

    # Supplying RESCALE via extra_permutable_ops lets the region collapse.
    with TosaLoweringContext(TOSA_INT_SPEC):
        result = RemovePermutesAroundElementwiseOps(
            extra_permutable_ops={RESCALE_TARGET}
        ).call(build())
    assert result.modified
    assert _count_nodes(result.graph_module, PERMUTE_TARGET) == 0
    assert _count_nodes(result.graph_module, RESCALE_TARGET) == 1


def test_remove_permutes_around_rescale_tosa_INT() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.zeros(1, 3, 4, 5, dtype=torch.int32)

    permute_in = graph.create_node(
        "call_function",
        PERMUTE_TARGET,
        args=(x, [0, 2, 3, 1]),
    )
    permute_in.meta["val"] = torch.zeros(1, 4, 5, 3, dtype=torch.int32)
    rescale = create_rescale_node(
        graph,
        args=(permute_in, torch.int8, [1.0], 0, 0),
    )
    permute_out = graph.create_node(
        "call_function",
        PERMUTE_TARGET,
        args=(rescale, [0, 3, 1, 2]),
    )
    graph.output(permute_out)

    graph_module = torch.fx.GraphModule({}, graph)

    with TosaLoweringContext(TOSA_INT_SPEC):
        result = RemovePermutesAroundElementwiseTosaOps(_fake_exported_program()).call(
            graph_module
        )

    assert result.modified
    assert _count_nodes(result.graph_module, PERMUTE_TARGET) == 0
    assert _count_nodes(result.graph_module, RESCALE_TARGET) == 1


def test_terminal_sink_view_broadcast_is_optimized_tosa_INT() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.zeros(1, 4, 1, 1, dtype=torch.int32)
    direct = graph.placeholder("direct")
    direct.meta["val"] = torch.zeros(1, 8, 4, dtype=torch.int8)

    permute = graph.create_node("call_function", PERMUTE_TARGET, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.zeros(1, 1, 1, 4, dtype=torch.int32)
    mul = graph.create_node("call_function", MUL_TARGET, args=(permute, permute))
    mul.meta["val"] = torch.zeros(1, 1, 1, 4, dtype=torch.int32)
    sink = graph.create_node("call_function", VIEW_TARGET, args=(mul, [1, 1, 4]))
    sink.meta["val"] = torch.zeros(1, 1, 4, dtype=torch.int32)
    rescale = create_rescale_node(
        graph,
        args=(sink, torch.int8, [1.0], 0, 0),
    )
    sub = graph.create_node("call_function", SUB_TARGET, args=(direct, rescale))
    sub.meta["val"] = torch.zeros(1, 8, 4, dtype=torch.int8)
    graph.output(sub)

    graph_module = torch.fx.GraphModule({}, graph)
    with TosaLoweringContext(TOSA_INT_SPEC):
        result = RemovePermutesAroundElementwiseTosaOps(_fake_exported_program()).call(
            graph_module
        )

    assert result.modified
    assert _count_nodes(result.graph_module, PERMUTE_TARGET) == 0
    assert sub.args == (direct, rescale)


def test_remove_permutes_around_singleton_view_and_gate_region_tosa_INT() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.randn(1, 8, 4)
    gate_source = graph.placeholder("gate_source")
    gate_source.meta["val"] = torch.randn(1, 1, 1, 4)
    skip = graph.placeholder("skip")
    skip.meta["val"] = torch.randn(1, 8, 4)

    layout_in = graph.create_node("call_function", PERMUTE_TARGET, args=(x, [0, 2, 1]))
    layout_in.meta["val"] = torch.randn(1, 4, 8)
    clamp = graph.create_node(
        "call_function", exir_ops.edge.aten.clamp.default, args=(layout_in, 0, None)
    )
    clamp.meta["val"] = torch.randn(1, 4, 8)

    pool_view = graph.create_node(
        "call_function", VIEW_TARGET, args=(clamp, [1, 4, 8, 1])
    )
    pool_view.meta["val"] = torch.randn(1, 4, 8, 1)
    pool_layout = graph.create_node(
        "call_function", PERMUTE_TARGET, args=(pool_view, [0, 2, 3, 1])
    )
    pool_layout.meta["val"] = torch.randn(1, 8, 1, 4)

    gate = graph.create_node(
        "call_function", VIEW_TARGET, args=(gate_source, [1, 4, 1])
    )
    gate.meta["val"] = torch.randn(1, 4, 1)
    gated = graph.create_node("call_function", MUL_TARGET, args=(clamp, gate))
    gated.meta["val"] = torch.randn(1, 4, 8)

    skip_layout = graph.create_node(
        "call_function", PERMUTE_TARGET, args=(skip, [0, 2, 1])
    )
    skip_layout.meta["val"] = torch.randn(1, 4, 8)
    residual = graph.create_node("call_function", ADD_TARGET, args=(gated, skip_layout))
    residual.meta["val"] = torch.randn(1, 4, 8)
    layout_out = graph.create_node(
        "call_function", PERMUTE_TARGET, args=(residual, [0, 2, 1])
    )
    layout_out.meta["val"] = torch.randn(1, 8, 4)
    graph.output((pool_layout, layout_out))

    graph_module = torch.fx.GraphModule({}, graph)
    inputs = (
        torch.randn(1, 8, 4),
        torch.randn(1, 1, 1, 4),
        torch.randn(1, 8, 4),
    )
    expected = graph_module(*inputs)

    with TosaLoweringContext(TOSA_INT_SPEC):
        result = RemovePermutesAroundElementwiseTosaOps(_fake_exported_program()).call(
            graph_module
        )

    assert result.modified
    assert _count_nodes(result.graph_module, PERMUTE_TARGET) == 0
    assert pool_view.args[1] == [1, 8, 1, 4]
    assert gate.args[1] == [1, 1, 4]
    actual = result.graph_module(*inputs)
    torch.testing.assert_close(actual, expected)


def test_remove_permutes_around_rescaled_singleton_gate_region_tosa_INT() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.zeros(1, 8, 4, dtype=torch.int32)
    gate_source = graph.placeholder("gate_source")
    gate_source.meta["val"] = torch.zeros(1, 1, 1, 4, dtype=torch.int16)

    layout_in = graph.create_node("call_function", PERMUTE_TARGET, args=(x, [0, 2, 1]))
    layout_in.meta["val"] = torch.zeros(1, 4, 8, dtype=torch.int32)
    clamp = graph.create_node(
        "call_function", exir_ops.edge.aten.clamp.default, args=(layout_in, 0, None)
    )
    clamp.meta["val"] = torch.zeros(1, 4, 8, dtype=torch.int32)
    gate = graph.create_node(
        "call_function", VIEW_TARGET, args=(gate_source, [1, 4, 1])
    )
    gate.meta["val"] = torch.zeros(1, 4, 1, dtype=torch.int16)
    rescaled_gate = create_rescale_node(graph, args=(gate, torch.int32, [1.0], 0, 0))
    gated = graph.create_node("call_function", MUL_TARGET, args=(clamp, rescaled_gate))
    gated.meta["val"] = torch.zeros(1, 4, 8, dtype=torch.int32)
    layout_out = graph.create_node(
        "call_function", PERMUTE_TARGET, args=(gated, [0, 2, 1])
    )
    layout_out.meta["val"] = torch.zeros(1, 8, 4, dtype=torch.int32)
    graph.output(layout_out)

    with TosaLoweringContext(TOSA_INT_SPEC):
        result = RemovePermutesAroundElementwiseTosaOps(_fake_exported_program()).call(
            torch.fx.GraphModule({}, graph)
        )

    assert result.modified
    assert _count_nodes(result.graph_module, PERMUTE_TARGET) == 0
    assert gate.args[1] == [1, 1, 4]


def test_remove_permutes_around_amax_reduction_region_tosa_INT() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.randn(1, 8, 4)

    layout_in = graph.create_node("call_function", PERMUTE_TARGET, args=(x, [0, 2, 1]))
    layout_in.meta["val"] = torch.randn(1, 4, 8)
    clamp = graph.create_node(
        "call_function", exir_ops.edge.aten.clamp.default, args=(layout_in, 0, None)
    )
    clamp.meta["val"] = torch.randn(1, 4, 8)

    conv_layout = graph.create_node(
        "call_function", PERMUTE_TARGET, args=(clamp, [0, 2, 1])
    )
    conv_layout.meta["val"] = torch.randn(1, 8, 4)
    maximum = graph.create_node(
        "call_function", exir_ops.edge.aten.amax.default, args=(clamp, 2, True)
    )
    maximum.meta["val"] = torch.randn(1, 4, 1)
    centered = graph.create_node("call_function", SUB_TARGET, args=(clamp, maximum))
    centered.meta["val"] = torch.randn(1, 4, 8)
    stats_layout = graph.create_node(
        "call_function", PERMUTE_TARGET, args=(centered, [0, 2, 1])
    )
    stats_layout.meta["val"] = torch.randn(1, 8, 4)
    graph.output((conv_layout, stats_layout))

    graph_module = torch.fx.GraphModule({}, graph)
    inputs = (torch.randn(1, 8, 4),)
    expected = graph_module(*inputs)

    with TosaLoweringContext(TOSA_INT_SPEC):
        result = RemovePermutesAroundElementwiseTosaOps(_fake_exported_program()).call(
            graph_module
        )

    assert result.modified
    assert _count_nodes(result.graph_module, PERMUTE_TARGET) == 0
    assert maximum.args[1] == 1
    actual = result.graph_module(*inputs)
    torch.testing.assert_close(actual, expected)


def test_remove_permutes_around_gelu_with_folded_scalar_constants_tosa_FP() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.randn(1, 2, 3, 4)

    scalar_constants = []
    for i in range(3):
        const = graph.placeholder(f"c_scalar_{i}")
        const.meta["val"] = torch.randn(1, 1, 1, 1)
        scalar_constants.append(const)

    permute_in = graph.create_node(
        "call_function",
        PERMUTE_TARGET,
        args=(x, [0, 2, 3, 1]),
    )
    permute_in.meta["val"] = torch.randn(1, 3, 4, 2)
    mul_0 = graph.create_node(
        "call_function",
        MUL_TARGET,
        args=(permute_in, scalar_constants[0]),
    )
    mul_0.meta["val"] = torch.randn(1, 3, 4, 2)
    erf = graph.create_node("call_function", ERF_TARGET, args=(mul_0,))
    erf.meta["val"] = torch.randn(1, 3, 4, 2)
    add = graph.create_node(
        "call_function",
        ADD_TARGET,
        args=(erf, scalar_constants[1]),
    )
    add.meta["val"] = torch.randn(1, 3, 4, 2)
    mul_1 = graph.create_node(
        "call_function",
        MUL_TARGET,
        args=(add, scalar_constants[2]),
    )
    mul_1.meta["val"] = torch.randn(1, 3, 4, 2)
    mul_2 = graph.create_node(
        "call_function",
        MUL_TARGET,
        args=(permute_in, mul_1),
    )
    mul_2.meta["val"] = torch.randn(1, 3, 4, 2)
    permute_out = graph.create_node(
        "call_function",
        PERMUTE_TARGET,
        args=(mul_2, [0, 3, 1, 2]),
    )
    permute_out.meta["val"] = torch.randn(1, 2, 3, 4)
    graph.output(permute_out)

    graph_module = torch.fx.GraphModule({}, graph)

    with TosaLoweringContext(TOSA_FP_SPEC):
        result = RemovePermutesAroundElementwiseTosaOps(_fake_exported_program()).call(
            graph_module
        )

    assert result.modified
    # The scalar constants are numel-1 (1,1,1,1): layout-invariant, so they are
    # left wired directly with no compensating permute, and every permute in the
    # region cancels.
    assert _count_nodes(result.graph_module, PERMUTE_TARGET) == 0
    assert _count_nodes(result.graph_module, ERF_TARGET) == 1


def test_remove_permutes_skips_stale_shared_boundary_subgraph_tosa_FP() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.randn(1, 16, 16, 8)

    channel_const = graph.placeholder("p_layer_norm_weight")
    channel_const.meta["val"] = torch.randn(1, 1, 1, 8)

    permute_in = graph.create_node(
        "call_function",
        PERMUTE_TARGET,
        args=(x, [0, 3, 1, 2]),
    )
    permute_in.meta["val"] = torch.randn(1, 8, 16, 16)
    first_mul = graph.create_node(
        "call_function",
        MUL_TARGET,
        args=(permute_in, permute_in),
    )
    first_mul.meta["val"] = torch.randn(1, 8, 16, 16)
    shared_permute = graph.create_node(
        "call_function",
        PERMUTE_TARGET,
        args=(first_mul, [0, 2, 3, 1]),
    )
    shared_permute.meta["val"] = torch.randn(1, 16, 16, 8)
    second_mul = graph.create_node(
        "call_function",
        MUL_TARGET,
        args=(shared_permute, channel_const),
    )
    second_mul.meta["val"] = torch.randn(1, 16, 16, 8)
    permute_out = graph.create_node(
        "call_function",
        PERMUTE_TARGET,
        args=(second_mul, [0, 3, 1, 2]),
    )
    permute_out.meta["val"] = torch.randn(1, 8, 16, 16)
    graph.output(permute_out)

    graph_module = torch.fx.GraphModule({}, graph)

    with TosaLoweringContext(TOSA_FP_SPEC):
        result = RemovePermutesAroundElementwiseTosaOps(_fake_exported_program()).call(
            graph_module
        )

    assert result.modified
    assert _count_nodes(result.graph_module, PERMUTE_TARGET) == 1
    assert second_mul.args[1] is channel_const

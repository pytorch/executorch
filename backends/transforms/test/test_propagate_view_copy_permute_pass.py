# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence

import pytest
import sympy  # type: ignore[import-untyped]
import torch

from executorch.backends.transforms.propagate_view_copy_permute_pass import (
    PropagateViewCopyPermuteDownPass,
    PropagateViewCopyPermuteUpPass,
)
from executorch.backends.transforms.remove_permutes_around_elementwise_ops import (
    RemovePermutesAroundElementwiseOps,
)
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

PERMUTE = exir_ops.edge.aten.permute_copy.default
ABS = exir_ops.edge.aten.abs.default
EXP = exir_ops.edge.aten.exp.default
NEG = exir_ops.edge.aten.neg.default
SIGMOID = exir_ops.edge.aten.sigmoid.default
ADD = exir_ops.edge.aten.add.Tensor
SUM = exir_ops.edge.aten.sum.dim_IntList
SLICE = exir_ops.edge.aten.slice_copy.Tensor
WHERE = exir_ops.edge.aten.where.self


def test_down_pass_propagates_view_with_materialized_shape() -> None:
    shape_env = ShapeEnv()
    batch = shape_env.create_symintnode(sympy.Symbol("batch"), hint=2)
    assert isinstance(batch, torch.SymInt)
    shape_env.constrain_symbol_range(batch.node.expr, compiler_min=1, compiler_max=64)

    with FakeTensorMode(shape_env=shape_env, allow_non_fake_inputs=True):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty((batch, 6))
        size = graph.call_function(torch.ops.aten.sym_size.int, (x, 0))
        size.meta["val"] = batch
        view = graph.call_function(
            exir_ops.edge.aten.view_copy.default, (x, [size, 1, 2, 3])
        )
        view.meta["val"] = torch.empty((batch, 1, 2, 3))
        relu = graph.call_function(exir_ops.edge.aten.relu.default, (view,))
        relu.meta["val"] = torch.empty((batch, 1, 2, 3))
        graph.output(relu)

        result = PropagateViewCopyPermuteDownPass().call(
            torch.fx.GraphModule({}, graph)
        )

    assert result.modified
    result.graph_module.graph.lint()
    assert view.args[0] is relu
    assert tuple(view.meta["val"].shape) == (batch, 1, 2, 3)


def test_down_pass_stops_at_slice_with_symbolic_strides() -> None:
    shape_env = ShapeEnv()
    height = shape_env.create_symintnode(sympy.Symbol("height"), hint=4)
    shape_env.constrain_symbol_range(height.node.expr, compiler_min=2, compiler_max=16)

    with FakeTensorMode(shape_env=shape_env, allow_non_fake_inputs=True):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty((1, 2, height, 4))
        permute = graph.call_function(PERMUTE, (x, [0, 2, 3, 1]))
        permute.meta["val"] = torch.empty((1, height, 4, 2))
        sliced = graph.call_function(SLICE, (permute, 1, 0, 2))
        sliced.meta["val"] = torch.empty((1, 2, 4, 2))
        graph.output(sliced)

        assert not PropagateViewCopyPermuteDownPass()._propagate(permute)

    graph.lint()
    assert sliced.args[0] is permute


def test_up_pass_stops_at_slice_with_symbolic_bound_node() -> None:
    shape_env = ShapeEnv()
    height = shape_env.create_symintnode(sympy.Symbol("height"), hint=4)
    shape_env.constrain_symbol_range(height.node.expr, compiler_min=2, compiler_max=16)

    with FakeTensorMode(shape_env=shape_env, allow_non_fake_inputs=True):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty((1, 2, height, 4))
        size = graph.call_function(torch.ops.aten.sym_size.int, (x, 2))
        size.meta["val"] = height
        sliced = graph.call_function(SLICE, (x, 2, 0, size))
        sliced.meta["val"] = torch.empty((1, 2, height, 4))
        permute = graph.call_function(PERMUTE, (sliced, [0, 2, 3, 1]))
        permute.meta["val"] = torch.empty((1, height, 4, 2))
        graph.output(permute)

        assert not PropagateViewCopyPermuteUpPass()._propagate(permute)

    graph.lint()
    assert permute.args[0] is sliced


class _UpPassWithRegionFusion(PropagateViewCopyPermuteUpPass):
    iterations = 0

    def make_fusion_pass(self) -> RemovePermutesAroundElementwiseOps:
        return RemovePermutesAroundElementwiseOps()

    def _propagate_iteration(self, graph_module: torch.fx.GraphModule) -> bool:
        self.iterations += 1
        assert self.iterations <= 8, "Propagation and fusion are undoing each other"
        return super()._propagate_iteration(graph_module)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("producer", ["input", "mean", "sum", "slice", "repeated"])
def test_upward_cat_split_reaches_fixed_point(producer: str, dynamic: bool) -> None:
    class Cat(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            if producer == "mean":
                x, y = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
            elif producer == "sum":
                x, y = x.sum(0, keepdim=True), y.sum(0, keepdim=True)
            elif producer == "slice":
                x, y = x[:1], y[:1]
            elif producer == "repeated":
                x, y = x.mean(0, keepdim=True).relu(), y[:1]
                return torch.cat((x, y, x), dim=0).permute(1, 2, 0).cumsum(1)
            return torch.cat((x, y), dim=0).transpose(0, 1).cumsum(1)

    def inputs(batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (1 if producer == "input" else 3, batch, 8)
        return torch.randn(shape), torch.randn(shape)

    model = Cat()
    batch = torch.export.Dim("batch", min=2, max=8)
    ep = torch.export.export(
        model,
        inputs(2),
        dynamic_shapes=({"x": {1: batch}, "y": {1: batch}} if dynamic else None),
    )
    gm = to_edge(ep).exported_program().graph_module
    result = _UpPassWithRegionFusion().call(gm)
    assert result.modified
    gm = result.graph_module
    gm.graph.lint()
    cat = next(n for n in gm.graph.nodes if n.target == exir_ops.edge.aten.cat.default)
    assert cat.args[1] == (2 if producer == "repeated" else 1)
    assert not _UpPassWithRegionFusion().call(gm).modified
    for size in (2, 5) if dynamic else (2,):
        args = inputs(size)
        torch.testing.assert_close(gm(*args)[0], model(*args))


@pytest.mark.parametrize("layout_bound", [False, True])
def test_upward_cat_split_over_sibling_slices(layout_bound: bool) -> None:
    class SliceCat(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            cat = torch.cat((x[:1].neg(), x[1:].abs()), dim=0).transpose(0, 1)
            return cat.cumsum(1) if layout_bound else cat

    model = SliceCat()
    x = torch.randn(2, 5, 8)
    gm = to_edge(torch.export.export(model, (x,))).exported_program().graph_module
    gm = _UpPassWithRegionFusion().call(gm).graph_module
    gm.graph.lint()
    # A returned cat can share one transpose before the two slices. With
    # compensation, keep the two reshape-only permutations as views instead.
    assert sum(n.target == PERMUTE for n in gm.graph.nodes) == (
        0 if layout_bound else 1
    )
    assert not _UpPassWithRegionFusion().call(gm).modified
    torch.testing.assert_close(gm(x)[0], model(x))


SOURCE_SHAPE = (1, 2, 3, 4)
PERMUTED_SHAPE = (1, 3, 4, 2)
PERMUTATION = [0, 2, 3, 1]


def _forked_permute(graph: torch.fx.Graph, branches: int) -> list[torch.fx.Node]:
    """A permute feeding `branches` pointwise users."""
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(SOURCE_SHAPE)
    permute = graph.call_function(PERMUTE, args=(x, PERMUTATION))
    permute.meta["val"] = torch.empty(PERMUTED_SHAPE)

    users = []
    for target in (ABS, NEG, SIGMOID)[:branches]:
        user = graph.call_function(target, args=(permute,))
        user.meta["val"] = torch.empty(PERMUTED_SHAPE)
        users.append(user)
    return users


def _permute_counts(graph: torch.fx.Graph) -> tuple[int, int, int]:
    """Permute counts before propagation, after the down pass, and after the up pass."""
    graph.lint()
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)

    def count() -> int:
        return [
            node.target
            for node in graph_module.graph.nodes
            if node.op == "call_function"
        ].count(PERMUTE)

    before = count()
    graph_module = PropagateViewCopyPermuteDownPass().call(graph_module).graph_module
    after_down = count()
    graph_module = PropagateViewCopyPermuteUpPass().call(graph_module).graph_module
    return before, after_down, count()


@pytest.mark.xfail(
    strict=True,
    reason="Splitting a fork where some branches rejoin and others do not leaves "
    "one copy below the meeting node and one at the source, and the up pass has "
    "no fork split of its own to hoist the first above the rejoin. No model in a "
    "15-model sweep produces this shape, so the driver does not special-case it; "
    "the general fix is to stop propagation increasing the copy count at all.",
)
def test_mixed_reconvergence_fork_does_not_strand_a_permute() -> None:
    graph = torch.fx.Graph()
    left, right, diverging = _forked_permute(graph, branches=3)
    rejoin = graph.call_function(ADD, args=(left, right))
    rejoin.meta["val"] = torch.empty(PERMUTED_SHAPE)
    graph.output((rejoin, diverging))

    assert _permute_counts(graph) == (1, 1, 1)


def test_fork_split_still_applies_when_every_branch_rejoins() -> None:
    graph = torch.fx.Graph()
    left, right = _forked_permute(graph, branches=2)
    rejoin = graph.call_function(ADD, args=(left, right))
    rejoin.meta["val"] = torch.empty(PERMUTED_SHAPE)
    graph.output(rejoin)

    assert _permute_counts(graph) == (1, 1, 1)


def test_fork_split_still_applies_when_every_branch_diverges() -> None:
    graph = torch.fx.Graph()
    left, right = _forked_permute(graph, branches=2)
    graph.output((left, right))

    # The down pass gives each branch its own copy; the up pass merges them
    # back onto the shared producer.
    assert _permute_counts(graph) == (1, 2, 1)


class _BlockAddToAddPass(PropagateViewCopyPermuteDownPass):
    def blocks_moving(
        self,
        moving_node: torch.fx.Node,
        frontier: torch.fx.Node,
        next_nodes: Sequence[torch.fx.Node],
    ) -> bool:
        return frontier.target == ADD and any(
            next_node.target == ADD for next_node in next_nodes
        )


def test_down_pass_remembers_path_blocked_before_shared_node() -> None:
    """Keep a permute when a blocked path reaches a shared node first.

    Here ``P`` means permute and ``X`` marks the blocked connection:

                    +-> abs --+
                    |         v
        P(x) --------+-------> add_1 --X-> add_2 -> output
                    |                     ^
                    +-> neg --------------+

    The depth-first search sees ``add_1 -> add_2`` before ``neg -> add_2``.
    The blocked connection must still prevent the whole region from moving.

    """
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(SOURCE_SHAPE)
    permute = graph.call_function(PERMUTE, args=(x, PERMUTATION))
    permute.meta["val"] = torch.empty(PERMUTED_SHAPE)
    absolute = graph.call_function(ABS, args=(permute,))
    absolute.meta["val"] = torch.empty(PERMUTED_SHAPE)
    neg = graph.call_function(NEG, args=(permute,))
    neg.meta["val"] = torch.empty(PERMUTED_SHAPE)
    inner_add = graph.call_function(ADD, args=(permute, absolute))
    inner_add.meta["val"] = torch.empty(PERMUTED_SHAPE)
    outer_add = graph.call_function(ADD, args=(inner_add, neg))
    outer_add.meta["val"] = torch.empty(PERMUTED_SHAPE)
    graph.output(outer_add)
    graph.lint()
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)

    result = _BlockAddToAddPass().call(graph_module)
    targets = [
        node.target
        for node in result.graph_module.graph.nodes
        if node.op == "call_function"
    ]

    assert targets == [PERMUTE, ABS, NEG, ADD, ADD]


def test_is_swappable_accepts_reduction_that_drops_the_dimension() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    pass_ = PropagateViewCopyPermuteUpPass()

    assert pass_.is_swappable(graph.call_function(SUM, args=(x, [1], True)))
    assert pass_.is_swappable(graph.call_function(SUM, args=(x, [1], False)))
    assert pass_.is_swappable(graph.call_function(SUM, args=(x, [1])))


@pytest.mark.parametrize(
    ("pass_cls", "expected_permute", "expected_reduction_dims"),
    [
        (PropagateViewCopyPermuteDownPass, [1, 0], [0]),
        (PropagateViewCopyPermuteUpPass, [0, 2, 1], [0]),
    ],
)
@pytest.mark.parametrize("keepdim_explicit", [False, True])
def test_permute_crosses_rank_dropping_reduction(
    pass_cls: (
        type[PropagateViewCopyPermuteDownPass] | type[PropagateViewCopyPermuteUpPass]
    ),
    expected_permute: list[int],
    expected_reduction_dims: list[int],
    keepdim_explicit: bool,
) -> None:
    values = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = values
    if pass_cls is PropagateViewCopyPermuteDownPass:
        permute = graph.call_function(PERMUTE, args=(x, [2, 0, 1]))
        permute.meta["val"] = values.permute(2, 0, 1)
        reduction_args = (permute, [1], False) if keepdim_explicit else (permute, [1])
        reduction = graph.call_function(SUM, args=reduction_args)
        reduction.meta["val"] = permute.meta["val"].sum(dim=1)
        graph.output(reduction)
    else:
        reduction_args = (x, [0], False) if keepdim_explicit else (x, [0])
        reduction = graph.call_function(SUM, args=reduction_args)
        reduction.meta["val"] = values.sum(dim=0)
        permute = graph.call_function(PERMUTE, args=(reduction, [1, 0]))
        permute.meta["val"] = reduction.meta["val"].permute(1, 0)
        graph.output(permute)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    expected = graph_module(values)

    result = pass_cls().call(graph_module).graph_module
    call_nodes = [node for node in result.graph.nodes if node.op == "call_function"]
    moved_permute = next(node for node in call_nodes if node.target == PERMUTE)
    moved_reduction = next(node for node in call_nodes if node.target == SUM)

    if pass_cls is PropagateViewCopyPermuteDownPass:
        assert call_nodes.index(moved_reduction) < call_nodes.index(moved_permute)
    else:
        assert call_nodes.index(moved_permute) < call_nodes.index(moved_reduction)
    assert moved_permute.args[1] == expected_permute
    assert moved_reduction.args[1] == expected_reduction_dims
    torch.testing.assert_close(result(values), expected)


@pytest.mark.parametrize("dims", [[0], [-1], []])
@pytest.mark.parametrize("keepdim_explicit", [False, True])
def test_upward_permute_preserves_scalar_reduction(
    dims: list[int], keepdim_explicit: bool
) -> None:
    values = torch.tensor(3.0)
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = values
    reduction_args = (x, dims, False) if keepdim_explicit else (x, dims)
    reduction = graph.call_function(SUM, args=reduction_args)
    reduction.meta["val"] = values.sum(dim=dims)
    permute = graph.call_function(PERMUTE, args=(reduction, []))
    permute.meta["val"] = reduction.meta["val"].permute([])
    graph.output(permute)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    expected = graph_module(values)

    pass_ = PropagateViewCopyPermuteUpPass()
    assert not pass_._propagate_iteration(graph_module)
    result = pass_.call(graph_module).graph_module
    result.graph.lint()
    reduced = next(node for node in result.graph.nodes if node.target == SUM)

    assert reduced.args[1:] == reduction_args[1:]
    assert reduced.meta["val"].shape == torch.Size(())
    torch.testing.assert_close(result(values), expected)


def test_downward_permute_crosses_reduction_over_all_dims() -> None:
    values = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = values
    permute = graph.call_function(PERMUTE, args=(x, [2, 0, 1]))
    permute.meta["val"] = values.permute(2, 0, 1)
    reduction = graph.call_function(SUM, args=(permute, []))
    reduction.meta["val"] = permute.meta["val"].sum()
    graph.output(reduction)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    expected = graph_module(values)

    result = PropagateViewCopyPermuteDownPass().call(graph_module).graph_module
    call_targets = [
        node.target for node in result.graph.nodes if node.op == "call_function"
    ]

    assert call_targets == [SUM]
    torch.testing.assert_close(result(values), expected)


@pytest.mark.parametrize(
    ("target", "args", "expected_dims"),
    [(SLICE, (1, 0, 4), 3), (SUM, ([1], True), [3])],
    ids=["slice", "keepdim_sum"],
)
def test_downward_permute_crosses_arg_update_op_before_unsplittable_fork(
    target: Callable[..., object],
    args: tuple[object, ...],
    expected_dims: int | list[int],
) -> None:
    """Keep a crossed op's dims valid when the fork after it cannot be split.

    Here ``P`` means permute:

        P(x) -> abs -> op --+-> P -> output
                            +-> neg -> output

    Crossing ``op`` rewrites its dims for the unpermuted input, so the first
    permute must not then move past ``abs`` alone.

    """
    values = torch.randn(1, 3, 5, 8)
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = values
    permute = graph.call_function(PERMUTE, args=(x, [0, 3, 1, 2]))
    permute.meta["val"] = values.permute(0, 3, 1, 2)
    absolute = graph.call_function(ABS, args=(permute,))
    absolute.meta["val"] = permute.meta["val"].abs()
    crossed = graph.call_function(target, args=(absolute, *args))
    crossed.meta["val"] = target(absolute.meta["val"], *args)
    restored = graph.call_function(PERMUTE, args=(crossed, [0, 2, 3, 1]))
    restored.meta["val"] = crossed.meta["val"].permute(0, 2, 3, 1)
    neg = graph.call_function(NEG, args=(crossed,))
    neg.meta["val"] = -crossed.meta["val"]
    graph.output((restored, neg))
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    expected = graph_module(values)

    result = PropagateViewCopyPermuteDownPass().call(graph_module).graph_module
    moved_op = next(node for node in result.graph.nodes if node.target == target)

    assert moved_op.args[1] == expected_dims
    torch.testing.assert_close(result(values), expected)


class _BackendElementwiseExpPass(PropagateViewCopyPermuteDownPass):
    def is_elementwise(self, node: torch.fx.Node) -> bool:
        return node.target != EXP and super().is_elementwise(node)

    def is_backend_elementwise(self, node: torch.fx.Node) -> bool:
        return node.target == EXP


class _BiasAfterExp(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(1, 8, 1, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.exp(x.permute(0, 3, 1, 2).abs()) + self.bias
        return y.permute(0, 2, 3, 1), -y


def test_downward_permute_crosses_constant_before_unsplittable_fork() -> None:
    """Keep a crossed constant valid when the fork after it cannot be split.

    Here ``P`` means permute and ``exp`` stands in for a backend op that the
    pass may cross but not include in a pointwise region:

        P(x) -> abs -> exp -> add(bias) --+-> P -> output
                                          +-> neg -> output

    Crossing ``add`` permutes ``bias`` for the unpermuted input, so the first
    permute must not then move past ``abs`` alone.

    """
    values = torch.randn(1, 3, 5, 8)
    model = _BiasAfterExp()
    expected = model(values)
    exported_program = to_edge(torch.export.export(model, (values,))).exported_program()

    result = _BackendElementwiseExpPass(exported_program=exported_program).call(
        exported_program.graph_module
    )
    bias = exported_program.state_dict["bias"]

    torch.testing.assert_close(result.graph_module(bias, values), expected)


def test_upward_permute_crosses_rank_expanding_binary_after_reduction() -> None:
    values = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    bias_value = torch.ones((1, 1, 1, 1), dtype=torch.float32)
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = values
    bias = graph.placeholder("bias")
    bias.meta["val"] = bias_value
    add = graph.call_function(ADD, args=(x, bias))
    add.meta["val"] = values + bias_value
    reduction = graph.call_function(SUM, args=(add, [0]))
    reduction.meta["val"] = add.meta["val"].sum(dim=0)
    permute = graph.call_function(PERMUTE, args=(reduction, [0, 2, 1]))
    permute.meta["val"] = reduction.meta["val"].permute(0, 2, 1)
    graph.output(permute)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    expected = graph_module(values, bias_value)

    result = PropagateViewCopyPermuteUpPass().call(graph_module).graph_module
    call_nodes = [node for node in result.graph.nodes if node.op == "call_function"]
    moved_permute = next(node for node in call_nodes if node.target == PERMUTE)
    moved_add = next(node for node in call_nodes if node.target == ADD)

    assert call_nodes.index(moved_permute) < call_nodes.index(moved_add)
    assert moved_permute.args[1] == [1, 0]
    torch.testing.assert_close(result(values, bias_value), expected)


@pytest.mark.parametrize("shape", [(1, 3, 5), (1, 5, 5)])
def test_upward_permute_preserves_broadcast_comparison(shape: tuple[int, ...]) -> None:
    # Unequal axes expose reshape errors; equal axes expose incorrect mask values.
    values = torch.arange(shape[1] * shape[2]).reshape(shape) - 2
    limit = torch.zeros((1, 1, 1), dtype=values.dtype)
    graph = torch.fx.Graph()
    scalar = graph.placeholder("scalar")
    scalar.meta["val"] = limit
    data = graph.placeholder("data")
    data.meta["val"] = values
    comparison = graph.call_function(exir_ops.edge.aten.ge.Tensor, args=(scalar, data))
    comparison.meta["val"] = torch.ge(limit, values)
    permute = graph.call_function(PERMUTE, args=(comparison, [0, 2, 1]))
    permute.meta["val"] = comparison.meta["val"].permute(0, 2, 1)
    reduced = graph.call_function(exir_ops.edge.aten.any.dim, args=(permute, -1, True))
    reduced.meta["val"] = permute.meta["val"].any(dim=-1, keepdim=True)
    output = graph.call_function(
        exir_ops.edge.aten.view_copy.default, args=(reduced, [1, shape[2]])
    )
    output.meta["val"] = reduced.meta["val"].reshape(1, shape[2])
    graph.output(output)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    expected = graph_module(limit, values)

    result = PropagateViewCopyPermuteUpPass().call(graph_module)

    torch.testing.assert_close(result.graph_module(limit, values), expected)


def test_upward_permute_moves_through_broadcast_where() -> None:
    inputs = (
        torch.ones((1, 1, 1), dtype=torch.bool),
        torch.arange(15, dtype=torch.float32).reshape(1, 3, 5),
        torch.zeros((1, 1, 1)),
    )
    graph = torch.fx.Graph()
    condition, data, other = [
        graph.placeholder(name) for name in ("condition", "data", "other")
    ]
    for node, value in zip((condition, data, other), inputs):
        node.meta["val"] = value
    where = graph.call_function(WHERE, args=(condition, data, other))
    where.meta["val"] = torch.where(*inputs)
    permute = graph.call_function(PERMUTE, args=(where, [0, 2, 1]))
    permute.meta["val"] = where.meta["val"].permute(0, 2, 1)
    graph.output(permute)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    expected = graph_module(*inputs)

    result = PropagateViewCopyPermuteUpPass().call(graph_module)

    call_nodes = [
        node for node in result.graph_module.graph.nodes if node.op == "call_function"
    ]
    assert [node.target for node in call_nodes] == [PERMUTE, WHERE]
    assert call_nodes[1].args[1] is call_nodes[0]
    torch.testing.assert_close(result.graph_module(*inputs), expected)

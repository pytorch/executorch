# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from typing import Tuple

import pytest
import sympy  # type: ignore[import-untyped]
import torch
from executorch.backends.arm._passes import (
    MoveDataMovementOpsToSmallerDtypePass,
    PropagateViewCopyPermuteDownPass,
    PropagateViewCopyPermuteUpPass,
)
from executorch.backends.arm._passes.arm_pass import ArmPass
from executorch.backends.arm._passes.tosa_lowering_utils import create_rescale_node
from executorch.backends.arm.common.source_handles import SOURCE_HANDLES
from executorch.backends.arm.test.tester.test_pipeline import PassPipeline
from executorch.backends.arm.tosa.mapping import TosaSpecialDtype
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.backends.transforms.fuse_identical_input_transforms_pass import (
    FuseIdenticalInputTransformsPass,
)
from executorch.backends.transforms.utils import get_param_tensor
from executorch.exir import ExportedProgram
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

input_t = Tuple[torch.Tensor]

PERMUTE = exir_ops.edge.aten.permute_copy.default
VIEW = exir_ops.edge.aten.view_copy.default
ADD = exir_ops.edge.aten.add.Tensor
SUB = exir_ops.edge.aten.sub.Tensor
MUL = exir_ops.edge.aten.mul.Tensor
GE = exir_ops.edge.aten.ge.Tensor
FLOOR = exir_ops.edge.aten.floor.default
CEIL = exir_ops.edge.aten.ceil.default
WHERE = exir_ops.edge.aten.where.self
RELU = exir_ops.edge.aten.relu.default
NEG = exir_ops.edge.aten.neg.default
MM = exir_ops.edge.aten.mm.default
RESCALE = exir_ops.backend.tosa.RESCALE.default
CLONE = exir_ops.edge.dim_order_ops._clone_dim_order.default
TABLE = exir_ops.backend.tosa.TABLE.default
SCATTER = exir_ops.backend.tosa.SCATTER.default
CAT = exir_ops.edge.aten.cat.default
SLICE = exir_ops.edge.aten.slice_copy.Tensor
SUM = exir_ops.edge.aten.sum.dim_IntList
MEAN = exir_ops.edge.aten.mean.dim
BINARY_OPS = sorted(FuseIdenticalInputTransformsPass._BINARY_ELEMENTWISE_OPS, key=str)
COMPARISON_OPS = {
    exir_ops.edge.aten.eq.Tensor,
    exir_ops.edge.aten.gt.Tensor,
    exir_ops.edge.aten.ge.Tensor,
    exir_ops.edge.aten.lt.Tensor,
    exir_ops.edge.aten.le.Tensor,
    exir_ops.edge.aten.ne.Tensor,
}


def _assert_call_targets(
    predicate: Callable[[list[object]], None],
) -> Callable[[ExportedProgram], ExportedProgram]:
    def check_order(exported_program: ExportedProgram) -> ExportedProgram:
        targets = [
            node.target
            for node in exported_program.graph_module.graph.nodes
            if node.op == "call_function"
        ]
        predicate(targets)
        return exported_program

    return check_order


class DownwardPermute(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 3, 1).relu().neg()

    data = (torch.randn(1, 2, 3, 4),)


def test_propagate_permute_down_through_transparent_ops_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.index(PERMUTE) < targets.index(RELU) < targets.index(NEG)

    pipeline = PassPipeline[input_t](
        DownwardPermute(),
        DownwardPermute.data,
        quantize=False,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[_assert_call_targets(predicate)],
    )
    pipeline.run()


class DownwardBinaryPermute(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 3, 1) + y.permute(0, 2, 3, 1)

    data = (torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))


class DownwardView(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(2, 12).relu().neg()

    data = (torch.randn(2, 3, 4),)


def test_propagate_view_down_through_transparent_ops_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.index(VIEW) < targets.index(RELU) < targets.index(NEG)

    pipeline = PassPipeline[input_t](
        DownwardView(),
        DownwardView.data,
        quantize=False,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_view_copy_default": 1,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_aten_view_copy_default": 1,
        },
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[_assert_call_targets(predicate)],
    )
    pipeline.run()


def test_propagate_scalar_view_down_through_unary_elementwise() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(())
    view = graph.call_function(VIEW, args=(x, [1]))
    view.meta["val"] = torch.empty((1,))
    relu = graph.call_function(RELU, args=(view,))
    relu.meta["val"] = torch.empty((1,))
    graph.output(relu)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    relu = next(node for node in call_nodes if node.target == RELU)
    view = next(node for node in call_nodes if node.target == VIEW)

    assert targets.index(RELU) < targets.index(VIEW)
    assert relu.meta["val"].shape == torch.Size(())
    assert view.meta["val"].shape == torch.Size((1,))


class UpwardPermute(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.relu().neg().permute(0, 2, 3, 1)

    data = (torch.randn(1, 2, 3, 4),)


def test_propagate_permute_up_through_transparent_ops_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.index(PERMUTE) < targets.index(RELU) < targets.index(NEG)

    pipeline = PassPipeline[input_t](
        UpwardPermute(),
        UpwardPermute.data,
        quantize=False,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[_assert_call_targets(predicate)],
    )
    pipeline.run()


class UpwardBinaryPermute(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x + y).permute(0, 2, 3, 1)

    data = (torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))


def test_propagate_permute_up_swaps_with_binary_transparent_op_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.count(PERMUTE) == 1
        assert targets.index(ADD) < targets.index(PERMUTE)

    pipeline = PassPipeline[Tuple[torch.Tensor, torch.Tensor]](
        UpwardBinaryPermute(),
        UpwardBinaryPermute.data,
        quantize=False,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[_assert_call_targets(predicate)],
    )
    pipeline.run()


class UpwardView(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.relu().neg().view(2, 12)

    data = (torch.randn(2, 3, 4),)


def test_propagate_view_up_through_transparent_ops_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.index(VIEW) < targets.index(RELU) < targets.index(NEG)

    pipeline = PassPipeline[input_t](
        UpwardView(),
        UpwardView.data,
        quantize=False,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_view_copy_default": 1,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_aten_view_copy_default": 1,
        },
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[_assert_call_targets(predicate)],
    )
    pipeline.run()


class StopAtNonTransparent(torch.nn.Module):
    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x.permute(1, 0).mm(weight)

    data = (torch.randn(3, 2), torch.randn(3, 4))


def test_propagate_stops_at_non_transparent_ops_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.index(PERMUTE) < targets.index(MM)

    pipeline = PassPipeline[Tuple[torch.Tensor, torch.Tensor]](
        StopAtNonTransparent(),
        StopAtNonTransparent.data,
        quantize=False,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[_assert_call_targets(predicate)],
    )
    pipeline.run()


class StopAtBranch(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.permute(0, 2, 3, 1)
        return y.relu() + y.neg()

    data = (torch.randn(1, 2, 3, 4),)


def test_propagate_stops_at_branches_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.index(PERMUTE) < targets.index(RELU)
        assert targets.index(PERMUTE) < targets.index(NEG)

    pipeline = PassPipeline[input_t](
        StopAtBranch(),
        StopAtBranch.data,
        quantize=False,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[_assert_call_targets(predicate)],
    )
    pipeline.run()


class StopAtSharedTransformInput(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.permute(0, 2, 3, 1)
        return (y * y.sigmoid()).permute(0, 3, 1, 2)

    data = (torch.randn(1, 2, 3, 4),)


class StopAtParameter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(2, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.weight - x).permute(0, 2, 3, 1)

    data = (torch.randn(1, 2, 3, 4),)


def test_propagate_moves_before_parameter_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.index(PERMUTE) < targets.index(SUB)

    module = StopAtParameter()
    expected_weight = module.weight.detach().reshape(1, 2, 1, 1).permute(0, 2, 3, 1)

    def check_parameter(exported_program: ExportedProgram) -> ExportedProgram:
        parameter = next(
            node
            for node in exported_program.graph.nodes
            if node.name in exported_program.graph_signature.inputs_to_parameters
        )
        torch.testing.assert_close(
            get_param_tensor(exported_program, parameter), expected_weight
        )
        sub = next(node for node in exported_program.graph.nodes if node.target == SUB)
        assert sub.args[0] is parameter
        assert sub.args[1].target == PERMUTE
        return exported_program

    pipeline = PassPipeline[input_t](
        module,
        StopAtParameter.data,
        quantize=False,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[_assert_call_targets(predicate), check_parameter],
    )
    pipeline.run()


class RepeatedParameter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[0.0, 1.0], [2.0, 3.0]]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.weight + self.weight).permute(1, 0) + x

    data = (torch.zeros(2, 2),)


def test_propagate_up_stops_at_repeated_parameter_tosa_FP() -> None:
    module = RepeatedParameter()
    expected_weight = module.weight.detach().clone()

    def check(exported_program: ExportedProgram) -> ExportedProgram:
        parameter = next(
            node
            for node in exported_program.graph.nodes
            if node.name in exported_program.graph_signature.inputs_to_parameters
        )
        torch.testing.assert_close(
            get_param_tensor(exported_program, parameter), expected_weight
        )
        inner_add = next(
            node
            for node in exported_program.graph.nodes
            if node.target == ADD and node.args == (parameter, parameter)
        )
        permute = next(
            node for node in exported_program.graph.nodes if node.target == PERMUTE
        )
        nodes = list(exported_program.graph.nodes)
        assert nodes.index(inner_add) < nodes.index(permute)
        return exported_program

    pipeline = PassPipeline[input_t](
        module,
        RepeatedParameter.data,
        quantize=False,
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[check],
    )
    pipeline.run()


class DownwardParameter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 3, 1) - self.weight

    data = (torch.randn(1, 2, 3, 4),)


def test_propagate_down_moves_before_parameter_tosa_FP() -> None:
    module = DownwardParameter()
    expected_weight = module.weight.detach().reshape(1, 1, 1, 2).permute(0, 3, 1, 2)

    def check(exported_program: ExportedProgram) -> ExportedProgram:
        call_targets = [
            node.target
            for node in exported_program.graph.nodes
            if node.op == "call_function"
        ]
        assert call_targets.index(SUB) < call_targets.index(PERMUTE)
        parameter = next(
            node
            for node in exported_program.graph.nodes
            if node.name in exported_program.graph_signature.inputs_to_parameters
        )
        torch.testing.assert_close(
            get_param_tensor(exported_program, parameter), expected_weight
        )
        sub = next(node for node in exported_program.graph.nodes if node.target == SUB)
        assert sub.args[0].name == "x"
        assert sub.args[1] is parameter
        return exported_program

    pipeline = PassPipeline[input_t](
        module,
        DownwardParameter.data,
        quantize=False,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        },
        pass_list=[PropagateViewCopyPermuteDownPass],
        pass_functions=[check],
    )
    pipeline.run()


class RankExpandingDownwardParameter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(1, 1, 3, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(1, 0) - self.weight

    data = (torch.randn(2, 3),)


def test_propagate_down_lifts_permute_for_rank_expanding_parameter_tosa_FP() -> None:
    module = RankExpandingDownwardParameter()
    expected_weight = module.weight.detach().permute(0, 1, 3, 2)

    def check(exported_program: ExportedProgram) -> ExportedProgram:
        parameter = next(
            node
            for node in exported_program.graph.nodes
            if node.name in exported_program.graph_signature.inputs_to_parameters
        )
        torch.testing.assert_close(
            get_param_tensor(exported_program, parameter), expected_weight
        )
        sub = next(node for node in exported_program.graph.nodes if node.target == SUB)
        moved_permute = next(
            node for node in exported_program.graph.nodes if node.target == PERMUTE
        )
        assert sub.args[0].name == "x"
        assert sub.args[1] is parameter
        assert moved_permute.args[1] == [0, 1, 3, 2]
        return exported_program

    pipeline = PassPipeline[input_t](
        module,
        RankExpandingDownwardParameter.data,
        quantize=False,
        pass_list=[PropagateViewCopyPermuteDownPass],
        pass_functions=[check],
    )
    pipeline.run()


class RankExpandingUpwardParameter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(1, 1, 2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.weight - x).permute(0, 1, 3, 2)

    data = (torch.randn(2, 3),)


def test_propagate_up_projects_permute_for_rank_expanding_parameter_tosa_FP() -> None:
    module = RankExpandingUpwardParameter()
    expected_weight = module.weight.detach().permute(0, 1, 3, 2)

    def check(exported_program: ExportedProgram) -> ExportedProgram:
        parameter = next(
            node
            for node in exported_program.graph.nodes
            if node.name in exported_program.graph_signature.inputs_to_parameters
        )
        torch.testing.assert_close(
            get_param_tensor(exported_program, parameter), expected_weight
        )
        sub = next(node for node in exported_program.graph.nodes if node.target == SUB)
        moved_permute = next(
            node for node in exported_program.graph.nodes if node.target == PERMUTE
        )
        assert sub.args[0] is parameter
        assert sub.args[1] is moved_permute
        assert moved_permute.args[1] == [1, 0]
        return exported_program

    pipeline = PassPipeline[input_t](
        module,
        RankExpandingUpwardParameter.data,
        quantize=False,
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[check],
    )
    pipeline.run()


class UnprojectableRankExpandingUpwardParameter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, 1, 2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.weight - x).permute(2, 1, 0, 3)

    data = (torch.randn(2, 3),)


def test_propagate_up_rejects_permute_mixing_added_dims_tosa_FP() -> None:
    module = UnprojectableRankExpandingUpwardParameter()
    expected_weight = module.weight.detach().clone()

    def check(exported_program: ExportedProgram) -> ExportedProgram:
        targets = [
            node.target
            for node in exported_program.graph.nodes
            if node.op == "call_function"
        ]
        assert targets.index(SUB) < targets.index(PERMUTE)
        parameter = next(
            node
            for node in exported_program.graph.nodes
            if node.name in exported_program.graph_signature.inputs_to_parameters
        )
        torch.testing.assert_close(
            get_param_tensor(exported_program, parameter), expected_weight
        )
        return exported_program

    pipeline = PassPipeline[input_t](
        module,
        UnprojectableRankExpandingUpwardParameter.data,
        quantize=False,
        pass_list=[PropagateViewCopyPermuteUpPass],
        pass_functions=[check],
    )
    pipeline.run()


class DownwardForkParameter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([10.0, 20.0]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = x.permute(0, 2, 3, 1)
        return y - self.weight, -y

    data = (torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2),)


def test_propagate_down_updates_parameter_when_splitting_fork_tosa_FP() -> None:
    module = DownwardForkParameter()
    expected_weight = module.weight.detach().reshape(1, 1, 1, 2).permute(0, 3, 1, 2)

    def check(exported_program: ExportedProgram) -> ExportedProgram:
        parameter = next(
            node
            for node in exported_program.graph.nodes
            if node.name in exported_program.graph_signature.inputs_to_parameters
        )
        torch.testing.assert_close(
            get_param_tensor(exported_program, parameter), expected_weight
        )
        call_targets = [
            node.target
            for node in exported_program.graph.nodes
            if node.op == "call_function"
        ]
        assert call_targets.count(PERMUTE) == 2
        assert call_targets.index(SUB) < call_targets.index(PERMUTE)
        return exported_program

    pipeline = PassPipeline[input_t](
        module,
        DownwardForkParameter.data,
        quantize=False,
        pass_list=[PropagateViewCopyPermuteDownPass],
        pass_functions=[check],
    )
    pipeline.run()


class RankExpandingDownwardForkParameter(torch.nn.Module):
    def __init__(self, leading_size: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(leading_size, 3, 4, 2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = x.permute(1, 2, 0)
        return y - self.weight, -y

    data = (torch.randn(2, 3, 4),)


@pytest.mark.parametrize("leading_size", [1, 5])
def test_propagate_down_updates_rank_expanding_parameter_at_fork_tosa_FP(
    leading_size: int,
) -> None:
    module = RankExpandingDownwardForkParameter(leading_size)
    expected_weight = module.weight.detach().permute(0, 3, 1, 2)

    def check(exported_program: ExportedProgram) -> ExportedProgram:
        parameter = next(
            node
            for node in exported_program.graph.nodes
            if node.name in exported_program.graph_signature.inputs_to_parameters
        )
        torch.testing.assert_close(
            get_param_tensor(exported_program, parameter), expected_weight
        )
        sub = next(node for node in exported_program.graph.nodes if node.target == SUB)
        neg = next(node for node in exported_program.graph.nodes if node.target == NEG)
        assert sub.args[0].name == "x"
        assert sub.args[1] is parameter
        assert neg.args[0].name == "x"
        permutes = {
            node.args[0]: node.args[1]
            for node in exported_program.graph.nodes
            if node.target == PERMUTE
        }
        assert permutes == {sub: [0, 2, 3, 1], neg: [1, 2, 0]}
        return exported_program

    pipeline = PassPipeline[input_t](
        module,
        RankExpandingDownwardForkParameter.data,
        quantize=False,
        pass_list=[PropagateViewCopyPermuteDownPass],
        pass_functions=[check],
    )
    pipeline.run()


class SharedDownwardParameter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x.permute(0, 2, 3, 1) - self.weight, self.weight

    data = (torch.randn(1, 2, 3, 4),)


def test_propagate_down_stops_at_shared_parameter_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.index(PERMUTE) < targets.index(SUB)

    pipeline = PassPipeline[input_t](
        SharedDownwardParameter(),
        SharedDownwardParameter.data,
        quantize=False,
        pass_list=[PropagateViewCopyPermuteDownPass],
        pass_functions=[_assert_call_targets(predicate)],
    )
    pipeline.run()


class MutableDownwardBuffer(torch.nn.Module):
    offset: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("offset", torch.randn(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.offset.add_(1.0)
        return x.permute(0, 2, 3, 1) - self.offset

    data = (torch.randn(1, 2, 3, 4),)


def test_propagate_down_stops_at_mutable_buffer_tosa_FP() -> None:
    def predicate(targets: list[object]) -> None:
        assert targets.index(PERMUTE) < targets.index(SUB)

    def check_mutation(exported_program: ExportedProgram) -> ExportedProgram:
        assert exported_program.graph_signature.buffers_to_mutate
        return exported_program

    pipeline = PassPipeline[input_t](
        MutableDownwardBuffer(),
        MutableDownwardBuffer.data,
        quantize=False,
        pass_list=[PropagateViewCopyPermuteDownPass],
        pass_functions=[_assert_call_targets(predicate), check_mutation],
    )
    pipeline.run()


def _run_pass_on_graph_module(
    graph: torch.fx.Graph,
    pass_cls: type[ArmPass] = PropagateViewCopyPermuteUpPass,
) -> torch.fx.GraphModule:
    graph.lint()
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    result = pass_cls().call(graph_module)
    return result.graph_module


class _CountingDownPass(PropagateViewCopyPermuteDownPass):
    def __init__(self) -> None:
        super().__init__()
        self.retrace_count = 0
        self.local_refresh_count = 0

    def _refresh_propagation_meta(self, moving_node, propagation_path):
        self.local_refresh_count += 1
        return super()._refresh_propagation_meta(moving_node, propagation_path)

    def _retrace(self, graph_module):
        self.retrace_count += 1
        return super()._retrace(graph_module)


def test_propagation_retraces_once_after_reaching_fixed_point() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(neg)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    propagation_pass = _CountingDownPass()

    result = propagation_pass.call(graph_module)

    assert result.modified
    assert propagation_pass.retrace_count == 1
    assert propagation_pass.local_refresh_count == 1


@pytest.mark.parametrize("target", [VIEW, PERMUTE], ids=["view", "permute"])
def test_local_refresh_preserves_symbolic_view_permute_meta(target) -> None:
    shape_env = ShapeEnv()
    batch = shape_env.create_symintnode(sympy.Symbol("batch"), hint=2)
    assert isinstance(batch, torch.SymInt)
    shape_env.constrain_symbol_range(batch.node.expr, compiler_min=1, compiler_max=8)

    with FakeTensorMode(shape_env=shape_env, allow_non_fake_inputs=True):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty((batch, 2, 3))
        if target == VIEW:
            transform = graph.call_function(target, args=(x, [batch, 6]))
            symbolic_axis = 0
        else:
            transform = graph.call_function(target, args=(x, [1, 0, 2]))
            symbolic_axis = 1
        transform.meta["val"] = torch.empty((2, 6))
        graph.output(transform)

        PropagateViewCopyPermuteDownPass()._refresh_node_meta(transform)

    output_dim = transform.meta["val"].shape[symbolic_axis]
    assert isinstance(output_dim, torch.SymInt)
    assert output_dim.node.expr == batch.node.expr


def test_down_propagation_visits_nodes_in_reverse_order() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    view = graph.call_function(VIEW, args=(x, [1, 2, 3, 4]))
    view.meta["val"] = torch.empty((1, 2, 3, 4))
    relu = graph.call_function(RELU, args=(view,))
    relu.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(relu, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(permute,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(neg)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    propagation_pass = PropagateViewCopyPermuteDownPass()

    assert propagation_pass._propagate_iteration(graph_module)

    targets = [
        node.target for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    assert targets == [RELU, NEG, VIEW, PERMUTE]
    assert not propagation_pass._propagate_iteration(graph_module)


def test_down_propagation_refreshes_metadata_in_dependency_order() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(neg)
    torch.fx.GraphModule(torch.nn.Module(), graph)

    assert PropagateViewCopyPermuteDownPass()._propagate(permute)

    assert relu.meta["val"].shape == torch.Size((1, 2, 3, 4))
    assert neg.meta["val"].shape == torch.Size((1, 2, 3, 4))
    assert permute.meta["val"].shape == torch.Size((1, 3, 4, 2))


def test_up_propagation_refreshes_metadata_in_dependency_order() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    relu = graph.call_function(RELU, args=(x,))
    relu.meta["val"] = torch.empty((1, 2, 3, 4))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(neg, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(permute)
    torch.fx.GraphModule(torch.nn.Module(), graph)

    assert PropagateViewCopyPermuteUpPass()._propagate(permute)

    assert permute.meta["val"].shape == torch.Size((1, 3, 4, 2))
    assert relu.meta["val"].shape == torch.Size((1, 3, 4, 2))
    assert neg.meta["val"].shape == torch.Size((1, 3, 4, 2))


def _run_pass_on_graph(
    graph: torch.fx.Graph,
    pass_cls: type[ArmPass] = PropagateViewCopyPermuteUpPass,
) -> list[object]:
    graph_module = _run_pass_on_graph_module(graph, pass_cls)
    return [
        node.target for node in graph_module.graph.nodes if node.op == "call_function"
    ]


def test_is_swappable_rejects_unnormalized_keep_dim_operator() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    mean_node = graph.call_function(MEAN, args=(x, [1], False))

    with pytest.raises(
        RuntimeError,
        match="expects keep_dim=True for reduction ops to simplify propagation logic, got",
    ):
        PropagateViewCopyPermuteUpPass().is_swappable(mean_node)


def test_down_pass_moves_permute_after_transparent_chain() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(neg)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.index(RELU) < targets.index(NEG) < targets.index(PERMUTE)


def test_down_pass_propagates_for_u85_like_tosa_int_cf() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(neg)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT+cf")):
        targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.index(RELU) < targets.index(NEG) < targets.index(PERMUTE)


def test_down_pass_still_canonicalizes_for_u85_like_tosa_int_cf() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3))
    first_permute = graph.call_function(PERMUTE, args=(x, [0, 2, 1]))
    first_permute.meta["val"] = torch.empty((1, 3, 2))
    second_permute = graph.call_function(PERMUTE, args=(first_permute, [0, 2, 1]))
    second_permute.meta["val"] = torch.empty((1, 2, 3))
    graph.output(second_permute)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT+cf")):
        targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert PERMUTE not in targets


def test_down_pass_moves_view_after_transparent_chain() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 3, 4))
    view = graph.call_function(VIEW, args=(x, [2, 12]))
    view.meta["val"] = torch.empty((2, 12))
    relu = graph.call_function(RELU, args=(view,))
    relu.meta["val"] = torch.empty((2, 12))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((2, 12))
    graph.output(neg)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.index(RELU) < targets.index(NEG) < targets.index(VIEW)


def test_down_pass_moves_permute_to_graph_output() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(neg)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    nodes = list(graph_module.graph.nodes)
    output = next(node for node in nodes if node.op == "output")
    moved_permute = next(node for node in nodes if node.target == PERMUTE)
    moved_neg = next(node for node in nodes if node.target == NEG)

    assert output.args[0] is moved_permute
    assert moved_permute.args[0] is moved_neg
    assert nodes.index(moved_neg) < nodes.index(moved_permute) < nodes.index(output)


def test_down_pass_moves_permute_to_matching_output_branch() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    left = graph.call_function(RELU, args=(x,))
    left.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output((left, neg))

    graph_module = torch.fx.GraphModule({}, graph)
    output = next(node for node in graph.nodes if node.op == "output")
    PropagateViewCopyPermuteDownPass()._move_node(permute, output, neg)
    graph.lint()
    graph_module.recompile()

    assert output.args[0] == (left, permute)
    assert relu.args[0] is x
    assert permute.args[0] is neg


def test_up_pass_moves_permute_to_graph_input() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    relu = graph.call_function(RELU, args=(x,))
    relu.meta["val"] = torch.empty((1, 2, 3, 4))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(neg, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(permute)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    nodes = list(graph_module.graph.nodes)
    x = next(node for node in nodes if node.op == "placeholder")
    moved_permute = next(node for node in nodes if node.target == PERMUTE)
    moved_relu = next(node for node in nodes if node.target == RELU)

    assert moved_permute.args[0] is x
    assert moved_relu.args[0] is moved_permute
    assert nodes.index(x) < nodes.index(moved_permute) < nodes.index(moved_relu)


def test_up_pass_fuses_duplicate_permutes_at_placeholder() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 4, 3, 3))
    left_slice = graph.call_function(SLICE, args=(x, 1, 0, 2))
    left_slice.meta["val"] = torch.empty((1, 2, 3, 3))
    right_slice = graph.call_function(SLICE, args=(x, 1, 2, 4))
    right_slice.meta["val"] = torch.empty((1, 2, 3, 3))
    left_permute = graph.call_function(PERMUTE, args=(left_slice, [0, 2, 3, 1]))
    left_permute.meta["val"] = torch.empty((1, 3, 3, 2))
    right_permute = graph.call_function(PERMUTE, args=(right_slice, [0, 2, 3, 1]))
    right_permute.meta["val"] = torch.empty((1, 3, 3, 2))
    graph.output((left_permute, right_permute))

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    permutes = [node for node in call_nodes if node.target == PERMUTE]
    slices = [node for node in call_nodes if node.target == SLICE]
    x = next(node for node in graph_module.graph.nodes if node.op == "placeholder")

    assert len(permutes) == 1
    assert len(slices) == 2
    assert permutes[0].args == (x, [0, 2, 3, 1])
    assert [slice_node.args for slice_node in slices] == [
        (permutes[0], 3, 0, 2),
        (permutes[0], 3, 2, 4),
    ]


def test_up_pass_refreshes_permute_meta_before_view_slice_swap() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((3, 2, 8, 16))
    slice_node = graph.call_function(SLICE, args=(x, 0, 0, 1))
    slice_node.meta["val"] = torch.empty((1, 2, 8, 16))
    permute = graph.call_function(PERMUTE, args=(slice_node, [0, 3, 1, 2]))
    permute.meta["val"] = torch.empty((1, 16, 2, 8))
    view = graph.call_function(VIEW, args=(permute, [1, 32, 8]))
    view.meta["val"] = torch.empty((1, 32, 8))
    graph.output(view)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    permute = next(node for node in call_nodes if node.target == PERMUTE)
    view = next(node for node in call_nodes if node.target == VIEW)
    slice_node = next(node for node in call_nodes if node.target == SLICE)
    graph_input = next(
        node for node in graph_module.graph.nodes if node.op == "placeholder"
    )

    assert permute.args == (graph_input, [0, 3, 1, 2])
    assert permute.meta["val"].shape == torch.Size((3, 16, 2, 8))
    assert view.args == (permute, [3, 32, 8])
    assert slice_node.args == (view, 0, 0, 1)


class ViewPermutePropagationMRE(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.ops.aten.slice_copy.Tensor(x, 1, 0, 1, 1)
        x = torch.ops.aten.permute_copy.default(x, [2, 1, 0])
        return torch.ops.aten.view_copy.default(x, [8, 1])

    data = (torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),)


def test_up_pass_preserves_slice_permute_view_output() -> None:
    pipeline = PassPipeline[input_t](
        ViewPermutePropagationMRE(),
        ViewPermutePropagationMRE.data,
        quantize=False,
        pass_list=[PropagateViewCopyPermuteUpPass],
    )
    pipeline.run()


def test_up_pass_keeps_scatter_input_view_after_slice() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((3, 16, 2, 8))
    indices = graph.placeholder("indices")
    indices.meta["val"] = torch.empty((1, 4), dtype=torch.int32)
    data = graph.placeholder("data")
    data.meta["val"] = torch.empty((1, 4, 16))
    slice_node = graph.call_function(SLICE, args=(x, 0, 0, 1))
    slice_node.meta["val"] = torch.empty((1, 16, 2, 8))
    view = graph.call_function(VIEW, args=(slice_node, [1, 32, 8]))
    view.meta["val"] = torch.empty((1, 32, 8))
    scatter = graph.call_function(SCATTER, args=(view, indices, data))
    scatter.meta["val"] = torch.empty((1, 32, 8))
    graph.output(scatter)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    view = next(node for node in call_nodes if node.target == VIEW)
    slice_node = next(node for node in call_nodes if node.target == SLICE)
    scatter = next(node for node in call_nodes if node.target == SCATTER)

    assert view.args == (slice_node, [1, 32, 8])
    assert scatter.args[0] is view


@pytest.mark.parametrize(
    "width, shared, metadata, hoist",
    [
        (2, True, "static", False),
        (6, True, "static", False),
        (7, True, "static", True),
        (4, False, "static", True),
        (4, True, "symbolic", False),
        (7, True, "int48", False),
    ],
)
def test_up_pass_permute_across_slice(
    width: int, shared: bool, metadata: str, hoist: bool
) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    part = graph.call_function(SLICE, args=(x, 2, 0, width))
    permute = graph.call_function(PERMUTE, args=(part, [0, 2, 1]))
    graph.output((permute, x) if shared else (permute,))

    dtype = torch.int32 if metadata == "int48" else torch.float32
    shape_env = ShapeEnv()
    batch = (
        shape_env.create_symintnode(sympy.Symbol("batch"), hint=2)
        if metadata == "symbolic"
        else 2
    )
    if isinstance(batch, torch.SymInt):
        shape_env.constrain_symbol_range(
            batch.node.expr, compiler_min=2, compiler_max=8
        )
    with FakeTensorMode(shape_env=shape_env):
        x.meta["val"] = torch.empty((batch, 5, 12), dtype=dtype)
        part.meta["val"] = torch.empty((batch, 5, width), dtype=dtype)
        permute.meta["val"] = torch.empty((batch, width, 5), dtype=dtype)
    if metadata == "int48":
        x.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT48

    gm = _run_pass_on_graph_module(graph)
    gm.graph.lint()
    (moved,) = [n for n in gm.graph.nodes if n.target == PERMUTE]
    (source,) = moved.all_input_nodes
    assert source.target == ("x" if hoist else SLICE)
    for size in (2, 3) if metadata == "symbolic" else (2,):
        data = torch.arange(size * 5 * 12, dtype=dtype).reshape(size, 5, 12)
        expected = data[:, :, :width].transpose(1, 2)
        torch.testing.assert_close(
            gm(data), (expected, data) if shared else (expected,)
        )


def test_up_pass_does_not_block_slice_with_missing_metadata() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    part = graph.call_function(SLICE, args=(x, 2, 0, 4))
    permute = graph.call_function(PERMUTE, args=(part, [0, 2, 1]))
    graph.output((permute, x))

    # Canonicalization needs complete metadata before propagation starts.
    assert not PropagateViewCopyPermuteUpPass().blocks_moving(permute, permute, [part])


@pytest.mark.parametrize(
    "layouts, full, local",
    [
        ((None, (0, 2, 1), None), 0, 1),
        (((0, 2, 1), (2, 0, 1), None), 0, 2),
        # A shared transpose plus a local one costs 160 elements, versus 120.
        (((0, 2, 1), (2, 0, 1), (0, 2, 1)), 0, 3),
        (((0, 2, 1),) * 3, 1, 0),
    ],
)
def test_up_pass_shares_only_matching_slice_permutations(
    layouts: tuple[tuple[int, ...] | None, ...], full: int, local: int
) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    data = torch.arange(120, dtype=torch.float32).reshape(2, 5, 12)
    x.meta["val"] = data
    outputs = []
    expected = []
    for i, layout in enumerate(layouts):
        start = 4 * i
        node = graph.call_function(SLICE, args=(x, 2, start, start + 4))
        value = data[:, :, start : start + 4].contiguous()
        node.meta["val"] = value
        if layout is not None:
            node = graph.call_function(PERMUTE, args=(node, list(layout)))
            value = value.permute(layout).contiguous()
            node.meta["val"] = value
        outputs.append(node)
        expected.append(value)
    graph.output(tuple(outputs))

    gm = _run_pass_on_graph_module(graph)
    gm.graph.lint()
    torch.testing.assert_close(gm(data), tuple(expected))
    permutes = [n for n in gm.graph.nodes if n.target == PERMUTE]
    assert len(permutes) == full + local
    assert sum(n.meta["val"].numel() for n in permutes) == sum(
        value.numel() for layout, value in zip(layouts, expected) if layout is not None
    )
    assert sum(n.all_input_nodes[0].target == SLICE for n in permutes) == local
    if full:
        (shared,) = [n for n in permutes if n.all_input_nodes[0].op == "placeholder"]
        assert len(shared.users) == layouts.count((0, 2, 1))


@pytest.mark.parametrize(
    "widths, hoist",
    [
        ((1, 1), False),  # Two 1% slices would cost 50x as much if hoisted.
        ((60, 39), False),
        ((39, 60), False),
        ((40, 60), True),  # Equal volume, one fewer transpose.
        ((45, 60), True),  # Overlapping slices count once per local transpose.
    ],
)
def test_up_pass_compares_matching_slice_volume(
    widths: tuple[int, int], hoist: bool
) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    data = torch.arange(1000, dtype=torch.float32).reshape(2, 5, 100)
    x.meta["val"] = data
    outputs = []
    expected = []
    for start, end in ((0, widths[0]), (100 - widths[1], 100)):
        part = graph.call_function(SLICE, args=(x, 2, start, end))
        part.meta["val"] = data[:, :, start:end].contiguous()
        permute = graph.call_function(PERMUTE, args=(part, [1, 0, 2]))
        value = data[:, :, start:end].transpose(0, 1).contiguous()
        permute.meta["val"] = value
        outputs.append(permute)
        expected.append(value)
    graph.output(tuple(outputs))

    gm = _run_pass_on_graph_module(graph)
    gm.graph.lint()
    torch.testing.assert_close(gm(data), tuple(expected))
    permutes = [n for n in gm.graph.nodes if n.target == PERMUTE]
    assert len(permutes) == (1 if hoist else 2)
    target = "x" if hoist else SLICE
    assert all(n.all_input_nodes[0].target == target for n in permutes)
    assert sum(n.meta["val"].numel() for n in permutes) == min(
        data.numel(), sum(value.numel() for value in expected)
    )


@pytest.mark.parametrize("sibling", ["full", "multiple_users", "int48", "missing"])
def test_up_pass_counts_only_reusable_slice_permutations(sibling: str) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 5, 12))
    part = graph.call_function(SLICE, args=(x, 2, 0, 4))
    part.meta["val"] = torch.empty((2, 5, 4))
    permute = graph.call_function(PERMUTE, args=(part, [0, 2, 1]))
    other = x
    if sibling != "full":
        other = graph.call_function(SLICE, args=(x, 2, 4, 12))
        if sibling != "missing":
            other.meta["val"] = torch.empty((2, 5, 8))
        if sibling == "int48":
            other.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT48
    peer = graph.call_function(PERMUTE, args=(other, [0, 2, 1]))
    graph.output(
        (permute, peer, other) if sibling == "multiple_users" else (permute, peer)
    )

    blocked = PropagateViewCopyPermuteUpPass().blocks_moving(permute, permute, [part])
    assert blocked == (sibling != "full")


@pytest.mark.parametrize(
    "width, extra_user, hoist",
    [
        (6, False, True),  # Both slices feed multiple users in the same layout.
        (8, False, False),  # A full transpose would double the volume.
        (6, True, False),  # Another consumer needs the original layout.
    ],
)
def test_up_pass_shares_matching_slice_fanouts(
    width: int, extra_user: bool, hoist: bool
) -> None:
    """Check placement and values when both slice permutations fan out."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    data = torch.arange(10 * width, dtype=torch.float32).reshape(2, 5, width)
    x.meta["val"] = data
    outputs: list[torch.fx.Node] = []
    expected: list[torch.Tensor] = []
    for start in (0, 2):
        part = graph.call_function(SLICE, args=(x, 2, start, start + 2))
        part.meta["val"] = data[:, :, start : start + 2].contiguous()
        permute = graph.call_function(PERMUTE, args=(part, [0, 2, 1]))
        value = part.meta["val"].transpose(1, 2).contiguous()
        permute.meta["val"] = value
        neg = graph.call_function(NEG, args=(permute,))
        neg.meta["val"] = -value
        outputs.extend((permute, neg))
        expected.extend((value, -value))
    if extra_user:
        outputs.append(x)
        expected.append(data)
    graph.output(tuple(outputs))

    gm = _run_pass_on_graph_module(graph)
    gm.graph.lint()
    torch.testing.assert_close(gm(data), tuple(expected))
    permutes = [n for n in gm.graph.nodes if n.target == PERMUTE]
    assert len(permutes) == (1 if hoist else 2)
    target = "x" if hoist else SLICE
    assert all(n.all_input_nodes[0].target == target for n in permutes)


def test_up_pass_hoists_matching_transform_chain_across_slice_fanout() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 4, 3, 3))
    left_slice = graph.call_function(SLICE, args=(x, 1, 0, 2))
    left_slice.meta["val"] = torch.empty((1, 2, 3, 3))
    right_slice = graph.call_function(SLICE, args=(x, 1, 2, 4))
    right_slice.meta["val"] = torch.empty((1, 2, 3, 3))
    left_view = graph.call_function(VIEW, args=(left_slice, [1, 2, 9]))
    left_view.meta["val"] = torch.empty((1, 2, 9))
    right_view = graph.call_function(VIEW, args=(right_slice, [1, 2, 9]))
    right_view.meta["val"] = torch.empty((1, 2, 9))
    left_permute = graph.call_function(PERMUTE, args=(left_view, [0, 2, 1]))
    left_permute.meta["val"] = torch.empty((1, 9, 2))
    right_permute = graph.call_function(PERMUTE, args=(right_view, [0, 2, 1]))
    right_permute.meta["val"] = torch.empty((1, 9, 2))
    graph.output((left_permute, right_permute))

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    views = [node for node in call_nodes if node.target == VIEW]
    permutes = [node for node in call_nodes if node.target == PERMUTE]
    slices = [node for node in call_nodes if node.target == SLICE]
    graph_input = next(
        node for node in graph_module.graph.nodes if node.op == "placeholder"
    )

    assert len(views) == 1
    assert len(permutes) == 1
    assert len(slices) == 2
    assert views[0].args == (graph_input, [1, 4, 9])
    assert permutes[0].args == (views[0], [0, 2, 1])
    assert [slice_node.args for slice_node in slices] == [
        (permutes[0], 2, 0, 2),
        (permutes[0], 2, 2, 4),
    ]


def test_up_pass_hoists_unit_slice_views_with_different_args() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((5, 2, 3, 4, 6))
    left_slice = graph.call_function(SLICE, args=(x, 2, 0, 1))
    left_slice.meta["val"] = torch.empty((5, 2, 1, 4, 6))
    right_slice = graph.call_function(SLICE, args=(x, 2, 1, 2))
    right_slice.meta["val"] = torch.empty((5, 2, 1, 4, 6))
    left_view = graph.call_function(VIEW, args=(left_slice, [5, 2, 4, 6]))
    left_view.meta["val"] = torch.empty((5, 2, 4, 6))
    right_view = graph.call_function(VIEW, args=(right_slice, [5, 2, 24]))
    right_view.meta["val"] = torch.empty((5, 2, 24))
    graph.output((left_view, right_view))

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    views = [node for node in call_nodes if node.target == VIEW]
    slices = [node for node in call_nodes if node.target == SLICE]
    graph_input = next(
        node for node in graph_module.graph.nodes if node.op == "placeholder"
    )

    assert [view.args for view in views] == [
        (graph_input, [5, 2, 12, 6]),
        (graph_input, [5, 2, 72]),
    ]
    assert [slice_node.args for slice_node in slices] == [
        (views[0], 2, 0, 4),
        (views[1], 2, 24, 48),
    ]


def test_up_pass_keeps_mismatched_transform_slice_fanout_split() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 4, 3, 3))
    left_slice = graph.call_function(SLICE, args=(x, 1, 0, 2))
    left_slice.meta["val"] = torch.empty((1, 2, 3, 3))
    right_slice = graph.call_function(SLICE, args=(x, 1, 2, 4))
    right_slice.meta["val"] = torch.empty((1, 2, 3, 3))
    left_view = graph.call_function(VIEW, args=(left_slice, [1, 2, 9]))
    left_view.meta["val"] = torch.empty((1, 2, 9))
    right_permute = graph.call_function(PERMUTE, args=(right_slice, [0, 2, 3, 1]))
    right_permute.meta["val"] = torch.empty((1, 3, 3, 2))
    graph.output((left_view, right_permute))

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    slices = [node for node in call_nodes if node.target == SLICE]

    assert len(slices) == 2
    assert slices[0].args[0] is not slices[1].args[0]


def test_down_pass_moves_matching_input_permutations_after_binary_op() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 2, 3, 4))
    x_permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    x_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    y_permute = graph.call_function(PERMUTE, args=(y, [0, 2, 3, 1]))
    y_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    add = graph.call_function(ADD, args=(x_permute, y_permute))
    add.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(add)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.count(PERMUTE) == 1
    assert targets.index(ADD) < targets.index(PERMUTE)


def test_down_pass_moves_permute_through_single_exit_pointwise_region() -> None:
    """Move a dimension reorder after related per-value operations.

    Here ``P`` means permute, Both ``floor`` and ``sub`` process values independently:

        Before:  P(x) --+-----------------> sub -> output
                        |                    ^
                        +-> floor -----------+

        After:       x --+-----------------> sub -> P -> output
                        |                    ^
                        +-> floor -----------+

    The first check confirms that the permute moved after both operations. The second
    check confirms that the rewritten graph still calculates the same values.

    """
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    floor = graph.call_function(FLOOR, args=(permute,))
    floor.meta["val"] = torch.empty((1, 3, 4, 2))
    sub = graph.call_function(SUB, args=(permute, floor))
    sub.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(sub)

    x_data = torch.randn(1, 2, 3, 4)
    expected = x_data.permute(0, 2, 3, 1)
    expected = expected - expected.floor()
    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]

    assert targets.index(FLOOR) < targets.index(SUB) < targets.index(PERMUTE)
    torch.testing.assert_close(graph_module(x_data), expected)


class _BlockFloorToSubPass(PropagateViewCopyPermuteDownPass):
    def blocks_moving(
        self,
        moving_node: torch.fx.Node,
        frontier: torch.fx.Node,
        next_nodes: Sequence[torch.fx.Node],
    ) -> bool:
        return frontier.target == FLOOR and any(
            next_node.target == SUB for next_node in next_nodes
        )


def test_down_pass_checks_each_path_into_shared_pointwise_node() -> None:
    """Keep a permute when a backend rejects one path into a shared node."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    floor = graph.call_function(FLOOR, args=(permute,))
    floor.meta["val"] = torch.empty((1, 3, 4, 2))
    sub = graph.call_function(SUB, args=(permute, floor))
    sub.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(sub)

    targets = _run_pass_on_graph(graph, _BlockFloorToSubPass)

    assert targets.index(PERMUTE) < targets.index(FLOOR) < targets.index(SUB)


def test_down_pass_keeps_permute_before_multiple_exit_pointwise_region() -> None:
    """Keep a dimension reorder in place when two results are returned.

    Here ``P`` means permute. Both ``floor`` and ``sub`` are returned from the graph:

        P(x) --+-----------------> sub -> output 1
               |                    ^
               +-> floor -----------+
                         |
                         +---------------> output 0

    Moving the permute would require adding a separate reorder before each output.
    This rewrite deliberately handles only one outgoing result, so the graph
    must remain unchanged.

    """
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    floor = graph.call_function(FLOOR, args=(permute,))
    floor.meta["val"] = torch.empty((1, 3, 4, 2))
    sub = graph.call_function(SUB, args=(permute, floor))
    sub.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output((floor, sub))

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.index(PERMUTE) < targets.index(FLOOR) < targets.index(SUB)


def test_down_pass_moves_past_lower_rank_singleton_input() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 1))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    add = graph.call_function(ADD, args=(permute, y))
    add.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(add)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.index(ADD) < targets.index(PERMUTE)


def test_down_pass_lifts_permute_across_rank_expanding_binary_op() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 3))
    invariant = graph.placeholder("invariant")
    invariant.meta["val"] = torch.empty((1, 1, 1, 1))
    permute = graph.call_function(PERMUTE, args=(x, [1, 0]))
    permute.meta["val"] = torch.empty((3, 2))
    add = graph.call_function(ADD, args=(permute, invariant))
    add.meta["val"] = torch.empty((1, 1, 3, 2))
    graph.output(add)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    moved_permute = next(node for node in call_nodes if node.target == PERMUTE)

    assert targets.index(ADD) < targets.index(PERMUTE)
    assert moved_permute.args[1] == [0, 1, 3, 2]
    x_data = torch.randn(2, 3)
    invariant_data = torch.randn(1, 1, 1, 1)
    expected = x_data.permute(1, 0) + invariant_data
    torch.testing.assert_close(graph_module(x_data, invariant_data), expected)


def test_up_pass_projects_permute_across_rank_expanding_binary_op() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 3))
    invariant = graph.placeholder("invariant")
    invariant.meta["val"] = torch.empty((1, 1, 1, 1))
    add = graph.call_function(ADD, args=(x, invariant))
    add.meta["val"] = torch.empty((1, 1, 2, 3))
    permute = graph.call_function(PERMUTE, args=(add, [0, 1, 3, 2]))
    permute.meta["val"] = torch.empty((1, 1, 3, 2))
    graph.output(permute)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    moved_permute = next(node for node in call_nodes if node.target == PERMUTE)

    assert targets.index(PERMUTE) < targets.index(ADD)
    assert moved_permute.args[1] == [1, 0]
    x_data = torch.randn(2, 3)
    invariant_data = torch.randn(1, 1, 1, 1)
    expected = (x_data + invariant_data).permute(0, 1, 3, 2)
    torch.testing.assert_close(graph_module(x_data, invariant_data), expected)


@pytest.mark.parametrize(
    "binary_op",
    BINARY_OPS,
)
def test_down_pass_moves_past_invariant_input_for_all_binary_ops(
    binary_op: Callable[..., object],
) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    invariant = graph.placeholder("invariant")
    invariant.meta["val"] = torch.empty((1, 1), dtype=torch.int32)
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.int32)
    binary = graph.call_function(binary_op, args=(permute, invariant))
    output_dtype = (
        torch.bool
        if binary_op in COMPARISON_OPS
        else (
            torch.float32 if binary_op == exir_ops.edge.aten.div.Tensor else torch.int32
        )
    )
    binary.meta["val"] = torch.empty((1, 3, 4, 2), dtype=output_dtype)
    graph.output(binary)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.index(binary_op) < targets.index(PERMUTE)


@pytest.mark.parametrize("binary_op", BINARY_OPS)
def test_up_pass_crosses_invariant_fan_in_for_all_binary_ops(
    binary_op: Callable[..., object],
) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    invariant = graph.placeholder("invariant")
    invariant.meta["val"] = torch.empty((1, 1), dtype=torch.int32)
    neg = graph.call_function(NEG, args=(x,))
    neg.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    binary = graph.call_function(binary_op, args=(invariant, neg))
    output_dtype = (
        torch.bool
        if binary_op in COMPARISON_OPS
        else (
            torch.float32 if binary_op == exir_ops.edge.aten.div.Tensor else torch.int32
        )
    )
    binary.meta["val"] = torch.empty((1, 2, 3, 4), dtype=output_dtype)
    permute = graph.call_function(PERMUTE, args=(binary, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=output_dtype)
    graph.output(permute)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteUpPass)

    assert targets.index(PERMUTE) < targets.index(NEG) < targets.index(binary_op)


def test_down_pass_keeps_sunk_view_before_rank_reducing_permute() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 8, 1, 32))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((2, 8, 1, 32))
    x_view = graph.call_function(VIEW, args=(x, [2, 8, 32]))
    x_view.meta["val"] = torch.empty((2, 8, 32))
    y_view = graph.call_function(VIEW, args=(y, [2, 8, 32]))
    y_view.meta["val"] = torch.empty((2, 8, 32))
    add = graph.call_function(ADD, args=(x_view, y_view))
    add.meta["val"] = torch.empty((2, 8, 32))
    output_view = graph.call_function(VIEW, args=(add, [2, 8, 32]))
    output_view.meta["val"] = torch.empty((2, 8, 32))
    permute = graph.call_function(PERMUTE, args=(output_view, [0, 2, 1]))
    permute.meta["val"] = torch.empty((2, 32, 8))
    graph.output(permute)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    add = next(node for node in call_nodes if node.target == ADD)
    output_view = next(node for node in call_nodes if node.target == VIEW)
    permute = next(node for node in call_nodes if node.target == PERMUTE)

    assert targets.count(VIEW) == 1
    assert targets.index(ADD) < targets.index(VIEW) < targets.index(PERMUTE)
    assert add.meta["val"].shape == torch.Size((2, 8, 1, 32))
    assert output_view.args[0] is add
    assert permute.args[0] is output_view


def test_down_pass_canonicalizes_horizontally_fused_singleton_permute() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 1, 1, 1))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 1, 1, 1))
    x_permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    x_permute.meta["val"] = torch.empty((1, 1, 1, 1))
    y_permute = graph.call_function(PERMUTE, args=(y, [0, 2, 3, 1]))
    y_permute.meta["val"] = torch.empty((1, 1, 1, 1))
    add = graph.call_function(ADD, args=(x_permute, y_permute))
    add.meta["val"] = torch.empty((1, 1, 1, 1))
    graph.output(add)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    add = next(node for node in call_nodes if node.target == ADD)

    assert targets.count(PERMUTE) == 0
    assert targets.count(VIEW) == 0
    assert [input_node.name for input_node in add.all_input_nodes] == ["x", "y"]
    assert next(iter(add.users)).op == "output"


def test_down_pass_moves_matching_input_permutations_after_cat() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 2, 3, 4))
    x_permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    x_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    y_permute = graph.call_function(PERMUTE, args=(y, [0, 2, 3, 1]))
    y_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    cat_node = graph.call_function(CAT, args=([x_permute, y_permute], 3))
    cat_node.meta["val"] = torch.empty((1, 3, 4, 4))
    graph.output(cat_node)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    cat_node = next(node for node in call_nodes if node.target == CAT)

    assert targets.count(PERMUTE) == 1
    assert targets.index(CAT) < targets.index(PERMUTE)
    assert cat_node.args[1] == 1


def test_down_pass_swaps_concat_with_matching_input_permutations() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 2, 3, 4))
    x_permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    x_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    y_permute = graph.call_function(PERMUTE, args=(y, [0, 2, 3, 1]))
    y_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    cat_node = graph.call_function(CAT, args=([x_permute, y_permute], 3))
    cat_node.meta["val"] = torch.empty((1, 3, 4, 4))
    graph.output(cat_node)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    cat_node = next(node for node in call_nodes if node.target == CAT)
    permute = next(node for node in call_nodes if node.target == PERMUTE)

    assert targets.count(PERMUTE) == 1
    assert targets.index(CAT) < targets.index(PERMUTE)
    assert [input_node.name for input_node in cat_node.args[0]] == ["x", "y"]
    assert cat_node.args[1] == 1
    assert cat_node.meta["val"].shape == torch.Size((1, 4, 3, 4))
    assert permute.args == (cat_node, [0, 2, 3, 1])


def test_up_pass_moves_noop_input_permutations_before_cat() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 1, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 1, 3, 4))
    cat_node = graph.call_function(CAT, args=([x, y], 1))
    cat_node.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(cat_node, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(permute)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    cat_node = next(node for node in call_nodes if node.target == CAT)

    assert targets.count(PERMUTE) == 0
    assert targets.count(VIEW) == 2
    assert cat_node.args[1] == 3
    assert cat_node.meta["val"].shape == torch.Size((1, 3, 4, 2))
    assert all(input_node.target == VIEW for input_node in cat_node.args[0])


def test_up_pass_swaps_concat_with_noop_output_permutation() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 1, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 1, 3, 4))
    cat_node = graph.call_function(CAT, args=([x, y], 1))
    cat_node.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(cat_node, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(permute)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    cat_node = next(node for node in call_nodes if node.target == CAT)

    assert targets.count(PERMUTE) == 0
    assert targets.count(VIEW) == 2
    assert cat_node.args[1] == 3
    assert cat_node.meta["val"].shape == torch.Size((1, 3, 4, 2))
    assert all(input_node.target == VIEW for input_node in cat_node.args[0])


def test_down_pass_keeps_shared_input_permutations_before_cat() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 2, 3, 4))
    x_permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    x_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    y_permute = graph.call_function(PERMUTE, args=(y, [0, 2, 3, 1]))
    y_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(x_permute,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    cat_node = graph.call_function(CAT, args=([x_permute, y_permute], 3))
    cat_node.meta["val"] = torch.empty((1, 3, 4, 4))
    graph.output((cat_node, relu))

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    cat_node = next(node for node in call_nodes if node.target == CAT)

    assert targets.count(PERMUTE) == 2
    assert [input_node.target for input_node in cat_node.args[0]] == [
        PERMUTE,
        PERMUTE,
    ]
    assert cat_node.args[1] == 3


def test_down_pass_keeps_permutation_before_sum() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    sum_node = graph.call_function(SUM, args=(permute, [3], True))
    sum_node.meta["val"] = torch.empty((1, 3, 4, 1))
    graph.output(sum_node)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    sum_node = next(node for node in call_nodes if node.target == SUM)
    transform = next(node for node in call_nodes if node.target in (PERMUTE, VIEW))

    assert targets.index(transform.target) < targets.index(SUM)
    assert sum_node.args[1] == [3]
    assert transform.meta["val"].shape == torch.Size((1, 3, 4, 2))


@pytest.mark.parametrize("shape", [(3, 3), (2, 3)])
@pytest.mark.parametrize("mean_first", [False, True])
@pytest.mark.parametrize("run_up_pass", [False, True])
@pytest.mark.parametrize("fork", [False, True])
def test_down_pass_keeps_layout_invariant_frontier_on_its_branch(
    shape: tuple[int, int], mean_first: bool, run_up_pass: bool, fork: bool
) -> None:
    x_data = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
    y_data = x_data + 1
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty_like(x_data)
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty_like(y_data)
    permute = graph.call_function(PERMUTE, args=(x, [1, 0]))
    permute.meta["val"] = torch.empty((shape[1], shape[0]))
    mean = graph.call_function(MEAN, args=(permute, [0, 1], True))
    mean.meta["val"] = torch.empty((1, 1))
    add_args = (mean, y) if mean_first else (y, mean)
    add = graph.call_function(ADD, args=add_args)
    add.meta["val"] = torch.empty_like(y_data)
    if fork:
        neg = graph.call_function(NEG, args=(mean,))
        neg.meta["val"] = torch.empty((1, 1))
        graph.output((add, neg))
    else:
        graph.output(add)

    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    expected = graph_module(x_data, y_data)
    graph_module = PropagateViewCopyPermuteDownPass().call(graph_module).graph_module
    if run_up_pass:
        graph_module = PropagateViewCopyPermuteUpPass().call(graph_module).graph_module

    graph_module.graph.lint()
    torch.testing.assert_close(graph_module(x_data, y_data), expected)


@pytest.mark.parametrize("mean_first", [False, True])
def test_down_pass_keeps_permute_before_reduction_with_layout_dependent_user(
    mean_first: bool,
) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 512, 796))
    direct = graph.placeholder("direct")
    direct.meta["val"] = torch.empty((1, 796, 512))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 1]))
    permute.meta["val"] = torch.empty((1, 796, 512))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((1, 796, 512))
    mean = graph.call_function(MEAN, args=(relu, [1], True))
    mean.meta["val"] = torch.empty((1, 1, 512))
    sub_args = (mean, direct) if mean_first else (direct, mean)
    sub = graph.call_function(SUB, args=sub_args)
    sub.meta["val"] = torch.empty((1, 796, 512))
    graph.output(sub)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    mean = next(node for node in call_nodes if node.target == MEAN)
    sub = next(node for node in call_nodes if node.target == SUB)
    mean_input_shape = mean.all_input_nodes[0].meta["val"].shape
    mean_output_shape = mean.meta["val"].shape
    sub_input_shapes = [
        input_node.meta["val"].shape for input_node in sub.all_input_nodes
    ]
    reduction_dims = [dim % len(mean_input_shape) for dim in mean.args[1]]

    assert all(mean_output_shape[dim] == 1 for dim in reduction_dims)
    assert all(
        output_dim == 1 if dim in reduction_dims else output_dim == input_dim
        for dim, (input_dim, output_dim) in enumerate(
            zip(mean_input_shape, mean_output_shape)
        )
    )
    assert torch.broadcast_shapes(*sub_input_shapes) == sub.meta["val"].shape
    assert torch.Size((1, 512, 1)) not in sub_input_shapes


def test_down_pass_splits_permute_over_elementwise_fanout() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(permute,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output((relu, neg))

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    branch_transforms = [node for node in call_nodes if node.target == PERMUTE]

    assert targets.count(PERMUTE) == 2
    assert {transform.args[0].target for transform in branch_transforms} == {
        RELU,
        NEG,
    }


def test_down_pass_splits_permute_over_slice_fanout() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 4, 3, 3))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 3, 4))
    left_slice = graph.call_function(SLICE, args=(permute, 3, 0, 2))
    left_slice.meta["val"] = torch.empty((1, 3, 3, 2))
    right_slice = graph.call_function(SLICE, args=(permute, 3, 2, 4))
    right_slice.meta["val"] = torch.empty((1, 3, 3, 2))
    left_view = graph.call_function(VIEW, args=(left_slice, [1, 9, 2]))
    left_view.meta["val"] = torch.empty((1, 9, 2))
    right_view = graph.call_function(VIEW, args=(right_slice, [1, 9, 2]))
    right_view.meta["val"] = torch.empty((1, 9, 2))
    left_permute = graph.call_function(PERMUTE, args=(left_view, [0, 2, 1]))
    left_permute.meta["val"] = torch.empty((1, 2, 9))
    right_permute = graph.call_function(PERMUTE, args=(right_view, [0, 2, 1]))
    right_permute.meta["val"] = torch.empty((1, 2, 9))
    graph.output((left_permute, right_permute))

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    slices = [node for node in call_nodes if node.target == SLICE]
    permutes = [node for node in call_nodes if node.target == PERMUTE]
    graph_input = next(
        node for node in graph_module.graph.nodes if node.op == "placeholder"
    )

    assert [slice_node.args for slice_node in slices] == [
        (graph_input, 1, 0, 2),
        (graph_input, 1, 2, 4),
    ]
    assert all(permute_node.args[0].target == SLICE for permute_node in permutes)


def test_down_pass_stops_when_fanout_branch_has_nontransparent_op() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 3))
    weight = graph.placeholder("weight")
    weight.meta["val"] = torch.empty((2, 2))
    permute = graph.call_function(PERMUTE, args=(x, [1, 0]))
    permute.meta["val"] = torch.empty((3, 2))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((3, 2))
    mm = graph.call_function(MM, args=(permute, weight))
    mm.meta["val"] = torch.empty((3, 2))
    add = graph.call_function(ADD, args=(relu, mm))
    add.meta["val"] = torch.empty((3, 2))
    graph.output(add)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.count(PERMUTE) == 1
    assert targets.index(PERMUTE) < targets.index(RELU)
    assert targets.index(PERMUTE) < targets.index(MM)


def test_down_pass_stops_when_convergence_has_untracked_input() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 3, 4, 2))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(permute,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(permute,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    cat_node = graph.call_function(CAT, args=([relu, neg, y], 3))
    cat_node.meta["val"] = torch.empty((1, 3, 4, 6))
    graph.output(cat_node)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    branch_transforms = [node for node in call_nodes if node.target == PERMUTE]

    assert targets.count(PERMUTE) == 2
    assert {transform.args[0].target for transform in branch_transforms} == {
        RELU,
        NEG,
    }


def test_down_pass_stops_view_before_cat_converging_fanout() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    view = graph.call_function(VIEW, args=(x, [1, 3, 4, 2]))
    view.meta["val"] = torch.empty((1, 3, 4, 2))
    relu = graph.call_function(RELU, args=(view,))
    relu.meta["val"] = torch.empty((1, 3, 4, 2))
    neg = graph.call_function(NEG, args=(view,))
    neg.meta["val"] = torch.empty((1, 3, 4, 2))
    cat_node = graph.call_function(CAT, args=([relu, neg], 3))
    cat_node.meta["val"] = torch.empty((1, 3, 4, 4))
    graph.output(cat_node)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.count(VIEW) == 1
    assert targets.index(VIEW) < targets.index(RELU)
    assert targets.index(VIEW) < targets.index(NEG)


def test_up_pass_fuses_equivalent_output_permutations_before_fan_out() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    relu = graph.call_function(RELU, args=(x,))
    relu.meta["val"] = torch.empty((1, 2, 3, 4))
    first_permute = graph.call_function(PERMUTE, args=(relu, [0, 2, 3, 1]))
    first_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    second_permute = graph.call_function(PERMUTE, args=(relu, [0, 2, 3, 1]))
    second_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    first_permute.meta[SOURCE_HANDLES] = (3,)
    second_permute.meta[SOURCE_HANDLES] = (8,)
    add = graph.call_function(ADD, args=(first_permute, second_permute))
    add.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(add)
    graph.lint()
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)

    result = PropagateViewCopyPermuteUpPass().call(graph_module)
    targets = [
        node.target
        for node in result.graph_module.graph.nodes
        if node.op == "call_function"
    ]

    assert targets.count(PERMUTE) == 1
    (permute,) = result.graph_module.graph.find_nodes(
        op="call_function", target=PERMUTE
    )
    assert permute.meta[SOURCE_HANDLES] == (3, 8)
    assert targets.index(PERMUTE) < targets.index(RELU) < targets.index(ADD)


def test_up_pass_fusion_enables_further_propagation() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    relu = graph.call_function(RELU, args=(x,))
    relu.meta["val"] = torch.empty((1, 2, 3, 4))
    neg = graph.call_function(NEG, args=(relu,))
    neg.meta["val"] = torch.empty((1, 2, 3, 4))
    first_permute = graph.call_function(PERMUTE, args=(neg, [0, 2, 3, 1]))
    first_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    second_permute = graph.call_function(PERMUTE, args=(relu, [0, 2, 3, 1]))
    second_permute.meta["val"] = torch.empty((1, 3, 4, 2))
    add = graph.call_function(ADD, args=(first_permute, second_permute))
    add.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(add)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteUpPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    permutes = [node for node in call_nodes if node.target == PERMUTE]
    x = next(node for node in graph_module.graph.nodes if node.op == "placeholder")
    relu = next(node for node in call_nodes if node.target == RELU)
    neg = next(node for node in call_nodes if node.target == NEG)
    add = next(node for node in call_nodes if node.target == ADD)

    assert len(permutes) == 1
    assert permutes[0].args[0] is x
    assert relu.args[0] is permutes[0]
    assert neg.args[0] is relu
    assert set(add.all_input_nodes) == {relu, neg}


def test_propagate_moves_before_dtype_changing_rescale() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    rescale = create_rescale_node(graph, args=(x, torch.int8, [1.0], 0, 0))
    rescale.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int8)
    permute = graph.call_function(PERMUTE, args=(rescale, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.int8)
    graph.output(permute)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        targets = _run_pass_on_graph(graph)

    assert targets.index(PERMUTE) < targets.index(RESCALE)


def test_propagate_moves_through_elementwise_fork() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.float32)
    scale = graph.placeholder("scale")
    scale.meta["val"] = torch.empty((1, 1, 1, 1), dtype=torch.float32)
    bias = graph.placeholder("bias")
    bias.meta["val"] = torch.empty((1, 1, 1, 1), dtype=torch.float32)

    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.float32)
    scaled = graph.call_function(MUL, args=(permute, scale))
    scaled.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.float32)
    condition = graph.call_function(GE, args=(scaled, bias))
    condition.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.bool)
    add = graph.call_function(ADD, args=(scaled, bias))
    add.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.float32)
    sub = graph.call_function(SUB, args=(scaled, bias))
    sub.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.float32)
    floor = graph.call_function(FLOOR, args=(add,))
    floor.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.float32)
    ceil = graph.call_function(CEIL, args=(sub,))
    ceil.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.float32)
    where = graph.call_function(WHERE, args=(condition, floor, ceil))
    where.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.float32)
    graph.output(where)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.count(PERMUTE) == 1
    assert targets.index(WHERE) < targets.index(PERMUTE)


def test_propagate_stops_at_sum_reduction_fork() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.float32)
    bias = graph.placeholder("bias")
    bias.meta["val"] = torch.empty((1, 1, 1, 1), dtype=torch.float32)

    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.float32)
    condition_sum = graph.call_function(SUM, args=(permute, [1], True))
    condition_sum.meta["val"] = torch.empty((1, 1, 4, 2), dtype=torch.float32)
    condition = graph.call_function(GE, args=(condition_sum, bias))
    condition.meta["val"] = torch.empty((1, 1, 4, 2), dtype=torch.bool)
    data_sum = graph.call_function(SUM, args=(permute, [1], True))
    data_sum.meta["val"] = torch.empty((1, 1, 4, 2), dtype=torch.float32)
    data_mean = graph.call_function(MEAN, args=(permute, [1], True))
    data_mean.meta["val"] = torch.empty((1, 1, 4, 2), dtype=torch.float32)
    floor = graph.call_function(FLOOR, args=(data_sum,))
    floor.meta["val"] = torch.empty((1, 1, 4, 2), dtype=torch.float32)
    ceil = graph.call_function(CEIL, args=(data_mean,))
    ceil.meta["val"] = torch.empty((1, 1, 4, 2), dtype=torch.float32)
    where = graph.call_function(WHERE, args=(condition, floor, ceil))
    where.meta["val"] = torch.empty((1, 1, 4, 2), dtype=torch.float32)
    graph.output(where)

    graph_module = _run_pass_on_graph_module(graph, PropagateViewCopyPermuteDownPass)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    reductions = [node for node in call_nodes if node.target in {SUM, MEAN}]

    assert targets.count(PERMUTE) == 1
    assert targets.index(PERMUTE) < min(
        targets.index(reduction.target) for reduction in reductions
    )
    assert [reduction.args[1] for reduction in reductions] == [[1], [1], [1]]


def test_propagate_view_moves_through_elementwise_fork() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 12), dtype=torch.float32)
    scale = graph.placeholder("scale")
    scale.meta["val"] = torch.empty((1, 1, 1), dtype=torch.float32)
    bias = graph.placeholder("bias")
    bias.meta["val"] = torch.empty((1, 1, 1), dtype=torch.float32)

    view = graph.call_function(VIEW, args=(x, [1, 3, 8]))
    view.meta["val"] = torch.empty((1, 3, 8), dtype=torch.float32)
    scaled = graph.call_function(MUL, args=(view, scale))
    scaled.meta["val"] = torch.empty((1, 3, 8), dtype=torch.float32)
    condition = graph.call_function(GE, args=(scaled, bias))
    condition.meta["val"] = torch.empty((1, 3, 8), dtype=torch.bool)
    add = graph.call_function(ADD, args=(scaled, bias))
    add.meta["val"] = torch.empty((1, 3, 8), dtype=torch.float32)
    sub = graph.call_function(SUB, args=(scaled, bias))
    sub.meta["val"] = torch.empty((1, 3, 8), dtype=torch.float32)
    floor = graph.call_function(FLOOR, args=(add,))
    floor.meta["val"] = torch.empty((1, 3, 8), dtype=torch.float32)
    ceil = graph.call_function(CEIL, args=(sub,))
    ceil.meta["val"] = torch.empty((1, 3, 8), dtype=torch.float32)
    where = graph.call_function(WHERE, args=(condition, floor, ceil))
    where.meta["val"] = torch.empty((1, 3, 8), dtype=torch.float32)
    graph.output(where)

    targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.count(VIEW) == 1
    assert targets.index(MUL) < targets.index(VIEW)
    assert targets.index(VIEW) < targets.index(GE)
    assert targets.index(VIEW) < targets.index(ADD)
    assert targets.index(VIEW) < targets.index(SUB)


def test_propagate_fuses_permute_view_around_table() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 3, 4), dtype=torch.int8)
    table = graph.placeholder("table")
    table.meta["val"] = torch.empty((256,), dtype=torch.int8)
    permute = graph.call_function(PERMUTE, args=(x, [1, 0, 2]))
    permute.meta["val"] = torch.empty((3, 2, 4), dtype=torch.int8)
    view = graph.call_function(VIEW, args=(permute, [3, 8]))
    view.meta["val"] = torch.empty((3, 8), dtype=torch.int8)
    table_node = graph.call_function(TABLE, args=(view, table))
    table_node.meta["val"] = torch.empty((3, 8), dtype=torch.int8)
    output_view = graph.call_function(VIEW, args=(table_node, [3, 2, 4]))
    output_view.meta["val"] = torch.empty((3, 2, 4), dtype=torch.int8)
    output_permute = graph.call_function(PERMUTE, args=(output_view, [1, 0, 2]))
    output_permute.meta["val"] = torch.empty((2, 3, 4), dtype=torch.int8)
    graph.output(output_permute)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        graph_module = _run_pass_on_graph_module(
            graph, PropagateViewCopyPermuteDownPass
        )
    targets = [
        node.target for node in graph_module.graph.nodes if node.op == "call_function"
    ]

    assert targets == [TABLE]


def test_propagate_up_moves_permute_before_table() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 3, 4), dtype=torch.int8)
    table = graph.placeholder("table")
    table.meta["val"] = torch.empty((256,), dtype=torch.int8)
    table_node = graph.call_function(TABLE, args=(x, table))
    table_node.meta["val"] = torch.empty((2, 3, 4), dtype=torch.int8)
    permute = graph.call_function(PERMUTE, args=(table_node, [1, 0, 2]))
    permute.meta["val"] = torch.empty((3, 2, 4), dtype=torch.int8)
    graph.output(permute)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteUpPass)

    assert targets.index(PERMUTE) < targets.index(TABLE)


def test_propagate_down_keeps_view_before_table_with_batched_singleton_spatial() -> (
    None
):
    """Ethos-U85 miscompiles a TABLE reading [N, 1, 1, C] with N > 1.

    Sinking the view would leave the table on the [990, 1, 1, 64] operand, so it
    has to stay in front of the table.

    """
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((990, 1, 1, 64), dtype=torch.int8)
    table = graph.placeholder("table")
    table.meta["val"] = torch.empty((256,), dtype=torch.int8)
    view = graph.call_function(VIEW, args=(x, [99, 10, 64]))
    view.meta["val"] = torch.empty((99, 10, 64), dtype=torch.int8)
    table_node = graph.call_function(TABLE, args=(view, table))
    table_node.meta["val"] = torch.empty((99, 10, 64), dtype=torch.int8)
    graph.output(table_node)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.index(VIEW) < targets.index(TABLE)


def test_propagate_up_keeps_view_after_table_with_batched_singleton_spatial() -> None:
    """The upward pass must not hoist the view above the table either.

    Hoisting it would leave the table reading the view's [990, 1, 1, 64] output.

    """
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((99, 10, 64), dtype=torch.int8)
    table = graph.placeholder("table")
    table.meta["val"] = torch.empty((256,), dtype=torch.int8)
    table_node = graph.call_function(TABLE, args=(x, table))
    table_node.meta["val"] = torch.empty((99, 10, 64), dtype=torch.int8)
    view = graph.call_function(VIEW, args=(table_node, [990, 1, 1, 64]))
    view.meta["val"] = torch.empty((990, 1, 1, 64), dtype=torch.int8)
    graph.output(view)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteUpPass)

    assert targets.index(TABLE) < targets.index(VIEW)


def test_propagate_up_hoists_view_through_table_for_safe_shapes() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 1, 1, 64), dtype=torch.int8)
    table = graph.placeholder("table")
    table.meta["val"] = torch.empty((256,), dtype=torch.int8)
    table_node = graph.call_function(TABLE, args=(x, table))
    table_node.meta["val"] = torch.empty((1, 1, 1, 64), dtype=torch.int8)
    view = graph.call_function(VIEW, args=(table_node, [1, 64]))
    view.meta["val"] = torch.empty((1, 64), dtype=torch.int8)
    graph.output(view)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteUpPass)

    assert targets.index(VIEW) < targets.index(TABLE)


def test_propagate_down_still_sinks_view_through_table_for_safe_shapes() -> None:
    """The guard is limited to [N, 1, 1, C] with N > 1; other views sink."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 1, 1, 64), dtype=torch.int8)
    table = graph.placeholder("table")
    table.meta["val"] = torch.empty((256,), dtype=torch.int8)
    view = graph.call_function(VIEW, args=(x, [1, 64]))
    view.meta["val"] = torch.empty((1, 64), dtype=torch.int8)
    table_node = graph.call_function(TABLE, args=(view, table))
    table_node.meta["val"] = torch.empty((1, 64), dtype=torch.int8)
    graph.output(table_node)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        targets = _run_pass_on_graph(graph, PropagateViewCopyPermuteDownPass)

    assert targets.index(TABLE) < targets.index(VIEW)


def test_propagate_stops_at_per_channel_rescale() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 3, 4, 5), dtype=torch.int32)
    rescale = create_rescale_node(
        graph, args=(x, torch.int8, [1.0, 1.0, 1.0, 1.0, 1.0], 0, 0)
    )
    rescale.meta["val"] = torch.empty((2, 3, 4, 5), dtype=torch.int8)
    permute = graph.call_function(PERMUTE, args=(rescale, [0, 3, 1, 2]))
    permute.meta["val"] = torch.empty((2, 5, 3, 4), dtype=torch.int8)
    graph.output(permute)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        targets = _run_pass_on_graph(graph)

    assert targets.index(RESCALE) < targets.index(PERMUTE)


def test_propagate_stops_at_rescale_changing_special_dtype() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 1, 1, 15), dtype=torch.int32)
    x.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT48
    rescale = create_rescale_node(graph, args=(x, torch.int32, [1.0], 0, 0))
    rescale.meta["val"] = torch.empty((1, 1, 1, 15), dtype=torch.int32)
    view = graph.call_function(VIEW, args=(rescale, [15]))
    view.meta["val"] = torch.empty((15,), dtype=torch.int32)
    graph.output(view)

    targets = _run_pass_on_graph(graph)

    assert targets.index(RESCALE) < targets.index(VIEW)


def test_propagate_up_stops_at_shared_rescale_producer() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((10, 80, 16), dtype=torch.int8)
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((10, 80, 16), dtype=torch.int32)
    rescale = create_rescale_node(graph, args=(x, torch.int32, [1.0], 0, 0))
    rescale.meta["val"] = torch.empty((10, 80, 16), dtype=torch.int32)
    permute = graph.call_function(PERMUTE, args=(rescale, [1, 0, 2]))
    permute.meta["val"] = torch.empty((80, 10, 16), dtype=torch.int32)
    add = graph.call_function(ADD, args=(rescale, y))
    add.meta["val"] = torch.empty((10, 80, 16), dtype=torch.int32)
    graph.output((permute, add))

    targets = _run_pass_on_graph(graph)

    assert targets.index(RESCALE) < targets.index(PERMUTE)


def test_smaller_dtype_pass_restores_permute_after_narrowing_rescale_fed_by_binary_op() -> (
    None
):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    add = graph.call_function(ADD, args=(x, y))
    add.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    rescale = create_rescale_node(graph, args=(add, torch.int8, [1.0], 0, 0))
    rescale.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int8)
    permute = graph.call_function(PERMUTE, args=(rescale, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.int8)
    graph.output(permute)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        graph_module = _run_pass_on_graph_module(graph)
        result = MoveDataMovementOpsToSmallerDtypePass().call(graph_module)
        targets = [
            node.target
            for node in result.graph_module.graph.nodes
            if node.op == "call_function"
        ]

    assert targets.index(RESCALE) < targets.index(PERMUTE)


def test_propagate_up_crosses_same_width_rescale_fed_by_binary_op() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    add = graph.call_function(ADD, args=(x, y))
    add.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    rescale = create_rescale_node(graph, args=(add, torch.int32, [1.0], 0, 0))
    rescale.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    permute = graph.call_function(PERMUTE, args=(rescale, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.int32)
    graph.output(permute)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        targets = _run_pass_on_graph(graph)

    assert targets.index(PERMUTE) < targets.index(RESCALE)


def test_smaller_dtype_pass_restores_permute_after_narrowing_rescale_from_shared_placeholder() -> (
    None
):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    rescale = create_rescale_node(graph, args=(x, torch.int8, [1.0], 0, 0))
    rescale.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int8)
    other = graph.call_function(NEG, args=(x,))
    other.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    permute = graph.call_function(PERMUTE, args=(rescale, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.int8)
    graph.output((permute, other))

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        graph_module = _run_pass_on_graph_module(graph)
        result = MoveDataMovementOpsToSmallerDtypePass().call(graph_module)
        targets = [
            node.target
            for node in result.graph_module.graph.nodes
            if node.op == "call_function"
        ]

    assert targets.index(RESCALE) < targets.index(PERMUTE)


def test_propagate_up_crosses_widening_rescale_fed_by_binary_op() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int8)
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int8)
    add = graph.call_function(ADD, args=(x, y))
    add.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int8)
    rescale = create_rescale_node(graph, args=(add, torch.int32, [1.0], 0, 0))
    rescale.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    permute = graph.call_function(PERMUTE, args=(rescale, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.int32)
    graph.output(permute)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        targets = _run_pass_on_graph(graph)

    assert targets.index(PERMUTE) < targets.index(RESCALE)


def test_smaller_dtype_pass_restores_permute_after_narrowing_rescale_behind_unary() -> (
    None
):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    clone = graph.call_function(CLONE, args=(x,))
    clone.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    rescale = create_rescale_node(graph, args=(clone, torch.int8, [1.0], 0, 0))
    rescale.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int8)
    permute = graph.call_function(PERMUTE, args=(rescale, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.int8)
    graph.output(permute)

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        graph_module = _run_pass_on_graph_module(graph)
        result = MoveDataMovementOpsToSmallerDtypePass().call(graph_module)
        targets = [
            node.target
            for node in result.graph_module.graph.nodes
            if node.op == "call_function"
        ]

    assert targets.index(RESCALE) < targets.index(PERMUTE)


def test_tagged_int48_permute_does_not_propagate() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    x.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT48
    relu = graph.call_function(RELU, args=(x,))
    relu.meta["val"] = torch.empty((1, 2, 3, 4), dtype=torch.int32)
    relu.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT48
    permute = graph.call_function(PERMUTE, args=(relu, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2), dtype=torch.int32)
    permute.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT48
    graph.output(permute)

    targets = _run_pass_on_graph(graph)

    assert targets.index(RELU) < targets.index(PERMUTE)


def test_permute_does_not_cross_int48_rescale_input() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 3, 5), dtype=torch.int32)
    x.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT48
    rescale = create_rescale_node(graph, args=(x, torch.int8, [0.25], 0, 0))
    rescale.meta["val"] = torch.empty((2, 3, 5), dtype=torch.int8)
    permute = graph.call_function(PERMUTE, args=(rescale, [1, 0, 2]))
    permute.meta["val"] = torch.empty((3, 2, 5), dtype=torch.int8)
    graph.output(permute)

    targets = _run_pass_on_graph(graph)

    assert targets.index(RESCALE) < targets.index(PERMUTE)


def test_propagate_keeps_output_view_after_sum_with_split_dim_remap() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((6, 4))
    sum_node = graph.call_function(SUM, args=(x, [0], True))
    sum_node.meta["val"] = torch.empty((1, 4))
    view = graph.call_function(VIEW, args=(sum_node, [1, 1, 4]))
    view.meta["val"] = torch.empty((1, 1, 4))
    graph.output(view)

    graph_module = _run_pass_on_graph_module(graph)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    sum_node = next(node for node in call_nodes if node.target == SUM)
    view = next(node for node in call_nodes if node.target == VIEW)

    assert targets.index(SUM) < targets.index(VIEW)
    assert sum_node.args[1] == [0]
    assert view.args[1] == [1, 1, 4]


def test_propagate_stops_view_map_update_before_sum() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((6, 4))
    slice_node = graph.call_function(SLICE, args=(x, 0, 0, 4))
    slice_node.meta["val"] = torch.empty((4, 4))
    sum_node = graph.call_function(SUM, args=(slice_node, [0], True))
    sum_node.meta["val"] = torch.empty((1, 4))
    view = graph.call_function(VIEW, args=(sum_node, [1, 1, 4]))
    view.meta["val"] = torch.empty((1, 1, 4))
    graph.output(view)

    graph_module = _run_pass_on_graph_module(graph)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    view = next(node for node in call_nodes if node.target == VIEW)
    slice_node = next(node for node in call_nodes if node.target == SLICE)
    sum_node = next(node for node in call_nodes if node.target == SUM)

    assert targets.index(SLICE) < targets.index(SUM) < targets.index(VIEW)
    assert view.args[1] == [1, 1, 4]
    assert slice_node.args[1] == 0
    assert sum_node.args[1] == [0]


def test_propagate_moves_output_view_before_mean_with_split_dim_remap() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((6, 4))
    mean_node = graph.call_function(MEAN, args=(x, [0], True))
    mean_node.meta["val"] = torch.empty((1, 4))
    view = graph.call_function(VIEW, args=(mean_node, [1, 1, 4]))
    view.meta["val"] = torch.empty((1, 1, 4))
    graph.output(view)

    graph_module = _run_pass_on_graph_module(graph)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    mean_node = next(node for node in call_nodes if node.target == MEAN)
    view = next(node for node in call_nodes if node.target == VIEW)

    assert targets.index(VIEW) < targets.index(MEAN)
    assert mean_node.args[1] == [0, 1]
    assert view.args[1] == [6, 1, 4]


def test_propagate_keeps_reduction_squeeze_after_sum() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 50, 10, 20))
    sum_node = graph.call_function(SUM, args=(x, [-1], True))
    sum_node.meta["val"] = torch.empty((1, 50, 10, 1))
    view = graph.call_function(VIEW, args=(sum_node, [1, 50, 10]))
    view.meta["val"] = torch.empty((1, 50, 10))
    graph.output(view)

    graph_module = _run_pass_on_graph_module(graph)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    sum_node = next(node for node in call_nodes if node.target == SUM)
    view = next(node for node in call_nodes if node.target == VIEW)

    assert targets.index(SUM) < targets.index(VIEW)
    assert sum_node.args[1] == [-1]
    assert view.args[1] == [1, 50, 10]


def test_propagate_keeps_unit_slice_before_reordering_view() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 3, 1, 7))
    slice_node = graph.call_function(SLICE, args=(x, 3, 2, 3))
    slice_node.meta["val"] = torch.empty((1, 3, 1, 1))
    view = graph.call_function(VIEW, args=(slice_node, [1, 1, 1, 3]))
    view.meta["val"] = torch.empty((1, 1, 1, 3))
    graph.output(view)

    graph_module = _run_pass_on_graph_module(graph)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    slice_node = next(node for node in call_nodes if node.target == SLICE)
    view = next(node for node in call_nodes if node.target == VIEW)

    assert targets.index(SLICE) < targets.index(VIEW)
    assert slice_node.args[1:4] == (3, 2, 3)
    assert view.args == (slice_node, [1, 1, 1, 3])


def test_propagate_stops_when_downward_inputs_are_not_equivalent_transforms() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 3, 4, 2))
    permute = graph.call_function(PERMUTE, args=(x, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    add = graph.call_function(ADD, args=(permute, y))
    add.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(add)

    targets = _run_pass_on_graph(graph)

    assert targets.index(PERMUTE) < targets.index(ADD)


def test_propagate_stops_split_dim_view_at_slice() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((6, 4))
    slice_node = graph.call_function(SLICE, args=(x, 0, 0, 4))
    slice_node.meta["val"] = torch.empty((4, 4))
    view = graph.call_function(VIEW, args=(slice_node, [2, 2, 4]))
    view.meta["val"] = torch.empty((2, 2, 4))
    graph.output(view)

    targets = _run_pass_on_graph(graph)

    assert targets.index(SLICE) < targets.index(VIEW)


def test_propagate_stops_merged_trailing_dim_view_at_slice() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((25, 5, 13, 7))
    slice_node = graph.call_function(SLICE, args=(x, 1, 0, 2))
    slice_node.meta["val"] = torch.empty((25, 2, 13, 7))
    view = graph.call_function(VIEW, args=(slice_node, [1, 25, 182]))
    view.meta["val"] = torch.empty((1, 25, 182))
    graph.output(view)

    targets = _run_pass_on_graph(graph)

    assert targets.index(SLICE) < targets.index(VIEW)


def test_propagate_stops_split_dim_view_at_cat() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((3, 4))
    cat_node = graph.call_function(CAT, args=([x, y], 0))
    cat_node.meta["val"] = torch.empty((6, 4))
    view = graph.call_function(VIEW, args=(cat_node, [2, 3, 4]))
    view.meta["val"] = torch.empty((2, 3, 4))
    graph.output(view)

    targets = _run_pass_on_graph(graph)

    assert targets.index(CAT) < targets.index(VIEW)


def test_propagate_keeps_channel_unit_slice_before_reordering_view() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    slice_node = graph.call_function(SLICE, args=(x, 1, 0, 1))
    slice_node.meta["val"] = torch.empty((1, 1, 3, 4))
    view = graph.call_function(VIEW, args=(slice_node, [1, 3, 4, 1]))
    view.meta["val"] = torch.empty((1, 3, 4, 1))
    graph.output(view)

    graph_module = _run_pass_on_graph_module(graph)
    call_nodes = [
        node for node in graph_module.graph.nodes if node.op == "call_function"
    ]
    targets = [node.target for node in call_nodes]
    slice_node = next(node for node in call_nodes if node.target == SLICE)
    view = next(node for node in call_nodes if node.target == VIEW)

    assert targets.index(SLICE) < targets.index(VIEW)
    assert slice_node.args[1:4] == (1, 0, 1)
    assert view.args == (slice_node, [1, 3, 4, 1])


def test_propagate_up_stops_at_multiple_distinct_edge_nodes() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 2, 3, 4))
    add = graph.call_function(ADD, args=(x, y))
    add.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(add, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(permute)

    targets = _run_pass_on_graph(graph)

    assert targets.count(PERMUTE) == 1
    assert targets.index(ADD) < targets.index(PERMUTE)


def test_propagate_up_moves_to_top_node_before_distinct_edge_nodes() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3, 4))
    y = graph.placeholder("y")
    y.meta["val"] = torch.empty((1, 2, 3, 4))
    add = graph.call_function(ADD, args=(x, y))
    add.meta["val"] = torch.empty((1, 2, 3, 4))
    relu = graph.call_function(RELU, args=(add,))
    relu.meta["val"] = torch.empty((1, 2, 3, 4))
    permute = graph.call_function(PERMUTE, args=(relu, [0, 2, 3, 1]))
    permute.meta["val"] = torch.empty((1, 3, 4, 2))
    graph.output(permute)

    targets = _run_pass_on_graph(graph)

    assert targets.count(PERMUTE) == 1
    assert targets.index(ADD) < targets.index(PERMUTE) < targets.index(RELU)


def test_propagate_stops_rank_changing_view_at_slice() -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 2, 3))
    slice_node = graph.call_function(SLICE, args=(x, 0, 0, 1))
    slice_node.meta["val"] = torch.empty((1, 2, 3))
    view = graph.call_function(VIEW, args=(slice_node, [2, 3]))
    view.meta["val"] = torch.empty((2, 3))
    graph.output(view)

    targets = _run_pass_on_graph(graph)

    assert targets.index(SLICE) < targets.index(VIEW)

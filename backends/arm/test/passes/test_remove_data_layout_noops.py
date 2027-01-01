# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch
from executorch.backends.arm._passes import (
    CanonicalizeViewCopyPermutePass,
    DeduplicateConstShapesPass,
    EnsureUniqueOutputNodesPass,
    ExirToTosaPass,
    FuseConvPaddingPass,
    FuseDuplicateUsersPass,
    InsertRescalePass,
    RemoveNoopPass,
    RewriteSlicePass,
    SymbolicToTosaShapesPass,
)
from executorch.backends.arm._passes.arm_pass_manager import ArmPassManager
from executorch.backends.arm._passes.tosa_lowering_utils import create_const
from executorch.backends.arm.test.tester.test_pipeline import PassPipeline
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch._export.utils import _get_shape_env_from_gm
from torch.export import Dim, export, ExportedProgram
from torch.fx import Graph, GraphModule, Node


def _call(
    graph: Graph,
    target,
    args,
    val,
    kwargs=None,
) -> Node:
    node = graph.call_function(target, args, kwargs or {})
    node.meta["val"] = val
    return node


def _count_target(graph_module: GraphModule, target) -> int:
    return sum(node.target == target for node in graph_module.graph.nodes)


def _run_remove_noop(graph_module: GraphModule) -> GraphModule:
    spec = TosaSpecification.create_from_string("TOSA-1.0+FP")
    with TosaLoweringContext(spec):
        result = RemoveNoopPass()(graph_module)
    assert result is not None
    return result.graph_module


def _tosa_data_layout_graph(
    target,
    shape_values: tuple[list[int], ...],
    output_shape: tuple[int, ...],
) -> GraphModule:
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(2, 3)
    shape_nodes = [
        _call(
            graph,
            exir_ops.backend.tosa.CONST_SHAPE.default,
            (values,),
            values,
        )
        for values in shape_values
    ]
    kwargs = (
        {"value": create_const(graph, 0.0, x.meta["val"].dtype, x)}
        if target == exir_ops.backend.tosa.PAD.default
        else {}
    )
    result = _call(
        graph,
        target,
        (x, *shape_nodes),
        torch.ones(output_shape),
        kwargs,
    )
    graph.output((result,))
    return GraphModule(torch.nn.Module(), graph)


@pytest.mark.parametrize(
    "target",
    [
        exir_ops.edge.aten.cat.default,
        exir_ops.edge.aten.concatenate.default,
    ],
)
def test_remove_single_input_concat(target):
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(2, 3)
    concat = _call(graph, target, ([x], 0), torch.ones(2, 3))
    graph.output((concat,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, target) == 0
    assert result.graph.output_node().args[0][0].op == "placeholder"


def test_keep_multi_input_concat():
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(2, 3)
    concat = _call(
        graph,
        exir_ops.edge.aten.cat.default,
        ([x, x], 0),
        torch.ones(4, 3),
    )
    graph.output((concat,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, exir_ops.edge.aten.cat.default) == 1


def test_lower_broadcast_copy_to_repeat():
    graph = Graph()
    destination = graph.placeholder("destination")
    destination.meta["val"] = torch.zeros(2, 3, 4)
    source = graph.placeholder("source")
    source.meta["val"] = torch.tensor(1.0)
    copy = _call(
        graph,
        exir_ops.edge.aten.copy.default,
        (destination, source),
        torch.ones(2, 3, 4),
    )
    other = graph.placeholder("other")
    other.meta["val"] = torch.ones(2, 3, 4)
    concat = _call(
        graph,
        exir_ops.edge.aten.cat.default,
        ([copy, other], 2),
        torch.ones(2, 3, 8),
    )
    graph.output((concat,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, exir_ops.edge.aten.copy.default) == 0
    assert _count_target(result, exir_ops.edge.aten.view_copy.default) == 1
    assert _count_target(result, exir_ops.edge.aten.repeat.default) == 1

    output = result(
        torch.zeros(2, 3, 4),
        torch.tensor(2.0),
        torch.ones(2, 3, 4),
    )[0]
    expected = torch.cat((torch.full((2, 3, 4), 2.0), torch.ones(2, 3, 4)), dim=2)
    torch.testing.assert_close(output, expected)

    spec = TosaSpecification.create_from_string("TOSA-1.0+FP")
    exported_program = export(torch.nn.Identity(), (torch.ones(1),), strict=True)
    with TosaLoweringContext(spec):
        lowered = ExirToTosaPass(exported_program)(result).graph_module
    assert _count_target(lowered, exir_ops.edge.aten.view_copy.default) == 0
    assert _count_target(lowered, exir_ops.edge.aten.repeat.default) == 0
    assert _count_target(lowered, exir_ops.backend.tosa.RESHAPE.default) == 1
    assert _count_target(lowered, exir_ops.backend.tosa.TILE.default) == 1


def test_lower_copy_dtype_conversion():
    graph = Graph()
    destination = graph.placeholder("destination")
    destination.meta["val"] = torch.zeros(2, 3)
    source = graph.placeholder("source")
    source.meta["val"] = torch.ones(2, 3, dtype=torch.int32)
    copy = _call(
        graph,
        exir_ops.edge.aten.copy.default,
        (destination, source),
        torch.ones(2, 3),
    )
    graph.output((copy,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, exir_ops.edge.aten.copy.default) == 0
    assert (
        _count_target(result, exir_ops.edge.dim_order_ops._to_dim_order_copy.default)
        == 1
    )
    output = result(torch.zeros(2, 3), torch.full((2, 3), 2, dtype=torch.int32))[0]
    torch.testing.assert_close(output, torch.full((2, 3), 2.0))


def test_keep_identity_bilinear_upsample_when_only_partition_op():
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(1, 4, 768, 384)
    upsample = _call(
        graph,
        exir_ops.edge.aten.upsample_bilinear2d.vec,
        (x, None, False, [1.0, 1.0]),
        torch.ones(1, 4, 768, 384),
    )
    graph.output((upsample,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, exir_ops.edge.aten.upsample_bilinear2d.vec) == 1


def test_keep_identity_nearest_upsample_when_only_partition_op():
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(1, 4, 768, 384)
    upsample = _call(
        graph,
        exir_ops.edge.aten.upsample_nearest2d.vec,
        (x, None, [1.0, 1.0]),
        torch.ones(1, 4, 768, 384),
    )
    graph.output((upsample,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, exir_ops.edge.aten.upsample_nearest2d.vec) == 1


def test_keep_identity_bilinear_upsample_with_only_removable_noops():
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(1, 4, 768, 384)
    upsample = _call(
        graph,
        exir_ops.edge.aten.upsample_bilinear2d.vec,
        (x, None, False, [1.0, 1.0]),
        torch.ones(1, 4, 768, 384),
    )
    alias = _call(
        graph,
        exir_ops.edge.aten.alias_copy.default,
        (upsample,),
        torch.ones(1, 4, 768, 384),
    )
    graph.output((alias,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, exir_ops.edge.aten.upsample_bilinear2d.vec) == 1
    assert _count_target(result, exir_ops.edge.aten.alias_copy.default) == 1


def test_remove_identity_bilinear_upsample_when_compute_op_survives():
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(1, 4, 768, 384)
    y = graph.placeholder("y")
    y.meta["val"] = torch.ones(1, 4, 768, 384)
    upsample = _call(
        graph,
        exir_ops.edge.aten.upsample_bilinear2d.vec,
        (x, None, False, [1.0, 1.0]),
        torch.ones(1, 4, 768, 384),
    )
    add = _call(
        graph,
        exir_ops.edge.aten.add.Tensor,
        (upsample, y),
        torch.ones(1, 4, 768, 384),
    )
    graph.output((add,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, exir_ops.edge.aten.upsample_bilinear2d.vec) == 0
    assert _count_target(result, exir_ops.edge.aten.add.Tensor) == 1


def test_keep_bilinear_upsample_with_rounded_identity_shape():
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(1, 4, 3, 3)
    upsample = _call(
        graph,
        exir_ops.edge.aten.upsample_bilinear2d.vec,
        (x, None, False, [1.1, 1.1]),
        torch.ones(1, 4, 3, 3),
    )
    graph.output((upsample,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, exir_ops.edge.aten.upsample_bilinear2d.vec) == 1


class _ResizeNearestToExampleSpatialSizeModule(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.interpolate(x, size=(8, 3), mode="nearest")


class _ResizeBilinearToExampleSpatialSizeModule(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.interpolate(
            x, size=(8, 3), mode="bilinear", align_corners=False
        )


@pytest.mark.parametrize(
    "module, target",
    [
        (
            _ResizeNearestToExampleSpatialSizeModule(),
            exir_ops.edge.aten.upsample_nearest2d.vec,
        ),
        (
            _ResizeBilinearToExampleSpatialSizeModule(),
            exir_ops.edge.aten.upsample_bilinear2d.vec,
        ),
    ],
)
def test_keep_upsample_matching_example_shape_with_dynamic_spatial_dims(module, target):
    exported_program = export(
        module,
        (torch.ones(2, 4, 8, 3),),
        dynamic_shapes={
            "x": {
                2: Dim("input_height", min=4, max=12),
                3: Dim("input_width", min=2, max=6),
            }
        },
        strict=True,
    )
    edge_program = to_edge(
        exported_program,
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()

    assert _count_target(edge_program.graph_module, target) == 1
    result = _run_remove_noop(edge_program.graph_module)

    assert _count_target(result, target) == 1


class _IdentityUpsampleModule(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.interpolate(
            x, scale_factor=1.0, mode="bilinear", align_corners=False
        )


def test_keep_identity_bilinear_upsample_backend_pipeline_when_only_partition_op():
    exported_program = export(
        _IdentityUpsampleModule(), (torch.ones(1, 4, 768, 384),), strict=True
    )
    edge_program = to_edge(
        exported_program,
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()

    assert (
        _count_target(
            edge_program.graph_module, exir_ops.edge.aten.upsample_bilinear2d.vec
        )
        == 1
    )

    graph_module = ArmPassManager(
        TosaCompileSpec("TOSA-1.0+FP")
    ).transform_to_backend_pipeline(edge_program, edge_program.graph_module)

    assert _count_target(graph_module, exir_ops.backend.tosa.RESIZE.default) == 1


def test_remove_full_slice_and_unused_shape_constants():
    graph_module = _tosa_data_layout_graph(
        exir_ops.backend.tosa.SLICE.default,
        ([0, 0], [2, 3]),
        (2, 3),
    )

    result = _run_remove_noop(graph_module)

    assert _count_target(result, exir_ops.backend.tosa.SLICE.default) == 0
    assert _count_target(result, exir_ops.backend.tosa.CONST_SHAPE.default) == 0
    assert result.graph.output_node().args[0][0].op == "placeholder"


def test_keep_partial_slice():
    graph_module = _tosa_data_layout_graph(
        exir_ops.backend.tosa.SLICE.default,
        ([1, 0], [1, 3]),
        (1, 3),
    )

    result = _run_remove_noop(graph_module)

    assert _count_target(result, exir_ops.backend.tosa.SLICE.default) == 1


def test_keep_slice_with_nonconstant_shape_operands():
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(2, 3)
    starts = graph.placeholder("starts")
    starts.meta["val"] = [0, 0]
    sizes = graph.placeholder("sizes")
    sizes.meta["val"] = [2, 3]
    sliced = _call(
        graph,
        exir_ops.backend.tosa.SLICE.default,
        (x, starts, sizes),
        torch.ones(2, 3),
    )
    graph.output((sliced,))

    result = _run_remove_noop(GraphModule(torch.nn.Module(), graph))

    assert _count_target(result, exir_ops.backend.tosa.SLICE.default) == 1


def test_keep_full_slice_with_symbolic_shape():
    class FullSlice(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.slice.Tensor(x, 0, 0, torch.iinfo(torch.int64).max, 1)

    exported_program = export(
        FullSlice(),
        (torch.ones(4, 3),),
        dynamic_shapes={
            "x": {0: torch.export.Dim("batch", min=2, max=8)},
        },
        strict=True,
    )
    edge_program = to_edge(
        exported_program,
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()
    spec = TosaSpecification.create_from_string("TOSA-1.0+FP")
    with TosaLoweringContext(spec, _get_shape_env_from_gm(edge_program.graph_module)):
        rewritten = RewriteSlicePass()(edge_program.graph_module).graph_module

    slice_nodes = [
        node
        for node in rewritten.graph.nodes
        if node.target == exir_ops.backend.tosa.SLICE.default
    ]
    assert len(slice_nodes) == 1
    size = slice_nodes[0].args[2][0]
    assert isinstance(size, Node)
    assert size.meta["val"] == slice_nodes[0].meta["val"].shape[0]

    result = _run_remove_noop(rewritten)

    assert _count_target(result, exir_ops.backend.tosa.SLICE.default) == 1


def test_remove_zero_pad_and_unused_shape_constant():
    graph_module = _tosa_data_layout_graph(
        exir_ops.backend.tosa.PAD.default,
        ([0, 0, 0, 0],),
        (2, 3),
    )

    result = _run_remove_noop(graph_module)

    assert _count_target(result, exir_ops.backend.tosa.PAD.default) == 0
    assert _count_target(result, exir_ops.backend.tosa.CONST_SHAPE.default) == 0


def test_keep_nonzero_pad():
    graph_module = _tosa_data_layout_graph(
        exir_ops.backend.tosa.PAD.default,
        ([0, 0, 1, 0],),
        (2, 4),
    )

    result = _run_remove_noop(graph_module)

    assert _count_target(result, exir_ops.backend.tosa.PAD.default) == 1


@pytest.mark.parametrize("padding", [[], [0], [0, 0]])
def test_reject_malformed_zero_pad(padding: list[int]):
    graph_module = _tosa_data_layout_graph(
        exir_ops.backend.tosa.PAD.default,
        (padding,),
        (2, 3),
    )

    with pytest.raises(TosaValueError, match="Padding length"):
        _run_remove_noop(graph_module)


def test_noop_removal_exposes_transpose_cleanup():
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(2, 3)
    first_permute = _call(
        graph,
        exir_ops.edge.aten.permute_copy.default,
        (x, [1, 0]),
        torch.ones(3, 2),
    )
    padding = _call(
        graph,
        exir_ops.backend.tosa.CONST_SHAPE.default,
        ([0, 0, 0, 0],),
        [0, 0, 0, 0],
    )
    padded = _call(
        graph,
        exir_ops.backend.tosa.PAD.default,
        (first_permute, padding),
        torch.ones(3, 2),
        {"value": 0.0},
    )
    second_permute = _call(
        graph,
        exir_ops.edge.aten.permute_copy.default,
        (padded, [1, 0]),
        torch.ones(2, 3),
    )
    graph.output((second_permute,))

    graph_module = _run_remove_noop(GraphModule(torch.nn.Module(), graph))
    result = CanonicalizeViewCopyPermutePass()(graph_module).graph_module

    assert _count_target(result, exir_ops.backend.tosa.PAD.default) == 0
    assert _count_target(result, exir_ops.edge.aten.permute_copy.default) == 0


def test_noop_removal_exposes_duplicate_user_cleanup():
    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.ones(2, 3)
    y = graph.placeholder("y")
    y.meta["val"] = torch.ones(2, 3)
    padding = _call(
        graph,
        exir_ops.backend.tosa.CONST_SHAPE.default,
        ([0, 0, 0, 0],),
        [0, 0, 0, 0],
    )
    padded = _call(
        graph,
        exir_ops.backend.tosa.PAD.default,
        (x, padding),
        torch.ones(2, 3),
        {"value": 0.0},
    )
    first_add = _call(
        graph,
        exir_ops.edge.aten.add.Tensor,
        (padded, y),
        torch.ones(2, 3),
    )
    second_add = _call(
        graph,
        exir_ops.edge.aten.add.Tensor,
        (x, y),
        torch.ones(2, 3),
    )
    graph.output((first_add, second_add))

    graph_module = _run_remove_noop(GraphModule(torch.nn.Module(), graph))
    graph_module = FuseDuplicateUsersPass()(graph_module).graph_module
    result = EnsureUniqueOutputNodesPass()(graph_module).graph_module

    assert _count_target(result, exir_ops.edge.aten.add.Tensor) == 1
    outputs = result.graph.output_node().args[0]
    assert outputs[0] is not outputs[1]


class _PipelineInspectionPassManager(ArmPassManager):
    def _transform(
        self, exported_program: ExportedProgram, graph_module: GraphModule
    ) -> GraphModule:
        return graph_module


class _DataLayoutNoopPipelineModule(torch.nn.Module):
    def forward(self, x, y):
        selected = torch.select(x, 1, 0)
        permuted = x.permute(0, 2, 1)
        permuted = torch.nn.functional.pad(permuted, (0, 0, 0, 0, 0, 0))
        permuted = permuted.permute(0, 2, 1)
        padded = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 0))
        return selected, permuted, padded + y, x + y


def test_data_layout_noop_cleanup_backend_pipeline():
    exported_program = export(
        _DataLayoutNoopPipelineModule(),
        (torch.ones(2, 1, 3), torch.ones(2, 1, 3)),
        strict=True,
    )
    edge_program = to_edge(
        exported_program,
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()

    assert (
        _count_target(edge_program.graph_module, exir_ops.edge.aten.select_copy.int)
        == 1
    )
    assert (
        _count_target(
            edge_program.graph_module,
            exir_ops.edge.aten.constant_pad_nd.default,
        )
        == 2
    )
    assert (
        _count_target(
            edge_program.graph_module, exir_ops.edge.aten.permute_copy.default
        )
        == 2
    )
    assert _count_target(edge_program.graph_module, exir_ops.edge.aten.add.Tensor) == 2

    graph_module = ArmPassManager(
        TosaCompileSpec("TOSA-1.0+FP")
    ).transform_to_backend_pipeline(edge_program, edge_program.graph_module)

    assert _count_target(graph_module, exir_ops.backend.tosa.PAD.default) == 0
    assert _count_target(graph_module, exir_ops.backend.tosa.SLICE.default) == 0
    assert _count_target(graph_module, exir_ops.edge.aten.permute_copy.default) == 0
    assert _count_target(graph_module, exir_ops.backend.tosa.TRANSPOSE.default) == 0

    add_nodes = [
        node
        for node in graph_module.graph.nodes
        if node.target == exir_ops.backend.tosa.ADD.default
    ]
    identity_nodes = [
        node
        for node in graph_module.graph.nodes
        if node.target == exir_ops.backend.tosa.IDENTITY.default
    ]
    assert len(add_nodes) == 1
    assert len(identity_nodes) == 2
    assert all(node.args[0] is add_nodes[0] for node in identity_nodes)

    outputs = graph_module.graph.output_node().args[0]
    assert len(outputs) == len(set(outputs))
    graph_module.graph.lint()


def test_data_layout_noop_cleanup_pipeline_order():
    exported_program = export(torch.nn.Identity(), (torch.ones(1),), strict=True)
    pass_manager = _PipelineInspectionPassManager(TosaCompileSpec("TOSA-1.0+FP"))

    pass_manager.transform_to_backend_pipeline(
        exported_program, exported_program.graph_module
    )

    pass_types = [type(pass_) for pass_ in pass_manager.passes]
    exir_to_tosa_index = pass_types.index(ExirToTosaPass)
    cleanup_indices = [
        index
        for index, pass_type in enumerate(pass_types)
        if pass_type is RemoveNoopPass
    ]
    pre_tosa_cleanup = max(
        index for index in cleanup_indices if index < exir_to_tosa_index
    )
    post_tosa_cleanup = min(
        index for index in cleanup_indices if index > exir_to_tosa_index
    )

    assert pass_types[pre_tosa_cleanup + 1] is CanonicalizeViewCopyPermutePass
    assert pass_types[post_tosa_cleanup + 1] is FuseDuplicateUsersPass
    assert pass_types[post_tosa_cleanup + 2] is InsertRescalePass
    assert pass_types[post_tosa_cleanup + 3] is FuseConvPaddingPass
    assert pass_types[post_tosa_cleanup + 4] is DeduplicateConstShapesPass
    assert pass_types[post_tosa_cleanup + 5] is EnsureUniqueOutputNodesPass


@pytest.mark.parametrize(
    "start, size",
    [
        ([0, 2], [2, 2]),
        ([0, 0], [0, 3]),
    ],
)
def test_tosa_slice_rejects_invalid_static_bounds(start, size):
    spec = TosaSpecification.create_from_string("TOSA-1.0+FP")
    with TosaLoweringContext(spec):
        with pytest.raises(TosaValueError):
            exir_ops.backend.tosa.SLICE.default(
                torch.empty(2, 3, device="meta"), start, size
            )


def _rewrite_slice_with_dynamic_shapes(module, inputs, dynamic_shapes):
    edge_program = to_edge(
        export(module, inputs, dynamic_shapes=dynamic_shapes, strict=True),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+shape")
    with TosaLoweringContext(spec, _get_shape_env_from_gm(edge_program.graph_module)):
        return RewriteSlicePass()(edge_program.graph_module).graph_module


def test_rewrite_slice_clamps_dynamic_end_and_size():
    class SlicePastEnd(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.slice.Tensor(x, 0, 0, 10, 1)

    rewritten = _rewrite_slice_with_dynamic_shapes(
        SlicePastEnd(),
        (torch.ones(4, 3),),
        {"x": {0: torch.export.Dim("batch", min=1, max=8)}},
    )

    targets = [node.target for node in rewritten.graph.nodes]
    slice_node = next(
        node
        for node in rewritten.graph.nodes
        if node.target == exir_ops.backend.tosa.SLICE.default
    )
    size = slice_node.args[2][0]

    assert min in targets
    assert isinstance(size, Node)
    assert size.target is max

    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+shape")
    with TosaLoweringContext(spec):
        materialized = SymbolicToTosaShapesPass()(rewritten).graph_module
    materialized_targets = [node.target for node in materialized.graph.nodes]

    assert exir_ops.backend.tosa.MIN_SHAPE.default in materialized_targets


def test_rewrite_slice_keeps_empty_static_dimension_empty():
    class EmptyStaticSlice(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.slice.Tensor(x, 1, 0, -6, 1)

    rewritten = _rewrite_slice_with_dynamic_shapes(
        EmptyStaticSlice(),
        (torch.ones(4, 5),),
        {"x": {0: torch.export.Dim("batch", min=1, max=8)}},
    )

    slice_node = next(
        node
        for node in rewritten.graph.nodes
        if node.target == exir_ops.edge.aten.slice_copy.Tensor
    )

    assert slice_node.args[1:] == (1, 0, -6)


def test_rewrite_slice_keeps_slice_with_empty_unsliced_dimension():
    class SliceSecondDimension(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.slice.Tensor(x, 1, 0, 3, 1)

    rewritten = _rewrite_slice_with_dynamic_shapes(
        SliceSecondDimension(),
        (torch.ones(0, 5),),
        None,
    )

    assert any(
        node.target == exir_ops.edge.aten.slice_copy.Tensor
        for node in rewritten.graph.nodes
    )
    assert all(
        node.target != exir_ops.backend.tosa.SLICE.default
        for node in rewritten.graph.nodes
    )


def test_rewrite_slice_lowers_symbolic_bound():
    class SymbolicBoundSlice(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.slice.Tensor(x, 1, 0, x.shape[0], 1)

    rewritten = _rewrite_slice_with_dynamic_shapes(
        SymbolicBoundSlice(),
        (torch.ones(4, 5),),
        {"x": {0: torch.export.Dim("batch", min=2, max=5)}},
    )

    assert _count_target(rewritten, exir_ops.backend.tosa.SLICE.default) == 1
    assert _count_target(rewritten, exir_ops.edge.aten.slice_copy.Tensor) == 0

    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+shape")
    with TosaLoweringContext(spec):
        materialized = SymbolicToTosaShapesPass()(rewritten).graph_module

    assert _count_target(materialized, exir_ops.backend.tosa.DIM.default) >= 1
    assert _count_target(materialized, exir_ops.backend.tosa.CONCAT_SHAPE.default) == 1


@pytest.mark.parametrize("is_start", [False, True])
def test_rewrite_slice_normalizes_negative_symbolic_bound(is_start):
    class NegativeSymbolicBound(torch.nn.Module):
        def forward(self, x):
            bound = x.shape[0] - 10
            start, end = (bound, None) if is_start else (0, bound)
            return torch.ops.aten.slice.Tensor(x, 1, start, end, 1)

    rewritten = _rewrite_slice_with_dynamic_shapes(
        NegativeSymbolicBound(),
        (torch.ones(4, 12),),
        {"x": {0: torch.export.Dim("batch", min=2, max=8)}},
    )

    slice_node = next(
        node
        for node in rewritten.graph.nodes
        if node.target == exir_ops.backend.tosa.SLICE.default
    )
    bound = slice_node.args[1 if is_start else 2][1]
    assert isinstance(bound, Node)
    assert bound.target is max
    assert int(bound.meta["val"]) == 6

    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+shape")
    with TosaLoweringContext(spec):
        materialized = SymbolicToTosaShapesPass()(rewritten).graph_module
    assert _count_target(materialized, exir_ops.backend.tosa.ADD_SHAPE.default) >= 1


def test_remove_broadcast_copy_pipeline() -> None:
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch.ops.aten.copy.default(x, y)

    copy = "executorch_exir_dialects_edge__ops_aten_copy_default"
    PassPipeline(
        Model(),
        (torch.zeros(2), torch.ones(1)),
        ops_before_pass={copy: 1},
        ops_not_after_pass=[copy],
        pass_list=[RemoveNoopPass],
    ).run()

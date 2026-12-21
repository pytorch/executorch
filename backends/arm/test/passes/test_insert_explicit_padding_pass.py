# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.arm._passes.insert_explicit_padding import (
    InsertExplicitPaddingPass,
)
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm._passes.rewrite_conv_pass import RewriteConvPass
from executorch.backends.arm._passes.symbolic_to_tosa_shape_pass import (
    SymbolicToTosaShapesPass,
)
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch._export.utils import _get_shape_env_from_gm
from torch.export import Dim, export
from torch.fx import GraphModule


def _assert_inserted_padding(
    graph_module: GraphModule,
    target_op,
    zero_spatial_padding: list[int],
    expected_full_padding_len: int,
    expected_spatial_padding: list,
) -> None:
    nodes = graph_module.graph.nodes
    conv_node = next(n for n in nodes if n.target == target_op)
    # ``Graph.materialize_symints`` may have lifted SymInt pad entries into
    # FX nodes; accept either plain ints or Nodes with the SymInt in meta['val'].
    assert (
        all(
            (
                (p == exp)
                if isinstance(p, int)
                else (p.meta["val"] == exp) if isinstance(p, torch.fx.Node) else False
            )
            for p, exp in zip(conv_node.args[3], zero_spatial_padding, strict=True)
        )
        or conv_node.args[3] == zero_spatial_padding
    )

    padding_node = next(
        n for n in nodes if n.target == exir_ops.backend.tosa.PAD.default
    )
    padding_shape_node = padding_node.args[1]
    assert padding_shape_node.target == exir_ops.backend.tosa.CONCAT_SHAPE.default

    pad_list = padding_shape_node.meta["val"]
    pad_list_vals = [
        p.meta["val"] if isinstance(p, torch.fx.Node) else p for p in pad_list
    ]
    assert len(pad_list_vals) == expected_full_padding_len
    assert pad_list_vals[:2] == [0, 0]
    assert pad_list_vals[2:-2] == expected_spatial_padding
    assert pad_list_vals[-2:] == [0, 0]


class ConvModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 16, kernel_size=2, stride=3, padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Conv3dModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(3, 16, kernel_size=2, stride=3, padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _export_conv_model(conv_cls, example_inputs, dynamic_shapes):
    model = conv_cls()
    ep = export(model, example_inputs, dynamic_shapes=dynamic_shapes)
    edge_model = to_edge(ep)
    shape_env = _get_shape_env_from_gm(edge_model.exported_program().graph_module)
    return edge_model, shape_env


def test_insert_explicit_padding():
    edge_model, shape_env = _export_conv_model(
        ConvModule,
        (torch.randn(1, 3, 8, 8),),
        dynamic_shapes={
            "x": {2: Dim("height", min=4, max=10), 3: Dim("width", min=4, max=10)}
        },
    )
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP+shape"), shape_env
    ):
        edge_model = edge_model.transform(
            [RewriteConvPass(edge_model.exported_program())]
        )
        # Verify pad was materialized into FX nodes (Graph.materialize_symints).
        nodes = edge_model.exported_program().graph.nodes
        conv_node = next(
            n for n in nodes if n.target == exir_ops.backend.tosa.CONV2D.default
        )
        initial_padding = conv_node.args[3]
        assert any(isinstance(p, torch.fx.Node) for p in initial_padding)
        initial_padding_vals = [
            p.meta["val"] if isinstance(p, torch.fx.Node) else p
            for p in initial_padding
        ]

        edge_model = edge_model.transform([InsertExplicitPaddingPass()])
        edge_model = edge_model.transform([SymbolicToTosaShapesPass()])
        graph_module = edge_model.exported_program().graph_module

        conv_node = next(
            n
            for n in graph_module.graph.nodes
            if n.target == exir_ops.backend.tosa.CONV2D.default
        )
        assert conv_node.args[3] == [0, 0, 0, 0]
        padding_node = next(
            n
            for n in graph_module.graph.nodes
            if n.target == exir_ops.backend.tosa.PAD.default
        )
        assert padding_node is not None
        pad_list = padding_node.args[1].meta["val"]
        assert len(pad_list) == 8
        assert pad_list[:2] == [0, 0]
        assert pad_list[2:6] == initial_padding_vals
        assert pad_list[6:] == [0, 0]

        # Cross-check the shared _assert_inserted_padding helper against the same graph.
        _assert_inserted_padding(
            graph_module,
            exir_ops.backend.tosa.CONV2D.default,
            zero_spatial_padding=[0, 0, 0, 0],
            expected_full_padding_len=8,
            expected_spatial_padding=initial_padding_vals,
        )


def test_insert_explicit_padding_conv3d():
    edge_model, shape_env = _export_conv_model(
        Conv3dModule,
        (torch.randn(1, 3, 8, 8, 8),),
        dynamic_shapes={
            "x": {
                2: Dim("depth", min=4, max=10),
                3: Dim("height", min=4, max=10),
                4: Dim("width", min=4, max=10),
            }
        },
    )
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP+shape"), shape_env
    ):
        edge_model = edge_model.transform(
            [RewriteConvPass(edge_model.exported_program())]
        )
        nodes = edge_model.exported_program().graph.nodes
        conv_node = next(
            n for n in nodes if n.target == exir_ops.backend.tosa.CONV3D.default
        )
        initial_padding = conv_node.args[3]
        assert any(isinstance(p, torch.fx.Node) for p in initial_padding)
        initial_padding_vals = [
            p.meta["val"] if isinstance(p, torch.fx.Node) else p
            for p in initial_padding
        ]

        edge_model = edge_model.transform([InsertExplicitPaddingPass()])
        edge_model = edge_model.transform([SymbolicToTosaShapesPass()])
        graph_module = edge_model.exported_program().graph_module

        conv_node = next(
            n
            for n in graph_module.graph.nodes
            if n.target == exir_ops.backend.tosa.CONV3D.default
        )
        assert conv_node.args[3] == [0, 0, 0, 0, 0, 0]
        padding_node = next(
            n
            for n in graph_module.graph.nodes
            if n.target == exir_ops.backend.tosa.PAD.default
        )
        assert padding_node is not None
        pad_list = padding_node.args[1].meta["val"]
        assert len(pad_list) == 10
        assert pad_list[:2] == [0, 0]
        assert pad_list[2:8] == initial_padding_vals
        assert pad_list[8:] == [0, 0]

        _assert_inserted_padding(
            graph_module,
            exir_ops.backend.tosa.CONV3D.default,
            zero_spatial_padding=[0, 0, 0, 0, 0, 0],
            expected_full_padding_len=10,
            expected_spatial_padding=initial_padding_vals,
        )


@pytest.mark.parametrize("dtype, minimum", [(torch.int8, -128), (torch.int16, -32768)])
@pytest.mark.parametrize(
    "enabled, stride, padding, expected_padding",
    [
        (True, [5, 5], [1, 0, 2, 0], True),
        (False, [5, 5], [1, 0, 2, 0], False),
        (True, [3, 3], [1, 0, 2, 0], False),
        (True, [5, 5], [0, 0, 0, 0], False),
    ],
)
def test_static_large_stride_max_pool_padding(
    dtype, minimum, enabled, stride, padding, expected_padding
):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 20, 20, 8), dtype=dtype, device="meta")
    pool = graph.call_function(
        exir_ops.backend.tosa.MAX_POOL2D.default,
        (x, [5, 5], stride, padding),
    )
    pool.meta["val"] = torch.empty((1, 4, 4, 8), dtype=dtype, device="meta")
    graph.output(pool)

    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16")
    ):
        result = InsertExplicitPaddingPass(large_stride_pool_padding=enabled)(
            GraphModule({}, graph)
        )

    nodes = list(result.graph_module.graph.nodes)
    pads = [n for n in nodes if n.target == exir_ops.backend.tosa.PAD.default]
    assert len(pads) == int(expected_padding)
    rewritten_pool = next(
        n for n in nodes if n.target == exir_ops.backend.tosa.MAX_POOL2D.default
    )
    if expected_padding:
        assert rewritten_pool.args[0] == pads[0]
        assert rewritten_pool.args[3] == [0, 0, 0, 0]
        assert pads[0].args[1].args[0] == [0, 0, 1, 0, 2, 0, 0, 0]
        assert pads[0].args[2].args[0] == [minimum]
    else:
        assert rewritten_pool.args[3] == padding


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16])
@pytest.mark.parametrize(
    "padding, cropped_shape, expected_padding",
    [
        ([1, -1, 0, 0], [1, 19, 20, 8], [0, 0, 1, 0, 0, 0, 0, 0]),
        ([0, 0, 2, -2], [1, 20, 18, 8], [0, 0, 0, 0, 2, 0, 0, 0]),
        ([1, -1, 2, -2], [1, 19, 18, 8], [0, 0, 1, 0, 2, 0, 0, 0]),
    ],
)
def test_static_large_stride_max_pool_crops_negative_padding(
    dtype, padding, cropped_shape, expected_padding
):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((1, 20, 20, 8), dtype=dtype, device="meta")
    pool = graph.call_function(
        exir_ops.backend.tosa.MAX_POOL2D.default,
        (x, [5, 5], [5, 5], padding),
    )
    pool.meta["val"] = torch.empty((1, 4, 4, 8), dtype=dtype, device="meta")
    graph.output(pool)

    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16")
    ):
        result = InsertExplicitPaddingPass(large_stride_pool_padding=True)(
            GraphModule({}, graph)
        )

    nodes = list(result.graph_module.graph.nodes)
    slices = [n for n in nodes if n.target == exir_ops.backend.tosa.SLICE.default]
    assert len(slices) == 1
    crop = slices[0]
    assert crop.args[0].op == "placeholder"
    assert crop.args[1].args[0] == [0, 0, 0, 0]
    assert crop.args[2].args[0] == cropped_shape
    pad = next(n for n in nodes if n.target == exir_ops.backend.tosa.PAD.default)
    assert pad.args[0] == crop
    assert pad.args[1].args[0] == expected_padding
    assert pad.args[2].args[0] == [torch.iinfo(dtype).min]
    rewritten_pool = next(
        n for n in nodes if n.target == exir_ops.backend.tosa.MAX_POOL2D.default
    )
    assert rewritten_pool.args[0] == pad
    assert rewritten_pool.args[3] == [0, 0, 0, 0]
    assert tuple(rewritten_pool.meta["val"].shape) == (1, 4, 4, 8)


@pytest.mark.parametrize(
    "target_op,weight_shape",
    [
        (exir_ops.backend.tosa.CONV2D.default, (4, 2, 2, 3)),
        (exir_ops.backend.tosa.CONV3D.default, (4, 2, 2, 2, 3)),
        (exir_ops.backend.tosa.DEPTHWISE_CONV2D.default, (2, 2, 3, 1)),
    ],
)
@pytest.mark.parametrize("input_zero_point", [-13, 0, 17])
def test_insert_explicit_padding_scalar_zero_point(
    target_op, weight_shape, input_zero_point
):
    spatial_rank = len(weight_shape) - 2
    output_channels = (
        weight_shape[-2] * weight_shape[-1]
        if target_op == exir_ops.backend.tosa.DEPTHWISE_CONV2D.default
        else weight_shape[0]
    )

    class TosaConvModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.ones(weight_shape, dtype=torch.int8))
            self.register_buffer(
                "bias", torch.zeros(output_channels, dtype=torch.int32)
            )

        def forward(self, input_tensor):
            padding = [
                value
                for axis in range(1, spatial_rank + 1)
                for value in (0, input_tensor.shape[axis] % 3)
            ]
            return target_op(
                input_tensor,
                self.weight,
                self.bias,
                padding,
                [1] * spatial_rank,
                [1] * spatial_rank,
                input_zero_point,
                0,
                acc_type="INT32",
            )

    inputs = (torch.ones((1, *([8] * spatial_rank), 3), dtype=torch.int8),)
    dynamic_shapes = {
        "input_tensor": {
            axis: Dim(f"spatial_{axis}", min=4, max=10)
            for axis in range(1, spatial_rank + 1)
        }
    }
    specification = TosaSpecification.create_from_string("TOSA-1.1+INT+shape")
    with TosaLoweringContext(specification):
        exported_program = export(
            TosaConvModule(), inputs, dynamic_shapes=dynamic_shapes
        )
    graph_module = exported_program.graph_module
    for node in graph_module.graph.find_nodes(op="call_function", target=target_op._op):
        node.target = target_op
    graph_module.recompile()
    shape_env = _get_shape_env_from_gm(graph_module)
    with TosaLoweringContext(specification, shape_env):
        graph_module = InsertExplicitPaddingPass()(graph_module).graph_module
    graph_module.graph.lint()
    conv_node = next(
        node for node in graph_module.graph.nodes if node.target == target_op
    )
    padding_node = conv_node.args[0]
    assert padding_node.target == exir_ops.backend.tosa.PAD.default
    pad_value = padding_node.args[2]
    assert pad_value.target == exir_ops.backend.tosa.CONST.default
    assert pad_value.args == ([input_zero_point], [1], torch.int8)
    assert pad_value.meta["val"].dtype == torch.int8
    assert conv_node.args[3] == [0] * (2 * spatial_rank)
    assert conv_node.args[6:] == (input_zero_point, 0)


@pytest.mark.filterwarnings("error:Raw SymInt value")
def test_insert_explicit_padding_materializes_raw_symints() -> None:
    edge_model, shape_env = _export_conv_model(
        ConvModule,
        (torch.randn(1, 3, 8, 8),),
        dynamic_shapes={
            "x": {2: Dim("height", min=4, max=10), 3: Dim("width", min=4, max=10)}
        },
    )
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP+shape"), shape_env
    ):
        edge_model = edge_model.transform(
            [RewriteConvPass(edge_model.exported_program())]
        )
        conv_node = next(
            n
            for n in edge_model.exported_program().graph.nodes
            if n.target == exir_ops.backend.tosa.CONV2D.default
        )
        padding = [
            p.meta["val"] if isinstance(p, torch.fx.Node) else p
            for p in conv_node.args[3]
        ]
        assert any(isinstance(p, torch.SymInt) for p in padding)
        conv_node.args = (*conv_node.args[:3], padding, *conv_node.args[4:])
        edge_model = edge_model.transform(
            [InsertExplicitPaddingPass(), SymbolicToTosaShapesPass()]
        )

    _assert_inserted_padding(
        edge_model.exported_program().graph_module,
        exir_ops.backend.tosa.CONV2D.default,
        [0, 0, 0, 0],
        8,
        padding,
    )


def test_insert_explicit_padding_avg_pool_uses_input_zero_point() -> None:
    target_op = exir_ops.backend.tosa.AVG_POOL2D.default
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(1, 8, 8, 3, dtype=torch.int8)
    padding = graph.placeholder("padding")
    padding.meta["val"] = 1
    zero_point = graph.call_function(
        exir_ops.backend.tosa.CONST.default, ([-37], [1], torch.int8)
    )
    zero_point.meta["val"] = torch.tensor([-37], dtype=torch.int8)
    pool = graph.call_function(
        target_op,
        (
            x,
            zero_point,
            zero_point,
            [2, 2],
            [1, 1],
            [0, padding, 0, padding],
            torch.int32,
        ),
    )
    pool.meta["val"] = torch.empty(1, 8, 8, 3, dtype=torch.int8)
    pool.meta["input_qparams"] = {0: QuantArgs(0.1, -37, -128, 127, torch.int8)}
    graph.output(pool)
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+INT+shape")
    ):
        result = InsertExplicitPaddingPass()(GraphModule(torch.nn.Module(), graph))
    assert result is not None
    pool = next(n for n in result.graph_module.graph.nodes if n.target == target_op)
    pad = pool.args[0]
    assert pad.target == exir_ops.backend.tosa.PAD.default
    assert pad.args[2].args == ([-37], [1], torch.int8)
    assert pool.args[5] == [0, 0, 0, 0]


@pytest.mark.parametrize(
    "dtype, minimum, profile",
    [
        (torch.int8, -128, "INT"),
        (torch.int16, -32768, "INT+int16"),
        (torch.float16, float("-inf"), "FP"),
        (torch.float32, float("-inf"), "FP"),
        (torch.bfloat16, float("-inf"), "FP+bf16"),
        (torch.float8_e4m3fn, -448.0, "FP+fp8e4m3"),
        (torch.float8_e5m2, float("-inf"), "FP+fp8e5m2"),
    ],
)
def test_dynamic_max_pool_padding_uses_minimum(dtype, minimum, profile) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.full((1, 4, 4, 1), -64, dtype=dtype)
    padding = graph.placeholder("padding")
    padding.meta["val"] = 1
    pool = graph.call_function(
        exir_ops.backend.tosa.MAX_POOL2D.default,
        (x, [2, 2], [1, 1], [0, padding, 0, padding]),
    )
    pool.meta["val"] = torch.empty((1, 4, 4, 1), dtype=dtype)
    if not dtype.is_floating_point:
        limits = torch.iinfo(dtype)
        pool.meta["input_qparams"] = {
            0: QuantArgs(0.1, -37, limits.min, limits.max, dtype)
        }
    graph.output(pool)
    spec = f"TOSA-1.1+{profile}+shape"
    with TosaLoweringContext(TosaSpecification.create_from_string(spec)):
        result = InsertExplicitPaddingPass()(GraphModule({}, graph))
    assert result is not None
    rewritten_pool = next(
        n
        for n in result.graph_module.graph.nodes
        if n.target == exir_ops.backend.tosa.MAX_POOL2D.default
    )
    pad = rewritten_pool.args[0]
    assert pad.target == exir_ops.backend.tosa.PAD.default
    assert pad.args[2].args == ([minimum], [1], dtype)
    stored_value = torch.tensor(pad.args[2].args[0], dtype=dtype).float()
    assert not stored_value.isnan().any()
    assert stored_value.item() == minimum
    assert rewritten_pool.args[3] == [0, 0, 0, 0]

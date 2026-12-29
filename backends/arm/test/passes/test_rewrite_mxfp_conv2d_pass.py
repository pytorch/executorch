# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch
from executorch.backends.arm._passes.rewrite_mxfp_conv2d import RewriteMXFPConv2dPass
from executorch.backends.arm.ao_ext import MXFPOpConfig, to_mxfp
from executorch.backends.arm.ao_ext.mxfp import mxfp_dtype_to_str
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.tosa.partitioner import TOSAPartitioner
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export import export
from torchao.prototype.mx_formats.mx_tensor import DTYPE_FP6_E2M3


class _Conv2dModule(torch.nn.Module):
    def __init__(self, bias: bool = True) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(
            32,
            8,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _is_conv2d(module: torch.nn.Module, _fqn: str) -> bool:
    return isinstance(module, torch.nn.Conv2d)


def _targets(graph_module: torch.fx.GraphModule) -> list[object]:
    return [
        node.target for node in graph_module.graph.nodes if node.op == "call_function"
    ]


def _nodes_from_target(
    graph_module: torch.fx.GraphModule, target_op
) -> list[torch.fx.Node]:
    return [
        node
        for node in graph_module.graph.nodes
        if node.op == "call_function" and node.target == target_op
    ]


def _rewrite_conv2d_module(
    config: MXFPOpConfig,
    bias: bool = True,
    model_dtype: torch.dtype = torch.float32,
) -> tuple[torch.fx.GraphModule, list[torch.fx.Node], list[torch.fx.Node]]:
    model = _Conv2dModule(bias=bias).eval().to(model_dtype)
    to_mxfp(model, config, filter_fn=_is_conv2d)
    exported = export(
        model,
        (torch.randn(1, 32, 10, 12, dtype=model_dtype),),
        strict=False,
    )
    tosa_spec = TosaSpecification.create_from_string(
        "TOSA-1.1+FP+bf16+mx_common+mx_fp8e4m3fn+mx_fp4e2m1fn+mx_fp6e2m3fn"
    )

    with TosaLoweringContext(tosa_spec):
        graph_module = (
            RewriteMXFPConv2dPass(exported).call(exported.graph_module).graph_module
        )

    cast_nodes = _nodes_from_target(graph_module, exir_ops.backend.tosa.CAST.default)
    conv_nodes = _nodes_from_target(graph_module, exir_ops.backend.tosa.CONV2D.default)
    return graph_module, cast_nodes, conv_nodes


def test_rewrite_mxfp_conv2d_replaces_custom_op() -> None:
    graph_module, cast_nodes, conv_nodes = _rewrite_conv2d_module(MXFPOpConfig())
    targets = _targets(graph_module)

    assert torch.ops.tosa_mxfp.conv2d.default not in targets
    assert len(cast_nodes) == 1
    assert len(conv_nodes) == 1
    assert exir_ops.edge.aten.permute_copy.default in targets

    cast_value = cast_nodes[0].meta["val"]
    assert isinstance(cast_value, TosaMxTensor)
    assert cast_value.shape == (1, 10, 12, 32)
    assert cast_value.scales.shape == (1, 10, 12, 1)

    conv_node = conv_nodes[0]
    assert conv_node.args[3] == [1, 0, 1, 0]
    assert conv_node.args[4] == [2, 2]
    assert tuple(conv_node.meta["val"].shape) == (1, 5, 6, 8)


def test_rewrite_mxfp_conv2d_restores_output_shape() -> None:
    graph_module, _cast_nodes, conv_nodes = _rewrite_conv2d_module(
        MXFPOpConfig(), bias=False
    )
    conv_node = conv_nodes[0]
    output_node = next(
        node
        for node in reversed(tuple(graph_module.graph.nodes))
        if node.op == "call_function"
        and node.target == exir_ops.edge.aten.permute_copy.default
    )

    assert tuple(conv_node.meta["val"].shape) == (1, 5, 6, 8)
    assert tuple(output_node.meta["val"].shape) == (1, 8, 5, 6)


def test_rewrite_mxfp_conv2d_preserves_inferred_bfloat16_output_cast() -> None:
    graph_module, _, conv_nodes = _rewrite_conv2d_module(
        MXFPOpConfig(),
        model_dtype=torch.bfloat16,
    )

    output_node = graph_module.graph.output_node()

    assert len(conv_nodes) == 1
    assert conv_nodes[0].meta["val"].dtype == torch.float32
    assert output_node.meta["val"][0].dtype == torch.bfloat16


@pytest.mark.parametrize("dtype", [torch.float4_e2m1fn_x2, DTYPE_FP6_E2M3])
def test_rewrite_mxfp_conv2d_preserves_payload_format(dtype) -> None:
    _, (cast_node,), (conv_node,) = _rewrite_conv2d_module(
        MXFPOpConfig(weight_dtype=dtype)
    )
    mx_type = TosaMxType.from_payload_format(mxfp_dtype_to_str(dtype))
    weight_node = conv_node.args[1]
    assert isinstance(weight_node, torch.fx.Node)
    assert cast_node.meta["val"].mx_type == mx_type
    assert weight_node.meta["val"].mx_type == mx_type


@pytest.mark.parametrize("bias_dtype", [None, torch.float32, torch.bfloat16])
def test_composite_conv2d_preserves_weight_components(bias_dtype):
    model = _Conv2dModule(bias=bias_dtype is not None).eval()
    to_mxfp(
        model,
        MXFPOpConfig(
            weight_dtype=torch.float4_e2m1fn_x2,
        ),
    )
    if bias_dtype is not None:
        model.conv.bias = torch.nn.Parameter(
            model.conv.bias.to(bias_dtype), requires_grad=False
        )
    payload = model.conv.weight_qdata.clone()
    scales = model.conv.weight_scale.view(torch.uint8).clone()
    ep = export(model, (torch.randn(1, 32, 10, 12),), strict=False)
    spec = TosaSpecification.create_from_string(
        "TOSA-1.1+FP+bf16+mx_common+mx_fp4e2m1fn"
    )
    with TosaLoweringContext(spec):
        gm = RewriteMXFPConv2dPass(ep)(ep.graph_module).graph_module
    constants = [v for v in ep.state_dict.values() if isinstance(v, TosaMxTensor)]
    assert len(constants) == 1
    torch.testing.assert_close(constants[0].payload, payload, rtol=0, atol=0)
    torch.testing.assert_close(
        constants[0].scales.view(torch.uint8), scales, rtol=0, atol=0
    )
    (conv,) = _nodes_from_target(gm, exir_ops.backend.tosa.CONV2D.default)
    assert conv.args[2].meta["val"].dtype == torch.float32
    assert "conv.weight_qdata" not in ep.state_dict
    assert "conv.weight_scale" not in ep.state_dict
    gm.graph.lint()


@pytest.mark.parametrize("axis", [2, 3], ids=["height", "width"])
def test_composite_conv2d_rejects_symbolic_spatial_dims(axis, caplog):
    model = _Conv2dModule().eval()
    to_mxfp(
        model,
        MXFPOpConfig(
            weight_dtype=torch.float4_e2m1fn_x2,
        ),
    )
    ep = export(
        model,
        (torch.randn(1, 32, 10, 12),),
        dynamic_shapes=({axis: torch.export.Dim("spatial", min=8, max=16)},),
        strict=False,
    )
    edge = to_edge(ep, compile_config=EdgeCompileConfig(_check_ir_validity=False))
    program = edge.exported_program()
    partitioner = TOSAPartitioner(
        TosaCompileSpec("TOSA-1.1+FP+shape+mx_common+mx_fp4e2m1fn")
    )
    with caplog.at_level("INFO"):
        result = partitioner.partition(program)
    assert not result.partition_tags
    assert "Use fixed height and width" in caplog.text

# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch
from executorch.backends.arm._passes.rewrite_mxfp_linear import RewriteMXFPLinearPass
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
from torchao.prototype.mx_formats.config import ScaleCalculationMode
from torchao.prototype.mx_formats.mx_tensor import DTYPE_FP6_E2M3


class _LinearModule(torch.nn.Module):
    def __init__(self, bias: bool = True) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(32, 8, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _DualLinearModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(32, 8, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.linear(x)


def _is_linear(module: torch.nn.Module, _fqn: str) -> bool:
    return isinstance(module, torch.nn.Linear)


def _get_nodes_from_target(
    graph_module: torch.fx.GraphModule, target_op
) -> list[torch.fx.Node]:
    return [
        node
        for node in graph_module.graph.nodes
        if node.op == "call_function" and node.target == target_op
    ]


def _rewrite_linear_module(
    config: MXFPOpConfig,
    model_dtype: torch.dtype = torch.float32,
) -> tuple[torch.fx.GraphModule, list[torch.fx.Node], list[torch.fx.Node]]:
    model = _LinearModule(bias=True).eval().to(model_dtype)
    to_mxfp(model, config, filter_fn=_is_linear)
    exported = export(
        model,
        (torch.randn(4, 5, 32, dtype=model_dtype),),
        strict=False,
    )
    tosa_spec = TosaSpecification.create_from_string(
        "TOSA-1.1+FP+bf16+mx_common+mx_fp8e4m3fn+mx_fp6e2m3fn+matmul_t"
    )

    with TosaLoweringContext(tosa_spec):
        graph_module = (
            RewriteMXFPLinearPass(exported).call(exported.graph_module).graph_module
        )

    cast_nodes = _get_nodes_from_target(
        graph_module, exir_ops.backend.tosa.CAST.default
    )
    matmul_nodes = _get_nodes_from_target(
        graph_module, exir_ops.backend.tosa.MATMUL_T.default
    )
    return graph_module, cast_nodes, matmul_nodes


def test_rewrite_mxfp_linear_replaces_custom_op() -> None:
    graph_module, cast_nodes, matmul_nodes = _rewrite_linear_module(MXFPOpConfig())

    assert (
        len(_get_nodes_from_target(graph_module, torch.ops.tosa_mxfp.linear.default))
        == 0
    )
    assert len(cast_nodes) == 1
    assert len(matmul_nodes) == 1
    assert len(_get_nodes_from_target(graph_module, exir_ops.edge.aten.add.Tensor)) == 1
    cast_value = cast_nodes[0].meta["val"]
    assert isinstance(cast_value, TosaMxTensor)
    assert cast_value.shape == (1, 4 * 5, 32)
    assert cast_value.scales.shape == (1, 4 * 5, 1)

    matmul_node = matmul_nodes[0]
    assert tuple(matmul_node.meta["val"].shape) == (1, 4 * 5, 8)

    output_node = graph_module.graph.output_node()
    assert tuple(output_node.meta["val"][0].shape) == (4, 5, 8)


def test_rewrite_mxfp_linear_preserves_inferred_bfloat16_output_cast() -> None:
    graph_module, _, matmul_nodes = _rewrite_linear_module(
        MXFPOpConfig(),
        model_dtype=torch.bfloat16,
    )

    output_node = graph_module.graph.output_node()

    assert len(matmul_nodes) == 1
    assert matmul_nodes[0].meta["val"].dtype == torch.float32
    assert output_node.meta["val"][0].dtype == torch.bfloat16


def test_rewrite_mxfp6_linear_preserves_payload_format() -> None:
    _, (cast_node,), (matmul_node,) = _rewrite_linear_module(
        MXFPOpConfig(weight_dtype=DTYPE_FP6_E2M3)
    )
    mx_type = TosaMxType.from_payload_format(mxfp_dtype_to_str(DTYPE_FP6_E2M3))
    weight_node = matmul_node.args[1]
    assert isinstance(weight_node, torch.fx.Node)
    assert cast_node.meta["val"].mx_type == mx_type
    assert weight_node.meta["val"].mx_type == mx_type


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "weight_mode", [ScaleCalculationMode.RCEIL, ScaleCalculationMode.FLOOR]
)
def test_composite_linear_preserves_weight_components(shared, weight_mode):
    model = (_DualLinearModule() if shared else _LinearModule()).eval()
    to_mxfp(
        model,
        MXFPOpConfig(
            weight_dtype=torch.float4_e2m1fn_x2,
            weight_scaling_mode=weight_mode,
        ),
    )
    payload = model.linear.weight_qdata.clone()
    scales = model.linear.weight_scale.view(torch.uint8).clone()
    ep = export(model, (torch.randn(2, 32),), strict=False)
    spec = TosaSpecification.create_from_string(
        "TOSA-1.1+FP+mx_common+mx_fp4e2m1fn+matmul_t"
    )
    with TosaLoweringContext(spec):
        gm = RewriteMXFPLinearPass(ep)(ep.graph_module).graph_module
    constants = [
        value for value in ep.state_dict.values() if isinstance(value, TosaMxTensor)
    ]
    assert len(constants) == 1
    torch.testing.assert_close(constants[0].payload, payload, atol=0, rtol=0)
    torch.testing.assert_close(
        constants[0].scales.view(torch.uint8), scales, atol=0, rtol=0
    )
    assert len(_get_nodes_from_target(gm, exir_ops.backend.tosa.CAST.default)) == (
        2 if shared else 1
    )
    assert len(_get_nodes_from_target(gm, exir_ops.backend.tosa.MATMUL_T.default)) == (
        2 if shared else 1
    )
    assert "linear.weight_qdata" not in ep.state_dict
    assert "linear.weight_scale" not in ep.state_dict
    gm.graph.lint()


class _RuntimeWeightLinear(torch.nn.Module):
    def forward(self, x, payload, scales):
        return torch.ops.tosa_mxfp.linear.default(
            x, payload, scales, None, 32, "f4e2m1"
        )


@pytest.mark.parametrize(
    "extension", ["", "+shape"], ids=["without_shape", "with_shape"]
)
def test_mx_linear_symbolic_batch_requires_shape_extension(extension):
    model = _LinearModule().eval()
    to_mxfp(model, MXFPOpConfig())
    ep = export(
        model,
        (torch.randn(2, 32),),
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=6)},),
        strict=False,
    )
    edge = to_edge(ep, compile_config=EdgeCompileConfig(_check_ir_validity=False))
    spec = TosaCompileSpec(f"TOSA-1.1+FP+mx_common+mx_fp8e4m3fn+matmul_t{extension}")
    result = TOSAPartitioner(spec).partition(edge.exported_program())
    assert bool(result.partition_tags) == bool(extension)


def test_mx_linear_rejects_runtime_weight_components():
    ep = export(
        _RuntimeWeightLinear(),
        (
            torch.randn(2, 32),
            torch.zeros(1, 8, 16, dtype=torch.uint8),
            torch.ones(1, 8, 1).to(torch.float8_e8m0fnu),
        ),
        strict=False,
    )
    spec_string = "TOSA-1.1+FP+mx_common+mx_fp4e2m1fn+matmul_t"
    edge = to_edge(ep, compile_config=EdgeCompileConfig(_check_ir_validity=False))
    result = TOSAPartitioner(TosaCompileSpec(spec_string)).partition(
        edge.exported_program()
    )
    assert not result.partition_tags
    spec = TosaSpecification.create_from_string(spec_string)
    with TosaLoweringContext(spec), pytest.raises(
        ValueError, match="immutable constants"
    ):
        RewriteMXFPLinearPass(ep)(ep.graph_module)

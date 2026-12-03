# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from collections import Counter
from typing import Callable, Tuple

import pytest
import torch
from executorch.backends.arm._passes.fuse_quantized_activation_pass import (
    FuseQuantizedActivationPass,
)
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.test_pipeline import (
    PassPipeline,
    TosaPipelineINT,
)
from executorch.exir.dialects._ops import ops as exir_ops

input_t = Tuple[torch.Tensor]
input_t2 = Tuple[torch.Tensor, torch.Tensor]


class ConvRelu(torch.nn.Module):
    """Conv2d followed by ReLU — existing fuseable behavior."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)
        self.relu = torch.nn.ReLU()

    def get_inputs(self) -> input_t:
        return (torch.randn(1, 3, 8, 8),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x))


class ConvReluCat(torch.nn.Module):
    """The ReLU output shares its qparams with negative values in the
    concatenation, so its zero point is above qmin.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 1)

    def get_inputs(self) -> input_t2:
        return (torch.randn(1, 4, 8, 13), torch.randn(1, 4, 8, 13))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.cat([y, torch.relu(self.conv(x))])


class LinearReluCat(torch.nn.Module):
    """Linear + ReLU sharing qparams with negative concat inputs."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 8)

    def get_inputs(self) -> input_t2:
        return (torch.randn(2, 8), torch.randn(2, 8))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.cat([y, torch.relu(self.linear(x))])


class ConvHardtanhCat(torch.nn.Module):
    """Conv2d + non-saturating Hardtanh sharing qparams with concat inputs."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 1)
        self.hardtanh = torch.nn.Hardtanh(0.0, 0.25)

    def get_inputs(self) -> input_t2:
        return (torch.randn(1, 4, 8, 13), torch.randn(1, 4, 8, 13))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.cat([y, self.hardtanh(self.conv(x))])


def _activation_and_quant(
    target,
    activation_args,
    scale: float = 0.1,
    zp: int = 0,
    qmin: int = -128,
    qmax: int = 127,
    dtype: torch.dtype = torch.int8,
):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    conv = graph.call_function(exir_ops.edge.aten.convolution.default, (x,))
    activation = graph.call_function(target, (conv, *activation_args))
    quant = graph.call_function(
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        (activation, scale, zp, qmin, qmax, dtype),
    )
    return activation, quant


def _activation_and_tensor_qparam_quant(
    target,
    activation_args,
    qmin: int = -128,
    qmax: int = 127,
    dtype: torch.dtype = torch.int8,
):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    scale = graph.placeholder("scale")
    zp = graph.placeholder("zp")
    conv = graph.call_function(exir_ops.edge.aten.convolution.default, (x,))
    activation = graph.call_function(target, (conv, *activation_args))
    quant = graph.call_function(
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.tensor,
        (activation, scale, zp, qmin, qmax, dtype),
    )
    return activation, quant


def _activation_quant_graph(
    target,
    activation_args,
    scale: float = 0.1,
    zp: int = 0,
    qmin: int = -128,
    qmax: int = 127,
    dtype: torch.dtype = torch.int8,
) -> torch.fx.GraphModule:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 4))
    weight = graph.placeholder("weight")
    weight.meta["val"] = torch.empty((4, 4))
    bias = graph.placeholder("bias")
    bias.meta["val"] = torch.empty(4)
    linear = graph.call_function(exir_ops.edge.aten.linear.default, (x, weight, bias))
    linear.meta["val"] = torch.empty((2, 4))
    activation = graph.call_function(target, (linear, *activation_args))
    activation.meta["val"] = torch.empty((2, 4))
    quant = graph.call_function(
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        (activation, scale, zp, qmin, qmax, dtype),
    )
    quant.meta["val"] = torch.empty((2, 4), dtype=dtype)
    graph.output(quant)
    return torch.fx.GraphModule(torch.nn.Module(), graph)


def _assert_fusion_preserves_output(graph_module: torch.fx.GraphModule) -> None:
    original = copy.deepcopy(graph_module)
    result = FuseQuantizedActivationPass().call(graph_module)
    assert result.modified

    inputs = (
        torch.tensor(
            [[-5.0, -0.06, 0.0, 0.04], [1.2, 12.7, 13.0, 20.0]],
        ),
        torch.eye(4),
        torch.zeros(4),
    )
    with torch.no_grad():
        expected = original(*inputs)
        actual = result.graph_module(*inputs)

    torch.testing.assert_close(actual, expected)


def test_fuse_relu_after_conv_quantized() -> None:
    """Existing behavior: ReLU after conv is fused in quantized graph."""
    module = ConvRelu()
    pipeline = PassPipeline[input_t](
        module,
        module.get_inputs(),
        quantize=True,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_aten_relu_default": 1,
        },
        ops_not_after_pass=[
            "executorch_exir_dialects_edge__ops_aten_relu_default",
        ],
        pass_list=[FuseQuantizedActivationPass],
    )
    pipeline.run()


def test_relu_with_zero_point_at_qmin_is_fuseable() -> None:
    activation, _ = _activation_and_quant(
        exir_ops.edge.aten.relu.default,
        (),
        zp=-128,
    )

    assert FuseQuantizedActivationPass._is_fuseable_quantized_activation(activation)


def test_relu_with_zero_point_above_qmin_is_not_fuseable() -> None:
    activation, _ = _activation_and_quant(
        exir_ops.edge.aten.relu.default,
        (),
    )

    assert FuseQuantizedActivationPass._is_quantized_activation(activation)
    assert not FuseQuantizedActivationPass._is_fuseable_quantized_activation(activation)


@pytest.mark.parametrize(
    ("zp", "qmin", "qmax", "dtype"),
    (
        (-3, -128, 127, torch.int8),
        (0, -32768, 32767, torch.int16),
    ),
)
def test_unfused_quantized_activation_inserts_producer_qdq(
    zp: int, qmin: int, qmax: int, dtype: torch.dtype
) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((2, 4), dtype=dtype)
    weight = graph.placeholder("weight")
    weight.meta["val"] = torch.empty((4, 4), dtype=torch.int8)
    x_dq = graph.call_function(
        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
        (x, 0.1, 0, qmin, qmax, dtype),
    )
    x_dq.meta["val"] = torch.empty((2, 4))
    w_dq = graph.call_function(
        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
        (weight, 0.1, 0, -128, 127, torch.int8),
    )
    w_dq.meta["val"] = torch.empty((4, 4))
    linear = graph.call_function(exir_ops.edge.aten.linear.default, (x_dq, w_dq))
    linear.meta["val"] = torch.empty((2, 4))
    relu = graph.call_function(exir_ops.edge.aten.relu.default, (linear,))
    relu.meta["val"] = torch.empty((2, 4))
    quant = graph.call_function(
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        (relu, 0.1, zp, qmin, qmax, dtype),
    )
    quant.meta["val"] = torch.empty((2, 4), dtype=dtype)
    graph.output(quant)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    original = copy.deepcopy(gm)
    result = FuseQuantizedActivationPass().call(gm)
    assert result.modified

    call_nodes = [
        node for node in result.graph_module.graph.nodes if node.op == "call_function"
    ]
    counts = Counter(node.target for node in call_nodes)
    assert counts[exir_ops.edge.aten.relu.default] == 1
    assert counts[exir_ops.edge.quantized_decomposed.quantize_per_tensor.default] == 2
    assert counts[exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default] == 3
    linear_after = next(
        node for node in call_nodes if node.target == exir_ops.edge.aten.linear.default
    )
    for node in call_nodes:
        if node is not linear_after:
            assert node.meta is not linear_after.meta

    inputs = (
        torch.tensor([[-50, -1, 0, 1], [12, 120, -128, 127]], dtype=dtype),
        torch.eye(4, dtype=torch.int8) * 10,
    )
    with torch.no_grad():
        torch.testing.assert_close(result.graph_module(*inputs), original(*inputs))
    assert not FuseQuantizedActivationPass().call(result.graph_module).modified


def test_relu_fusion_preserves_quantized_values() -> None:
    graph_module = _activation_quant_graph(
        exir_ops.edge.aten.relu.default,
        (),
        zp=-128,
    )

    _assert_fusion_preserves_output(graph_module)
    counts = Counter(
        node.target for node in graph_module.graph.nodes if node.op == "call_function"
    )
    assert counts[exir_ops.edge.aten.relu.default] == 0


def test_conv_relu_fused_tosa_INT() -> None:
    module = ConvRelu()
    pipeline = TosaPipelineINT[input_t](
        module,
        module.get_inputs(),
        [],
        [
            "executorch_exir_dialects_edge__ops_aten_convolution_default",
            "executorch_exir_dialects_edge__ops_aten_relu_default",
            "executorch_exir_dialects_edge__ops_aten_clamp_default",
        ],
        use_to_edge_transform_and_lower=True,
    )
    pipeline.count_tosa_ops({"CONV2D": 1, "CLAMP": 0})
    pipeline.run()


def test_conv_relu_a16w8_tosa_INT() -> None:
    module = ConvRelu()
    pipeline = TosaPipelineINT[input_t](
        module,
        module.get_inputs(),
        [],
        [
            "executorch_exir_dialects_edge__ops_aten_convolution_default",
            "executorch_exir_dialects_edge__ops_aten_relu_default",
            "executorch_exir_dialects_edge__ops_aten_clamp_default",
        ],
        tosa_extensions=["int16"],
        use_to_edge_transform_and_lower=True,
    )
    pipeline.count_tosa_ops({"CONV2D": 1, "CLAMP": 1})
    pipeline.run()


unfused_model_test_data: dict[str, Callable[[], Tuple[torch.nn.Module, input_t2]]] = {
    "conv_relu_cat": lambda: (ConvReluCat(), ConvReluCat().get_inputs()),
    "linear_relu_cat": lambda: (LinearReluCat(), LinearReluCat().get_inputs()),
    "conv_hardtanh_cat": lambda: (ConvHardtanhCat(), ConvHardtanhCat().get_inputs()),
}


@common.parametrize("case_fn", unfused_model_test_data)
def test_relu_with_zero_point_above_qmin_tosa_INT(
    case_fn: Callable[[], Tuple[torch.nn.Module, input_t2]],
) -> None:
    module, inputs = case_fn()
    pipeline = TosaPipelineINT[input_t2](
        module,
        inputs,
        [],
        [
            "executorch_exir_dialects_edge__ops_aten_convolution_default",
            "executorch_exir_dialects_edge__ops_aten_linear_default",
            "executorch_exir_dialects_edge__ops_aten_relu_default",
            "executorch_exir_dialects_edge__ops_aten_hardtanh_default",
            "executorch_exir_dialects_edge__ops_aten_clamp_default",
            "executorch_exir_dialects_edge__ops_aten_cat_default",
        ],
        use_to_edge_transform_and_lower=True,
    )
    pipeline.count_tosa_ops({"CONV2D": 1, "CLAMP": 1, "CONCAT": 1})
    pipeline.run()


def test_relu_with_tensor_qparams_is_not_fuseable() -> None:
    activation, _ = _activation_and_tensor_qparam_quant(
        exir_ops.edge.aten.relu.default,
        (),
    )

    assert not FuseQuantizedActivationPass._is_quantized_activation(activation)
    assert not FuseQuantizedActivationPass._is_fuseable_quantized_activation(activation)


def test_hardtanh_with_non_saturating_max_is_not_fuseable() -> None:
    activation, _ = _activation_and_quant(
        exir_ops.edge.aten.hardtanh.default,
        (0.0, 6.0),
        zp=-128,
    )

    assert FuseQuantizedActivationPass._is_quantized_activation(activation)
    assert not FuseQuantizedActivationPass._is_fuseable_quantized_activation(activation)


def test_hardtanh_with_saturating_max_is_fuseable() -> None:
    activation, _ = _activation_and_quant(
        exir_ops.edge.aten.hardtanh.default,
        (0.0, 26.0),
        zp=-128,
    )

    assert FuseQuantizedActivationPass._is_fuseable_quantized_activation(activation)


def test_saturating_hardtanh_fusion_preserves_quantized_values() -> None:
    graph_module = _activation_quant_graph(
        exir_ops.edge.aten.hardtanh.default,
        (0.0, 26.0),
        zp=-128,
    )

    _assert_fusion_preserves_output(graph_module)
    counts = Counter(
        node.target for node in graph_module.graph.nodes if node.op == "call_function"
    )
    assert counts[exir_ops.edge.aten.hardtanh.default] == 0

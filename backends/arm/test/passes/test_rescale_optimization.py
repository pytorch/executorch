# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Callable, Tuple

import pytest
import torch
from executorch.backends.arm._passes import FuseConsecutiveRescalesPass
from executorch.backends.arm._passes.tosa_lowering_utils import create_rescale_node
from executorch.backends.arm.quantizer.arm_quantizer_utils import mark_node_as_annotated
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.test_pipeline import (
    EthosU55PipelineINT,
    TosaPipelineINT,
)
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir.dialects._ops import ops as exir_ops


class QuantizedBinaryChain(torch.nn.Module):
    def __init__(
        self, op: Callable, dtype: torch.dtype, io_scale: float, intermediate_zp: int
    ):
        super().__init__()
        self.op = op
        limits = torch.iinfo(dtype)
        qrange = (limits.min, limits.max, dtype)
        self.io_qparams = (io_scale, 0, *qrange)
        self.unit_qparams = (1.0, 0, *qrange)
        self.intermediate_qparams = (1.0, intermediate_zp, *qrange)

    def forward(self, x, y, z):
        quantize = torch.ops.quantized_decomposed.quantize_per_tensor.default
        dequantize = torch.ops.quantized_decomposed.dequantize_per_tensor.default
        x = dequantize(x, *self.io_qparams)
        y = dequantize(y, *self.unit_qparams)
        z = dequantize(z, *self.unit_qparams)
        a = quantize(self.op(x, y), *self.intermediate_qparams)
        a = dequantize(a, *self.intermediate_qparams)
        return quantize(self.op(a, z), *self.io_qparams)


def _run_chain(
    op: Callable,
    dtype: torch.dtype,
    values: tuple[int, int, int],
    expected_ops: dict[str, int],
    io_scale: float = 1.0,
    intermediate_zp: int = 0,
) -> None:
    inputs = tuple(torch.tensor([v, -v], dtype=dtype) for v in values)
    pipeline = TosaPipelineINT(
        QuantizedBinaryChain(op, dtype, io_scale, intermediate_zp),
        inputs,
        aten_op=f"torch.ops.{op}",
        tosa_extensions=["int16"] if dtype == torch.int16 else [],
        atol=0,
        rtol=0,
        qtol=0,
    )

    def annotate_ops():
        graph = pipeline.tester.get_artifact().graph
        for node in graph.find_nodes(op="call_function", target=op):
            mark_node_as_annotated(node)

    # Keep the fixed Q/DQ parameters and supply the annotation needed for INT delegation.
    pipeline.pop_stage("quantize")
    pipeline.add_stage_after("export", annotate_ops)
    pipeline.count_tosa_ops(expected_ops)
    pipeline.run()


@pytest.mark.parametrize(
    "dtype, io_scale, intermediate_zp, values",
    [
        pytest.param(torch.int8, 1.0, 0, (127, 127, -127), id="int8_saturation"),
        pytest.param(
            torch.int16, 1.0, 0, (32767, 32767, -32767), id="int16_saturation"
        ),
        pytest.param(torch.int8, 1.0, 3, (125, 1, -126), id="shifted_saturation"),
        pytest.param(torch.int8, 0.25, 0, (1, 1, -1), id="int8_rounding"),
        pytest.param(torch.int16, 0.25, 0, (1, 1, -1), id="int16_rounding"),
    ],
)
def test_consecutive_rescales_tosa_INT_add_chain(
    dtype: torch.dtype,
    io_scale: float,
    intermediate_zp: int,
    values: tuple[int, int, int],
) -> None:
    """Preserve requantization when the adds share an accumulator scale."""
    _run_chain(
        torch.ops.aten.add.Tensor,
        dtype,
        values,
        {"ADD": 2, "RESCALE": 6},
        io_scale,
        intermediate_zp,
    )


def test_consecutive_rescales_tosa_INT_unit_scale_saturation() -> None:
    # Both RESCALE factors are exactly one. Saturating 127 * 2 before
    # multiplying by -1 gives -127, whereas bypassing the pair gives -128.
    _run_chain(
        torch.ops.aten.mul.Tensor, torch.int8, (127, 2, -1), {"MUL": 2, "RESCALE": 6}
    )


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16])
@pytest.mark.parametrize(
    "op, name",
    [
        (torch.ops.aten.minimum.default, "MINIMUM"),
        (torch.ops.aten.maximum.default, "MAXIMUM"),
    ],
)
def test_consecutive_rescales_tosa_INT_bounded_result(op, name, dtype) -> None:
    limit = torch.iinfo(dtype).max
    _run_chain(op, dtype, (limit, -limit, 1), {name: 2, "RESCALE": 4})


@pytest.mark.parametrize("io_scale, intermediate_zp", [(4.0, 0), (1.0, 3)])
def test_consecutive_rescales_tosa_INT_saturating_maximum(
    io_scale: float, intermediate_zp: int
) -> None:
    _run_chain(
        torch.ops.aten.maximum.default,
        torch.int8,
        (127, 1, 1),
        {"MAXIMUM": 2, "RESCALE": 6},
        io_scale,
        intermediate_zp,
    )


@pytest.mark.parametrize("u55", [False, True])
def test_fuse_consecutive_rescales_tosa_INT_shared_output(u55: bool) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    x.meta["val"] = y.meta["val"] = torch.empty(2, dtype=torch.int8)
    lhs = create_rescale_node(graph, (x, torch.int32, [1.0], 3, 0))
    rhs = create_rescale_node(graph, (y, torch.int32, [1.0], 3, 0))
    maximum = graph.call_function(exir_ops.edge.aten.maximum.default, (lhs, rhs))
    maximum.meta["val"] = torch.empty(2, dtype=torch.int32)
    narrow = create_rescale_node(graph, (maximum, torch.int8, [1.0], 0, 3))
    wide = create_rescale_node(graph, (narrow, torch.int32, [1.0], 3, 0))
    shifted = create_rescale_node(graph, (narrow, torch.int32, [1.0], 4, 0))
    scaled = create_rescale_node(graph, (narrow, torch.int32, [1.0000001], 3, 0))
    output = graph.output((narrow, wide, shifted, scaled))
    module = torch.fx.GraphModule({}, graph)

    spec = "TOSA-1.0+INT+u55" if u55 else "TOSA-1.0+INT"
    with TosaLoweringContext(TosaSpecification.create_from_string(spec)):
        result = FuseConsecutiveRescalesPass().call(module)

    assert result.modified == (not u55)
    assert output.args[0] == (narrow, wide if u55 else maximum, shifted, scaled)


class LSTMGatePattern(torch.nn.Module):
    """Mimics the LSTM cell-state update f * c_prev + i * g."""

    input_t = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

    def forward(self, forget_gate_in, cell_prev, input_gate_in, candidate):
        f = torch.sigmoid(forget_gate_in)
        i = torch.sigmoid(input_gate_in)
        g = torch.tanh(candidate)
        return f * cell_prev + i * g

    @staticmethod
    def get_test_inputs():
        return (
            torch.randn(1, 3, 8, 8),
            torch.randn(1, 3, 8, 8),
            torch.randn(1, 3, 8, 8),
            torch.randn(1, 3, 8, 8),
        )


def test_fuse_consecutive_rescales_tosa_INT_lstm_gate_pattern_pipeline() -> None:
    """Checks the LSTM-shaped regression path in the TOSA INT pipeline."""
    model = LSTMGatePattern()
    pipeline = TosaPipelineINT[LSTMGatePattern.input_t](
        model,
        model.get_test_inputs(),
        aten_op=[],
        exir_op=[],
        use_to_edge_transform_and_lower=True,
        frobenius_threshold=None,
        cosine_threshold=None,
    )
    pipeline.run()


@common.XfailIfNoCorstone300
def test_fuse_consecutive_rescales_u55_INT_lstm_gate_pattern_pipeline() -> None:
    """Checks the LSTM-shaped regression path in the U55 INT pipeline."""
    model = LSTMGatePattern()
    pipeline = EthosU55PipelineINT[LSTMGatePattern.input_t](
        model,
        model.get_test_inputs(),
        aten_ops=[],
        exir_ops=[],
        use_to_edge_transform_and_lower=True,
    )
    pipeline.run()

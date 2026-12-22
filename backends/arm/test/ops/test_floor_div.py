# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Tuple, Union

import torch
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm.constants import DEQUANT_PER_TENSOR_OP, QUANT_PER_TENSOR_OP
from executorch.backends.arm.test import common, runner_utils

from executorch.backends.arm.test.tester.test_pipeline import (
    EthosU55PipelineINT,
    EthosU85PipelineINT,
    TosaPipelineFP,
    TosaPipelineINT,
    VgfPipeline,
)
from executorch.backends.test.harness.stages import StageType

test_data_suite = {
    # (test_name, input, other)
    "op_floor_div_rank1_ones": lambda: (
        torch.ones(5),
        torch.ones(5),
    ),
    "op_floor_div_rank1_rand": lambda: (
        torch.rand(5) * 5,
        torch.rand(5) * 5,
    ),
    "op_floor_div_rank4_negative_ones": lambda: (
        (-1) * torch.ones(5, 10, 25, 20),
        torch.ones(5, 10, 25, 20),
    ),
    "op_floor_div_rank4_ones_div_negative": lambda: (
        torch.ones(5, 10, 25, 20),
        (-1) * torch.ones(5, 10, 25, 20),
    ),
    "op_floor_div_rank4_randn_multiple_broadcasts": lambda: (
        torch.randn(1, 4, 4, 1),
        torch.randn(1, 1, 4, 4),
    ),
    "op_floor_div_rank4_randn_scalar": lambda: (
        torch.randn(1, 4, 4, 1),
        2,
    ),
    "op_floor_div_rank4_large_rand": lambda: (
        200 * torch.rand(5, 10, 25, 20),
        torch.rand(5, 10, 25, 20),
    ),
}


class FloorDivide(torch.nn.Module):
    aten_op = "torch.ops.aten.floor_divide.default"
    aten_ops_int = ["aten.mul.Tensor", "aten.reciprocal.default", "aten.floor.default"]
    exir_op = "executorch_exir_dialects_edge__ops_aten_div_Tensor_mode"
    exir_ops_int = [
        "executorch_exir_dialects_edge__ops_aten_reciprocal_default",
        "executorch_exir_dialects_edge__ops_aten_mul_Tensor",
        "executorch_exir_dialects_edge__ops_aten_floor_default",
    ]

    @classmethod
    def expected_int_ops(
        cls, divisor: torch.Tensor | int
    ) -> tuple[str | list[str], str | list[str]]:
        if isinstance(divisor, int):
            return "aten.div.Tensor_mode", cls.exir_op
        return cls.aten_ops_int, cls.exir_ops_int

    def forward(
        self,
        input_: Union[torch.Tensor, torch.types.Number],
        other_: Union[torch.Tensor, torch.types.Number],
    ):
        return torch.floor_divide(input=input_, other=other_)


input_t1 = Tuple[torch.Tensor, Union[torch.Tensor, int]]


@common.parametrize("test_data", test_data_suite)
def test_floor_divide_tosa_FP(test_data: input_t1):
    pipeline = TosaPipelineFP[input_t1](
        FloorDivide(),
        test_data(),
        FloorDivide.aten_op,
        FloorDivide.exir_op,
        use_to_edge_transform_and_lower=False,
        rtol=0.06,
    )
    pipeline.run()


@common.parametrize(
    "test_data",
    test_data_suite,
    xfails={
        "op_floor_div_rank4_large_rand": "Numerical failure in TFA",
    },
)
def test_floor_divide_tosa_INT(test_data: input_t1):
    inputs = test_data()
    aten_ops, exir_ops = FloorDivide.expected_int_ops(inputs[1])
    pipeline = TosaPipelineINT[input_t1](
        FloorDivide(),
        inputs,
        aten_op=aten_ops,
        exir_op=exir_ops,
        use_to_edge_transform_and_lower=False,
    )
    pipeline.run()


@common.parametrize(
    "test_data",
    {
        "nonnegative": ("min", 1, False),
        "nonpositive": ("max", -2, False),
        "unit_divisor": (None, 1, False),
        "unit_tensor_literal": ("literal", 1, False),
        "unit_buffer": ("buffer", 1, False),
        "nonunit_tensor_literal": ("literal", 3, True),
        "possible_zero_divisor": ("min", 0, True),
        "unknown_signs": (None, None, True),
    },
)
def test_integer_floor_divide_tosa_INT(test_data):
    """Check exact results and the presence of floor correction in TOSA."""
    source, divisor, needs_correction = test_data

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if source == "buffer":
                self.register_buffer(
                    "divisor", torch.tensor([divisor], dtype=torch.int32)
                )

        def forward(self, a, b):
            if source in ("min", "max"):
                a = a.clamp(**{source: 0})
                b = b.clamp(**{source: divisor})
            elif source == "literal":
                return (
                    torch.floor_divide(a, torch.tensor([divisor], dtype=torch.int32)),
                    b,
                )
            elif source == "buffer":
                return torch.floor_divide(a, self.divisor), b
            elif divisor is not None:
                return torch.floor_divide(a, divisor), b
            return torch.floor_divide(a, b)

    inputs = (
        torch.tensor([[-7, -2, 0, 5, 7]], dtype=torch.int32),
        torch.tensor([[3, 3, 3, 3 if divisor == 0 else -3, 3]], dtype=torch.int32),
    )
    pipeline = TosaPipelineINT(Model(), inputs, aten_op=[], exir_op=[], atol=0, rtol=0)
    pipeline.count_tosa_ops(
        {"INTDIV": 1, "SUB": 2 * needs_correction, "LOGICAL_XOR": int(needs_correction)}
    )
    pipeline.run()


@common.parametrize(
    "test_data",
    {
        "bounded_add": ("bounded_add", False),
        "add_can_overflow": ("overflow", True),
        "bounded_abs": ("bounded_abs", False),
        "abs_can_overflow": ("abs", True),
        "reduce_max": ("reduce_max", False),
        "reduce_min_and_view": ("reduce_min_and_view", False),
    },
)
def test_integer_floor_divide_producer_bounds_tosa_INT(test_data):
    """Check which producer bounds let TOSA skip floor correction."""
    producer, needs_correction = test_data

    class Model(torch.nn.Module):
        def forward(self, a, b):
            if producer == "bounded_add":
                return torch.floor_divide(a.clamp(min=0), b.clamp(0, 7) + 1)
            if producer == "overflow":
                return torch.floor_divide(a.clamp(min=0), b.clamp(min=0) + 1)
            if producer == "bounded_abs":
                a = a.clamp(min=-100).abs()
            elif producer == "abs":
                a = a.abs()
            elif producer == "reduce_min_and_view":
                divisor = b.clamp(min=2).amin(dim=-1).view(1, 1, 1)
                return torch.floor_divide(a.clamp(min=0), divisor)
            else:
                a = a.clamp(min=0).amax(dim=-1, keepdim=True)
            return torch.floor_divide(a, b.clamp(min=1))

    inputs = (
        torch.tensor([[-7, -2, 0, 5, 7]], dtype=torch.int32),
        torch.tensor([[3, 3, 3, -3, 3]], dtype=torch.int32),
    )
    pipeline = TosaPipelineINT(Model(), inputs, aten_op=[], exir_op=[], atol=0, rtol=0)
    pipeline.count_tosa_ops({"INTDIV": 1, "LOGICAL_XOR": int(needs_correction)})
    pipeline.run()


@common.parametrize(
    "case",
    {
        "constant_divisor": "divisor",
        "tiny_constant_divisor": "tiny",
        "constant_numerator": "numerator",
        "uniform_tensor_divisor": "uniform",
        "frozen_parameter_divisor": "parameter",
        "registered_buffer_divisor": "buffer",
        "nonuniform_tensor_divisor": "nonuniform",
        "broadcast_expands_input": "expand",
        "runtime_divisor": "runtime",
        "int16_constant_divisor": "int16",
    },
)
def test_quantized_floor_divide_table_tosa_INT(case):
    """Compare exact INT8 tables and numerically check the arithmetic
    fallback.
    """

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if case == "parameter":
                self.divisor = torch.nn.Parameter(
                    torch.tensor([3.25]), requires_grad=False
                )
            elif case == "buffer":
                self.register_buffer("divisor", torch.tensor([3.25]))

        def forward(self, x, y):
            if case in ("divisor", "tiny", "int16"):
                return torch.floor_divide(x, 1.20456e-7 if case == "tiny" else 3.25)
            if case == "numerator":
                return torch.floor_divide(5.75, x)
            if case in ("parameter", "buffer"):
                return torch.floor_divide(x, self.divisor)
            if case in ("uniform", "nonuniform"):
                divisor = torch.tensor([3.25, 3.25 if case == "uniform" else 2.0])
                return torch.floor_divide(x, divisor)
            if case == "expand":
                return torch.floor_divide(x, torch.full((2, 1, 1), 3.25))
            return torch.floor_divide(x, y)

    expect_table = case in (
        "divisor",
        "tiny",
        "numerator",
        "uniform",
        "parameter",
        "buffer",
    )
    codes = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8).reshape(128, 2)
    if expect_table:
        x = codes.float() * 0.125
        x = x.masked_fill(x == 0, 0.125)
        y = torch.full_like(x, 3.25)
    else:
        # Keep the quotients away from integer boundaries after input quantization.
        x = torch.tensor([[-7.5, -5.5], [-3.5, -1.5], [1.5, 3.5], [5.5, 7.5]])
        y = torch.tensor([[3.0, 5.0], [2.0, 4.0], [4.0, 2.0], [5.0, 3.0]])
    model = Model()
    pipeline = TosaPipelineINT(
        model,
        (x, y),
        aten_op=[],
        exir_op=[],
        symmetric_io_quantization=True,
        run_on_tosa_ref_model=False,
        tosa_extensions=["int16"] if case == "int16" else None,
    )
    tester = pipeline.tester
    pipeline.pop_stage("to_executorch")
    # Compare the lowered result directly. The quantized eager graph can round
    # the constant before division, including rounding the tiny divisor to zero.
    pipeline.pop_stage("run_method_and_compare_outputs.original_model")
    pipeline.count_tosa_ops({"TABLE": 1, "MUL": 0} if expect_table else {"MUL": 1})
    pipeline.run()
    if not expect_table:
        tester.run_method_and_compare_outputs(
            inputs=(x, y),
            reference_stage_type=StageType.INITIAL_MODEL,
            qtol=1,
        )
        return

    gm = tester.get_artifact().exported_program().graph_module
    (quantize,) = gm.graph.find_nodes(op="call_function", target=QUANT_PER_TENSOR_OP)
    (dequantize,) = gm.graph.find_nodes(
        op="call_function", target=DEQUANT_PER_TENSOR_OP
    )
    input_qargs = QuantArgs.from_operator(quantize.target, quantize.args)
    output_qargs = QuantArgs.from_operator(dequantize.target, dequantize.args)
    expected = output_qargs.quantize_value(
        model(input_qargs.dequantize_value(codes), y)
    )
    lowered = gm.lowered_module_0
    (actual,) = runner_utils.run_tosa_graph(
        lowered.processed_bytes,
        pipeline.tester.compile_spec.tosa_spec,
        [codes],
        lowered.original_module.graph.output_node(),
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone300
def test_floor_divide_u55_INT(test_data: input_t1):
    inputs = test_data()
    aten_ops, _ = FloorDivide.expected_int_ops(inputs[1])
    pipeline = EthosU55PipelineINT[input_t1](
        FloorDivide(),
        inputs,
        aten_ops=aten_ops,
        exir_ops=[],
        run_on_fvp=True,
        use_to_edge_transform_and_lower=False,
    )
    pipeline.pop_stage("check_not.exir")
    pipeline.pop_stage("check_count.exir")
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone320
def test_floor_divide_u85_INT(test_data: input_t1):
    inputs = test_data()
    aten_ops, exir_ops = FloorDivide.expected_int_ops(inputs[1])
    pipeline = EthosU85PipelineINT[input_t1](
        FloorDivide(),
        inputs,
        aten_ops=aten_ops,
        exir_ops=exir_ops,
        run_on_fvp=True,
        use_to_edge_transform_and_lower=False,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.SkipIfNoModelConverter
def test_floor_divide_vgf_no_quant(test_data: input_t1):
    pipeline = VgfPipeline[input_t1](
        FloorDivide(),
        test_data(),
        FloorDivide.aten_op,
        FloorDivide.exir_op,
        use_to_edge_transform_and_lower=False,
        rtol=0.06,
        quantize=False,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.SkipIfNoModelConverter
def test_floor_divide_vgf_quant(test_data: input_t1):
    inputs = test_data()
    aten_ops, exir_ops = FloorDivide.expected_int_ops(inputs[1])
    pipeline = VgfPipeline[input_t1](
        FloorDivide(),
        inputs,
        aten_op=aten_ops,
        exir_op=exir_ops,
        use_to_edge_transform_and_lower=False,
        quantize=True,
    )
    pipeline.run()

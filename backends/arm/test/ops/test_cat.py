# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from typing import Tuple

import pytest
import torch
from executorch.backends.arm.quantizer.arm_quantizer import (
    get_symmetric_a16w8_quantization_config,
)
from executorch.backends.arm.test import common

from executorch.backends.arm.test.tester.test_pipeline import (
    EthosU55PipelineINT,
    EthosU85PipelineINT,
    TosaPipelineFP,
    TosaPipelineINT,
    VgfPipeline,
)

input_t1 = Tuple[torch.Tensor]  # Input x

aten_op = "torch.ops.aten.cat.default"
exir_op = "executorch_exir_dialects_edge__ops_aten_cat_default"


class Cat(torch.nn.Module):
    test_parameters = {
        "cat_ones_two_tensors": lambda: ((torch.ones(1), torch.ones(1)), 0),
        "cat_ones_and_rand_three_tensors": lambda: (
            (torch.ones(1, 2), torch.randn(1, 5), torch.randn(1, 1)),
            1,
        ),
        "cat_ones_and_rand_four_tensors": lambda: (
            (
                torch.ones(1, 2, 5),
                torch.randn(1, 2, 4),
                torch.randn(1, 2, 2),
                torch.randn(1, 2, 1),
            ),
            -1,
        ),
        "cat_rand_two_tensors": lambda: (
            (torch.randn(1, 2, 4, 4), torch.randn(1, 2, 4, 1)),
            3,
        ),
        "cat_rand_two_tensors_dim_0": lambda: (
            (torch.randn(1, 2, 4, 4), torch.randn(1, 2, 4, 4)),
            0,
        ),
        "cat_rand_two_tensors_dim_3": lambda: (
            (torch.randn(2, 2, 4, 4), torch.randn(2, 2, 4, 1)),
            3,
        ),
        "cat_rand_large": lambda: (
            (
                10000 * torch.randn(2, 3, 1, 4),
                torch.randn(2, 7, 1, 4),
                torch.randn(2, 1, 1, 4),
            ),
            -3,
        ),
    }

    test_parameters_bf16 = {
        "cat_rand_two_tensors_bf16": lambda: (
            (
                torch.randn(1, 2, 4, 4, dtype=torch.bfloat16),
                torch.randn(1, 2, 4, 1, dtype=torch.bfloat16),
            ),
            3,
        ),
        "cat_rand_dim0_bf16": lambda: (
            (
                torch.randn(1, 2, 4, 4, dtype=torch.bfloat16),
                torch.randn(1, 2, 4, 4, dtype=torch.bfloat16),
            ),
            0,
        ),
    }
    test_parameters_fp16 = {
        "cat_rand_two_tensors_fp16": lambda: (
            (
                torch.randn(1, 2, 4, 4, dtype=torch.float16),
                torch.randn(1, 2, 4, 1, dtype=torch.float16),
            ),
            3,
        ),
        "cat_rand_dim0_fp16": lambda: (
            (
                torch.randn(1, 2, 4, 4, dtype=torch.float16),
                torch.randn(1, 2, 4, 4, dtype=torch.float16),
            ),
            0,
        ),
    }
    test_parameters_fp8 = {
        "cat_rand_two_tensors_fp8e4m3": lambda: (
            (
                torch.randn(1, 2, 4, 4, dtype=torch.float32).to(torch.float8_e4m3fn),
                torch.randn(1, 2, 4, 1, dtype=torch.float32).to(torch.float8_e4m3fn),
            ),
            3,
            "fp8e4m3",
        ),
        "cat_rand_dim0_fp8e5m2": lambda: (
            (
                torch.randn(1, 2, 4, 4, dtype=torch.float32).to(torch.float8_e5m2),
                torch.randn(1, 2, 4, 4, dtype=torch.float32).to(torch.float8_e5m2),
            ),
            0,
            "fp8e5m2",
        ),
    }

    def __init__(self):
        super().__init__()

    def forward(self, t: tuple[torch.Tensor, ...], dim: int) -> torch.Tensor:
        return torch.cat(t, dim=dim)


@common.parametrize(
    "test_data",
    Cat.test_parameters | Cat.test_parameters_bf16 | Cat.test_parameters_fp16,
)
def test_cat_tosa_FP(test_data: Tuple):
    pipeline = TosaPipelineFP[input_t1](
        Cat(),
        test_data(),
        aten_op,
        exir_op,
        tosa_extensions=["bf16"],
    )
    pipeline.run()


def test_cat_tosa_FP_4d():
    square = torch.ones((2, 2, 2, 2), dtype=torch.bfloat16)
    for dim in range(-3, 3):
        test_data = ((square, square.clone()), dim)
        pipeline = TosaPipelineFP[input_t1](
            Cat(),
            test_data,
            aten_op,
            exir_op,
            tosa_extensions=["bf16"],
        )
        pipeline.run()


@common.parametrize("test_data", Cat.test_parameters_fp8)
def test_cat_tosa_FP_fp8(test_data: Tuple):
    tensors, dim, tosa_extension = test_data()
    pipeline = TosaPipelineFP[input_t1](
        Cat(),
        (tensors, dim),
        aten_op,
        exir_op,
        tosa_extensions=[tosa_extension],
    )
    pipeline.run()


@common.parametrize("test_data", Cat.test_parameters)
def test_cat_tosa_INT(test_data: Tuple):
    pipeline = TosaPipelineINT[input_t1](
        Cat(),
        test_data(),
        aten_op,
        exir_op,
    )
    pipeline.run()


@common.parametrize("test_data", Cat.test_parameters)
@common.XfailIfNoCorstone300
def test_cat_u55_INT(test_data: Tuple):
    pipeline = EthosU55PipelineINT[input_t1](
        Cat(),
        test_data(),
        aten_op,
        exir_op,
    )
    pipeline.run()


@common.parametrize("test_data", Cat.test_parameters)
@common.XfailIfNoCorstone320
def test_cat_u85_INT(test_data: Tuple):
    pipeline = EthosU85PipelineINT[input_t1](
        Cat(),
        test_data(),
        aten_op,
        exir_op,
    )
    pipeline.run()


@common.parametrize("test_data", Cat.test_parameters_fp8)
@common.SkipIfNoModelConverter
def test_cat_vgf_no_quant_fp8(test_data: Tuple):
    tensors, dim, _ = test_data()
    pipeline = VgfPipeline[input_t1](
        Cat(),
        (tensors, dim),
        aten_op,
        exir_op,
        tosa_extensions=["fp8e4m3", "fp8e5m2"],
        quantize=False,
        atol=0,
        rtol=0,
    )
    pipeline.run()


@common.parametrize(
    "test_data",
    Cat.test_parameters | Cat.test_parameters_bf16 | Cat.test_parameters_fp16,
)
@common.SkipIfNoModelConverter
def test_cat_vgf_no_quant(test_data: Tuple):
    pipeline = VgfPipeline[input_t1](
        Cat(),
        test_data(),
        aten_op,
        exir_op,
        quantize=False,
    )
    pipeline.run()


@common.parametrize("test_data", Cat.test_parameters)
@common.SkipIfNoModelConverter
def test_cat_vgf_quant(test_data: Tuple):
    pipeline = VgfPipeline[input_t1](
        Cat(),
        test_data(),
        aten_op,
        exir_op,
        quantize=True,
    )
    pipeline.run()


@common.parametrize("test_data", Cat.test_parameters)
def test_cat_16a8w_tosa_INT(test_data: Tuple):
    """Test cat operation with 16A8W quantization (16-bit activations, 8-bit
    weights)
    """
    per_channel_quantization = False

    pipeline = TosaPipelineINT[input_t1](
        Cat(),
        test_data(),
        aten_op,
        exir_op=[],
        per_channel_quantization=per_channel_quantization,
        use_to_edge_transform_and_lower=True,
        tosa_extensions=["int16"],
    )
    pipeline.quantizer.set_global(
        get_symmetric_a16w8_quantization_config(is_per_channel=per_channel_quantization)
    )
    pipeline.run()


@common.parametrize("test_data", Cat.test_parameters)
@common.XfailIfNoCorstone300
def test_cat_16a8w_u55_INT(test_data: Tuple):
    """Test cat operation with 16A8W quantization on U55 (16-bit activations,
    8-bit weights)
    """
    per_channel_quantization = False

    pipeline = EthosU55PipelineINT[input_t1](
        Cat(),
        test_data(),
        aten_op,
        exir_op,
        per_channel_quantization=per_channel_quantization,
        use_to_edge_transform_and_lower=True,
    )
    pipeline.quantizer.set_global(
        get_symmetric_a16w8_quantization_config(is_per_channel=per_channel_quantization)
    )

    pipeline.run()


@common.parametrize("test_data", Cat.test_parameters)
@common.XfailIfNoCorstone320
def test_cat_16a8w_u85_INT(test_data: Tuple):
    """Test cat operation with 16A8W quantization on U85 (16-bit activations,
    8-bit weights)
    """
    per_channel_quantization = False

    pipeline = EthosU85PipelineINT[input_t1](
        Cat(),
        test_data(),
        aten_op,
        exir_op,
        per_channel_quantization=per_channel_quantization,
        use_to_edge_transform_and_lower=True,
    )
    pipeline.quantizer.set_global(
        get_symmetric_a16w8_quantization_config(is_per_channel=per_channel_quantization)
    )
    pipeline.run()


def _scale_cat_qdq(gm: torch.fx.GraphModule, side: str, factor: float) -> None:
    cat = next(n for n in gm.graph.nodes if n.target == torch.ops.aten.cat.default)
    if side == "input":
        cat_inputs = cat.args[0]
        assert isinstance(cat_inputs, (list, tuple))
        dq_b = cat_inputs[1]
        assert isinstance(dq_b, torch.fx.Node)
        q_b = dq_b.args[0]
        assert isinstance(q_b, torch.fx.Node)
        pair = (q_b, dq_b)
    else:
        q_out = next(iter(cat.users))
        pair = (q_out, next(iter(q_out.users)))
    scale = pair[0].args[1]
    assert isinstance(scale, (int, float))
    new_scale = float(scale) * factor
    for node in pair:
        node.update_arg(1, new_scale)
    gm.recompile()


@pytest.mark.parametrize(("side", "factor"), [("input", 2.5), ("output", 2.0)])
def test_cat_16a8w_mismatched_scale_tosa_INT(side: str, factor: float):
    a = torch.tensor([[1.0, -2.0, 3.0, -4.0]], dtype=torch.float32)
    b = torch.tensor([[2.5, -5.0, 7.5, -10.0]], dtype=torch.float32)
    pipeline = TosaPipelineINT[input_t1](
        Cat(),
        ((a, b), 1),
        aten_op,
        exir_op=[],
        per_channel_quantization=False,
        use_to_edge_transform_and_lower=True,
        tosa_extensions=["int16"],
    )
    pipeline.quantizer.set_global(
        get_symmetric_a16w8_quantization_config(is_per_channel=False)
    )
    pipeline.add_stage_after(
        "quantize",
        lambda: _scale_cat_qdq(
            pipeline.tester.stages[pipeline.tester.cur].artifact, side, factor
        ),
    )
    pipeline.run()


@common.XfailIfNoCorstone300
def test_cat_16a8w_mismatched_input_scale_u55_INT():
    a = torch.tensor([[1.0, -2.0, 3.0, -4.0]], dtype=torch.float32)
    b = torch.tensor([[2.5, -5.0, 7.5, -10.0]], dtype=torch.float32)
    pipeline = EthosU55PipelineINT[input_t1](
        Cat(),
        ((a, b), 1),
        aten_op,
        exir_op,
        per_channel_quantization=False,
        use_to_edge_transform_and_lower=True,
    )
    pipeline.quantizer.set_global(
        get_symmetric_a16w8_quantization_config(is_per_channel=False)
    )
    pipeline.add_stage_after(
        "quantize",
        lambda: _scale_cat_qdq(
            pipeline.tester.stages[pipeline.tester.cur].artifact, "input", 2.5
        ),
    )
    pipeline.run()

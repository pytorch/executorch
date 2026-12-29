# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from typing import Tuple

import torch

from executorch.backends.arm.test import common

from executorch.backends.arm.test.tester.test_pipeline import (
    EthosU55PipelineINT,
    EthosU85PipelineINT,
    TosaPipelineFP,
    TosaPipelineINT,
    VgfPipeline,
)

input_t1 = Tuple[torch.Tensor]  # Input x, Input y
aten_op = "torch.ops.aten.reciprocal.default"

test_data_suite = {
    "op_reciprocal_rank1_ones": lambda: torch.ones(5),
    "op_reciprocal_rank1_rand": lambda: torch.rand(5) * 5,
    "op_reciprocal_rank1_negative_ones": lambda: torch.ones(5) * (-1),
    "op_reciprocal_rank4_ones": lambda: torch.ones(1, 10, 25, 20),
    "op_reciprocal_rank4_negative_ones": lambda: (-1) * torch.ones(1, 10, 25, 20),
    "op_reciprocal_rank4_ones_reciprocal_negative": lambda: torch.ones(1, 10, 25, 20),
    "op_reciprocal_rank4_large_rand": lambda: 200 * torch.rand(1, 10, 25, 20),
    "op_reciprocal_rank4_negative_large_rand": lambda: (-200)
    * torch.rand(1, 10, 25, 20),
    "op_reciprocal_rank4_large_randn": lambda: 200 * torch.randn(1, 10, 25, 20) + 1,
}

test_data_suite_fp16 = {
    "op_reciprocal_rank2_fp16": lambda: torch.rand(3, 4, dtype=torch.float16),
}

test_data_suite_bf16 = {
    "op_reciprocal_rank2_bf16": lambda: torch.rand(3, 4, dtype=torch.bfloat16),
}


class Reciprocal(torch.nn.Module):

    def forward(self, input_: torch.Tensor):
        return input_.reciprocal()


@common.parametrize(
    "test_data", test_data_suite | test_data_suite_fp16 | test_data_suite_bf16
)
def test_reciprocal_tosa_FP(test_data: torch.Tensor):
    pipeline = TosaPipelineFP[input_t1](
        Reciprocal(),
        (test_data(),),
        aten_op,
        exir_op=[],
        tosa_extensions=["bf16"],
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
def test_reciprocal_tosa_INT(test_data: torch.Tensor):
    pipeline = TosaPipelineINT[input_t1](
        Reciprocal(),
        (test_data(),),
        aten_op,
        exir_op=[],
        frobenius_threshold=None,
        cosine_threshold=None,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone300
def test_reciprocal_u55_INT(test_data: torch.Tensor):
    pipeline = EthosU55PipelineINT[input_t1](
        Reciprocal(),
        (test_data(),),
        aten_op,
        exir_ops=[],
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone320
def test_reciprocal_u85_INT(test_data: torch.Tensor):
    pipeline = EthosU85PipelineINT[input_t1](
        Reciprocal(),
        (test_data(),),
        aten_op,
        exir_ops=[],
        symmetric_io_quantization=True,
    )
    pipeline.run()


@common.parametrize(
    "test_data", test_data_suite | test_data_suite_bf16 | test_data_suite_fp16
)
@common.SkipIfNoModelConverter
def test_reciprocal_vgf_no_quant(test_data: torch.Tensor):
    data = test_data()
    match data.dtype:
        case torch.bfloat16:
            atol = 5e-2
            rtol = 5e-2
        case _:
            atol = 1e-3
            rtol = 1e-3
    pipeline = VgfPipeline[input_t1](
        Reciprocal(),
        (data,),
        aten_op,
        quantize=False,
        atol=atol,
        rtol=rtol,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.SkipIfNoModelConverter
def test_reciprocal_vgf_quant(test_data: torch.Tensor):
    pipeline = VgfPipeline[input_t1](
        Reciprocal(),
        (test_data(),),
        aten_op,
        quantize=True,
    )
    pipeline.run()


a16w8_reciprocal_test_parameters = {
    "rank1": lambda: torch.rand(10) + 0.5,
    "rank2": lambda: torch.rand(5, 10) + 0.5,
    "rank3": lambda: torch.rand(2, 5, 10) + 0.5,
    # Most values near zero: the generic 513-entry TABLE overestimates them.
    "rank1_near_zero": lambda: torch.cat(
        (torch.linspace(0.02, 1.0, 50), torch.tensor([50.0]))
    ),
    "rank1_near_zero_negative": lambda: torch.cat(
        (torch.linspace(-1.0, -0.02, 50), torch.tensor([-50.0]))
    ),
    "rank1_near_zero_mixed_sign": lambda: torch.cat(
        (
            torch.linspace(-1.0, -0.02, 25),
            torch.linspace(0.02, 1.0, 25),
            torch.tensor([50.0]),
        )
    ),
    "rank4_near_zero": lambda: torch.cat(
        (
            torch.rand(1, 3, 8, 8) * 0.5 + 0.02,
            torch.full((1, 1, 8, 8), 40.0),
        ),
        dim=1,
    ),
    # The output saturates at input code ~120 and ~2730.
    "saturation_code_120": lambda: torch.linspace(1.0, 273.06, 64),
    "saturation_code_2730": lambda: torch.linspace(1.0, 12.0, 64),
    # 1e-6 quantizes to code 0, whose reciprocal saturates.
    "quantized_zero": lambda: torch.tensor([1e-6, 0.01, 0.5, 2.0, -0.3]),
}


@common.parametrize("test_data", a16w8_reciprocal_test_parameters)
def test_reciprocal_16a8w_tosa_INT(test_data: torch.Tensor):
    pipeline = TosaPipelineINT[input_t1](
        Reciprocal(),
        (test_data(),),
        aten_op,
        exir_op=[],
        per_channel_quantization=False,
        use_to_edge_transform_and_lower=True,
        tosa_extensions=["int16"],
        epsilon=2**-16,
        qtol=1,
    )
    pipeline.run()


@common.parametrize("test_data", a16w8_reciprocal_test_parameters)
@common.XfailIfNoCorstone300
def test_reciprocal_a16w8_u55_INT(test_data: torch.Tensor):
    pipeline = EthosU55PipelineINT[input_t1](
        Reciprocal(),
        (test_data(),),
        aten_op,
        exir_ops=[],
        a16w8_quantization=True,
        symmetric_io_quantization=True,
        qtol=1,
        epsilon=2**-16,
    )
    pipeline.run()


@common.parametrize("test_data", a16w8_reciprocal_test_parameters)
@common.XfailIfNoCorstone320
def test_reciprocal_a16w8_u85_INT(test_data: torch.Tensor):
    pipeline = EthosU85PipelineINT[input_t1](
        Reciprocal(),
        (test_data(),),
        aten_op,
        exir_ops=[],
        a16w8_quantization=True,
        symmetric_io_quantization=True,
        qtol=1,
        epsilon=2**-16,
    )
    pipeline.run()


class ReciprocalOfSum(torch.nn.Module):

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        return torch.reciprocal(x + y)


def test_reciprocal_16a8w_tosa_INT_input_code_below_qmin():
    """The add before the reciprocal can emit -32768, one code below the
    reciprocal's qmin of -32767.

    The first output must stay close to -1.

    """
    x = torch.tensor([-4.0, 4.0, 1.0, -1.0])
    calibration_inputs = (x, torch.tensor([3.0, -3.0, -0.99, 0.9]))
    test_inputs = (x, torch.tensor([-4.0, 4.0, -0.99, 0.9]))
    pipeline = TosaPipelineINT[Tuple[torch.Tensor, torch.Tensor]](
        ReciprocalOfSum(),
        test_inputs,
        aten_op,
        exir_op=[],
        per_channel_quantization=False,
        use_to_edge_transform_and_lower=True,
        tosa_extensions=["int16"],
        epsilon=2**-16,
        qtol=1,
    )
    pipeline.set_quantization_calibration([calibration_inputs])
    pipeline.run()

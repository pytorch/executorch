# Copyright 2025-2026 Arm Limited and/or its affiliates.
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

input_t = Tuple[torch.Tensor]  # Input x
aten_op = "torch.ops.aten.asinh.default"

test_data_suite = {
    "zeros": lambda: torch.zeros(1, 5, 3, 2),
    "ones": lambda: torch.ones(10, 10, 10),
    "neg_ones": lambda: -torch.ones(10, 10, 10),
    "rand": lambda: (torch.rand(10, 10) - 0.5) * 20,
    "ramp": lambda: torch.linspace(-10.0, 10.0, steps=160),
    "near_zero": lambda: torch.tensor([-1e-6, 0.0, 1e-6]),
    "large": lambda: torch.tensor([-100.0, -10.0, 0.0, 10.0, 100.0]),
    "rand_4d": lambda: torch.randn(1, 3, 4, 5),
}


class Asinh(torch.nn.Module):
    def forward(self, x):
        return torch.asinh(x)


@common.parametrize("test_data", test_data_suite)
def test_asinh_tosa_FP(test_data: Tuple):
    pipeline = TosaPipelineFP[input_t](
        Asinh(),
        (test_data(),),
        aten_op,
        exir_op=[],
    )
    pipeline.run()


@common.parametrize(
    "dtype", {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
)
def test_asinh_tosa_FP_full_range(dtype: torch.dtype):
    info = torch.finfo(dtype)
    large = 256.0 if dtype == torch.float16 else 1e20
    x = torch.tensor([0.0, 1e-6, 0.1, 1.0, 1e4, large, info.max], dtype=dtype)
    TosaPipelineFP[input_t](
        Asinh(),
        (torch.cat((-x, x)),),
        aten_op,
        atol=0.0,
        rtol=max(1e-5, info.eps),
        tosa_extensions=["bf16"] if dtype == torch.bfloat16 else [],
    ).run()


@common.parametrize("test_data", test_data_suite)
def test_asinh_tosa_INT(test_data: Tuple):
    pipeline = TosaPipelineINT[input_t](
        Asinh(),
        (test_data(),),
        aten_op=[],
        exir_op=[],
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone300
def test_asinh_u55_INT(test_data: Tuple):
    pipeline = EthosU55PipelineINT[input_t](
        Asinh(),
        (test_data(),),
        aten_ops=[],
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone320
def test_asinh_u85_INT(test_data: Tuple):
    pipeline = EthosU85PipelineINT[input_t](
        Asinh(),
        (test_data(),),
        aten_ops=[],
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.SkipIfNoModelConverter
def test_asinh_vgf_no_quant(test_data: Tuple):
    pipeline = VgfPipeline[input_t](
        Asinh(),
        (test_data(),),
        aten_op,
        quantize=False,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.SkipIfNoModelConverter
def test_asinh_vgf_quant(test_data: Tuple):
    pipeline = VgfPipeline[input_t](
        Asinh(),
        (test_data(),),
        aten_op,
        quantize=True,
    )
    pipeline.run()

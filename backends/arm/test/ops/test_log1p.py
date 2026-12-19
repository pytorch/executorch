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

aten_op = "torch.ops.aten.log1p.default"
exir_op = "executorch_exir_dialects_edge__ops_aten_log1p_default"

input_t1 = Tuple[torch.Tensor]


def _tensor(values):
    return torch.tensor(values, dtype=torch.float32)


test_data_suite = {
    "tiny_positive": lambda: (_tensor([5e-4, 8e-4, 9e-4, 1e-3, 1.2e-3]),),
    "straddle_eps": lambda: (_tensor([5e-4, 1e-3, 2e-3, -5e-4, -1e-3]),),
    "mixed_range": lambda: (_tensor([1e-4, 5e-4, 2e-3, 1e-2, 5e-2]),),
}


class Log1p(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log1p(x)


@common.parametrize("test_data", test_data_suite)
def test_log1p_tosa_FP(test_data: input_t1):
    pipeline = TosaPipelineFP[input_t1](Log1p(), test_data(), aten_op, exir_op)
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
def test_log1p_tosa_INT(test_data: input_t1):
    pipeline = TosaPipelineINT[input_t1](
        Log1p(),
        test_data(),
        aten_op,
        exir_op,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone300
def test_log1p_u55_INT(test_data: input_t1):
    pipeline = EthosU55PipelineINT[input_t1](
        Log1p(),
        test_data(),
        aten_op,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.SkipIfNoModelConverter
def test_log1p_vgf_no_quant(test_data: Tuple):
    pipeline = VgfPipeline[input_t1](
        Log1p(),
        test_data(),
        aten_op,
        exir_op,
        quantize=False,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.SkipIfNoModelConverter
def test_log1p_vgf_quant(test_data: Tuple):
    pipeline = VgfPipeline[input_t1](
        Log1p(),
        test_data(),
        aten_op,
        exir_op,
        quantize=True,
    )
    pipeline.run()


@common.XfailIfNoCorstone320
def test_log1p_u85_INT():
    test_input = (
        torch.tensor(
            [1e-4, 5e-4, 2e-3, 1e-2, 5e-2],
            dtype=torch.float32,
        ),
    )
    pipeline = EthosU85PipelineINT[input_t1](
        Log1p(),
        test_input,
        aten_op,
    )
    pipeline.run()


@common.parametrize(
    "values",
    {
        "near_zero": [-1e-7, -1e-12, -0.0, 0.0, 1e-12, 1e-7],
        "polynomial_interval": [-0.001, -0.000999, -0.0005, 0.0005, 0.000999],
        "boundary": [0.001, 0.001001],
        "boundary_neighbors": torch.nextafter(
            torch.full((3,), 0.001), torch.tensor([-float("inf"), 0.001, float("inf")])
        ).tolist(),
        "negative_domain": [-1.1, -1.0, -0.999999, -0.9, -0.5],
        "special_values": [float("-inf"), float("inf"), float("nan")],
    },
    xfails={
        "negative_domain": "Existing log1p decomposition selects polynomial for all negative inputs",
        "special_values": "Existing log1p decomposition does not preserve special-value semantics",
    },
)
def test_log1p_accuracy_tosa_FP(values):
    pipeline = TosaPipelineFP[input_t1](
        Log1p(), (_tensor(values),), aten_op, exir_op, atol=5e-8, rtol=2e-7
    )
    pipeline.run()

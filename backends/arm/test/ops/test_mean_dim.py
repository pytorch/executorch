# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os

import pytest
import torch
from executorch.backends.arm.ethosu import EthosUCompileSpec
from executorch.backends.arm.quantizer import (
    EthosUQuantizer,
    get_symmetric_quantization_config,
)
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.quantize import ArmQuantize
from executorch.backends.arm.test.tester.test_pipeline import (
    EthosU55PipelineINT,
    EthosU85PipelineINT,
    TosaPipelineFP,
    TosaPipelineINT,
    VgfPipeline,
)
from executorch.backends.test.harness.stages import StageType

input_t = tuple[torch.Tensor]


class AdaptiveAveragePool2d(torch.nn.Module):
    test_data_suite = {
        # (test_name, test_data)
        "zeros": lambda: (torch.zeros(1, 1280, 7, 7),),
        "ones": lambda: (torch.ones(1, 1280, 7, 7),),
        "rand": lambda: (torch.rand(1, 1280, 7, 7),),
        "randn": lambda: (torch.randn(1, 1280, 7, 7),),
    }
    aten_op = "torch.ops.aten.adaptive_avg_pool2d.default"
    exir_op = "executorch_exir_dialects_edge__ops_aten_mean_dim"

    def __init__(self):
        super().__init__()
        self.adaptive_avg_pool2d = torch.nn.AdaptiveAvgPool2d(output_size=(1, 1))

    def forward(self, x):
        return self.adaptive_avg_pool2d(x)


@common.parametrize("test_data", AdaptiveAveragePool2d.test_data_suite)
def test_adaptive_avg_pool2d_tosa_FP(test_data):
    TosaPipelineFP[input_t](
        AdaptiveAveragePool2d(),
        test_data(),
        AdaptiveAveragePool2d.aten_op,
        AdaptiveAveragePool2d.exir_op,
    ).run()


@common.parametrize("test_data", AdaptiveAveragePool2d.test_data_suite)
def test_adaptive_avg_pool2d_tosa_INT(test_data):
    TosaPipelineINT[input_t](
        AdaptiveAveragePool2d(),
        test_data(),
        [],
        [],
        symmetric_io_quantization=True,
    ).run()


@common.parametrize("test_data", AdaptiveAveragePool2d.test_data_suite)
@common.XfailIfNoCorstone300
def test_adaptive_avg_pool2d_u55_INT(test_data):
    EthosU55PipelineINT[input_t](
        AdaptiveAveragePool2d(),
        test_data(),
        [],
        [],
        symmetric_io_quantization=True,
    ).run()


@common.parametrize("test_data", AdaptiveAveragePool2d.test_data_suite)
@common.XfailIfNoCorstone320
def test_adaptive_avg_pool2d_u85_INT(test_data):
    EthosU85PipelineINT[input_t](
        AdaptiveAveragePool2d(),
        test_data(),
        [],
        [],
        symmetric_io_quantization=True,
    ).run()


@common.parametrize("test_data", AdaptiveAveragePool2d.test_data_suite)
@common.SkipIfNoModelConverter
def test_adaptive_avg_pool2d_vgf_no_quant(test_data):
    pipeline = VgfPipeline[input_t](
        AdaptiveAveragePool2d(),
        test_data(),
        AdaptiveAveragePool2d.aten_op,
        AdaptiveAveragePool2d.exir_op,
        quantize=False,
    )
    pipeline.run()


@common.parametrize("test_data", AdaptiveAveragePool2d.test_data_suite)
@common.SkipIfNoModelConverter
def test_adaptive_avg_pool2d_vgf_quant(test_data):
    pipeline = VgfPipeline[input_t](
        AdaptiveAveragePool2d(),
        test_data(),
        [],
        [],
        symmetric_io_quantization=True,
        quantize=True,
    )
    pipeline.run()


class MeanDim(torch.nn.Module):
    test_data_suite: dict[str, tuple] = {
        "rank_1_keepdim": lambda: (
            torch.rand(7),
            0,
            True,
        ),
        "rank_2_keepdim": lambda: (
            torch.rand(7, 3),
            (0, 1),
            True,
        ),
        "rank_3_keepdim": lambda: (
            torch.rand(5, 7, 3),
            (0, 1, 2),
            True,
        ),
        "rand_1_keepdim": lambda: (
            torch.rand(1, 5, 7, 3),
            (1),
            True,
        ),
        "rand_2_keepdim": lambda: (
            torch.rand(1, 5, 7, 3),
            (2),
            True,
        ),
        "rand_3_keepdim": lambda: (
            torch.rand(1, 5, 7, 3),
            (3),
            True,
        ),
        "rand_12_keepdim": lambda: (
            torch.rand(1, 5, 7, 3),
            (1, 2),
            True,
        ),
        "rand_13_keepdim": lambda: (
            torch.rand(1, 5, 7, 3),
            (1, 3),
            True,
        ),
        "rand_23_keepdim": lambda: (
            torch.rand(1, 5, 7, 3),
            (2, 3),
            True,
        ),
        "rand_123_keepdim": lambda: (
            torch.rand(1, 5, 7, 3),
            (1, 2, 3),
            True,
        ),
        "rand_0123_keepdim": lambda: (
            torch.rand(1, 5, 7, 3),
            (0, 1, 2, 3),
            True,
        ),
        "rand_none_keepdim": lambda: (
            torch.rand(1, 5, 7, 3),
            None,
            True,
        ),
        "rank_1": lambda: (
            torch.rand(7),
            (-1),
            False,
        ),
        "rank_2": lambda: (
            torch.rand(5, 7),
            (-2, -1),
            False,
        ),
        "rank_3": lambda: (
            torch.rand(5, 7, 3),
            (-3, -2, -1),
            False,
        ),
        "rand_1": lambda: (
            torch.rand(1, 5, 7, 3),
            (-3),
            False,
        ),
        "rand_2": lambda: (
            torch.rand(1, 5, 7, 3),
            (-2),
            False,
        ),
        "rand_3": lambda: (
            torch.rand(1, 5, 7, 3),
            (-1),
            False,
        ),
        "rand_12": lambda: (
            torch.rand(1, 5, 7, 3),
            (-3, -2),
            False,
        ),
        "rand_13": lambda: (
            torch.rand(1, 5, 7, 3),
            (-3, -1),
            False,
        ),
        "rand_23": lambda: (
            torch.rand(1, 5, 7, 3),
            (-2, -1),
            False,
        ),
        "rand_123": lambda: (
            torch.rand(1, 5, 7, 3),
            (-3, -2, -1),
            False,
        ),
        "rand_0123": lambda: (
            torch.rand(1, 5, 7, 3),
            (-4, -3, -2, -1),
            False,
        ),
        "randn_large_axis": lambda: (
            torch.randn(1, 256, 400),
            (1, 2),
            True,
        ),
        "rank5_01234": lambda: (
            torch.rand(1, 1, 7, 3, 2),
            (-5, -4, -3, -2, -1),
            False,
        ),
        "rank5_234": lambda: (
            torch.rand(1, 1, 7, 3, 2),
            (-3, -2, -1),
            False,
        ),
        "rank5_12": lambda: (
            torch.rand(1, 1, 7, 3, 2),
            (1, 2),
            False,
        ),
        "rank5_2": lambda: (
            torch.rand(1, 4, 7, 3, 2),
            (2),
            False,
        ),
    }
    u55_test_data_suite = {
        "u55_avg_pool_not_supported": lambda: (
            torch.rand(1, 1, 1, 257),
            (0, 1, 2, 3),
            True,
        ),
    }
    torch_op = "torch.ops.aten.mean.dim"
    exir_op = "executorch_exir_dialects_edge__ops_aten_mean_dim"

    def __init__(self, dim: int | list[int] = -1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor):
        return x.mean(dim=self.dim, keepdim=self.keepdim)


@common.parametrize("test_data", MeanDim.test_data_suite)
def test_mean_dim_tosa_FP(test_data):
    test_data, dim, keep_dim = test_data()
    TosaPipelineFP[input_t](
        MeanDim(dim, keep_dim),
        (test_data,),
        MeanDim.torch_op,
        MeanDim.exir_op,
    ).run()


@common.parametrize("test_data", MeanDim.test_data_suite)
def test_mean_dim_tosa_INT(test_data):
    test_data, dim, keep_dim = test_data()
    pipeline = TosaPipelineINT[input_t](
        MeanDim(dim, keep_dim),
        (test_data,),
        [],  # Might be sum, avgpool, or both
        symmetric_io_quantization=True,
    )
    pipeline.run()


@common.parametrize(
    "test_data", {**MeanDim.test_data_suite, **MeanDim.u55_test_data_suite}
)
@common.XfailIfNoCorstone300
def test_mean_dim_u55_INT(test_data):
    test_data, dim, keep_dim = test_data()
    pipeline = EthosU55PipelineINT[input_t](
        MeanDim(dim, keep_dim),
        (test_data,),
        [],  # Might be sum, avgpool, or both
        symmetric_io_quantization=True,
    )
    pipeline.add_stage_after(
        "export",
        pipeline.tester.check_not,
        ["torch.ops.aten.adaptive_avg_pool2d.default"],
        suffix="avg_pool",
    )
    pipeline.run()


@common.parametrize("test_data", MeanDim.test_data_suite)
@common.XfailIfNoCorstone320
def test_mean_dim_u85_INT(test_data):
    test_data, dim, keep_dim = test_data()
    pipeline = EthosU85PipelineINT[input_t](
        MeanDim(dim, keep_dim),
        (test_data,),
        [],
        symmetric_io_quantization=True,
    )
    pipeline.run()


# Each mean reduces 2**18 elements. Its reciprocal falls below half the
# INT8 observer's minimum scale (2**-16). Both layouts retain means -0.5 and 1.
large_mean_cases = {
    "channel_width": lambda rows: (rows.repeat(1, 1024, 1, 128), [1, 3]),
    "height_width": lambda rows: (
        rows.reshape(1, 2, 1, 2).repeat(1, 1, 512, 256),
        [2, 3],
    ),
}


def _check_large_mean(pipeline_type, case):
    x, dims = case(torch.tensor([[-1.0, 0.0], [0.0, 2.0]]))
    pipeline = pipeline_type(
        MeanDim(dims, False), (x,), [], symmetric_io_quantization=True
    )
    pipeline.change_args(
        "run_method_and_compare_outputs",
        inputs=(x,),
        reference_stage_type=StageType.INITIAL_MODEL,
        atol=0.01,
        rtol=0,
    )
    pipeline.run()


@pytest.mark.parametrize("composable", [True, False])
def test_mean_dim_reciprocal_quantization(composable):
    # An empty dimension list reduces all 2**18 elements.
    x = torch.ones(512, 512)
    stage = ArmQuantize(
        EthosUQuantizer(
            EthosUCompileSpec("ethos-u85-128"), use_composable_quantizer=composable
        ),
        get_symmetric_quantization_config(),
    )
    stage.run(MeanDim([], False), (x,))
    gm = stage.artifact
    (mul,) = gm.graph.find_nodes(op="call_function", target=torch.ops.aten.mul.Tensor)
    reciprocal = mul.args[1]
    dequantize = torch.ops.quantized_decomposed.dequantize_per_tensor.default
    assert reciprocal.target == dequantize
    encoded = gm.get_buffer(reciprocal.args[0].target)
    assert encoded.dtype == torch.int8 and encoded.item() == 1
    assert dequantize(encoded, *reciprocal.args[1:]).item() == 1 / (512 * 512)


@common.parametrize("case", large_mean_cases)
def test_mean_dim_large_reciprocal_tosa_INT(case):
    _check_large_mean(TosaPipelineINT, case)


@common.parametrize("case", large_mean_cases)
@common.XfailIfNoCorstone300
def test_mean_dim_large_reciprocal_u55_INT(case):
    _check_large_mean(EthosU55PipelineINT, case)


@common.parametrize("case", large_mean_cases)
@common.XfailIfNoCorstone320
def test_mean_dim_large_reciprocal_u85_INT(case):
    _check_large_mean(EthosU85PipelineINT, case)


@common.parametrize("test_data", MeanDim.test_data_suite)
@common.SkipIfNoModelConverter
def test_mean_dim_vgf_no_quant(test_data):
    test_data_val, dim, keep_dim = test_data()
    pipeline = VgfPipeline[input_t](
        MeanDim(dim, keep_dim),
        (test_data_val,),
        MeanDim.torch_op,
        MeanDim.exir_op,
        quantize=False,
    )
    pipeline.run()


@common.parametrize("test_data", MeanDim.test_data_suite)
@common.SkipIfNoModelConverter
def test_mean_dim_vgf_quant(test_data):
    test_data_val, dim, keep_dim = test_data()
    pipeline = VgfPipeline[input_t](
        MeanDim(dim, keep_dim),
        (test_data_val,),
        [],  # Quantized mean.dim may be decomposed to sum, avgpool, or both.
        [],
        symmetric_io_quantization=True,
        quantize=True,
    )
    pipeline.run()


class MeanDefault(torch.nn.Module):
    torch_op = "torch.ops.aten.mean.default"
    exir_op = "executorch_exir_dialects_edge__ops_aten_mean_default"

    test_data_suite = {
        "rank_1": lambda: (torch.rand(7),),
        "rank_2": lambda: (torch.rand(2, 5),),
        "rank_3": lambda: (torch.rand(2, 5, 7),),
        "rank_4": lambda: (torch.rand(1, 5, 7, 3),),
    }

    def forward(self, x: torch.Tensor):
        return torch.mean(x)


@common.parametrize("test_data", MeanDefault.test_data_suite)
def test_mean_tosa_FP(test_data):
    pipeline = TosaPipelineFP[input_t](
        MeanDefault(),
        test_data(),
        MeanDefault.torch_op,
        MeanDefault.exir_op,
    )
    pipeline.run()


@common.parametrize("test_data", MeanDefault.test_data_suite)
def test_mean_tosa_INT(test_data):
    pipeline = TosaPipelineINT[input_t](
        MeanDefault(),
        test_data(),
        [],  # Might be sum, avgpool, or both
        symmetric_io_quantization=True,
    )
    pipeline.run()


@common.parametrize("test_data", MeanDefault.test_data_suite)
@common.SkipIfNoModelConverter
def test_mean_vgf_no_quant(test_data):
    pipeline = VgfPipeline[input_t](
        MeanDefault(),
        test_data(),
        MeanDefault.torch_op,
        MeanDefault.exir_op,
        quantize=False,
    )
    pipeline.run()


@common.parametrize("test_data", MeanDefault.test_data_suite)
@common.SkipIfNoModelConverter
def test_mean_vgf_quant(test_data):
    pipeline = VgfPipeline[input_t](
        MeanDefault(),
        test_data(),
        [],  # Quantized mean.default may be decomposed to sum, avgpool, or both.
        [],
        symmetric_io_quantization=True,
        quantize=True,
    )
    pipeline.run()


a16w8_mean_test_parameters = {
    "rank_2_keepdim": lambda: (torch.rand(7, 3), (0, 1), True),
    "rank_3_keepdim": lambda: (torch.rand(5, 7, 3), (0, 1, 2), True),
    "rand_23_keepdim": lambda: (torch.rand(1, 5, 7, 3), (2, 3), True),
    "rand_0123_keepdim": lambda: (torch.rand(1, 5, 7, 3), (0, 1, 2, 3), True),
    "rand_none_keepdim": lambda: (torch.rand(1, 5, 7, 3), None, True),
    "rank_2": lambda: (torch.rand(5, 7), (-2, -1), False),
    "rand_123": lambda: (torch.rand(1, 5, 7, 3), (-3, -2, -1), False),
}

a16w8_mean_test_parameters_u85_xfails = {
    "rank_1_keepdim": lambda: (torch.rand(7), 0, True),
    "rand_1_keepdim": lambda: (torch.rand(1, 5, 7, 3), (1), True),
    "rank_1": lambda: (torch.rand(7), (-1), False),
    "rand_3": lambda: (torch.rand(1, 5, 7, 3), (-1), False),
}


@common.parametrize(
    "test_data", {**a16w8_mean_test_parameters, **a16w8_mean_test_parameters_u85_xfails}
)
@common.XfailIfNoCorstone300
def test_mean_dim_a16w8_u55_INT(test_data):
    test_data, dim, keep_dim = test_data()
    pipeline = EthosU55PipelineINT[input_t](
        MeanDim(dim, keep_dim),
        (test_data,),
        [],
        symmetric_io_quantization=True,
        a16w8_quantization=True,
    )
    pipeline.run()


@common.parametrize("test_data", a16w8_mean_test_parameters)
@common.XfailIfNoCorstone320
def test_mean_dim_a16w8_u85_INT(test_data):
    test_data, dim, keep_dim = test_data()
    pipeline = EthosU85PipelineINT[input_t](
        MeanDim(dim, keep_dim),
        (test_data,),
        [],
        symmetric_io_quantization=True,
        a16w8_quantization=True,
    )
    pipeline.run()


@common.parametrize("test_data", a16w8_mean_test_parameters_u85_xfails)
@pytest.mark.xfail(
    reason="U85 mean_dim a16w8 produces all-zero output for single-dim reductions"
)
@common.XfailIfNoCorstone320
def test_mean_dim_a16w8_u85_INT_xfail(test_data):
    test_data, dim, keep_dim = test_data()
    pipeline = EthosU85PipelineINT[input_t](
        MeanDim(dim, keep_dim),
        (test_data,),
        [],
        symmetric_io_quantization=True,
        a16w8_quantization=True,
    )
    pipeline.run()


class DynamicMean(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean((2, 3), keepdim=True)


@pytest.mark.xfail(
    os.environ.get("TEST_RUNTIME_IS_NOT_OSS") == "1",
    raises=FileNotFoundError,
    reason="infer_shapes from tosa-tools is not available internally",
)
def test_mean_dim_tosa_FP_dyn_shape():
    from torch.export import Dim

    model = DynamicMean().eval()
    example = torch.randn(1, 3, 224, 224)
    dynamic_shapes = (
        {
            2: Dim("height", min=1, max=16) * 16,
            3: Dim("width", min=1, max=16) * 16,
        },
    )
    TosaPipelineFP[input_t](
        model,
        (example,),
        [],
        [],
        dynamic_shapes=dynamic_shapes,
        tosa_version="1.1",
        tosa_extensions=["shape"],
    ).run()

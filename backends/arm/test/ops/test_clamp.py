# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from numbers import Number
from typing import Tuple, Union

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
from executorch.backends.test.harness.stages import ToExecutorch

aten_op = "torch.ops.aten.clamp.default"
exir_op = "executorch_exir_dialects_edge__ops_aten_clamp_default"
exir_op_clone = (
    "executorch_exir_dialects_edge__ops_dim_order_ops__clone_dim_order_default"
)

input_t = Tuple[torch.Tensor]


test_data_suite = {
    # test_name: (test_data, min, max)
    "rank_1": lambda: (torch.rand(10) * 2, -1.0, 1.0),
    "rank_2": lambda: (torch.rand(1, 35), 0.5, 0.8),
    "rank_3": lambda: (torch.ones(1, 10, 10), -1, -1),
    "rank_4": lambda: (torch.rand(1, 10, 10, 1) * 2, -0.1, 2.0),
    "rank_4_mixed_min_max_dtype": lambda: (torch.rand(1, 10, 10, 5) + 10, 8.0, 10),
    "rank_4_no_min": lambda: (torch.rand(1, 10, 10, 1) * 10, None, 5),
    "rank_4_no_max": lambda: (torch.rand(1, 10, 10, 1) - 3, -3.3, None),
}

test_data_suite_bf16 = {
    "rank_2_bf16": lambda: (
        torch.rand(1, 35, dtype=torch.bfloat16),
        0.5,
        0.8,
    ),
    "rank_4_no_max_bf16": lambda: (
        torch.rand(1, 10, 10, 1, dtype=torch.bfloat16) - 3,
        -3.3,
        None,
    ),
}
test_data_suite_fp16 = {
    "rank_2_fp16": lambda: (
        torch.rand(1, 35, dtype=torch.float16),
        0.5,
        0.8,
    ),
    "rank_4_no_max_fp16": lambda: (
        torch.rand(1, 10, 10, 1, dtype=torch.float16) - 3,
        -3.3,
        None,
    ),
}

test_data_suite_int32 = {
    "int32_rank2": lambda: (torch.randint(-50, 50, (2, 3), dtype=torch.int32), -10, 10),
    "int32_rank3_no_min": lambda: (
        torch.randint(-100, 100, (1, 3, 3), dtype=torch.int32),
        None,
        25,
    ),
    "int32_rank3_no_max": lambda: (
        torch.randint(-100, 100, (1, 3, 3), dtype=torch.int32),
        -25,
        None,
    ),
    "int32_rank4_large_range": lambda: (
        torch.randint(-200, 200, (1, 2, 4, 4), dtype=torch.int32),
        torch.iinfo(torch.int32).min,
        torch.iinfo(torch.int32).max,
    ),
}


class Clamp(torch.nn.Module):
    def __init__(
        self,
        clamp_min: Union[torch.Tensor, Number, None],
        clamp_max: Union[torch.Tensor, Number, None],
    ):
        super().__init__()

        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return torch.clamp(x, self.clamp_min, self.clamp_max)


def _expect_identity(pipeline):
    pipeline.change_args(
        "check_count.exir",
        {"torch.ops.higher_order.executorch_call_delegate": 0},
    )
    # An identity graph has no TOSA delegate for the reference-model dispatch.
    pipeline.change_args("to_executorch", ToExecutorch())


def _expect_portable_clone(pipeline):
    _expect_identity(pipeline)
    pipeline.tester.use_portable_ops = True
    pipeline.add_stage_after(
        "to_edge_transform_and_lower",
        pipeline.tester.check,
        [exir_op_clone],
        suffix="portable",
    )


@common.parametrize(
    "test_data", test_data_suite | test_data_suite_bf16 | test_data_suite_fp16
)
def test_clamp_tosa_FP(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)

    pipeline = TosaPipelineFP[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
        tosa_extensions=["bf16"],
    )

    pipeline.run()


@common.parametrize("test_data", test_data_suite)
def test_clamp_tosa_INT(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)

    pipeline = TosaPipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite_int32)
def test_clamp_tosa_INT_int32_inputs(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)

    pipeline = TosaPipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
    )
    pipeline.pop_stage("quantize")
    if test_data is test_data_suite_int32["int32_rank4_large_range"]:
        _expect_identity(pipeline)
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
def test_clamp_tosa_INT_a16w8(test_data):
    """Test clamp operation with int16 I/O quantization for TOSA INT."""
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = TosaPipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
        tosa_extensions=["int16"],
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone300
def test_clamp_u55_INT(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)

    pipeline = EthosU55PipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone300
def test_clamp_u55_INT_16a8w(test_data):
    """Test clamp operation with 16A8W quantization on U55 (16-bit activations,
    8-bit weights)
    """
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = EthosU55PipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
        per_channel_quantization=False,
        a16w8_quantization=True,
        use_to_edge_transform_and_lower=True,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone320
def test_clamp_u85_INT(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)

    pipeline = EthosU85PipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.XfailIfNoCorstone320
def test_clamp_u85_INT_16a8w(test_data):
    """Test clamp operation with 16A8W quantization on U85 (16-bit activations,
    8-bit weights)
    """
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = EthosU85PipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
        per_channel_quantization=False,
        a16w8_quantization=True,
        use_to_edge_transform_and_lower=True,
    )
    pipeline.run()


@common.parametrize(
    "test_data", test_data_suite | test_data_suite_bf16 | test_data_suite_fp16
)
@common.SkipIfNoModelConverter
def test_clamp_vgf_no_quant(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = VgfPipeline[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
        quantize=False,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite)
@common.SkipIfNoModelConverter
def test_clamp_vgf_quant(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = VgfPipeline[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
        quantize=True,
    )
    pipeline.run()


aten_op_tensor = [
    "torch.ops.aten.clamp.Tensor",
]


@common.parametrize("test_data", test_data_suite)
@common.SkipIfNoModelConverter
def test_clamp_vgf_quant_a16w8(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = VgfPipeline[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op,
        quantize=True,
        tosa_extensions=["int16"],
    )
    pipeline.quantizer.set_global(get_symmetric_a16w8_quantization_config())
    pipeline.run()


exir_op_tensor = "executorch_exir_dialects_edge__ops_aten_clamp_Tensor"

test_data_suite_tensor_FP = {
    # test_name: (test_data, min, max)
    "rank_1": lambda: (torch.rand(10) * 2, torch.tensor(-1.0), torch.tensor(1.0)),
    "rank_2": lambda: (torch.rand(1, 35), torch.tensor(0.5), torch.tensor(0.8)),
    "rank_3": lambda: (
        torch.ones(1, 10, 10),
        torch.rand(1, 10, 10) * 0.5,
        torch.rand(1, 10, 10) * -0.5,
    ),
    "rank_4": lambda: (
        torch.rand(1, 10, 10, 1) * 2,
        torch.tensor(-0.1),
        torch.tensor(2.0),
    ),
    "rank_4_no_max": lambda: (
        torch.rand(10, 20, 30, 40) - 3,
        torch.rand(30, 40) - 3.3,
        None,
    ),
    "rank_4_no_min": lambda: (
        torch.rand(10, 20, 30, 40) * 10,
        None,
        torch.rand(10, 20, 30, 40) * 5.0,
    ),
}

test_data_suite_tensor_bf16 = {
    "rank_2_bf16": lambda: (
        torch.rand(1, 35, dtype=torch.bfloat16),
        torch.tensor(0.5, dtype=torch.bfloat16),
        torch.tensor(0.8, dtype=torch.bfloat16),
    ),
    "rank_4_no_max_bf16": lambda: (
        torch.rand(10, 20, 30, 40, dtype=torch.bfloat16) - 3,
        torch.tensor(-0.1, dtype=torch.bfloat16),
        None,
    ),
}
test_data_suite_tensor_fp16 = {
    "rank_2_fp16": lambda: (
        torch.rand(1, 35, dtype=torch.float16),
        torch.tensor(0.5, dtype=torch.float16),
        torch.tensor(0.8, dtype=torch.float16),
    ),
    "rank_4_no_max_fp16": lambda: (
        torch.rand(10, 20, 30, 40, dtype=torch.float16) - 3,
        torch.tensor(-0.1, dtype=torch.float16),
        None,
    ),
}

test_data_suite_tensor_INT32 = {
    "int32_rank2": lambda: (
        torch.randint(-50, 50, (2, 3), dtype=torch.int32),
        torch.tensor(-10),
        torch.tensor(10),
    ),
    "int32_rank3_no_min_broadcast_1_3": lambda: (
        torch.randint(0, 100, (1, 3, 3), dtype=torch.int32) + 10,
        None,
        torch.tensor([[3, 5, 7]], dtype=torch.int32),  # torch.Size([1, 3])
    ),
    "int32_rank3_no_max_broadcast_3_1": lambda: (
        torch.randint(-100, 100, (1, 3, 3), dtype=torch.int32),
        torch.tensor([[3], [5], [7]], dtype=torch.int32),  # torch.Size([3, 1])
        None,
    ),
    "int32_rank4_large_range": lambda: (
        torch.randint(-200, 200, (1, 2, 4, 4), dtype=torch.int32),
        torch.tensor((torch.iinfo(torch.int32).min)),
        torch.tensor((torch.iinfo(torch.int32).max)),
    ),
    "int32_rank4_broadcast_1_2": lambda: (
        torch.ones(1, 2, 4, 4, dtype=torch.int32) * 100,
        torch.randint(-10, 10, (4,), dtype=torch.int32),  # torch.Size([4])
        torch.randint(
            -10,
            10,
            (
                4,
                4,
            ),
            dtype=torch.int32,
        ),  # torch.Size([4, 4])
    ),
    "int32_rank4_broadcast_3_4": lambda: (
        torch.ones(1, 2, 4, 4, dtype=torch.int32) * 100,
        torch.randint(
            -10,
            10,
            (
                1,
                4,
                4,
            ),
            dtype=torch.int32,
        ),  # torch.Size([1, 4, 4])
        torch.randint(
            -10,
            10,
            (
                1,
                1,
                4,
                4,
            ),
            dtype=torch.int32,
        ),  # torch.Size([1, 1, 4, 4])
    ),
}

test_data_suite_tensor_INT64 = {
    "int64_rank_3": lambda: (
        torch.ones(1, 10, 10, dtype=torch.int64),
        torch.tensor(-1),
        torch.tensor(-1),
    ),
    "int64_rank_4": lambda: (
        torch.randint(-100, 100, (1, 3, 3)),
        torch.tensor(-10),
        torch.tensor(20),
    ),
}


@common.parametrize(
    "test_data",
    test_data_suite_tensor_FP
    | test_data_suite_tensor_bf16
    | test_data_suite_tensor_fp16,
)
def test_clamp_tosa_FP_tensor(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)

    pipeline = TosaPipelineFP[input_t](
        model,
        (input_tensor,),
        aten_op_tensor,
        exir_op_tensor,
        tosa_extensions=["bf16"],
    )

    pipeline.run()


@common.parametrize(
    "test_data", test_data_suite_tensor_INT32 | test_data_suite_tensor_INT64
)
def test_clamp_tosa_INT_tensor(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)

    # Check that int64 inputs are cast to int32 in the tfa pipeline
    if any(
        t.dtype == torch.int64
        for t in (input_tensor, min_val, max_val)
        if isinstance(t, torch.Tensor)
    ):
        aten_op = aten_op_tensor + [
            "torch.ops.dim_order_ops._to_dim_order_copy.default"
        ]
    else:
        aten_op = aten_op_tensor

    pipeline = TosaPipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op,
        exir_op_tensor,
    )
    if test_data is test_data_suite_tensor_INT32["int32_rank4_large_range"]:
        _expect_identity(pipeline)
    pipeline.run()


@common.parametrize(
    "test_data", test_data_suite_tensor_INT32 | test_data_suite_tensor_INT64
)
def test_clamp_tosa_INT_a16w8_tensor(test_data):
    """Test clamp operation with int16 I/O quantization for TOSA INT."""
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = TosaPipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op_tensor,
        exir_op_tensor,
        tosa_extensions=["int16"],
    )
    if test_data is test_data_suite_tensor_INT32["int32_rank4_large_range"]:
        _expect_identity(pipeline)
    pipeline.run()


@common.parametrize("test_data", test_data_suite_tensor_INT32)
@common.XfailIfNoCorstone300
def test_clamp_u55_INT_tensor(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)

    pipeline = EthosU55PipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op_tensor,
        exir_op_tensor,
    )
    if min_val is None or max_val is None:
        pipeline.expect_portable_ops([exir_op_tensor], n_expected_delegates=0)
    elif test_data is test_data_suite_tensor_INT32["int32_rank4_large_range"]:
        _expect_portable_clone(pipeline)
    pipeline.run()


@common.parametrize("test_data", test_data_suite_tensor_INT32)
@common.XfailIfNoCorstone300
def test_clamp_u55_INT_16a8w_tensor(test_data):
    """Test clamp operation with 16A8W quantization on U55 (16-bit activations,
    8-bit weights)
    """
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = EthosU55PipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op_tensor,
        exir_op_tensor,
        per_channel_quantization=False,
        a16w8_quantization=True,
        use_to_edge_transform_and_lower=True,
    )
    if min_val is None or max_val is None:
        pipeline.expect_portable_ops([exir_op_tensor], n_expected_delegates=0)
    elif test_data is test_data_suite_tensor_INT32["int32_rank4_large_range"]:
        _expect_portable_clone(pipeline)
    pipeline.run()


@common.parametrize("a16w8_quantization", {"int8": False, "int16": True})
@common.XfailIfNoCorstone300
def test_clamp_u55_INT_tensor_extrema(a16w8_quantization: bool):
    input_tensor = torch.tensor(
        [
            torch.iinfo(torch.int32).min,
            -32769,
            -32768,
            -11,
            -10,
            0,
            10,
            11,
            32767,
            32768,
            torch.iinfo(torch.int32).max,
        ],
        dtype=torch.int32,
    )
    model = Clamp(
        torch.tensor(-10, dtype=torch.int32), torch.tensor(10, dtype=torch.int32)
    )
    pipeline = EthosU55PipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op_tensor,
        exir_op_tensor,
        per_channel_quantization=False,
        a16w8_quantization=a16w8_quantization,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_suite_tensor_INT32)
@common.XfailIfNoCorstone320
def test_clamp_u85_INT_tensor(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)

    pipeline = EthosU85PipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op_tensor,
        exir_op_tensor,
    )
    if test_data is test_data_suite_tensor_INT32["int32_rank4_large_range"]:
        _expect_portable_clone(pipeline)
    pipeline.run()


@common.parametrize("test_data", test_data_suite_tensor_INT32)
@common.XfailIfNoCorstone320
def test_clamp_u85_INT_16a8w_tensor(test_data):
    """Test clamp operation with 16A8W quantization on U85 (16-bit activations,
    8-bit weights)
    """
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = EthosU85PipelineINT[input_t](
        model,
        (input_tensor,),
        aten_op_tensor,
        exir_op_tensor,
        per_channel_quantization=False,
        a16w8_quantization=True,
        use_to_edge_transform_and_lower=True,
    )
    if test_data is test_data_suite_tensor_INT32["int32_rank4_large_range"]:
        _expect_portable_clone(pipeline)
    pipeline.run()


@common.parametrize(
    "test_data",
    test_data_suite_tensor_FP
    | test_data_suite_tensor_bf16
    | test_data_suite_tensor_fp16,
)
@common.SkipIfNoModelConverter
def test_clamp_vgf_no_quant_tensor(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = VgfPipeline[input_t](
        model,
        (input_tensor,),
        aten_op_tensor,
        exir_op_tensor,
        quantize=False,
    )
    pipeline.run()


@common.parametrize(
    "test_data", test_data_suite_tensor_INT32 | test_data_suite_tensor_INT64
)
@common.SkipIfNoModelConverter
def test_clamp_vgf_quant_tensor(test_data):
    input_tensor, min_val, max_val = test_data()
    model = Clamp(min_val, max_val)
    pipeline = VgfPipeline[input_t](
        model,
        (input_tensor,),
        aten_op_tensor,
        exir_op_tensor,
        quantize=True,
    )
    if test_data is test_data_suite_tensor_INT32["int32_rank4_large_range"]:
        _expect_identity(pipeline)
    pipeline.run()

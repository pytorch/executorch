# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from collections import Counter
from typing import List, Tuple, Union

import torch
import torch.nn.functional as F
from executorch.backends.arm.quantizer.arm_quantizer import (
    get_symmetric_a16w8_quantization_config,
    get_symmetric_a8w4_quantization_config,
)
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.test_pipeline import (
    EthosU55PipelineINT,
    EthosU85PipelineINT,
    OpNotSupportedPipeline,
    TosaPipelineFP,
    TosaPipelineINT,
    VgfPipeline,
    VgfPipelineFP8,
)
from executorch.backends.arm.tosa.mapping import map_dtype
from tosa_tools import tosa_serializer as ts

aten_op = "torch.ops.aten.conv2d.default"
exir_op = "executorch_exir_dialects_edge__ops_aten_convolution_default"


class Conv2d(torch.nn.Module):
    """Creates one or many chained 2D-convolutions.

    For multiple convolutions, the respective parameters are provided as lists.

    """

    def __init__(
        self,
        height=8,
        width=8,
        nbr_conv=1,  # Number of chained convs
        in_channels: Union[List, int, None] = None,
        out_channels: Union[List, int, None] = None,
        kernel_size: Union[List, Tuple, None] = None,
        stride: Union[List, Tuple, int, None] = None,
        padding: Union[List, Tuple, int, None] = None,
        dilation: Union[List, Tuple, int, None] = None,
        groups: Union[List, int, None] = None,
        bias: Union[List, bool, None] = None,
        padding_mode: Union[List, str, None] = None,
        batches=1,
        dtype=torch.float,
    ):
        super().__init__()
        self.nbr_convs = nbr_conv
        self.groups = groups

        # Handle default values
        in_channels = [2] * nbr_conv if in_channels is None else in_channels
        out_channels = [1 * nbr_conv] if out_channels is None else out_channels
        kernel_size = [(3, 3)] * nbr_conv if kernel_size is None else kernel_size
        stride = [(2, 2)] * nbr_conv if stride is None else stride
        padding = [(1, 1)] * nbr_conv if padding is None else padding
        dilation = [(1, 1)] * nbr_conv if dilation is None else dilation
        groups = [1] * nbr_conv if groups is None else groups
        bias = [True] * nbr_conv if bias is None else bias
        padding_mode = ["zeros"] * nbr_conv if padding_mode is None else padding_mode

        # This allows the input parameters to be either a single value or a list
        # as type hint implies
        if not isinstance(in_channels, List):
            in_channels = [in_channels]
        if not isinstance(out_channels, List):
            out_channels = [out_channels]
        if not isinstance(kernel_size, List):
            kernel_size = [kernel_size]
        if not isinstance(stride, List):
            stride = [stride]
        if not isinstance(padding, List):
            padding = [padding]
        if not isinstance(dilation, List):
            dilation = [dilation]
        if not isinstance(groups, List):
            groups = [groups]
        if not isinstance(bias, List):
            bias = [bias]
        if not isinstance(padding_mode, List):
            padding_mode = [padding_mode]

        self.batches = batches
        self.in_channels = in_channels
        self.height = height
        self.width = width
        self.dtype = dtype

        # Build chain of convs
        for i in range(self.nbr_convs):
            setattr(
                self,
                f"conv_{i}",
                torch.nn.Conv2d(
                    in_channels=in_channels[i],
                    out_channels=out_channels[i],
                    kernel_size=kernel_size[i],
                    stride=stride[i],
                    padding=padding[i],
                    dilation=dilation[i],
                    groups=groups[i],
                    bias=bias[i],
                    padding_mode=padding_mode[i],
                ).to(dtype),
            )

    def get_inputs(self):
        return (
            torch.randn(self.batches, self.in_channels[0], self.height, self.width).to(
                self.dtype
            ),
        )

    def forward(self, x):
        for i in range(self.nbr_convs):
            conv = getattr(self, f"conv_{i}")
            x = conv(x)
        return x


def conv2d_2x2_3x2x14x14_nobias():
    return Conv2d(
        in_channels=2,
        out_channels=3,
        kernel_size=(2, 2),
        stride=1,
        bias=False,
        padding=3,
        width=14,
        height=14,
        batches=2,
        padding_mode="circular",
    )


def conv2d_3x3_1x3x12x12_st1_pd3_reflect():
    return Conv2d(
        in_channels=3,
        out_channels=4,
        kernel_size=(3, 3),
        stride=1,
        padding=3,
        width=12,
        height=12,
        batches=1,
        padding_mode="reflect",
    )


def conv2d_3x3_1x3x12x12_st1_pd3_replicate():
    return Conv2d(
        in_channels=3,
        out_channels=4,
        kernel_size=(3, 3),
        stride=1,
        padding=3,
        width=12,
        height=12,
        batches=1,
        padding_mode="replicate",
    )


def conv2d_3x3_1x3x24x24_st1():
    return Conv2d(
        in_channels=3,
        out_channels=10,
        kernel_size=(3, 3),
        stride=1,
        padding=0,
        width=24,
        height=24,
        batches=1,
    )


def conv2d_3x3_1x3x12x12_st2_pd1():
    return Conv2d(
        in_channels=3,
        out_channels=4,
        kernel_size=(3, 3),
        stride=2,
        padding=1,
        width=12,
        height=12,
        batches=1,
    )


def conv2d_1x1_1x2x16x16_st1():
    return Conv2d(
        in_channels=2,
        out_channels=1,
        kernel_size=(1, 1),
        stride=1,
        padding=0,
        width=16,
        height=16,
        batches=1,
    )


def conv2d_2x2_2x1x14x13_st2():
    return Conv2d(
        in_channels=2,
        out_channels=1,
        kernel_size=(2, 2),
        stride=2,
        padding=0,
        width=14,
        height=13,
        batches=1,
    )


def conv2d_5x5_3x2x24x24_st1():
    return Conv2d(
        in_channels=2,
        out_channels=3,
        kernel_size=(5, 5),
        stride=1,
        padding=0,
        width=24,
        height=24,
        batches=2,
    )


def conv2d_3x3_1x3x28x28_st2_pd1():
    return Conv2d(
        in_channels=3,
        out_channels=16,
        kernel_size=(3, 3),
        stride=2,
        padding=1,
        width=28,
        height=28,
        batches=1,
    )


def conv2d_5x5_1x3x14x15_st3_pd1():
    return Conv2d(
        in_channels=3,
        out_channels=16,
        kernel_size=(5, 5),
        stride=3,
        padding=1,
        width=14,
        height=15,
        batches=1,
    )


def conv2d_7x7_1x3x16x16_st2_pd1_dl2():
    return Conv2d(
        in_channels=3,
        out_channels=3,
        kernel_size=(7, 7),
        stride=2,
        padding=1,
        dilation=2,
        width=16,
        height=16,
        batches=1,
    )


def conv2d_7x7_1x3x15x15_st1_pd0_dl1():
    return Conv2d(
        in_channels=3,
        out_channels=3,
        kernel_size=(7, 7),
        stride=1,
        padding=0,
        dilation=1,
        width=15,
        height=15,
        batches=1,
    )


def conv2d_5x5_1x3x14x14_st5_pd0_dl1():
    return Conv2d(
        in_channels=3,
        out_channels=3,
        kernel_size=(5, 5),
        stride=5,
        padding=0,
        dilation=1,
        width=14,
        height=14,
        batches=1,
    )


def conv2d_5x5_1x3x9x9_st5_pd0_dl1():
    return Conv2d(
        in_channels=3,
        out_channels=3,
        kernel_size=(5, 5),
        stride=5,
        padding=0,
        dilation=1,
        width=9,
        height=9,
        batches=1,
    )


def conv2d_3x3_1x3x8x9_st3_pd0_dl1():
    return Conv2d(
        in_channels=3,
        out_channels=3,
        kernel_size=(3, 3),
        stride=3,
        padding=0,
        dilation=1,
        width=8,
        height=9,
        batches=1,
    )


def conv2d_3x3_1x3x9x8_st3_pd0_dl1():
    return Conv2d(
        in_channels=3,
        out_channels=3,
        kernel_size=(3, 3),
        stride=3,
        padding=0,
        dilation=1,
        width=9,
        height=8,
        batches=1,
    )


def conv2d_3x4_1x3x7x7_st3_pd0_dl1():
    return Conv2d(
        in_channels=3,
        out_channels=3,
        kernel_size=(3, 4),
        stride=3,
        padding=0,
        dilation=1,
        width=7,
        height=7,
        batches=1,
    )


def conv2d_4x3_1x3x7x7_st3_pd0_dl1():
    return Conv2d(
        in_channels=3,
        out_channels=3,
        kernel_size=(4, 3),
        stride=3,
        padding=0,
        dilation=1,
        width=7,
        height=7,
        batches=1,
    )


def two_conv2d_nobias():
    return Conv2d(
        nbr_conv=2,
        width=32,
        height=32,
        in_channels=[3, 10],
        out_channels=[10, 15],
        kernel_size=[(5, 5), (5, 5)],
        stride=[1, 1],
        padding=[0, 0],
        bias=[False, False],
        batches=1,
    )


def two_conv2d():
    return Conv2d(
        nbr_conv=2,
        width=32,
        height=32,
        in_channels=[3, 10],
        out_channels=[10, 15],
        kernel_size=[(5, 5), (5, 5)],
        stride=[1, 1],
        padding=[0, 0],
        bias=[True, True],
        batches=1,
    )


def conv2d_groups():
    return Conv2d(
        in_channels=12,
        out_channels=9,
        kernel_size=(3, 3),
        stride=1,
        padding=0,
        dilation=1,
        width=7,
        height=7,
        batches=1,
        groups=3,
        bias=False,
    )


def conv2d_groups_bias():
    return Conv2d(
        in_channels=15,
        out_channels=5,
        kernel_size=(3, 3),
        stride=1,
        padding=0,
        dilation=1,
        width=7,
        height=7,
        batches=1,
        groups=5,
        bias=True,
    )


def conv2d_bf16_3x3():
    return Conv2d(
        height=12,
        width=12,
        in_channels=3,
        out_channels=4,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        bias=True,
        dtype=torch.bfloat16,
    )


def conv2d_bf16_1x1():
    return Conv2d(
        height=8,
        width=8,
        in_channels=2,
        out_channels=2,
        kernel_size=(1, 1),
        stride=(2, 1),
        padding=(0, 3),
        bias=False,
        dtype=torch.bfloat16,
    )


def conv2d_fp16_3x3():
    return Conv2d(
        height=12,
        width=12,
        in_channels=3,
        out_channels=4,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        bias=True,
        dtype=torch.float16,
    )


def conv2d_fp16_1x1():
    return Conv2d(
        height=8,
        width=8,
        in_channels=2,
        out_channels=2,
        kernel_size=(1, 1),
        stride=(2, 1),
        padding=(0, 3),
        bias=False,
        dtype=torch.float16,
    )


# Shenanigan to get a nicer output when test fails. With unittest it looks like:
# FAIL: test_convolution_2d_tosa_INT_2_3x3_1x3x12x12_st2_pd1
test_data_FP = {
    "2x2_3x2x14x14_nobias_circular": conv2d_2x2_3x2x14x14_nobias,
    "3x3_1x3x12x12_st1_pd3_reflect": conv2d_3x3_1x3x12x12_st1_pd3_reflect,
    "3x3_1x3x12x12_st1_pd3_replicate": conv2d_3x3_1x3x12x12_st1_pd3_replicate,
    "3x3_1x3x24x24_st1": conv2d_3x3_1x3x24x24_st1,
    "3x3_1x3x12x12_st2_pd1": conv2d_3x3_1x3x12x12_st2_pd1,
    "1x1_1x2x16x16_st1": conv2d_1x1_1x2x16x16_st1,
    "2x2_2x1x14x13_st2_needs_adjust_pass": conv2d_2x2_2x1x14x13_st2,
    "5x5_1x3x14x15_st3_pd1_needs_adjust_pass": conv2d_5x5_1x3x14x15_st3_pd1,
    "7x7_1x3x16x16_st2_pd1_dl2_needs_adjust_pass": conv2d_7x7_1x3x16x16_st2_pd1_dl2,
    "7x7_1x3x15x15_st1_pd0_dl1_needs_adjust_pass": conv2d_7x7_1x3x15x15_st1_pd0_dl1,
    "5x5_1x3x14x14_st5_pd0_dl1_needs_adjust_pass": conv2d_5x5_1x3x14x14_st5_pd0_dl1,
    "5x5_1x3x9x9_st5_pd0_dl1_needs_adjust_pass": conv2d_5x5_1x3x9x9_st5_pd0_dl1,
    "3x3_1x3x9x8_st3_pd0_dl1_needs_adjust_pass": conv2d_3x3_1x3x9x8_st3_pd0_dl1,
    "3x3_1x3x8x9_st3_pd0_dl1_needs_adjust_pass": conv2d_3x3_1x3x8x9_st3_pd0_dl1,
    "3x4_1x3x7x7_st3_pd0_dl1_needs_adjust_pass": conv2d_3x4_1x3x7x7_st3_pd0_dl1,
    "4x3_1x3x7x7_st3_pd0_dl1_needs_adjust_pass": conv2d_4x3_1x3x7x7_st3_pd0_dl1,
    "5x5_3x2x24x24_st1": conv2d_5x5_3x2x24x24_st1,
    "3x3_1x3x28x28_st2_pd1": conv2d_3x3_1x3x28x28_st2_pd1,
    "two_conv2d_nobias": two_conv2d_nobias,
    "two_conv2d": two_conv2d,
    "groups": conv2d_groups,
    "groups_bias": conv2d_groups_bias,
}

test_data_FP_bf16 = {
    "bf16_3x3": conv2d_bf16_3x3,
    "bf16_1x1": conv2d_bf16_1x1,
}
test_data_FP_fp16 = {
    "fp16_3x3": conv2d_fp16_3x3,
    "fp16_1x1": conv2d_fp16_1x1,
}
test_data_FP_fp8_no_comparing = {
    "fp8e4m3": lambda: (
        Conv2d(
            height=8,
            width=8,
            in_channels=2,
            out_channels=2,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=True,
            dtype=torch.float8_e4m3fn,
        ),
        "fp8e4m3",
    ),
    "fp8e5m2": lambda: (
        Conv2d(
            height=8,
            width=8,
            in_channels=2,
            out_channels=2,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=True,
            dtype=torch.float8_e5m2,
        ),
        "fp8e5m2",
    ),
}
# Generate a new test set paired with per_channel_quant=True/False.
test_data_INT = {
    f"{k},per_channel_quant={q}": (lambda v=v, q=q: (v(), q))
    for (k, v) in test_data_FP.items()
    for q in [True, False]
}

input_t = Tuple[torch.Tensor]


def _get_dtype_count(model: torch.nn.Module):
    # Set nbr_conv to be the amount of groups set if necessary.
    nbr_convs: int = model.nbr_convs if model.groups is None else model.groups  # noqa
    return {
        # Each convolution has a distinct weight and shares the symmetric zero point.
        "CONST": {"INT4": nbr_convs + 1},
        "CONV2D": {"INT32": nbr_convs},
        "RESCALE": {"INT8": nbr_convs},
    }


@common.parametrize(
    "test_data",
    test_data_INT,
)
@common.SkipIfNoModelConverter
def test_convolution_2d_vgf_quant_a8w4(test_data):
    model, per_channel_quantization = test_data()
    pipeline = VgfPipeline[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
    )
    pipeline.quantizer.set_global(
        get_symmetric_a8w4_quantization_config(is_per_channel=per_channel_quantization)
    )
    pipeline.run()


@common.parametrize("test_data", test_data_FP | test_data_FP_bf16 | test_data_FP_fp16)
def test_convolution_2d_tosa_FP(test_data):
    model = test_data()
    match model.dtype:
        case torch.bfloat16:
            atol = 2e-2
            rtol = 2e-2
        case _:
            atol = 3e-3
            rtol = 3e-3
    pipeline = TosaPipelineFP[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        tosa_extensions=["bf16"],
        atol=atol,
        rtol=rtol,
    )
    pipeline.run()


def _run_conv_precision(
    pipeline, inputs, op=ts.Op.CONV2D, output=ts.DType.FP32, acc=ts.DType.FP32
):
    def check_precision():
        module = pipeline.tester.get_artifact().exported_program().graph_module
        graph = ts.TosaSerializer()
        assert graph.deserializeFlatbuffer(module.lowered_module_0.processed_bytes)
        block = graph.regions[0].basicBlocks[0]
        convs = [conv for conv in block.operators if conv.op == op]
        actual = Counter()
        for conv in convs:
            assert conv.attributes.acc_type == acc
            names = conv.inputs[:3] + conv.outputs
            actual[tuple(block.getTensorByName(name).dtype for name in names)] += 1
        assert actual == Counter((dtype, dtype, output, output) for dtype in inputs)

    pipeline.add_stage_after("to_edge_transform_and_lower", check_precision)
    pipeline.run()


@common.parametrize("test_data", test_data_FP_fp8_no_comparing)
@common.parametrize("version", {"v1_0": "1.0", "v1_1": "1.1"})
def test_convolution_2d_tosa_FP_fp8(test_data, version):
    model, tosa_extension = test_data()
    pipeline = TosaPipelineFP[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        compare_tosa_ref_model_outputs=False,
        tosa_extensions=[tosa_extension],
        tosa_version=version,
    )
    pipeline.count_tosa_ops({"CONV2D": 1, "CAST": 1})
    expected = ts.DType.FP16 if version == "1.0" else ts.DType.FP32
    _run_conv_precision(
        pipeline, [map_dtype(model.dtype)], output=expected, acc=expected
    )


@common.parametrize(
    "dtype", {"fp8": torch.float8_e4m3fn, "fp16": torch.float16, "bf16": torch.bfloat16}
)
@common.parametrize(
    "case",
    {
        "conv1d": (F.conv1d, 1, 2, 1, 1, ts.Op.CONV2D),
        "conv2d": (F.conv2d, 2, 2, 1, 1, ts.Op.CONV2D),
        "cropped": (F.conv2d, 2, 2, 1, 2, ts.Op.CONV2D),
        "grouped": (F.conv2d, 2, 4, 2, 1, ts.Op.CONV2D),
        "depthwise": (F.conv2d, 2, 2, 2, 1, ts.Op.DEPTHWISE_CONV2D),
        "conv3d": (F.conv3d, 3, 2, 1, 1, ts.Op.CONV3D),
        "transpose": (F.conv_transpose2d, 2, 2, 1, 1, ts.Op.TRANSPOSE_CONV2D),
    },
)
def test_widened_conv_tosa_FP(dtype, case):
    conv, dims, channels, groups, stride, op = case
    transpose = op == ts.Op.TRANSPOSE_CONV2D

    class Conv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # A dot product of one exposes bias rounding to FP16.
            weight = torch.zeros(2, channels // groups, *([1] * dims))
            weight[:, 0] = 1
            if transpose:
                weight = weight.transpose(0, 1).contiguous()
            self.register_buffer("weight", weight.to(dtype))
            self.register_buffer("bias", torch.full((2,), -1.0001))

        def forward(self, x):
            return conv(
                x.float(), self.weight.float(), self.bias, stride=stride, groups=groups
            )

    # Distinct channels and pixels expose incorrect group or crop offsets.
    x = torch.arange(1, channels * 2**dims + 1, dtype=torch.float32)
    pipeline = TosaPipelineFP[input_t](
        Conv(),
        (x.reshape(1, channels, *([2] * dims)).to(dtype),),
        (
            "torch.ops.aten.conv_transpose2d.input"
            if transpose
            else f"torch.ops.aten.conv{dims}d.default"
        ),
        exir_op,
        tosa_version="1.1",
        tosa_extensions=["fp8e4m3", "bf16"],
        atol=1e-7,
        rtol=0,
    )
    keep_cast = op == ts.Op.DEPTHWISE_CONV2D and dtype in (
        torch.float16,
        torch.bfloat16,
    )
    count = groups if op == ts.Op.CONV2D else 1
    pipeline.count_tosa_ops({"CAST": int(keep_cast)})
    _run_conv_precision(
        pipeline, [ts.DType.FP32 if keep_cast else map_dtype(dtype)] * count, op
    )


@common.parametrize(
    "case",
    {
        "fp8_weight_to_fp16": (
            torch.float16,
            torch.float8_e4m3fn,
            False,
            "1.1",
            ts.DType.FP16,
        ),
        "native_fp16": (torch.float16, torch.float16, False, "1.1", ts.DType.FP16),
        "mixed": (torch.float16, torch.bfloat16, True, "1.1", ts.DType.FP32),
        "tosa_1_0": (torch.float16, torch.float16, True, "1.0", ts.DType.FP32),
    },
)
def test_conv2d_preserve_precision_tosa_FP(case):
    activation, weight, widen, version, expected = case

    class Conv(torch.nn.Conv2d):
        def forward(self, x):
            if widen:
                return F.conv2d(x.float(), self.weight.float())
            return F.conv2d(x, self.weight.to(x.dtype))

    pipeline = TosaPipelineFP[input_t](
        Conv(2, 2, 1, bias=False).to(weight),
        (torch.ones(1, 2, 2, 2, dtype=activation),),
        aten_op,
        exir_op,
        tosa_version=version,
        tosa_extensions=["bf16", "fp8e4m3"],
    )
    if not widen:
        pipeline.count_tosa_ops({"CAST": 0})
    _run_conv_precision(pipeline, [expected], output=expected)


@common.parametrize(
    "case",
    {
        "e4m3": (torch.float8_e4m3fn, "fp8e4m3", "1.1", 1.0),
        "e5m2": (torch.float8_e5m2, "fp8e5m2", "1.1", 1.0),
        "tosa_1_0": (torch.float8_e4m3fn, "fp8e4m3", "1.0", 1.0),
        "infinite": (torch.float8_e5m2, "fp8e5m2", "1.1", float("inf")),
    },
)
def test_widened_fp8_conv2d_accumulation_tosa_FP(case):
    dtype, extension, version, first_weight = case

    class Conv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            weight = torch.tensor([first_weight, 1 / 64]).reshape(1, 2, 1, 1)
            self.register_buffer("weight", weight.to(dtype))

        def forward(self, x):
            return F.conv2d(x.float(), self.weight.float())

    # FP16 rounds 1 + 2**-12 to one, even with no bias.
    x = torch.tensor([1.0, 1 / 64]).reshape(1, 2, 1, 1).to(dtype)
    pipeline = TosaPipelineFP[input_t](
        Conv(),
        (x,),
        aten_op,
        exir_op,
        tosa_version=version,
        tosa_extensions=[extension],
        atol=0,
        rtol=0,
    )
    fold = version == "1.1" and first_weight == 1.0
    pipeline.count_tosa_ops({"CAST": int(not fold)})
    _run_conv_precision(pipeline, [map_dtype(dtype) if fold else ts.DType.FP32])


@common.parametrize("dtype", {"fp8": torch.float8_e4m3fn, "fp16": torch.float16})
@common.parametrize("scale", {"exact": 2.0, "inexact": 1.0001})
def test_widened_conv_preserves_output_scale_tosa_FP(dtype, scale):
    class Conv(torch.nn.Conv2d):
        def forward(self, x):
            return F.conv2d(x.float(), self.weight.float()) * scale

    model = Conv(2, 2, 1, bias=False)
    torch.nn.init.ones_(model.weight)
    pipeline = TosaPipelineFP[input_t](
        model.to(dtype),
        (torch.ones(1, 2, 2, 2, dtype=dtype),),
        aten_op,
        exir_op,
        tosa_version="1.1",
        tosa_extensions=["fp8e4m3"],
        atol=0,
        rtol=0,
    )
    pipeline.count_tosa_ops({"MUL": 1, "CAST": 0})
    _run_conv_precision(pipeline, [map_dtype(dtype)])


def test_widened_conv_shared_weight_tosa_FP():
    class Conv(torch.nn.Conv2d):
        def forward(self, x, y):
            weight = self.weight.float()
            return F.conv2d(x.float(), weight), F.conv2d(y, weight) + weight.sum()

    x = torch.randn(1, 4, 8, 8)
    pipeline = TosaPipelineFP[Tuple[torch.Tensor, torch.Tensor]](
        Conv(4, 8, 3, bias=False).to(torch.float8_e4m3fn),
        (x.to(torch.float8_e4m3fn), x),
        aten_op,
        exir_op,
        tosa_version="1.1",
        tosa_extensions=["fp8e4m3"],
    )
    pipeline.count_tosa_ops({"CAST": 0})
    _run_conv_precision(pipeline, [ts.DType.FP8E4M3, ts.DType.FP32])


@common.parametrize("weight_first", {"weight_first": True, "activation_first": False})
@common.parametrize("dtype", {"fp8": torch.float8_e4m3fn, "fp16": torch.float16})
def test_widened_constant_conv_tosa_FP(weight_first, dtype):
    class Conv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("x", torch.ones(1, 2, 4, 4, dtype=dtype))
            self.register_buffer("weight", torch.ones(2, 2, 1, 1, dtype=dtype))

        def forward(self, residual):
            if weight_first:
                w, x = self.weight.float(), self.x.float()
            else:
                x, w = self.x.float(), self.weight.float()
            return F.conv2d(x, w) + residual

    pipeline = TosaPipelineFP[input_t](
        Conv(),
        (torch.randn(1, 2, 4, 4),),
        aten_op,
        exir_op,
        tosa_version="1.1",
        tosa_extensions=["fp8e4m3"],
    )
    pipeline.count_tosa_ops({"CONV2D": 0, "CAST": 0, "ADD": 1})
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
def test_convolution_2d_tosa_INT(test_data):
    model, per_channel_quantization = test_data()
    pipeline = TosaPipelineINT[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        per_channel_quantization=per_channel_quantization,
        qtol=1,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
def test_convolution_2d_tosa_INT_a8w4(test_data):
    model, per_channel_quantization = test_data()
    pipeline = TosaPipelineINT[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        tosa_extensions=["int4"],
        frobenius_threshold=0.45,
    )
    pipeline.quantizer.set_global(
        get_symmetric_a8w4_quantization_config(is_per_channel=per_channel_quantization)
    )
    pipeline.add_stage_after(
        "to_edge_transform_and_lower",
        pipeline.tester.check_dtype_count,
        _get_dtype_count(model),
    )
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
@common.XfailIfNoCorstone300
def test_convolution_2d_u55_INT(test_data):
    model, per_channel_quantization = test_data()
    pipeline = EthosU55PipelineINT[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        per_channel_quantization=per_channel_quantization,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
@common.XfailIfNoCorstone300
def test_convolution_2d_u55_INT_a8w4(test_data):
    model, per_channel_quantization = test_data()
    pipeline = EthosU55PipelineINT[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
    )
    pipeline.quantizer.set_global(
        get_symmetric_a8w4_quantization_config(is_per_channel=per_channel_quantization)
    )
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
@common.XfailIfNoCorstone320
def test_convolution_u85_INT(test_data):
    model, per_channel_quantization = test_data()
    pipeline = EthosU85PipelineINT[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        per_channel_quantization=per_channel_quantization,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
@common.XfailIfNoCorstone320
def test_convolution_2d_u85_INT_a8w4(test_data):
    model, per_channel_quantization = test_data()
    pipeline = EthosU85PipelineINT[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
    )
    pipeline.quantizer.set_global(
        get_symmetric_a8w4_quantization_config(is_per_channel=per_channel_quantization)
    )
    pipeline.run()


@common.parametrize("test_data", test_data_FP_fp8_no_comparing)
@common.SkipIfNoModelConverter
def test_convolution_2d_vgf_no_quant_fp8(test_data):
    model, _ = test_data()
    pipeline = VgfPipelineFP8[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        expect_missing_reference=True,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_FP | test_data_FP_bf16 | test_data_FP_fp16)
@common.SkipIfNoModelConverter
def test_convolution_2d_vgf_no_quant(test_data):
    model = test_data()
    match model.dtype:
        case torch.bfloat16:
            atol = 2e-2
            rtol = 2e-2
        case _:
            atol = 3e-3
            rtol = 3e-3
    pipeline = VgfPipeline[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        quantize=False,
        atol=atol,
        rtol=rtol,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
@common.SkipIfNoModelConverter
def test_convolution_2d_vgf_quant(test_data):
    model, per_channel_quantization = test_data()
    pipeline = VgfPipeline[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        per_channel_quantization=per_channel_quantization,
        quantize=True,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
@common.SkipIfNoModelConverter
def test_convolution_2d_vgf_quant_a16w8(test_data):
    model, per_channel_quantization = test_data()
    pipeline = VgfPipeline[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        per_channel_quantization=per_channel_quantization,
        quantize=True,
        tosa_extensions=["int16"],
    )
    pipeline.quantizer.set_global(
        get_symmetric_a16w8_quantization_config(is_per_channel=per_channel_quantization)
    )
    pipeline.run()


reject_suite = {
    "large_stride": lambda: Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=(2, 4),
        stride=(2, 4),
        padding=1,
        width=10,
        height=14,
        batches=1,
    ),
    "large_kernel_height": lambda: Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=(2, 65),
        stride=(1, 1),
        padding=0,
        width=70,
        height=70,
        batches=1,
    ),
    "large_kernel": lambda: Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=(70, 60),
        stride=(1,),
        padding=0,
        width=80,
        height=80,
        batches=1,
    ),
}


@common.parametrize("module", reject_suite)
def test_convolution_2d_u55_INT_not_delegated(module: Conv2d):
    OpNotSupportedPipeline(
        module(),
        module().get_inputs(),
        {"executorch_exir_dialects_edge__ops_aten_convolution_default": 1},
        quantize=True,
        u55_subset=True,
    ).run()


@common.parametrize("test_data", test_data_INT)
def test_convolution_2d_tosa_INT_a16w8(test_data: input_t):
    """Test conv2d with 16A8W quantization for TOSA INT."""
    model, per_channel_quantization = test_data()
    pipeline = TosaPipelineINT[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        tosa_extensions=["int16"],
        per_channel_quantization=per_channel_quantization,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
@common.XfailIfNoCorstone300
def test_convolution_2d_u55_INT_a16w8(test_data: input_t):
    """Test conv2d with 16A8W quantization on U55 (16-bit activations, 8-bit
    weights)
    """
    model, per_channel_quantization = test_data()
    pipeline = EthosU55PipelineINT[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        a16w8_quantization=True,
        use_to_edge_transform_and_lower=True,
        per_channel_quantization=per_channel_quantization,
    )
    pipeline.run()


@common.parametrize("test_data", test_data_INT)
@common.XfailIfNoCorstone320
def test_convolution_2d_u85_INT_a16w8(test_data: input_t):
    """Test conv2d with 16A8W quantization on U85 (16-bit activations, 8-bit
    weights)
    """
    model, per_channel_quantization = test_data()
    pipeline = EthosU85PipelineINT[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        a16w8_quantization=True,
        use_to_edge_transform_and_lower=True,
        per_channel_quantization=per_channel_quantization,
    )
    pipeline.run()


def test_convolution_2d_tosa_FP_shape():
    from torch.export import Dim

    model = Conv2d(
        in_channels=3,
        out_channels=5,
        kernel_size=(3, 3),
        stride=1,
        padding=0,
        width=14,
        height=15,
        batches=1,
    )
    pipeline = TosaPipelineFP[input_t](
        model,
        model.get_inputs(),
        aten_op,
        exir_op,
        dynamic_shapes=(
            {
                2: Dim("height", min=4, max=16),
                3: Dim("width", min=4, max=16),
            },
        ),
        tosa_version="1.1",
        tosa_extensions=["shape"],
    )
    pipeline.run()


@common.parametrize(
    "per_channel_quantization", {"per_channel": True, "per_tensor": False}
)
def test_convolution_2d_tosa_INT_dynamic_shapes(per_channel_quantization):
    model = Conv2d(
        in_channels=3,
        out_channels=5,
        kernel_size=3,
        stride=2,
        padding=1,
    )
    pipeline = TosaPipelineINT[input_t](
        model,
        (torch.rand(1, 3, 8, 10),),
        aten_op,
        exir_op,
        per_channel_quantization=per_channel_quantization,
        dynamic_shapes=(
            {
                2: torch.export.Dim("height", min=4, max=16),
                3: torch.export.Dim("width", min=4, max=16),
            },
        ),
        tosa_version="1.1",
        tosa_extensions=["shape"],
    )
    pipeline.change_args(
        "run_method_and_compare_outputs",
        inputs=(torch.rand(1, 3, 9, 11),),
        qtol=1,
    )
    pipeline.run()

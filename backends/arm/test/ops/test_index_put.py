# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.arm._passes import InsertInt32CastsAfterInt64PlaceholdersPass

from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.test_pipeline import (
    EthosU85PipelineINT,
    OpNotSupportedPipeline,
    TosaPipelineFP,
    TosaPipelineINT,
    VgfPipeline,
)

test_data_suite_fp = {
    "rank3_accumulate": (
        lambda: (
            torch.rand((5, 9, 3), dtype=torch.float32),
            (
                torch.tensor([0, 3], dtype=torch.int64),
                torch.tensor([3, 1], dtype=torch.int64),
            ),
            torch.randint(-5, 5, (2, 3), dtype=torch.float32),
            True,
        ),
        1,  # used for u55 tests to config n_expected_delgates, only 1 when accumulate is True
    ),
    "rank4_rand": (
        lambda: (
            torch.rand((1, 2, 4, 5), dtype=torch.float32),
            (
                torch.tensor([0, 0], dtype=torch.int64),
                torch.tensor([1, 0], dtype=torch.int64),
                torch.tensor([2, 3], dtype=torch.int64),
            ),
            torch.tensor(([0, 1, 2, 3, 4], [5, 6, 7, 8, 9]), dtype=torch.float32),
            False,
        ),
        0,  # used for u55 tests to config n_expected_delgates, only 1 when accumulate is True
    ),
    "rank5_ones": (
        lambda: (
            torch.ones((3, 4, 20, 9, 5), dtype=torch.float32),
            (
                torch.tensor(
                    [0, 2, 2],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [1, 1, 1],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [4, 8, 5],
                    dtype=torch.int64,
                ),
            ),
            torch.randn((3, 9, 5), dtype=torch.float32),
            False,
        ),
        0,  # used for u55 tests to config n_expected_delgates, only 1 when accumulate is True
    ),
    "rank6_rand": (
        lambda: (
            torch.rand((1, 2, 3, 4, 2, 1), dtype=torch.float32),
            (
                torch.tensor(
                    [0, 0, 0],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [1, 1, 1],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [1, 2, 0],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [1, 2, 1],
                    dtype=torch.int64,
                ),
            ),
            torch.randn((3, 2, 1), dtype=torch.float32),
            False,
        ),
        0,  # used for u55 tests to config n_expected_delgates, only 1 when accumulate is True
    ),
    "same_index": (
        lambda: (
            torch.rand((1, 2, 3), dtype=torch.float32),
            (
                torch.tensor(
                    [0, 0],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [1, 1],
                    dtype=torch.int64,
                ),
            ),
            torch.randn((2, 3), dtype=torch.float32),
            False,
        ),
        0,  # used for u55 tests to config n_expected_delgates, only 1 when accumulate is True
    ),
    "broadcast_indices_mismatch": (
        lambda: (
            torch.zeros((1, 2, 3, 4), dtype=torch.float32),
            (
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([0, 1], dtype=torch.int64),
                torch.tensor([1], dtype=torch.int64),
            ),
            torch.randn((2, 4), dtype=torch.float32),
            False,
        ),
        0,
    ),
    "broadcast_values_scalar": (
        lambda: (
            torch.zeros((3, 4), dtype=torch.float32),
            (torch.tensor([0, 2], dtype=torch.int64),),
            torch.tensor([5.0], dtype=torch.float32),
            False,
        ),
        0,
    ),
    "broadcast_values_scalar_0d": (
        lambda: (
            torch.zeros((3, 4), dtype=torch.float32),
            (torch.tensor([0, 2], dtype=torch.int64),),
            torch.tensor(5.0, dtype=torch.float32),
            False,
        ),
        0,
    ),
    "broadcast_values_vector": (
        lambda: (
            torch.zeros((3, 4), dtype=torch.float32),
            (torch.tensor([0, 2], dtype=torch.int64),),
            torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32),
            False,
        ),
        0,
    ),
    "broadcast_values_with_implicit_w_and_c": (
        lambda: (
            torch.zeros((5, 2), dtype=torch.float32),
            (torch.tensor([0, 2], dtype=torch.int64),),
            torch.tensor([10.0, 20.0], dtype=torch.float32),
            False,
        ),
        0,
    ),
    "bool_mask_scalar": (
        lambda: (
            torch.randn((2, 3, 4), dtype=torch.float32),
            (
                torch.arange(3).expand(2, 3)
                >= torch.tensor([3, 2], dtype=torch.int64)[:, None],
            ),
            torch.tensor(0.0, dtype=torch.float32),
            False,
        ),
        0,
    ),
    "none_indices": (
        lambda: (
            torch.ones((5, 3, 2, 2), dtype=torch.float32),
            (torch.IntTensor([2, 3, 0]), None),
            torch.zeros(1),
            False,
        ),
        0,
    ),
    "none_indices_2": (
        lambda: (
            torch.ones((5, 3, 2, 2), dtype=torch.float32),
            (None, torch.IntTensor([2, 0]), None),
            torch.rand(2, 2, 2),
            False,
        ),
        0,
    ),
    "none_indices_3": (
        lambda: (
            torch.ones((5, 3, 2, 2), dtype=torch.float32),
            (None, torch.IntTensor([2, 1, 0]), None, None),
            torch.zeros(1),
            False,
        ),
        0,
    ),
    "none_indices_4": (
        lambda: (
            torch.ones((5, 3, 2, 2), dtype=torch.float32),
            (
                None,
                torch.IntTensor(
                    [
                        2,
                    ]
                ),
                None,
                torch.IntTensor([0]),
            ),
            torch.zeros(1, 5, 2),
            False,
        ),
        0,
    ),
    "none_indices_5": (
        lambda: (
            torch.ones((5, 3, 2, 2), dtype=torch.float32),
            (None, torch.IntTensor([2, 0]), None, torch.IntTensor([0])),
            torch.zeros(2, 1, 2),
            False,
        ),
        0,
    ),
    "none_contiguous_indices": (
        lambda: (
            torch.ones(2, 3, 3, 2),
            (
                None,
                torch.tensor([0, 2], dtype=torch.int32),
                torch.tensor([1, 0], dtype=torch.int32),
            ),
            torch.arange(8.0).reshape(2, 2, 2),
            False,
        ),
        0,
    ),
    "none_and_bool_indices_scalar": (
        lambda: (
            torch.randn((2, 3, 4), dtype=torch.float32),
            (None, torch.tensor([True, False, True]), None),
            torch.tensor(0.0, dtype=torch.float32),
            False,
        ),
        0,
    ),
}
mixed_indices_not_supported = {
    "bool_and_tensor_indices_scalar": (
        lambda: (
            torch.randn((2, 3, 4), dtype=torch.float32),
            (
                torch.tensor([True, False]),
                torch.tensor([1, 2], dtype=torch.int64),
            ),
            torch.tensor(0.0, dtype=torch.float32),
            False,
        ),
        0,
    ),
    "bool_mask_tensor": (
        lambda: (
            torch.randn((2, 3, 4), dtype=torch.float32),
            (torch.tensor([True, False]),),
            torch.rand((1, 3, 4), dtype=torch.float32),
            False,
        ),
        0,
    ),
    "two_bool_mask_scalar": (
        lambda: (
            torch.randn((2, 3, 4), dtype=torch.float32),
            (
                torch.tensor([False, True]),
                torch.tensor([True, False, False]),
            ),
            torch.tensor(0.0, dtype=torch.float32),
            False,
        ),
        0,
    ),
    "two_bool_mask_tensor": (
        lambda: (
            torch.randn((2, 3, 4), dtype=torch.float32),
            (
                torch.tensor([False, True]),
                torch.tensor([True, False, False]),
            ),
            torch.rand((1, 4), dtype=torch.float32),
            False,
        ),
        0,
    ),
}
test_data_int = {
    "rank3_zeros_int8": (
        lambda: (
            torch.zeros((1, 3, 2), dtype=torch.int8),
            (
                torch.tensor([0, 0], dtype=torch.int64),
                torch.tensor([2, 1], dtype=torch.int64),
            ),
            torch.randint(-5, 5, (2, 2), dtype=torch.int8),
            False,
        ),
        0,  # used for u55 tests to config n_expected_delgates, only 1 when accumulate is True
    ),
    "rank4_accumulate_int32": (
        lambda: (
            torch.ones((3, 4, 20, 9), dtype=torch.int32),
            (
                torch.tensor(
                    [0, 2, 2],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [1, 1, 1],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [4, 8, 5],
                    dtype=torch.int64,
                ),
                torch.tensor(
                    [1, 2, 3],
                    dtype=torch.int64,
                ),
            ),
            torch.zeros((3), dtype=torch.int32),
            True,
        ),
        1,  # used for u55 tests to config n_expected_delgates, only 1 when accumulate is True
    ),
}
test_data_suite_bf16 = {
    "rank3_rand_bf16": (
        lambda: (
            torch.rand((4, 5, 3), dtype=torch.bfloat16),
            (
                torch.tensor([0, 2], dtype=torch.int64),
                torch.tensor([1, 3], dtype=torch.int64),
            ),
            torch.rand((2, 3), dtype=torch.bfloat16),
            False,
        ),
        0,
    ),
}
test_data_suite_fp8 = {
    "rank2_fp8e4m3": (
        lambda: (
            torch.rand((4, 5), dtype=torch.float32).to(torch.float8_e4m3fn),
            (torch.tensor([0, 2], dtype=torch.int32),),
            torch.rand((2, 5), dtype=torch.float32).to(torch.float8_e4m3fn),
            False,
        ),
        "fp8e4m3",
    ),
    "rank3_fp8e5m2": (
        lambda: (
            torch.rand((3, 4, 2), dtype=torch.float32).to(torch.float8_e5m2),
            (
                torch.tensor([0, 2], dtype=torch.int32),
                torch.tensor([1, 3], dtype=torch.int32),
            ),
            torch.rand((2, 2), dtype=torch.float32).to(torch.float8_e5m2),
            False,
        ),
        "fp8e5m2",
    ),
}


class IndexPut(torch.nn.Module):
    aten_op = "torch.ops.aten.index_put.default"
    exir_op = "executorch_exir_dialects_edge__ops_aten_index_put_default"

    def forward(
        self,
        x: torch.Tensor,
        y: tuple[torch.Tensor],
        z: torch.Tensor,
        acc: bool,
    ):
        # Needs to use aten op directly to allow None indices.
        return torch.ops.aten.index_put.default(x, indices=y, values=z, accumulate=acc)


input_t = tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool], int]
input_no_indices_t = tuple[torch.Tensor, torch.Tensor]

xfails = {
    "same_index": "MLETORCH-1596: index_put with repeated indices not supported",
}

accumulate_test_data = {
    "scatter_reduce_example": lambda: (
        torch.tensor([10.0, 20.0, 30.0, 40.0]),
        (torch.tensor([1, 1, 3], dtype=torch.int32),),
        torch.tensor([2.0, 3.0, 7.0]),
        True,
    ),
    "eight_updates": lambda: (
        torch.ones(4, 2),
        (torch.tensor([1, 1, 3, 1, 3, 1, 1, 1], dtype=torch.int32),),
        torch.arange(16.0).reshape(8, 2) / 3,
        True,
    ),
    "nine_updates": lambda: (
        torch.ones(4, 2),
        (torch.tensor([1, 1, 3, 1, 3, 1, 1, 1, 3], dtype=torch.int32),),
        torch.arange(18.0).reshape(9, 2) / 3,
        True,
    ),
    "thirty_two_updates": lambda: (
        torch.ones(4, 2),
        (torch.arange(32, dtype=torch.int32) % 4,),
        torch.ones(32, 2),
        True,
    ),
    "leading_none": lambda: (
        torch.ones(2, 3, 3, 2),
        (
            None,
            torch.tensor([1, 1], dtype=torch.int32),
            torch.tensor([1, 1], dtype=torch.int32),
        ),
        torch.arange(8.0).reshape(2, 2, 2),
        True,
    ),
    "repeated_indices": lambda: (
        torch.ones(5),
        (torch.tensor([1, 1, 3, 3], dtype=torch.int32),),
        torch.tensor([10.0, 20.0, 30.0, 40.0]),
        True,
    ),
    "repeated_two_indices": lambda: (
        torch.ones(3, 2),
        (
            torch.tensor([1, 1, 2], dtype=torch.int32),
            torch.tensor([0, 0, 1], dtype=torch.int32),
        ),
        torch.tensor([5.0, 10.0, 15.0]),
        True,
    ),
    "broadcast_values": lambda: (
        torch.ones(4, 2),
        (torch.tensor([1, 1, 1], dtype=torch.int32),),
        torch.tensor(5.0),
        True,
    ),
    "broadcast_indices": lambda: (
        torch.ones(3, 2),
        (
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([0, 0, 1], dtype=torch.int32),
        ),
        torch.tensor([5.0, 10.0, 15.0]),
        True,
    ),
    "cancellation": lambda: (
        torch.ones(2),
        (torch.tensor([0, 0, 0], dtype=torch.int32),),
        torch.tensor([8.0, -8.0, 1.0]),
        True,
    ),
}


@common.parametrize("test_data", accumulate_test_data)
def test_index_put_accumulate_tosa_FP(test_data):
    TosaPipelineFP(
        IndexPut(), test_data(), aten_op=IndexPut.aten_op, exir_op=IndexPut.exir_op
    ).run()


@common.parametrize("test_data", accumulate_test_data)
def test_index_put_accumulate_tosa_INT(test_data):
    TosaPipelineINT(
        IndexPut(), test_data(), aten_op=IndexPut.aten_op, exir_op=IndexPut.exir_op
    ).run()


def test_index_put_accumulate_cancellation_tosa_INT16():
    inputs = (
        torch.ones(2),
        (torch.tensor([0, 0, 0], dtype=torch.int32),),
        torch.tensor([100.0, -100.0, 1.0]),
        True,
    )
    TosaPipelineINT(
        IndexPut(),
        inputs,
        aten_op=IndexPut.aten_op,
        exir_op=IndexPut.exir_op,
        tosa_extensions=["int16"],
    ).run()


@common.SkipIfNoModelConverter
@common.parametrize("test_data", accumulate_test_data)
def test_index_put_accumulate_vgf_quant(test_data):
    VgfPipeline(
        IndexPut(), test_data(), aten_op=IndexPut.aten_op, exir_op=IndexPut.exir_op
    ).run()


@common.SkipIfNoModelConverter
@common.parametrize("test_data", accumulate_test_data)
def test_index_put_accumulate_vgf_no_quant(test_data):
    VgfPipeline(
        IndexPut(),
        test_data(),
        aten_op=IndexPut.aten_op,
        exir_op=IndexPut.exir_op,
        quantize=False,
    ).run()


@common.XfailIfNoCorstone320
@common.parametrize("test_data", accumulate_test_data)
def test_index_put_accumulate_u85_INT(test_data):
    EthosU85PipelineINT(
        IndexPut(), test_data(), aten_ops=IndexPut.aten_op, exir_ops=IndexPut.exir_op
    ).run()


@common.parametrize(
    "test_module", test_data_suite_fp | test_data_suite_bf16, xfails=xfails
)
def test_index_put_tosa_FP(test_module: input_t):
    pipeline = TosaPipelineFP[input_t](
        IndexPut(),
        test_module[0](),
        aten_op=IndexPut.aten_op,
        exir_op=IndexPut.exir_op,
        transform_passes=[
            InsertInt32CastsAfterInt64PlaceholdersPass(),
        ],  # int64 inputs are not currently supported and need to be cast to int32
        tosa_extensions=["bf16"],
    )
    pipeline.run()


@common.parametrize("test_module", test_data_suite_fp8)
def test_index_put_tosa_FP_fp8(test_module):
    test_data, tosa_extension = test_module
    pipeline = TosaPipelineFP(
        IndexPut(),
        test_data(),
        aten_op=IndexPut.aten_op,
        exir_op=IndexPut.exir_op,
        tosa_extensions=[tosa_extension],
    )
    pipeline.run()


@common.parametrize("test_module", test_data_suite_fp | test_data_int, xfails=xfails)
def test_index_put_tosa_INT(test_module: input_t):
    pipeline = TosaPipelineINT[input_t](
        IndexPut(),
        test_module[0](),
        aten_op=IndexPut.aten_op,
        exir_op=IndexPut.exir_op,
    )
    pipeline.run()


@common.parametrize("test_module", test_data_suite_fp | test_data_int)
def test_index_put_u55_INT(test_module: input_t):
    # SCATTER op is not supported on U55
    test_data = test_module[0]()
    pipeline = OpNotSupportedPipeline[input_t](
        IndexPut(),
        test_data,
        {IndexPut.exir_op: 1},
        quantize=True,
        u55_subset=True,
        n_expected_delegates=test_module[1],
    )
    if test_data[3] or any(index is None for index in test_data[1]):
        # Surrounding arithmetic and permutes may delegate; writes stay on CPU.
        pipeline.pop_stage("check_count.exir")
        pipeline.add_stage(pipeline.tester.check_count, {IndexPut.exir_op: 1})
    pipeline.run()


@common.XfailIfNoCorstone320
@common.parametrize(
    "test_module",
    test_data_suite_fp | test_data_int,
)
def test_index_put_u85_INT(test_module: input_t):
    """same_index test case already supported on u85 even though it is not
    supported by TOSA spec.

    This is because the SCATTER is converted to a DMA op where the destination
    is specified by the index and each index leads to one copy to the output
    tensor. It has been implemented so because there is no realistic way of
    detecting repeat indices at runtime.

    """
    pipeline = EthosU85PipelineINT[input_t](
        IndexPut(),
        test_module[0](),
        aten_ops=IndexPut.aten_op,
        exir_ops=IndexPut.exir_op,
    )
    # The indices arg tensors have to be cast to int32 and the _to_dim_order_copy op is not delegated as it has int64 inputs, therefore portable ops have to be used.
    pipeline.tester.use_portable_ops = True
    pipeline.run()


@common.parametrize("test_module", test_data_suite_fp8)
@common.SkipIfNoModelConverter
def test_index_put_vgf_no_quant_fp8(test_module):
    test_data, _ = test_module
    pipeline = VgfPipeline(
        IndexPut(),
        test_data(),
        aten_op=IndexPut.aten_op,
        exir_op=IndexPut.exir_op,
        tosa_extensions=["fp8e4m3", "fp8e5m2"],
        quantize=False,
        atol=0,
        rtol=0,
    )
    pipeline.run()


@common.SkipIfNoModelConverter
@common.parametrize(
    "test_module",
    test_data_suite_fp | test_data_suite_bf16 | test_data_int,
    xfails=xfails,
)
def test_index_put_vgf_no_quant(test_module: input_t):
    pipeline = VgfPipeline[input_t](
        IndexPut(),
        test_module[0](),
        aten_op=IndexPut.aten_op,
        exir_op=IndexPut.exir_op,
        transform_passes=[
            InsertInt32CastsAfterInt64PlaceholdersPass(),
        ],  # int64 inputs are not currently supported and need to be cast to int32
        quantize=False,
    )
    pipeline.run()


@common.SkipIfNoModelConverter
@common.parametrize("test_module", test_data_suite_fp | test_data_int, xfails=xfails)
def test_index_put_vgf_quant(test_module: input_t):
    pipeline = VgfPipeline[input_t](
        IndexPut(),
        test_module[0](),
        aten_op=IndexPut.aten_op,
        exir_op=IndexPut.exir_op,
    )
    pipeline.run()


@common.parametrize("test_module", mixed_indices_not_supported)
def test_index_put_tosa_FP_not_delegated(test_module: input_t):
    pipeline = OpNotSupportedPipeline[input_t](
        IndexPut(),
        test_module[0](),
        {IndexPut.exir_op: 1},
        quantize=False,
        u55_subset=False,
        n_expected_delegates=0,
    )
    pipeline.run()


@common.parametrize("test_module", mixed_indices_not_supported)
def test_index_put_tosa_INT_not_delegated(test_module: input_t):
    pipeline = OpNotSupportedPipeline[input_t](
        IndexPut(),
        test_module[0](),
        {IndexPut.exir_op: 1},
        quantize=True,
        n_expected_delegates=0,
    )
    pipeline.run()

# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Tuple

import pytest
import torch
from executorch.backends.arm._passes import InsertInt32CastsAfterInt64PlaceholdersPass

from executorch.backends.arm.test.tester.test_pipeline import (
    PassPipeline,
    TosaPipelineINT,
)

input_t = Tuple[torch.Tensor, torch.Tensor]  # weights, indices
input_t3 = Tuple[torch.Tensor, torch.LongTensor, torch.Tensor]


class Int64InputModel(torch.nn.Module):
    def forward(self, weights: torch.Tensor, indices: torch.Tensor):
        return torch.embedding(weights, indices)

    def get_inputs(self) -> input_t:
        return (
            torch.randn(9, 3),
            torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64),
        )


def test_insert_int32_casts_after_int64_placeholders_tosa_FP():
    module = Int64InputModel()
    op_checks_before = {
        "executorch_exir_dialects_edge__ops_aten_embedding_default": 1,
    }
    op_checks_after = {
        "executorch_exir_dialects_edge__ops_dim_order_ops__to_dim_order_copy_default": 1,
        "executorch_exir_dialects_edge__ops_aten_embedding_default": 1,
    }

    pipeline = PassPipeline[input_t](
        module,
        module.get_inputs(),
        ops_before_pass=op_checks_before,
        ops_after_pass=op_checks_after,
        pass_list=[InsertInt32CastsAfterInt64PlaceholdersPass],
    )
    pipeline.pop_stage(-1)  # Do not compare output
    pipeline.run()


class UpcastToInt64ForIndexCopyInplaceModel(torch.nn.Module):
    aten_ops = [
        "torch.ops.dim_order_ops._to_dim_order_copy.default",
        "torch.ops.aten.index_put_.default",
    ]

    def forward(self, x: torch.Tensor, index: torch.LongTensor, y: torch.Tensor):
        return x.index_copy_(0, index, y)

    def get_inputs(self) -> input_t3:
        return (
            torch.zeros(5, 3),
            torch.LongTensor([0, 4, 2]),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float),
        )


def test_insert_int32_casts_after_int64_placeholders_tosa_INT_upcast_for_index_copy_inplace():
    module = UpcastToInt64ForIndexCopyInplaceModel()

    # In TOSA+INT index_copy_ decomposes to index_put_
    # There should also be cast from int64 to int32
    pipeline = TosaPipelineINT[input_t3](
        module,
        module.get_inputs(),
        aten_op=UpcastToInt64ForIndexCopyInplaceModel.aten_ops,
    )
    pipeline.run()


class UpcastToInt64ForIndexCopyModel(torch.nn.Module):
    aten_ops = [
        "torch.ops.dim_order_ops._to_dim_order_copy.default",
        "torch.ops.aten.index_put.default",
    ]

    def forward(self, x: torch.Tensor, index: torch.LongTensor, y: torch.Tensor):
        return x.index_copy(0, index, y)

    def get_inputs(self) -> input_t3:
        return (
            torch.zeros(5, 3),
            torch.LongTensor([0, 4, 2]),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float),
        )


def test_insert_int32_casts_after_int64_placeholders_tosa_INT_upcast_for_index_copy():
    module = UpcastToInt64ForIndexCopyModel()

    # In TOSA+INT index_copy decomposes to index_put
    # There should also be cast from int64 to int32
    pipeline = TosaPipelineINT[input_t3](
        module,
        module.get_inputs(),
        aten_op=UpcastToInt64ForIndexCopyModel.aten_ops,
    )
    pipeline.run()


@pytest.mark.parametrize(
    ("use_buffer", "index_handle"),
    [(False, 17), (True, 23), (False, None)],
    ids=["placeholder", "get_attr", "placeholder-without-handle"],
)
def test_one_hot_cast_metadata(use_buffer, index_handle):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("indices", torch.tensor([2, 1, 3]))

        def forward(self, x):
            index = self.indices if use_buffer else x
            return torch.nn.functional.one_hot(index, 4), index.eq(x)

    x = torch.tensor([3, 0, 2])
    model = Model()
    gm = torch.export.export(model, (x,)).module()
    one_hot_op = torch.ops.aten.one_hot.default
    (one_hot,) = gm.graph.find_nodes(op="call_function", target=one_hot_op)
    index = one_hot.args[0]
    assert index.op == ("get_attr" if use_buffer else "placeholder")
    if index_handle is not None:
        index.meta["debug_handle"] = index_handle
    else:
        index.meta.pop("debug_handle", None)
    index.meta["stack_trace"] = "original index"
    one_hot.meta["debug_handle"] = 41
    one_hot.meta["stack_trace"] = "original one_hot"

    result = InsertInt32CastsAfterInt64PlaceholdersPass()(gm)
    assert result.modified
    # The pass inserts casts in gm before replaying it into result.graph_module.
    for graph in (gm.graph, result.graph_module.graph):
        (one_hot,) = graph.find_nodes(op="call_function", target=one_hot_op)
        restore = one_hot.args[0]
        narrow = restore.args[0]
        assert restore.meta["val"].shape == x.shape
        assert one_hot.meta["val"].shape == (*x.shape, 4)
        for cast, dtype, handle, trace in (
            (restore, torch.int64, 41, "original one_hot"),
            (narrow, torch.int32, index_handle, "original index"),
        ):
            assert cast.target == torch.ops.dim_order_ops._to_dim_order_copy.default
            assert cast.kwargs["dtype"] == cast.meta["val"].dtype == dtype
            assert cast.meta["val"].shape == x.shape
            assert cast.meta.get("debug_handle") == handle
            assert trace in cast.meta["stack_trace"]
            if tensor_meta := cast.meta.get("tensor_meta"):
                assert tensor_meta.shape == x.shape
                assert tensor_meta.dtype == dtype
        (eq,) = graph.find_nodes(op="call_function", target=torch.ops.aten.eq.Tensor)
        assert eq.args[0] is narrow
        graph.lint()
    torch.testing.assert_close(result.graph_module(x), model(x))

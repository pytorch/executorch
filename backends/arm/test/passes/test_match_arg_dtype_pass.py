# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.arm._passes.match_arg_dtype_pass import MatchArgDtypePass
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode


@pytest.mark.parametrize(
    ("input_dtype", "cast_dtypes"),
    [
        (torch.int32, (torch.float32,)),
        (torch.bool, (torch.int8, torch.float32)),
    ],
    ids=["single_cast", "via_int8"],
)
def test_promotion_casts_preserve_consumer_provenance(input_dtype, cast_dtypes):
    x = torch.tensor([[0.5, 1.0, 1.5], [2.5, 3.0, 3.5]])
    y = torch.tensor([0, 1, -2], dtype=input_dtype)
    expected = x + y

    graph = torch.fx.Graph()
    lhs = graph.placeholder("x")
    rhs = graph.placeholder("y")
    add_op = exir_ops.edge.aten.add.Tensor
    add = graph.call_function(add_op, (lhs, rhs))
    graph.output(add)
    fake_mode = FakeTensorMode()
    lhs.meta["val"] = fake_mode.from_tensor(x)
    rhs.meta["val"] = fake_mode.from_tensor(y)
    rhs.meta["debug_handle"] = 41
    add.meta["val"] = fake_mode.from_tensor(expected)
    provenance = {
        "debug_handle": 42,
        "nn_module_stack": {"consumer": ("consumer", torch.nn.Module)},
        "source_fn_stack": [("consumer", add_op)],
    }
    add.meta.update(provenance)
    add.meta["stack_trace"] = "original add traceback"
    add.meta["input_qparams"] = {0: "original input"}
    add.meta["output_qparams"] = {0: "original output"}

    result = MatchArgDtypePass()(torch.fx.GraphModule({}, graph))
    assert result is not None and result.modified
    rewritten = result.graph_module.graph
    rewritten.lint()
    casts = rewritten.find_nodes(
        op="call_function",
        target=exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
    )
    assert tuple(node.meta["val"].dtype for node in casts) == cast_dtypes
    for node in casts:
        assert node.meta["val"].shape == y.shape
        for key, value in provenance.items():
            assert node.meta.get(key) == value, (node.name, key)
        assert "original add traceback" in node.meta["stack_trace"]
        assert not node.meta.get("input_qparams")
        assert not node.meta.get("output_qparams")

    (consumer,) = rewritten.find_nodes(op="call_function", target=add_op)
    assert consumer.args[1] is casts[-1]
    torch.testing.assert_close(result.graph_module(x, y), expected)

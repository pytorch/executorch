# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.arm._passes import RewriteBoolToFp32CastViaInt8Pass
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops


def test_bool_to_fp32_cast_preserves_provenance() -> None:
    class Cast(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(torch.float32)

    x = torch.tensor([False, True])
    ep = to_edge(
        torch.export.export(Cast(), (x,)),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()
    target = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
    (original,) = ep.graph.find_nodes(op="call_function", target=target)
    original.all_input_nodes[0].meta["debug_handle"] = 1001
    source = {
        "debug_handle": 1002,
        "nn_module_stack": {"cast": ("cast", torch.nn.Module)},
        "source_fn_stack": [("cast", original.target)],
    }
    original.meta.update(source)
    original.meta["stack_trace"] = "original bool-to-fp32 cast"

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+FP+INT")):
        result = RewriteBoolToFp32CastViaInt8Pass()(ep.graph_module)
    assert result is not None and result.modified
    graph = result.graph_module.graph
    graph.lint()
    int8_cast, fp32_cast = graph.find_nodes(op="call_function", target=target)
    assert fp32_cast.args == (int8_cast,)
    for node, dtype in ((int8_cast, torch.int8), (fp32_cast, torch.float32)):
        assert node.meta["val"].dtype == dtype
        for key, value in source.items():
            assert node.meta.get(key) == value, (node.name, key)
        assert "original bool-to-fp32 cast" in node.meta["stack_trace"]

    (actual,) = result.graph_module(x)
    torch.testing.assert_close(actual, x.float())

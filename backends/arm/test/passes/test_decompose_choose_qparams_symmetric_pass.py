# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.arm._passes.decompose_choose_qparams_symmetric_pass import (
    DecomposeChooseQParamsSymmetricPass,
)
from executorch.backends.arm.constants import ARM_DYNAMIC_W8A8_LINEAR_META_KEY
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops


def test_decompose_choose_qparams_symmetric_preserves_provenance() -> None:
    class Model(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            scale, zero_point = (
                torch.ops.quantized_decomposed.choose_qparams_symmetric.tensor(
                    x, -127, 127, 2**-12, torch.int8
                )
            )
            return scale, zero_point

    ep = to_edge(
        torch.export.export(Model(), (torch.randn(2, 3),)),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()
    target = exir_ops.edge.quantized_decomposed.choose_qparams_symmetric.tensor
    (choose,) = [node for node in ep.graph.nodes if node.target == target]
    assert len(choose.users) == 2
    source_metadata = {
        "nn_module_stack": {"qparams": ("qparams", torch.nn.Module)},
        "source_fn_stack": [("qparams", choose.target)],
        "debug_handle": 987654321,
    }
    choose.meta.update(source_metadata)
    choose.meta["stack_trace"] = "originating choose_qparams_symmetric stack trace"
    choose.meta["input_qparams"] = {0: "do not inherit"}
    choose.meta["output_qparams"] = {0: "do not inherit"}
    for user in choose.users:
        user.meta["debug_handle"] = 987654320

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+FP+INT")):
        result = DecomposeChooseQParamsSymmetricPass(ep)(ep.graph_module)
    assert result is not None and result.modified
    result.graph_module.graph.lint()
    generated = [
        node for node in result.graph_module.graph.nodes if node.op == "call_function"
    ]
    assert len(generated) == 8
    assert all(node.target != target for node in generated)
    for node in generated:
        for key, value in source_metadata.items():
            assert node.meta.get(key) == value, (node.name, key)
        assert "originating choose_qparams_symmetric stack trace" in node.meta.get(
            "stack_trace", ""
        )
        assert not node.meta.get("input_qparams")
        assert not node.meta.get("output_qparams")
        assert isinstance(node.meta["val"], torch.Tensor)

    scale, zero_point = result.graph_module.graph.output_node().args[0]
    assert scale.meta[ARM_DYNAMIC_W8A8_LINEAR_META_KEY] == {
        "dynamic_qparam": "scale",
        "symmetric": True,
    }
    assert zero_point.meta[ARM_DYNAMIC_W8A8_LINEAR_META_KEY] == {
        "dynamic_qparam": "zero_point",
        "symmetric": True,
        "value": 0,
    }
    assert scale.meta["val"].shape == (1,)
    assert scale.meta["val"].dtype == torch.float32
    assert zero_point.meta["val"].shape == (1,)
    assert zero_point.meta["val"].dtype == torch.int32

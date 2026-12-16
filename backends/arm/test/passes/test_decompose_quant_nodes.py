# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Tuple

import torch
from executorch.backends.arm._passes import (
    DecomposeChooseQParamsSymmetricPass,
    DecomposeQuantNodesPass,
)
from executorch.backends.arm.constants import DEQUANT_PER_TENSOR_OP, QUANT_PER_TENSOR_OP
from executorch.backends.arm.quantizer.arm_quantizer import (
    get_symmetric_quantization_config,
    TOSAQuantizer,
)
from executorch.backends.arm.test.common import parametrize
from executorch.backends.arm.test.tester.quantize import ArmQuantize
from executorch.backends.arm.test.tester.test_pipeline import PassPipeline
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops


class Mul(torch.nn.Module):
    test_data = {
        "randn": (torch.randn(1, 3, 16, 16), torch.randn(1, 3, 16, 16)),
        "large_randn": (10e10 * torch.randn(1, 3, 16, 16), torch.randn(1, 3, 16, 16)),
    }

    def forward(self, x, y):
        return x * y


@parametrize("test_data", Mul.test_data)
def test_decompose_quant_nodes_tosa_INT(test_data: Tuple[torch.Tensor]):
    module = Mul()
    q_dq_ops = {
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 3,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 3,
    }
    # Verify that DecomposeQuantNodesPass removes quantize/dequantize nodes
    # and that the output is correct.
    pipeline = PassPipeline(
        module,
        test_data,
        quantize=True,
        pass_list=[
            DecomposeQuantNodesPass,
        ],
        ops_before_pass=q_dq_ops,
        ops_not_after_pass=list(q_dq_ops.keys()),
        tosa_extensions=["FP"],
    )
    pipeline.run()


@parametrize("quantize", {"quantize": True, "dequantize": False})
def test_scalar_qdq_constants_preserve_provenance(quantize: bool) -> None:
    class Model(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ops = torch.ops.quantized_decomposed
            if quantize:
                return ops.quantize_per_tensor.default(
                    x, 0.25, 3, -128, 127, torch.int8
                )
            return ops.dequantize_per_tensor.default(x, 0.25, 3, -128, 127, torch.int8)

    x = torch.tensor(
        [[-6, 0], [2, 80]], dtype=torch.float32 if quantize else torch.int8
    )
    model = Model()
    ep = to_edge(torch.export.export(model, (x,))).exported_program()
    target = QUANT_PER_TENSOR_OP if quantize else DEQUANT_PER_TENSOR_OP
    (original,) = ep.graph.find_nodes(op="call_function", target=target)
    original.all_input_nodes[0].meta["debug_handle"] = 1001
    provenance = {
        "debug_handle": 1002,
        "nn_module_stack": {"qdq": ("qdq", torch.nn.Module)},
        "source_fn_stack": [("qdq", target)],
    }
    original.meta.update(provenance)
    original.meta["stack_trace"] = "original scalar Q/DQ"
    original.meta["input_qparams"] = {0: "original input"}
    original.meta["output_qparams"] = {0: "original output"}

    result = DecomposeQuantNodesPass()(ep.graph_module)
    assert result is not None and result.modified
    graph = result.graph_module.graph
    graph.lint()
    constants = graph.find_nodes(
        op="call_function", target=exir_ops.edge.aten.full.default
    )
    assert len(constants) == 2
    assert {(node.args[1], node.meta["val"].dtype) for node in constants} == {
        (4.0 if quantize else 0.25, torch.float32),
        (3, torch.float32 if quantize else torch.int32),
    }
    for node in constants:
        for key, value in provenance.items():
            assert node.meta.get(key) == value, (node.name, key)
        assert "original scalar Q/DQ" in node.meta["stack_trace"]
        assert not node.meta.get("input_qparams")
        assert not node.meta.get("output_qparams")
        assert node.meta["val"].shape == (1, 1)

    (actual,) = result.graph_module(x)
    torch.testing.assert_close(actual, model(x))


def test_decompose_choose_qparams_symmetric() -> None:
    choose_qparams = (
        "executorch_exir_dialects_edge__ops_quantized_decomposed_"
        "choose_qparams_symmetric_tensor"
    )
    pipeline = PassPipeline(
        torch.nn.Linear(2, 1),
        (torch.tensor([[-1.0, 2.0]]),),
        quantize=True,
        ops_before_pass={choose_qparams: 2},
        ops_not_after_pass=[choose_qparams],
        pass_list=[DecomposeChooseQParamsSymmetricPass],
        tosa_extensions=["FP"],
    )
    config = get_symmetric_quantization_config(
        is_per_channel=True,
        is_dynamic=True,
        act_qmin=-127,
        act_qmax=127,
    )
    pipeline.change_args(
        "quantize",
        ArmQuantize(
            TOSAQuantizer(pipeline.tester.compile_spec),
            config,
            fold_quantize=True,
        ),
    )
    pipeline.run()

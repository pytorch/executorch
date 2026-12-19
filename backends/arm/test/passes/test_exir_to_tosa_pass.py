# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.arm._passes.exir_to_tosa_pass import ExirToTosaPass
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm._passes.rewrite_argmax_pass import RewriteArgmaxPass
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops


class ArgmaxToInt32(torch.nn.Module):
    def forward(self, tensor):
        return tensor.argmax(dim=1).to(torch.int32)


@pytest.mark.parametrize("profile", ["TOSA-1.0+FP", "TOSA-1.1+FP+bf16"])
def test_integer_helper_cast_keeps_legacy_lowering(profile):
    class IntegerCast(torch.nn.Module):
        def forward(self, tensor):
            return tensor.to(torch.int32)

    program = to_edge(
        torch.export.export(IntegerCast(), (torch.ones(2, 3, dtype=torch.int16),))
    ).exported_program()
    with TosaLoweringContext(TosaSpecification.create_from_string(profile)):
        result = ExirToTosaPass(program)(program.graph_module)
    assert result is not None
    assert any(
        node.target == exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        for node in result.graph_module.graph.nodes
    )
    assert not any(
        node.target == exir_ops.backend.tosa.CAST.default
        for node in result.graph_module.graph.nodes
    )


class CastToInt32(torch.nn.Module):
    def forward(self, tensor):
        return tensor.to(torch.int32)


class ArgmaxCastChain(torch.nn.Module):
    def forward(self, tensor):
        return tensor.argmax(dim=1).to(torch.int32).to(torch.float32)


class CastChain(torch.nn.Module):
    def forward(self, tensor):
        return tensor.to(torch.int32).to(torch.float32)


class PointwiseOperands(torch.nn.Module):
    def forward(self, tensor, other):
        return tensor * other, -tensor


@pytest.mark.parametrize(
    "module,expected_casts,expected_dtype",
    [
        (ArgmaxToInt32(), 0, torch.int32),
        (CastToInt32(), 1, torch.int32),
        (ArgmaxCastChain(), 1, torch.float32),
        (CastChain(), 2, torch.float32),
    ],
)
def test_lowering_converts_remaining_dimension_order_copies_to_casts(
    module, expected_casts, expected_dtype
):
    inputs = (torch.randn(2, 3),)
    program = to_edge(torch.export.export(module, inputs)).exported_program()
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+FP")):
        rewritten = RewriteArgmaxPass()(program.graph_module)
        assert rewritten is not None
        result = ExirToTosaPass(program)(rewritten.graph_module)
    assert result is not None
    assert (
        sum(
            node.target == exir_ops.backend.tosa.CAST.default
            for node in result.graph_module.graph.nodes
        )
        == expected_casts
    )
    assert not any(
        node.target == exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        for node in result.graph_module.graph.nodes
    )
    output = result.graph_module.graph.output_node().args[0][0]
    assert output.meta["val"].dtype == expected_dtype


@pytest.mark.parametrize("dtype", (torch.float32, torch.int8, torch.int16, torch.int32))
def test_pointwise_rewrites_keep_constant_operands_inline(dtype):
    inputs = (torch.ones(2, 3, dtype=dtype), torch.ones(2, 3, dtype=dtype))
    program = to_edge(
        torch.export.export(PointwiseOperands(), inputs)
    ).exported_program()
    input_zp, output_zp = 0, 0
    if dtype == torch.int8:
        input_zp, output_zp = 3, -4
        negate = next(
            node
            for node in program.graph.nodes
            if node.target == exir_ops.edge.aten.neg.default
        )
        negate.meta["input_qparams"] = {0: QuantArgs(0.5, input_zp, -128, 127, dtype)}
        negate.meta["output_qparams"] = {0: QuantArgs(0.5, output_zp, -128, 127, dtype)}

    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT+FP")):
        result = ExirToTosaPass(program)(program.graph_module)
    assert result is not None
    result.graph_module.graph.lint()
    multiply = next(
        node
        for node in result.graph_module.graph.nodes
        if node.target == exir_ops.backend.tosa.MUL.default
    )
    assert len(multiply.args) == 3
    assert multiply.args[2] == 0

    negate = next(
        node
        for node in result.graph_module.graph.nodes
        if node.target == exir_ops.backend.tosa.NEGATE.default
    )
    assert len(negate.args) == 3
    assert negate.args[1] == input_zp
    assert negate.args[2] == output_zp
    assert not result.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.backend.tosa.CONST.default
    )
